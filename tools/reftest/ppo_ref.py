"""A single-file reference PPO (GOV-034; owner 2026-12-06: "add a single-file PPO reference to the plan. Use benchmarks
using a known cheap model for comparison to make sure our learning is on the right track not broken").

Every line of the learner is in this file (CleanRL's ppo_atari layout), so a gap between it and SkyBot can be read down to
the line. Its settings are the SB3 reference recipe (tools/reftest/sb3_reference.py; ASS-037 section 3), so before it is
trusted it must reproduce SB3 on the same tasks (GOV-034 rung R0). It is a comparison, not a competitor: SkyBot need not
beat it, only show it is learning and holding what it learns where this learner does.

Recipe: NatureCNN (32-8x8/4, 64-4x4/2, 64-3x3/1, 512), orthogonal init (sqrt 2; policy head 0.01; value head 1), 4 stacked
frames, 8 environments, 128-step rollouts, 4 epochs of 4 minibatches (256 rows at 8 envs), Adam lr 2.5e-4 eps 1e-5, clip
0.1, entropy 0.01, value 0.5, gamma 0.99, GAE 0.95, gradient norm 0.5, per-minibatch advantage normalisation, rewards
scaled by a running SD of the discounted return (SB3's VecNormalize, norm_reward only). A time-out is bootstrapped with
V(next state) (no time-limit bias); a termination is not. No logit cap, no KL stop.

Envs: "maze" (cue_tmaze_env forced_visible, junction only, via sb3_maze.JunctionOnly), "doom:<scenario>"
(vizdoom_scenario_env.VizdoomScenarioEnv, 64 x 64), "gym:<id>" (tools/reftest/bench_envs.py: MiniGrid, Crafter; needs
pylib_bench on PYTHONPATH), "bandit" (a tiny colour -> action task for the contracts).

CONTINUOUS ACTIONS (GOV-037 5.6 A1, 2026-12-18): an env with `continuous = True` (its `n_actions` = the action vector's
size) gets a Gaussian policy with a state-independent log-std (SB3's PPO for Box spaces): the sampled action is clipped to
[-1, 1] for the env, the unclipped sample keeps its log-probability, SB3's continuous defaults clip 0.2 and entropy 0.0
replace the Atari recipe's 0.1 and 0.01, everything else as above. Envs: "reach" (tools/devworld/reach_world.py, A0; needs
MuJoCo) and "cont_bandit" (the contracts' tiny continuous task). Discrete envs are unchanged.

Writes <out>/episodes.csv (timesteps, return) and <out>/summary.json.
Run: PYTHONPATH=<dir of this file> python ppo_ref.py --env maze --steps 32768 --seed 1 --out <dir>

MEMORY (ASS-043 section 9; owner 2026-12-10: "yes, go ahead with the LSTM reference after 3.15"). `--memory lstm` is the
standard recurrent PPO (CleanRL's ppo_atari_lstm layout): one frame (no stack), the same NatureCNN and 512 layer, then an
LSTM(512 -> 128) whose state is carried across steps, zeroed at each episode start, and trained BY THE PPO LOSS through
time: each update re-runs every rollout from its saved initial state, minibatched by whole environments (8 envs / 4
minibatches = 2 sequences of 128 steps). `--memory none` (default) is the learner above, unchanged.
Envs for it: "maze_seq:hidden" / "maze_seq:visible" play EVERY frame of the forced cue maze (cue_tmaze_env `forced` /
`forced_visible`): five forced up-moves, then the junction choice (0 = left, 1 = right), 6 frames a trial. In `hidden` the
cue is on frame 1 only. Only the junction frame's action does anything, so the env marks it (`decides`) and the policy loss,
its advantage normalisation and the entropy use those rows only; the value loss uses every row. "delay_bandit" (a colour,
then 2 grey frames, then the choice) is the contracts' small memory task.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---- envs ---------------------------------------------------------------------------------------------------------------
class Bandit:
    """One decision per episode: the frame is red or blue; action 0 on red / 1 on blue pays +1, otherwise -1."""

    def __init__(self, seed=0, size=40):
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.n_actions = 2

    def _frame(self):
        img = np.zeros((self.size, self.size, 3), np.uint8)
        img[..., 0 if self.c == 0 else 2] = 200
        return img

    def reset(self):
        self.c = int(self.rng.integers(2))
        return self._frame()

    def step(self, a):
        r = 1.0 if int(a) == self.c else -1.0
        return self._frame(), r, True, False


class DelayBandit:
    """A colour (red or blue) on frame 0, then `delay` grey frames, then the choice: action 0 on red / 1 on blue pays +1,
    otherwise -1. Only the last frame's action counts (`decides`). A learner without memory scores 0 on average."""

    def __init__(self, seed=0, size=40, delay=2):
        self.rng = np.random.default_rng(seed)
        self.size, self.delay = size, delay
        self.n_actions = 2

    @property
    def decides(self):
        return self.t >= self.delay

    def _frame(self):
        img = np.full((self.size, self.size, 3), 60, np.uint8)
        if self.t == 0:
            img[...] = 0
            img[..., 0 if self.c == 0 else 2] = 200
        return img

    def reset(self):
        self.c, self.t = int(self.rng.integers(2)), 0
        return self._frame()

    def step(self, a):
        if not self.decides:
            self.t += 1
            return self._frame(), 0.0, False, False
        r = 1.0 if int(a) == self.c else -1.0
        return self._frame(), r, True, False


class MazeSeq:
    """Every frame of the forced cue maze (see the module note): the junction frame alone `decides`."""

    def __init__(self, variant, seed, size=64):
        from cue_tmaze_env import CueTMazeEnv
        # GOV-036 L5b: "hidden_w10" / "visible_w10" = the same maze with 10 forced waits before the walk (longer delay)
        base, _, w = variant.partition("_w")
        self.maze = CueTMazeEnv({"hidden": "forced", "visible": "forced_visible"}[base], wait=int(w or 0))
        self.size, self._seed = size, seed
        self.n_actions = 2

    @property
    def decides(self):
        from sb3_maze import FORCED
        return self.maze.t >= FORCED + self.maze.wait

    def _obs(self, img):
        from vizdoom_scenario_env import _resize
        return _resize(np.ascontiguousarray(img), self.size, self.size)

    def reset(self):
        img, _ = self.maze.reset(seed=self._seed)
        self._seed = None                       # seed the first trial only; later trials draw from the env's own rng
        return self._obs(img)

    def step(self, a):
        from sb3_maze import NATIVE
        native = NATIVE[int(a)] if self.decides else 1      # the env forces up-moves anyway before the junction
        img, r, te, tr, _ = self.maze.step(native)
        return self._obs(img), float(r), bool(te), bool(tr)


class ContBandit:
    """Continuous: one decision per episode; the frame is red or blue; reward -(a[0] - target)^2 with target +0.5 on red,
    -0.5 on blue (a second action dimension is ignored). Learned when the mean return rises well above a random policy's."""
    continuous = True

    def __init__(self, seed=0, size=40, target=0.5):
        self.rng = np.random.default_rng(seed)
        self.size = size
        self.n_actions = 2
        self.t = float(target)

    def _frame(self):
        img = np.zeros((self.size, self.size, 3), np.uint8)
        img[..., 0 if self.c == 0 else 2] = 200
        return img

    def reset(self):
        self.c = int(self.rng.integers(2))
        return self._frame()

    def step(self, a):
        target = self.t if self.c == 0 else -self.t
        return self._frame(), -float((float(a[0]) - target) ** 2), True, False


class Reach:
    """A0 (GOV-037 5.6): the first-person two-joint reach world, continuous joint targets in [-1, 1]^2.
    obs "state" / size 128: the A1b scrutiny diagnostics (2026-12-18), never a rung."""
    continuous = True

    def __init__(self, seed=0, obs="pixels", size=64, action_mode="target"):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "devworld"))
        import reach_world
        self.env = reach_world.ReachWorld(seed=seed, obs=obs, size=size, action_mode=action_mode)
        self.n_actions = 2

    def reset(self):
        return self.env.reset()[0]

    def step(self, a):
        o, r, te, tr, info = self.env.step(a)
        self.last_info = info                   # evaluator truth (final distance, reached) for --eval; never an input
        return o, float(r), bool(te), bool(tr)


class GymWrap:
    def __init__(self, env, n_actions):
        self.env, self.n_actions = env, n_actions

    def reset(self):
        return self.env.reset()[0]

    def step(self, a):
        o, r, te, tr, _ = self.env.step(int(a))
        return o, float(r), bool(te), bool(tr)


def make_env(name, seed):
    if name == "bandit":
        return Bandit(seed)
    if name == "cont_bandit":
        return ContBandit(seed)
    if name == "cont_bandit_edge":              # targets +-0.9: a mean that overshoots the [-1, 1] clip still scores
        return ContBandit(seed, target=0.9)
    if name == "reach":
        return Reach(seed)
    if name == "reach_state":                  # A1b scrutiny: numbers, not pixels (vision vs control)
        return Reach(seed, obs="state")
    if name == "reach128":                     # A1b scrutiny: 128 x 128 frames
        return Reach(seed, size=128)
    if name == "reach_delta":                  # A1b scrutiny: each action CHANGES the joint targets
        return Reach(seed, action_mode="delta")
    if name == "reach_state_delta":
        return Reach(seed, obs="state", action_mode="delta")
    if name == "delay_bandit":
        return DelayBandit(seed)
    if name.startswith("maze_seq:"):
        return MazeSeq(name.split(":", 1)[1], seed)
    if name == "maze":
        from sb3_maze import JunctionOnly
        return GymWrap(JunctionOnly(seed=seed), 2)
    if name.startswith("gym:"):                 # GOV-034 R2b/R4b/R6: bench_envs (MiniGrid, Crafter); pylib_bench on PYTHONPATH
        import gymnasium as gym
        import bench_envs  # noqa: F401  (registers the Bench-* ids)
        e = gym.make(name.split(":", 1)[1])
        return GymWrap(e, int(e.action_space.n))
    if name.startswith("doom:"):
        from vizdoom_scenario_env import VizdoomScenarioEnv
        e = VizdoomScenarioEnv(name.split(":", 1)[1], size=(64, 64), seed=seed)
        return GymWrap(e, int(e.action_space.n))
    raise ValueError(f"unknown env {name!r}")


# ---- network --------------------------------------------------------------------------------------------------------------
def layer(m, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(m.weight, std)
    nn.init.constant_(m.bias, bias)
    return m


POLICIES = ("gauss", "tanh", "beta")   # A1b scrutiny (2026-12-18): how a continuous action is drawn
# gauss: SB3's unbounded Gaussian, sample clipped to [-1, 1] (the default; its mean can drift past the bound and stay)
# tanh : the same Gaussian, the sample squashed by tanh (SAC style); the Jacobian term cancels in PPO's ratio
# beta : a Beta distribution per dimension on [0, 1], mapped to [-1, 1] (Chou et al. 2017: bounded by construction)


class Agent(nn.Module):
    def __init__(self, in_ch, size, n_actions, continuous=False, vector=False, policy="gauss"):
        super().__init__()
        if policy not in POLICIES:
            raise ValueError(policy)
        self.continuous, self.vector, self.policy, self.n_act = continuous, vector, policy, n_actions
        n_out = 2 * n_actions if (continuous and policy == "beta") else n_actions
        if continuous:                                   # SB3 Box: a state-independent log-std, starting at std 1
            self.log_std = nn.Parameter(torch.zeros(n_actions))
        if vector:                                       # SB3 MlpPolicy: 64-64 tanh, separate heads (in_ch = width)
            self.body = nn.Sequential(layer(nn.Linear(in_ch, 64)), nn.Tanh(), layer(nn.Linear(64, 64)), nn.Tanh())
            self.pi = layer(nn.Linear(64, n_out), std=0.01)
            self.v = layer(nn.Linear(64, 1), std=1.0)
            return
        cnn = nn.Sequential(layer(nn.Conv2d(in_ch, 32, 8, 4)), nn.ReLU(), layer(nn.Conv2d(32, 64, 4, 2)), nn.ReLU(),
                            layer(nn.Conv2d(64, 64, 3, 1)), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = cnn(torch.zeros(1, in_ch, size, size)).shape[1]
        self.body = nn.Sequential(cnn, layer(nn.Linear(n, 512)), nn.ReLU())
        self.pi = layer(nn.Linear(512, n_out), std=0.01)
        self.v = layer(nn.Linear(512, 1), std=1.0)

    def forward(self, x):
        h = self.body(x if self.vector else x / 255.0)
        return self.pi(h), self.v(h).squeeze(-1)

    def dist(self, out):
        """Categorical over logits, or (continuous) a diagonal Gaussian whose log_prob / entropy sum over dimensions."""
        if not self.continuous:
            return torch.distributions.Categorical(logits=out)
        if self.policy == "beta":
            al = nn.functional.softplus(out[..., :self.n_act]) + 1.0
            be = nn.functional.softplus(out[..., self.n_act:]) + 1.0
            return torch.distributions.Independent(torch.distributions.Beta(al, be), 1)
        return torch.distributions.Independent(torch.distributions.Normal(out, self.log_std.exp()), 1)

    def to_env(self, sample):
        """A drawn sample -> the env's action in [-1, 1]."""
        if self.policy == "tanh":
            return np.tanh(sample)
        if self.policy == "beta":
            return 2.0 * sample - 1.0
        return np.clip(sample, -1.0, 1.0)

    def best_guess(self, out):
        """The network output -> the env action of the policy's best guess (raw mean for gauss/tanh, Beta mean)."""
        if self.policy == "beta":
            al = nn.functional.softplus(out[..., :self.n_act]) + 1.0
            be = nn.functional.softplus(out[..., self.n_act:]) + 1.0
            return (2.0 * al / (al + be) - 1.0).numpy()
        return self.to_env(out.numpy())


class LSTMAgent(nn.Module):
    """CleanRL ppo_atari_lstm: NatureCNN -> 512 -> LSTM(128) -> policy and value heads."""

    def __init__(self, in_ch, size, n_actions, hidden=128):
        super().__init__()
        cnn = nn.Sequential(layer(nn.Conv2d(in_ch, 32, 8, 4)), nn.ReLU(), layer(nn.Conv2d(32, 64, 4, 2)), nn.ReLU(),
                            layer(nn.Conv2d(64, 64, 3, 1)), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = cnn(torch.zeros(1, in_ch, size, size)).shape[1]
        self.body = nn.Sequential(cnn, layer(nn.Linear(n, 512)), nn.ReLU())
        self.lstm = nn.LSTM(512, hidden)
        for name, p in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(p, 0)
            elif "weight" in name:
                nn.init.orthogonal_(p, 1.0)
        self.hidden = hidden
        self.pi = layer(nn.Linear(hidden, n_actions), std=0.01)
        self.v = layer(nn.Linear(hidden, 1), std=1.0)

    def zero_state(self, n):
        return (torch.zeros(1, n, self.hidden), torch.zeros(1, n, self.hidden))

    def forward(self, x, state, start):
        """x: [T*N, C, H, W] time-major; state: (h, c) each [1, N, H]; start: [T*N], 1 where the frame begins an episode
        (the state is zeroed before that frame). Returns logits, values ([T*N]) and the state after the last frame."""
        n = state[0].shape[1]
        feat = self.body(x / 255.0).reshape(-1, n, 512)
        start = start.reshape(-1, n)
        outs = []
        for f, s in zip(feat, start):
            keep = (1.0 - s).view(1, -1, 1)
            o, state = self.lstm(f.unsqueeze(0), (keep * state[0], keep * state[1]))
            outs.append(o)
        h = torch.cat(outs).flatten(0, 1)
        return self.pi(h), self.v(h).squeeze(-1), state


def gae(rewards, values, dones, last_value, gamma, lam):
    """rewards, values, dones: [T, N]; dones[t] = the episode ended at step t (after its reward). Standard GAE; a time-out's
    bootstrap is already folded into its reward by the collector."""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(T)):
        nv = last_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * nv * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv


class RunningReturnScale:
    """SB3 VecNormalize(norm_reward=True): divide rewards by the running SD of the discounted return."""

    def __init__(self, n, gamma):
        self.ret = np.zeros(n)
        self.gamma = gamma
        self.count, self.mean, self.var = 1e-4, 0.0, 1.0

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r
        b_mean, b_var, b_n = self.ret.mean(), self.ret.var(), len(self.ret)
        d = b_mean - self.mean
        tot = self.count + b_n
        self.mean += d * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + d * d * self.count * b_n / tot) / tot
        self.count = tot
        out = np.clip(r / np.sqrt(self.var + 1e-8), -10, 10)
        self.ret[done] = 0.0
        return out


def scaled_reward(scale, rew, done, boot):
    """The stored reward: the raw reward divided by the return SD (clipped), THEN the time-out bootstrap gamma * V(final
    frame). The critic learns scaled returns, so V is already in scaled units and is added as it is, as SB3 adds its
    terminal value after VecNormalize; the bootstrap never enters the return statistics. Until 2026-12-21 it was added to
    the raw reward before scaling, which shrank it by the reward scale (CodeRabbit on PR #4; ASS-013 section 51)."""
    return scale(rew, done) + boot


# ---- training -------------------------------------------------------------------------------------------------------------
def evaluate(agent, env_name, seed, episodes, stack):
    """GOV-037 5.6 A1b: the trained policy acting on its BEST GUESS (the Gaussian's mean, clipped; the argmax for discrete
    actions) for `episodes` fresh episodes (env seeds 10**6 + seed * 1000 + i, never trained on). Returns the mean
    episode return and, where the env reports them (the reach world), the mean final distance and the share reached."""
    rets, dists, hits, clipped, n_act = [], [], [], 0, 0
    for i in range(episodes):
        e = make_env(env_name, 10 ** 6 + seed * 1000 + i)
        vec = agent.vector
        fr = deque(maxlen=1 if vec else stack)
        o0 = np.asarray(e.reset())
        o = o0.astype(np.float32) if vec else np.ascontiguousarray(o0).transpose(2, 0, 1)
        for _ in range(0 if vec else stack - 1):
            fr.append(np.zeros_like(o))
        fr.append(o)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                out, _ = agent(torch.as_tensor(np.concatenate(list(fr), 0)[None], dtype=torch.float32))
            if agent.continuous:
                a = agent.best_guess(out[0])
                raw = out[0].numpy()[:agent.n_act]
                # at the edge: a best-guess component within 4 % of the bound (the gauss overshoot, a saturated tanh or
                # an extreme Beta all read here)
                clipped += int((np.abs(a) >= 0.96).sum())
                n_act += a.size
            else:
                a = int(out[0].argmax())
            o, r, te, tr = e.step(a)
            total += r
            done = te or tr
            fr.append(np.asarray(o, np.float32) if vec else np.ascontiguousarray(o).transpose(2, 0, 1))
        rets.append(total)
        info = getattr(e, "last_info", None) or {}
        if "dist" in info:
            dists.append(float(info["dist"]))
            hits.append(bool(info.get("reached")))
        if hasattr(e, "env") and hasattr(e.env, "close"):
            e.env.close()
    res = {"episodes": episodes, "return_mean": float(np.mean(rets))}
    if n_act:
        res["edge_share"] = clipped / n_act     # best-guess action components at the bound (|a| >= 0.96)
    if dists:
        res.update(final_dist_mean=float(np.mean(dists)), reached_share=float(np.mean(hits)))
    return res


def train(env_name, steps, seed, out, envs=8, n_steps=128, epochs=4, minibatches=4, lr=2.5e-4, clip=0.1, ent=0.01,
          vf=0.5, gamma=0.99, lam=0.95, max_grad=0.5, stack=4, threads=4, log=print, memory="none", eval_episodes=0,
          policy="gauss"):
    if memory != "none":
        if eval_episodes:   # train_seq has no best-guess evaluation: refuse rather than drop it silently (CodeRabbit, PR #4)
            raise ValueError(f"--eval is not available with --memory {memory}")
        return train_seq(env_name, steps, seed, out, memory, envs=envs, n_steps=n_steps, epochs=epochs,
                         minibatches=minibatches, lr=lr, clip=clip, ent=ent, vf=vf, gamma=gamma, lam=lam,
                         max_grad=max_grad, stack=stack, threads=threads, log=log)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    os.makedirs(out, exist_ok=True)
    E = [make_env(env_name, seed * 1000 + i) for i in range(envs)]
    nA = E[0].n_actions
    cont = bool(getattr(E[0], "continuous", False))
    if cont:                                            # SB3's continuous defaults (see the docstring)
        clip, ent = 0.2, 0.0
    frames = [deque(maxlen=stack) for _ in range(envs)]

    first = np.asarray(E[0].reset())
    vec = first.ndim == 1                               # vector observations (the A1b state diagnostic): no stack

    def push(i, o, reset=False):
        if vec:
            return np.asarray(o, np.float32)
        o = np.ascontiguousarray(o).transpose(2, 0, 1)
        if reset:
            frames[i].clear()
            for _ in range(stack - 1):
                frames[i].append(np.zeros_like(o))
        frames[i].append(o)
        return np.concatenate(list(frames[i]), 0)

    obs = np.stack([push(i, first if i == 0 else e.reset(), True) for i, e in enumerate(E)])   # stream 0 reset once
    agent = (Agent(obs.shape[1], 0, nA, continuous=cont, vector=True, policy=policy) if vec
             else Agent(obs.shape[1], obs.shape[2], nA, continuous=cont, policy=policy))
    opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    scale = RunningReturnScale(envs, gamma)
    ep_ret = np.zeros(envs)
    f = open(os.path.join(out, "episodes.csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["timesteps", "return"])
    n_ep, t_done, t0 = 0, 0, time.time()
    kl_max, clipfr, n_upd = 0.0, [], 0
    mb = envs * n_steps // minibatches
    while t_done < steps:
        B_o = np.zeros((n_steps, envs) + obs.shape[1:], np.float32 if vec else np.uint8)
        B_a, B_lp, B_v, B_r, B_d = (np.zeros((n_steps, envs), np.float32) for _ in range(5))
        if cont:
            B_a = np.zeros((n_steps, envs, nA), np.float32)
        for t in range(n_steps):
            with torch.no_grad():
                lg, v = agent(torch.as_tensor(obs, dtype=torch.float32))
            dist = agent.dist(lg)
            a = dist.sample()
            if cont and agent.policy == "beta":
                a = a.clamp(1e-6, 1 - 1e-6)
            B_o[t], B_a[t], B_lp[t], B_v[t] = obs, a.numpy(), dist.log_prob(a).detach().numpy(), v.numpy()
            nxt, rew, done, boot = [], np.zeros(envs), np.zeros(envs, bool), np.zeros(envs)
            for i, e in enumerate(E):
                o, r, te, tr = e.step(agent.to_env(a[i].numpy()) if cont else int(a[i]))
                ep_ret[i] += r
                if tr and not te:                      # time-out: bootstrap with V(final frame), not zero
                    with torch.no_grad():
                        _, vb = agent(torch.as_tensor(push(i, o)[None], dtype=torch.float32))
                    boot[i] = gamma * float(vb)            # V is in SCALED units: added after scaling (SB3), ASS-013 51
                if te or tr:
                    w.writerow((t_done + (t + 1) * envs, ep_ret[i]))
                    n_ep += 1
                    ep_ret[i] = 0.0
                    nxt.append(push(i, e.reset(), True))
                else:
                    nxt.append(push(i, o))
                rew[i], done[i] = r, te or tr
            B_r[t], B_d[t] = scaled_reward(scale, rew, done, boot), done
            obs = np.stack(nxt)
        t_done += n_steps * envs
        with torch.no_grad():
            _, lv = agent(torch.as_tensor(obs, dtype=torch.float32))
        adv = gae(B_r, B_v, B_d, lv.numpy(), gamma, lam)
        ret = adv + B_v
        o_t = torch.as_tensor(B_o.reshape((-1,) + obs.shape[1:]), dtype=torch.float32)
        a_t = (torch.as_tensor(B_a.reshape(-1, nA)) if cont else torch.as_tensor(B_a.reshape(-1)).long())
        lp_t = torch.as_tensor(B_lp.reshape(-1))
        adv_t, ret_t = torch.as_tensor(adv.reshape(-1)), torch.as_tensor(ret.reshape(-1))
        n = o_t.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, mb):
                ix = perm[s:s + mb]
                lg, v = agent(o_t[ix])
                dist = agent.dist(lg)
                lr_ = dist.log_prob(a_t[ix]) - lp_t[ix]
                ratio = lr_.exp()
                with torch.no_grad():
                    kl_max = max(kl_max, float(((ratio - 1) - lr_).mean()))
                    clipfr.append(float(((ratio - 1).abs() > clip).float().mean()))
                ad = adv_t[ix]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                loss = pg + vf * ((v - ret_t[ix]) ** 2).mean() - ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad)
                opt.step()
                n_upd += 1
        f.flush()
    f.close()
    summary = {"learner": "ppo_ref", "env": env_name, "seed": seed, "steps": int(t_done), "episodes": n_ep,
               "seconds": round(time.time() - t0), "host": os.uname().nodename, "minibatch_steps": n_upd,
               "approx_kl_max": kl_max, "clipfrac_mean": float(np.mean(clipfr)) if clipfr else None,
               "continuous": cont, "policy": policy if cont else None}
    if cont:
        summary["log_std"] = [round(float(x), 4) for x in agent.log_std.detach()]
    if eval_episodes > 0:
        summary["eval"] = evaluate(agent, env_name, seed, eval_episodes, stack)
        torch.save(agent.state_dict(), os.path.join(out, "agent.pt"))     # for diagnosis (A1b); not read by any rule
    with open(os.path.join(out, "summary.json"), "w") as g:
        json.dump(summary, g, indent=1)
    log(json.dumps(summary))
    return summary


def train_seq(env_name, steps, seed, out, memory, envs=8, n_steps=128, epochs=4, minibatches=4, lr=2.5e-4, clip=0.1,
              ent=0.01, vf=0.5, gamma=0.99, lam=0.95, max_grad=0.5, stack=4, threads=4, log=print):
    """The same PPO with sequence minibatches and the `decides` mask (module note, MEMORY). memory "lstm": LSTMAgent on
    one frame; "stack": the feed-forward Agent on `stack` frames (the no-memory control beside it)."""
    assert memory in ("lstm", "stack"), memory
    assert envs % minibatches == 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    os.makedirs(out, exist_ok=True)
    E = [make_env(env_name, seed * 1000 + i) for i in range(envs)]
    nA = E[0].n_actions
    k = 1 if memory == "lstm" else stack
    frames = [deque(maxlen=k) for _ in range(envs)]

    def push(i, o, reset=False):
        o = np.ascontiguousarray(o).transpose(2, 0, 1)
        if reset:
            frames[i].clear()
            for _ in range(k - 1):
                frames[i].append(np.zeros_like(o))
        frames[i].append(o)
        return np.concatenate(list(frames[i]), 0)

    def decides(e):
        return bool(getattr(e, "decides", True))

    obs = np.stack([push(i, e.reset(), True) for i, e in enumerate(E)])
    lstm = memory == "lstm"
    agent = (LSTMAgent if lstm else Agent)(obs.shape[1], obs.shape[2], nA)

    def act(x, st, s0):
        if lstm:
            return agent(x, st, s0)
        lg, v = agent(x)
        return lg, v, st

    opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    scale = RunningReturnScale(envs, gamma)
    state = agent.zero_state(envs) if lstm else None
    start = np.ones(envs, np.float32)
    dec = np.array([decides(e) for e in E], np.float32)
    ep_ret = np.zeros(envs)
    f = open(os.path.join(out, "episodes.csv"), "w", newline="")
    w = csv.writer(f)
    w.writerow(["timesteps", "return"])
    n_ep, t_done, t0 = 0, 0, time.time()
    kl_max, clipfr, n_upd, n_dec = 0.0, [], 0, 0
    per = envs // minibatches
    while t_done < steps:
        init = tuple(s.clone() for s in state) if lstm else None
        B_o = np.zeros((n_steps, envs) + obs.shape[1:], np.uint8)
        B_a, B_lp, B_v, B_r, B_d, B_s, B_m = (np.zeros((n_steps, envs), np.float32) for _ in range(7))
        for t in range(n_steps):
            with torch.no_grad():
                lg, v, state = act(torch.as_tensor(obs, dtype=torch.float32), state, torch.as_tensor(start))
            dist = torch.distributions.Categorical(logits=lg)
            a = dist.sample()
            B_o[t], B_a[t], B_lp[t], B_v[t] = obs, a.numpy(), dist.log_prob(a).numpy(), v.numpy()
            B_s[t], B_m[t] = start, dec
            nxt, rew, done, boot = [], np.zeros(envs), np.zeros(envs, bool), np.zeros(envs)
            for i, e in enumerate(E):
                o, r, te, tr = e.step(int(a[i]))
                ep_ret[i] += r
                if tr and not te:                      # time-out: bootstrap with V(final frame), state carried on
                    with torch.no_grad():
                        st_i = (state[0][:, i:i + 1], state[1][:, i:i + 1]) if lstm else None
                        _, vb, _ = act(torch.as_tensor(push(i, o)[None], dtype=torch.float32), st_i, torch.zeros(1))
                    boot[i] = gamma * float(vb)            # V is in SCALED units: added after scaling (SB3), ASS-013 51
                if te or tr:
                    w.writerow((t_done + (t + 1) * envs, ep_ret[i]))
                    n_ep += 1
                    ep_ret[i] = 0.0
                    nxt.append(push(i, e.reset(), True))
                else:
                    nxt.append(push(i, o))
                rew[i], done[i] = r, te or tr
                dec[i] = decides(e)
            B_r[t], B_d[t] = scaled_reward(scale, rew, done, boot), done
            start = done.astype(np.float32)
            obs = np.stack(nxt)
        t_done += n_steps * envs
        n_dec += int(B_m.sum())
        with torch.no_grad():
            _, lv, _ = act(torch.as_tensor(obs, dtype=torch.float32), state, torch.as_tensor(start))
        adv = gae(B_r, B_v, B_d, lv.numpy(), gamma, lam)
        ret = adv + B_v
        T = torch.as_tensor
        o_all = T(B_o, dtype=torch.float32)
        for _ in range(epochs):
            perm = torch.randperm(envs)
            for s in range(0, envs, per):
                ix = perm[s:s + per]
                st0 = (init[0][:, ix], init[1][:, ix]) if lstm else None
                lg, v, _ = act(o_all[:, ix].flatten(0, 1), st0, T(B_s)[:, ix].flatten())
                a_t = T(B_a)[:, ix].flatten().long()
                m = T(B_m)[:, ix].flatten() > 0
                dist = torch.distributions.Categorical(logits=lg)
                lr_ = dist.log_prob(a_t) - T(B_lp)[:, ix].flatten()
                vloss = ((v - T(ret)[:, ix].flatten()) ** 2).mean()
                if m.sum() < 2:                        # no decision in this slice: train the value only
                    loss = vf * vloss
                else:
                    ratio = lr_[m].exp()
                    with torch.no_grad():
                        kl_max = max(kl_max, float(((ratio - 1) - lr_[m]).mean()))
                        clipfr.append(float(((ratio - 1).abs() > clip).float().mean()))
                    ad = T(adv)[:, ix].flatten()[m]
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                    loss = pg + vf * vloss - ent * dist.entropy()[m].mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad)
                opt.step()
                n_upd += 1
        f.flush()
    f.close()
    summary = {"learner": "ppo_ref", "memory": memory, "env": env_name, "seed": seed, "steps": int(t_done),
               "episodes": n_ep, "decisions": n_dec, "seconds": round(time.time() - t0), "host": os.uname().nodename,
               "minibatch_steps": n_upd, "approx_kl_max": kl_max,
               "clipfrac_mean": float(np.mean(clipfr)) if clipfr else None}
    with open(os.path.join(out, "summary.json"), "w") as g:
        json.dump(summary, g, indent=1)
    log(json.dumps(summary))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory", choices=("none", "lstm", "stack"), default="none",
                    help="none: the R0 learner unchanged; lstm / stack: sequence training with the decides mask")
    ap.add_argument("--eval", type=int, default=0, help="A1b: best-guess episodes after training (0 = none)")
    ap.add_argument("--policy", choices=POLICIES, default="gauss", help="continuous actions: how they are drawn")
    a = ap.parse_args()
    train(a.env, a.steps, a.seed, a.out, threads=a.threads, memory=a.memory, eval_episodes=a.eval, policy=a.policy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
