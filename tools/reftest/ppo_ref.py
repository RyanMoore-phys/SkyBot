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

Writes <out>/episodes.csv (timesteps, return) and <out>/summary.json.
Run: PYTHONPATH=<dir of this file> python ppo_ref.py --env maze --steps 32768 --seed 1 --out <dir>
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


class Agent(nn.Module):
    def __init__(self, in_ch, size, n_actions):
        super().__init__()
        cnn = nn.Sequential(layer(nn.Conv2d(in_ch, 32, 8, 4)), nn.ReLU(), layer(nn.Conv2d(32, 64, 4, 2)), nn.ReLU(),
                            layer(nn.Conv2d(64, 64, 3, 1)), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = cnn(torch.zeros(1, in_ch, size, size)).shape[1]
        self.body = nn.Sequential(cnn, layer(nn.Linear(n, 512)), nn.ReLU())
        self.pi = layer(nn.Linear(512, n_actions), std=0.01)
        self.v = layer(nn.Linear(512, 1), std=1.0)

    def forward(self, x):
        h = self.body(x / 255.0)
        return self.pi(h), self.v(h).squeeze(-1)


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


# ---- training -------------------------------------------------------------------------------------------------------------
def train(env_name, steps, seed, out, envs=8, n_steps=128, epochs=4, minibatches=4, lr=2.5e-4, clip=0.1, ent=0.01,
          vf=0.5, gamma=0.99, lam=0.95, max_grad=0.5, stack=4, threads=4, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    os.makedirs(out, exist_ok=True)
    E = [make_env(env_name, seed * 1000 + i) for i in range(envs)]
    nA = E[0].n_actions
    frames = [deque(maxlen=stack) for _ in range(envs)]

    def push(i, o, reset=False):
        o = np.ascontiguousarray(o).transpose(2, 0, 1)
        if reset:
            frames[i].clear()
            for _ in range(stack - 1):
                frames[i].append(np.zeros_like(o))
        frames[i].append(o)
        return np.concatenate(list(frames[i]), 0)

    obs = np.stack([push(i, e.reset(), True) for i, e in enumerate(E)])
    agent = Agent(obs.shape[1], obs.shape[2], nA)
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
        B_o = np.zeros((n_steps, envs) + obs.shape[1:], np.uint8)
        B_a, B_lp, B_v, B_r, B_d = (np.zeros((n_steps, envs), np.float32) for _ in range(5))
        for t in range(n_steps):
            with torch.no_grad():
                lg, v = agent(torch.as_tensor(obs, dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=lg)
            a = dist.sample()
            B_o[t], B_a[t], B_lp[t], B_v[t] = obs, a.numpy(), dist.log_prob(a).numpy(), v.numpy()
            nxt, rew, done = [], np.zeros(envs), np.zeros(envs, bool)
            for i, e in enumerate(E):
                o, r, te, tr = e.step(int(a[i]))
                ep_ret[i] += r
                if tr and not te:                      # time-out: bootstrap with V(final frame), not zero
                    with torch.no_grad():
                        _, vb = agent(torch.as_tensor(push(i, o)[None], dtype=torch.float32))
                    r = r + gamma * float(vb)
                if te or tr:
                    w.writerow((t_done + (t + 1) * envs, ep_ret[i]))
                    n_ep += 1
                    ep_ret[i] = 0.0
                    nxt.append(push(i, e.reset(), True))
                else:
                    nxt.append(push(i, o))
                rew[i], done[i] = r, te or tr
            B_r[t], B_d[t] = scale(rew, done), done
            obs = np.stack(nxt)
        t_done += n_steps * envs
        with torch.no_grad():
            _, lv = agent(torch.as_tensor(obs, dtype=torch.float32))
        adv = gae(B_r, B_v, B_d, lv.numpy(), gamma, lam)
        ret = adv + B_v
        o_t = torch.as_tensor(B_o.reshape((-1,) + obs.shape[1:]), dtype=torch.float32)
        a_t, lp_t = torch.as_tensor(B_a.reshape(-1)).long(), torch.as_tensor(B_lp.reshape(-1))
        adv_t, ret_t = torch.as_tensor(adv.reshape(-1)), torch.as_tensor(ret.reshape(-1))
        n = o_t.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, mb):
                ix = perm[s:s + mb]
                lg, v = agent(o_t[ix])
                dist = torch.distributions.Categorical(logits=lg)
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
               "approx_kl_max": kl_max, "clipfrac_mean": float(np.mean(clipfr)) if clipfr else None}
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
    a = ap.parse_args()
    train(a.env, a.steps, a.seed, a.out, threads=a.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
