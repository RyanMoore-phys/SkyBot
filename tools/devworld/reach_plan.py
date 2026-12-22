"""P-A, plan-to-reach (GOV-038 step 1; owner 2026-12-20: "go ahead with the planning experiment on the reach world").

Can SkyBot reach by IMAGINING instead of by millions of trials? The reference PPO needed about 2,097,152 decisions to reach
the A0 target within 0.10 m (GOV-037 5.6). Here:
  1. babble  the arm moves at random (holds a random joint target for HOLD steps, as infants' motor babbling), first-person
             64 x 64 frames + its own joint sense (cos, sin, speed): BABBLE decisions in all, no reward, no goal;
  2. learn   WM2 (developmental_ai/world_model/wm2.py, the default world model) learns what its actions do from the
             babbling only (action-conditioned, the action token C-4);
  3. reach   model-predictive control: at every step the cross-entropy method imagines CANDIDATES action sequences of
             HORIZON steps inside WM2, scores each by how close the imagined frame comes to a GOAL frame (the arm's own
             hand on the target, rendered from its own eye: a picture of the outcome, as V-JEPA 2's planner is given), keeps
             the ELITE best, refits, ITERS times, executes the first action and plans again.
The evaluation is A1's: 40 fresh targets (env seeds never used in babbling), mean final hand-to-target distance, share
reached (<= 4 cm). Evaluator truth (distance) never enters the planner.

    python tools/devworld/reach_plan.py --babble 50000 --seed 1 --out DIR [--steps 20000] [--cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import reach_world as R  # noqa: E402

HOLD = (3, 10)                      # babbling: hold each random joint target for 3-10 steps
SEQ = 16                            # WM2 training window
P_DIM = 6                           # own-body sense: cos q, sin q, 0.1 x joint speed (2 joints)


def body_sense(env) -> np.ndarray:
    q, qd = env.data.qpos[:2], env.data.qvel[:2]
    return np.concatenate([np.cos(q), np.sin(q), qd * 0.1]).astype(np.float32)


def babble(n_decisions: int, seed: int):
    """Episodes of T steps of random held joint targets. Returns frames [E, T+1, 64, 64, 3] uint8, actions [E, T, 2],
    body [E, T+1, P_DIM]; actions[:, t] is taken AFTER frame t (WM2's causal alignment)."""
    rng = np.random.default_rng(seed)
    env = R.ReachWorld(seed=seed)
    n_ep = max(1, n_decisions // R.T)
    F = np.zeros((n_ep, R.T + 1, R.SIZE, R.SIZE, 3), np.uint8)
    A = np.zeros((n_ep, R.T, 2), np.float32)
    P = np.zeros((n_ep, R.T + 1, P_DIM), np.float32)
    for e in range(n_ep):
        o, _ = env.reset(seed=int(rng.integers(1 << 30)))
        F[e, 0], P[e, 0] = o, body_sense(env)
        a, left = rng.uniform(-1, 1, 2), 0
        for t in range(R.T):
            if left <= 0:
                a, left = rng.uniform(-1, 1, 2), int(rng.integers(HOLD[0], HOLD[1] + 1))
            left -= 1
            A[e, t] = a
            o, *_ = env.step(a)
            F[e, t + 1], P[e, t + 1] = o, body_sense(env)
    env.close()
    return F, A, P


def to_rows(frames):
    """uint8 [..., 64, 64, 3] -> flat CHW float rows in [0, 1] (SkyBot's observation format)."""
    import torch
    x = torch.as_tensor(np.ascontiguousarray(frames)).float().div_(255.0)
    return x.movedim(-1, -3).reshape(*frames.shape[:-3], -1)


def train_wm(F, A, P, steps: int, dev, seed: int, batch: int = 16, log=print, **speed):
    import torch
    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.manual_seed(seed)
    np.random.seed(seed % 2 ** 32)  # WM2's loss draws its open-loop starts from NumPy's global generator (ASS-013 51)
    wm = WM2WorldModel(obs_dim=3 * R.SIZE * R.SIZE, action_dim=2, image_size=R.SIZE, proprio_dim=P_DIM, **speed).to(dev)
    rng = np.random.default_rng(seed)
    E = F.shape[0]
    hist = []
    for i in range(steps):
        ep = rng.integers(0, E, batch)
        t0 = rng.integers(0, R.T + 1 - SEQ, batch)
        idx = t0[:, None] + np.arange(SEQ)[None]
        obs = to_rows(F[ep[:, None], idx]).to(dev)
        act = torch.as_tensor(A[ep[:, None], np.minimum(idx, R.T - 1)]).to(dev)
        pro = torch.as_tensor(P[ep[:, None], idx]).to(dev)
        m = wm.train_step(obs, act, torch.zeros(batch, SEQ, device=dev), torch.ones(batch, SEQ, device=dev), proprio=pro)
        hist.append(m["total"])
        if (i + 1) % max(1, steps // 10) == 0:
            log(json.dumps({"step": i + 1, "loss": round(float(np.mean(hist[-200:])), 4), "kl": round(m["kl"], 5)}))
    wm.eval()
    return wm


def goal_frame(env) -> np.ndarray:
    """The arm's own view with its hand ON the target (the joint solution), rendered without moving the episode: a picture
    of the outcome to reach (the goal, as V-JEPA 2's planner is given one). Evaluator geometry builds it; the planner
    only ever sees the picture."""
    import mujoco
    m, d = env.model, env.data
    q_save, v_save, c_save = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()
    d.qpos[:2] = R.ik(env.target())
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    img = env._obs().copy()
    d.qpos[:], d.qvel[:], d.ctrl[:] = q_save, v_save, c_save
    mujoco.mj_forward(m, d)
    return img


def plan_steps(plan: str, horizon: int) -> int:
    """How many separate actions a plan holds: one per step ("free") or a single held one ("held")."""
    if plan not in ("free", "held"):
        raise ValueError(f"plan must be free|held, got {plan!r}")
    return horizon if plan == "free" else 1


def cem_plan(wm, state, goal32, dev, horizon=8, candidates=256, elite=32, iters=3, init_std=0.6, rng=None, mean0=None,
             plan="free"):
    """Cross-entropy method over action sequences inside WM2's imagination. Cost of a sequence: the mean squared error
    between the imagined decoded frame and the goal frame over its last half (32 x 32). Returns the first action and the
    refined mean shifted by one step (a warm start for the next step).
    `plan` "free" (P-A): a new action every imagined step. "held" (GOV-038 3.1.4): one action held for the whole horizon.
    The arm is springy, so a free plan's step-to-step jitter keeps it swinging past the target."""
    k = plan_steps(plan, horizon)
    import torch
    rng = rng or np.random.default_rng(0)
    mu = np.zeros((k, 2)) if mean0 is None else mean0.copy()
    sd = np.full((k, 2), init_std)
    g = torch.as_tensor(goal32, device=dev)
    with torch.no_grad():
        for _ in range(iters):
            seqs = np.clip(mu[None] + sd[None] * rng.standard_normal((candidates, k, 2)), -1, 1)
            st = {k: v.expand(candidates, -1).clone() for k, v in state.items()}
            cost = torch.zeros(candidates, device=dev)
            a = torch.as_tensor(seqs, dtype=torch.float32, device=dev)
            for t in range(horizon):
                st = wm.rssm.imagine_step(st, a[:, min(t, k - 1)])
                if t >= horizon // 2:
                    img = wm.rssm.decode(wm.rssm.slots_of(st))
                    cost += ((img - g) ** 2).mean((1, 2, 3))
            best = torch.argsort(cost)[:elite].cpu().numpy()
            mu, sd = seqs[best].mean(0), seqs[best].std(0) + 0.05
    return mu[0], np.concatenate([mu[1:], mu[-1:]], 0)


def evaluate(wm, dev, episodes: int, seed: int, plan_kw=None):
    import torch
    plan_kw = plan_kw or {}
    res = []
    rng = np.random.default_rng(seed)
    for i in range(episodes):
        env = R.ReachWorld(seed=0)
        o, _ = env.reset(seed=10 ** 6 + seed * 1000 + i)
        goal = goal_frame(env)
        _, g32 = wm._frames(to_rows(goal[None]).to(dev))
        state = wm.rssm.initial_state(1, dev)
        prev, mean0 = torch.zeros(1, 2, device=dev), None
        info = {"dist": float("nan"), "reached": False}
        for t in range(R.T):
            with torch.no_grad():
                e = wm.embed(to_rows(o[None]).to(dev), torch.as_tensor(body_sense(env)[None], device=dev))
                state, _ = wm.rssm.observe_step(state, prev, e)
            act, mean0 = cem_plan(wm, state, g32[0], dev, rng=rng, mean0=mean0, **plan_kw)
            o, _, _, _, info = env.step(act)
            prev = torch.as_tensor(np.clip(act, -1, 1)[None], dtype=torch.float32, device=dev)
        res.append((info["dist"], info["reached"]))
        env.close()
    d = np.array([r[0] for r in res])
    return {"episodes": episodes, "final_dist_mean": float(d.mean()), "final_dist_median": float(np.median(d)),
            "reached_share": float(np.mean([r[1] for r in res]))}


def main() -> int:
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--babble", type=int, required=True, help="real decisions of motor babbling (the only experience)")
    ap.add_argument("--steps", type=int, default=20000, help="WM2 gradient steps on the babbling")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval", type=int, default=40)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--candidates", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--stride", type=int, default=0, help="WM2 speed setting (GOV-037 5.6): pieces of this many moments, side by side")
    ap.add_argument("--compile", action="store_true", help="WM2 speed setting: compile one moment")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    F, A, P = babble(a.babble, a.seed)
    log(json.dumps({"babble_episodes": int(F.shape[0]), "decisions": int(F.shape[0] * R.T),
                    "seconds": round(time.time() - t0)}))
    wm = train_wm(F, A, P, a.steps, dev, a.seed, log=log, stride=a.stride, compile_step=a.compile)
    t1 = time.time()
    ev = evaluate(wm, dev, a.eval, a.seed, {"horizon": a.horizon, "candidates": a.candidates})
    out = {"experiment": "P-A plan-to-reach (GOV-038)", "seed": a.seed, "babble_decisions": int(F.shape[0] * R.T),
           "wm_steps": a.steps, "stride": a.stride, "compiled": a.compile, "strided_batches": wm.strided_batches, "horizon": a.horizon, "candidates": a.candidates, "device": dev,
           "eval": ev, "seconds_train": round(t1 - t0), "seconds_eval": round(time.time() - t1),
           "host": os.uname().nodename}
    torch.save(wm.state_dict(), os.path.join(a.out, "wm.pt"))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    log(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
