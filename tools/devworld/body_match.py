"""Seeing its own posture (GOV-038 3.1.6): a learned score for plan-to-reach.

SkyBot feels its joints and sees its arm. From its own babbling a small network learns which feeling (cos, sin of each
joint) goes with which sight. Two readers of WM2's FROZEN insides, trained on the same moments: one for the slots it tracks and
imagines, one for a single picture (its visual features; the slots need motion to settle, and read an elbow 0.65 rad wrong
from one still picture, 2026-12-22). A goal picture then becomes a goal feeling, and the planner scores an
imagined moment by how far its read-out feeling is from the goal's. No joint solution, distance or outside weights: the
evaluator renders the goal picture as in P-A and measures the result; the planner sees neither.

    python tools/devworld/body_match.py RUN_DIR --seed 1 --out OUT.json [--episodes 40] [--arms body,picture] [--shuffle]
`--shuffle` (falsifier) learns from feelings paired with the WRONG sights.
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
import reach_plan as RP  # noqa: E402
import reach_plan_diag as D  # noqa: E402
import reach_world as R  # noqa: E402

TRAIN_SEED0, TEST_SEED0 = 910_000, 920_000    # babbling seeds never used by P-A (1-3), 3.1.2 (900000) or evaluation
FEEL = 4                                      # cos, sin of both joints; joint speed is left out (one picture has none)


def make_head(slot_dim: int = 64):
    import torch
    from torch import nn

    class Head(nn.Module):
        """Order-free over slots: each slot votes, a learned weight says how much its vote counts."""

        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.LayerNorm(slot_dim), nn.Linear(slot_dim, 128), nn.SiLU(), nn.Linear(128, 129))
            self.out = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, FEEL))

        def forward(self, z):
            v = self.f(z)
            return self.out((torch.softmax(v[..., 128:], -2) * v[..., :128]).sum(-2))

    return Head()


def make_look(X=None):
    """One picture's visual features [N, 64 places, 64] -> feeling. `X` (training features): each feature is first rescaled
    by its own mean and spread. WM2's features sit on a large constant (spread 0.001 on 0.36), which hid the picture from
    a reader that only normalised across them (2026-12-22, GOV-038 3.5.2)."""
    from torch import nn

    class Rescale(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mid", X.float().mean(0))
            self.register_buffer("spread", X.float().std(0).clamp(min=1e-6))

        def forward(self, x):
            return (x - self.mid) / self.spread

    return nn.Sequential(nn.LayerNorm(64) if X is None else Rescale(), nn.Linear(64, 16), nn.SiLU(), nn.Flatten(), nn.Linear(1024, 256), nn.SiLU(),
                         nn.Linear(256, FEEL))


def looks(wm, frames, dev, chunk: int = 256):
    import torch
    with torch.no_grad():
        return torch.cat([wm.rssm.features(wm._frames(RP.to_rows(frames[i:i + chunk]).to(dev))[0]).float().cpu()      # never half precision: it rounds the picture away
                          for i in range(0, len(frames), chunk)])


def slots_of_babble(wm, F, A, dev, chunk: int = 50):
    """WM2's slots while it follows each episode, [E, T+1, K, D]. The slots never read the body sense, so it is zeros."""
    import torch
    tr = []
    with torch.no_grad():
        for i in range(0, len(F), chunk):
            f, a = F[i:i + chunk], torch.as_tensor(A[i:i + chunk], device=dev)
            st, prev, out = wm.rssm.initial_state(len(f), dev), torch.zeros(len(f), 2, device=dev), []
            for t in range(f.shape[1]):
                st, _ = wm.rssm.observe_step(st, prev, wm.embed(RP.to_rows(f[:, t]).to(dev), torch.zeros(len(f), RP.P_DIM, device=dev)))
                out.append(wm.rssm.slots_of(st))
                prev = a[:, min(t, a.shape[1] - 1)]
            tr.append(torch.stack(out, 1))
    return torch.cat(tr)


def fit(net, X, Y, dev, steps: int):
    import torch
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for i in range(steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1 - i / steps) + 1e-5
        j = torch.randint(len(X), (512,))
        loss = ((net(X[j].to(dev).float()) - Y[j].to(dev)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def angle_error(pred, true) -> np.ndarray:
    """Absolute joint-angle error (rad), [N, 2]."""
    p, t = np.arctan2(pred[:, 2:], pred[:, :2]), np.arctan2(true[:, 2:], true[:, :2])
    return np.abs(np.arctan2(np.sin(p - t), np.cos(p - t)))


def learn(wm, dev, seed: int, decisions: int = 20_000, steps: int = 3000, shuffle: bool = False):
    import torch
    torch.manual_seed(seed)
    F, A, P = RP.babble(decisions, TRAIN_SEED0 + seed)
    y = torch.as_tensor(P[..., :FEEL])
    X, Y = slots_of_babble(wm, F, A, dev)[:, 3:].flatten(0, 1).cpu(), y[:, 3:].flatten(0, 1)     # 3 frames to settle
    L, YL = looks(wm, F.reshape(-1, *F.shape[2:]), dev), y.flatten(0, 1)
    if shuffle:
        Y, YL = Y[torch.randperm(len(Y))], YL[torch.randperm(len(YL))]
    head, look = fit(make_head(wm.rssm.D), X, Y, dev, steps), fit(make_look(L), L, YL, dev, steps)
    F, A, P = RP.babble(2_000, TEST_SEED0 + seed)
    tr = slots_of_babble(wm, F, A, dev)
    y = P[..., :FEEL]
    with torch.no_grad():
        e = {"tracked": angle_error(head(tr[:, 3:].flatten(0, 1)).cpu().numpy(), y[:, 3:].reshape(-1, FEEL)),
             "look": angle_error(look(looks(wm, F.reshape(-1, *F.shape[2:]), dev).to(dev).float()).cpu().numpy(), y.reshape(-1, FEEL))}
        s, a = {"h": torch.zeros(len(F), wm.rssm.deterministic_size, device=dev), "z": tr[:, 10].flatten(1)}, torch.as_tensor(A, device=dev)
        for t in range(10, 18):
            s = wm.rssm.imagine_step(s, a[:, t])
        e["imagined_8"] = angle_error(head(wm.rssm.slots_of(s)).cpu().numpy(), y[:, 18])
    return (head, look), {k: {"median_rad": np.round(np.median(v, 0), 3).tolist(), "p90_rad": np.round(np.quantile(v, .9, axis=0), 3).tolist()}
                  for k, v in e.items()}


def evaluate(wm, readers, dev, episodes: int, target_seed: int, score: str, plan: str = "held", candidates: int = 256,
             elite: int = 32, iters: int = 3, horizon: int = 8, init_std: float = 0.6) -> dict:
    """P-A's evaluation (reach_plan.evaluate) with the score as an argument: "body" or "picture"."""
    import torch
    head, look = readers
    res, k, goal_err = [], RP.plan_steps(plan, horizon), []
    for i in range(episodes):
        rng, env = np.random.default_rng([target_seed, i]), R.ReachWorld(seed=0)
        o, _ = env.reset(seed=10 ** 6 + target_seed * 1000 + i)
        pic, info = RP.goal_frame(env), {}
        start = env.distance()
        with torch.no_grad():
            if score == "body":
                goal = look(looks(wm, pic[None], dev).to(dev).float())
                q = R.ik(env.target())                                    # evaluator only: how well was the goal felt?
                goal_err.append(angle_error(goal.cpu().numpy(), np.concatenate([np.cos(q), np.sin(q)])[None])[0])
            else:
                goal = wm._frames(RP.to_rows(pic[None]).to(dev))[1]
            state, prev, mu0 = wm.rssm.initial_state(1, dev), torch.zeros(1, 2, device=dev), None
            for _ in range(R.T):
                e = wm.embed(RP.to_rows(o[None]).to(dev), torch.as_tensor(RP.body_sense(env)[None], device=dev))
                state, _ = wm.rssm.observe_step(state, prev, e)
                mu, sd = (np.zeros((k, 2)) if mu0 is None else mu0), np.full((k, 2), init_std)
                for _ in range(iters):
                    seqs = np.clip(mu[None] + sd[None] * rng.standard_normal((candidates, k, 2)), -1, 1)
                    st = {n: v.expand(candidates, -1) for n, v in state.items()}
                    a, cost = torch.as_tensor(seqs, dtype=torch.float32, device=dev), torch.zeros(candidates, device=dev)
                    for t in range(horizon):
                        st = wm.rssm.imagine_step(st, a[:, min(t, k - 1)])
                        if t >= horizon // 2:
                            z = wm.rssm.slots_of(st)
                            cost += ((head(z) - goal) ** 2).mean(-1) if score == "body" else ((wm.rssm.decode(z) - goal) ** 2).mean((1, 2, 3))
                    best = torch.argsort(cost)[:elite].cpu().numpy()
                    mu, sd = seqs[best].mean(0), seqs[best].std(0) + 0.05
                act, mu0 = mu[0], np.concatenate([mu[1:], mu[-1:]], 0)
                o, _, _, _, info = env.step(act)
                prev = torch.as_tensor(np.clip(act, -1, 1)[None], dtype=torch.float32, device=dev)
        res.append((start, info["dist"]))
        env.close()
    s, d = np.array(res).T
    out = {"score": score, "plan": plan, "episodes": episodes, "start": float(s.mean()), "final": float(d.mean()),
           "within_010": float((d <= .1).mean()), "reached": float((d <= R.REACHED).mean()), "all": np.round(d, 4).tolist()}
    if goal_err:
        out["goal_felt_median_rad"] = np.round(np.median(goal_err, 0), 3).tolist()
    return out


def main() -> int:
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--target-seed", type=int)
    ap.add_argument("--decisions", type=int, default=20_000)
    ap.add_argument("--arms", default="body,picture")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--gpu-share", type=float, default=0.15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    wm = D.load_wm(a.run, dev)
    readers, feel = learn(wm, dev, a.seed, a.decisions, shuffle=a.shuffle)
    print(json.dumps({"feel": feel, "seconds": round(time.time() - t0)}), flush=True)
    out = {"run": os.path.basename(os.path.normpath(a.run)), "seed": a.seed, "shuffle": a.shuffle, "decisions": a.decisions, "feel": feel, "arms": {}}
    for arm in [x for x in a.arms.split(",") if x]:
        out["arms"][arm] = r = evaluate(wm, readers, dev, a.episodes, a.target_seed or 100 + a.seed, arm)
        print(json.dumps({k: v for k, v in r.items() if k != "all"}), round(time.time() - t0), "s", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
