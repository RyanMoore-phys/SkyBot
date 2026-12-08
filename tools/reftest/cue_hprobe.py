#!/usr/bin/env python3
"""Does the world model's h HOLD the T-maze cue? (ASS-041 section 4, "If P-M3 fails"; owner 2026-12-01: "go ahead with the
16k wave and the probe"). Evaluation only: nothing here trains, and nothing in developmental_ai/ imports it.

    python3 tools/reftest/cue_hprobe.py RUN_DIR [--episodes 400] [--untrained]

RUN_DIR is one wave run (runs/cuek_<arm>_s<seed>), holding overlay.json and the kept brain tour/brain/. The brain is copied
(without its replay) into a scratch folder and resumed by the SAME harness the run used (brain_portability.runnable/build),
so the encoder, the RSSM and the env adapter are the trained ones. Then, per episode:

    reset (the cue frame) -> observe it with a zero action, exactly as a segment starts -> 5 "up" moves (controller slot 2,
    native action 1), each observed with its one-hot action, exactly as the stepping body does -> the junction.

The walk is the same for both cues, so the actions carry no cue; only memory can. At every delay d = 0..5 (d = 0 is the cue
frame itself) a linear probe (L2 logistic regression, standardised, 5-fold cross-validated accuracy) is fitted to the cue
colour from:
    enc_acc               the encoder's output for frame d (what the posterior reads)
    post_acc              the posterior logits at d (frame d plus h)
    h_acc                 h at d. h_d = GRU(h_{d-1}, z_{d-1}, a_{d-1}) is computed BEFORE frame d is seen, so h_0 cannot hold
                          the cue; h_1 is the first h that can, and h_5 (the junction) holds it only by memory: frames
                          1..4 carry no cue (contract C)
    h_floor               the 95th percentile of the h probe on 20 label shuffles (chance as this probe measures it)
INSTRUMENT CHECK: at d = 0 the cue is on screen, so the encoder's output must give enc_acc >= 0.9; if not, the probe or the
encoder cannot see the cue and no h reading means anything (first local run, 2026-12-01: the check read h and the sampled z
at d = 0, and failed by design, since h_0 precedes the frame and z is a sample). `--untrained` probes the same architecture
freshly initialised: a random recurrent net can echo an input for a few steps, so "trained h holds the cue" is read against it.
Truth for the evaluator: the env's own `cue` attribute (never an input). Standard library + numpy + torch.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np

UP_SLOT = 2           # controller: slot 0 holds, slot k >= 1 is native k - 1; native 1 = up (cue_tmaze_env.MOVES)
DELAYS = 6            # d = 0 (cue frame) .. 5 (the junction; START y=6 -> y=1 is 5 ups)


def find_maze(root, depth=6):
    """The CueTMazeEnv inside the trainer's env wrappers (breadth first over attributes)."""
    import cue_tmaze_env as CT
    seen, frontier = set(), [root]
    for _ in range(depth):
        nxt = []
        for o in frontier:
            if id(o) in seen:
                continue
            seen.add(id(o))
            if isinstance(o, CT.CueTMazeEnv):
                return o
            u = getattr(o, "unwrapped", None)
            if isinstance(u, CT.CueTMazeEnv):
                return u
            for v in (getattr(o, "__dict__", None) or {}).values():
                if isinstance(v, (list, tuple)):
                    nxt.extend(x for x in v if hasattr(x, "__dict__"))
                elif hasattr(v, "__dict__") and not isinstance(v, type):
                    nxt.append(v)
        frontier = nxt
    raise RuntimeError("no CueTMazeEnv found inside the trainer's env")


def collect(ai, episodes):
    import torch
    maze = find_maze(ai.env)
    wm = ai.world_model
    n_act = int(ai.action_dim)
    if n_act <= UP_SLOT:
        raise RuntimeError(f"action_dim {n_act}: no slot {UP_SLOT}")
    up = torch.zeros(1, n_act, device=ai.device)
    up[0, UP_SLOT] = 1.0
    zero = torch.zeros(1, n_act, device=ai.device)
    H = [[] for _ in range(DELAYS)]
    E = [[] for _ in range(DELAYS)]
    P = [[] for _ in range(DELAYS)]

    def keep(d, st, enc, inf):
        H[d].append(st["h"][0].float().cpu().numpy())
        E[d].append(enc[0].float().cpu().numpy())
        P[d].append(inf["posterior_logits"][0].float().reshape(-1).cpu().numpy())
    cues, path_ok = [], 0
    with torch.no_grad():
        for _ in range(episodes):
            obs, info = ai.env.reset()
            cues.append(1 if maze.cue == "red" else 0)
            st = wm.rssm.initial_state(1, ai.device)
            o = torch.from_numpy(np.asarray(obs, dtype=np.float32)[None]).to(ai.device)
            enc = wm.embed(o, ai._wm_proprio_batch([info], 1))
            st, inf = wm.rssm.observe_step(st, zero, enc)
            keep(0, st, enc, inf)
            te = tr = False
            for d in range(1, DELAYS):
                obs, r, te, tr, info = ai.env.step(UP_SLOT)
                o = torch.from_numpy(np.asarray(obs, dtype=np.float32)[None]).to(ai.device)
                enc = wm.embed(o, ai._wm_proprio_batch([info], 1))
                st, inf = wm.rssm.observe_step(st, up, enc)
                keep(d, st, enc, inf)
            path_ok += int(maze.agent == (5, 1) and not (te or tr))    # at the junction, episode still open
    return [np.stack(x) for x in H], [np.stack(x) for x in E], [np.stack(x) for x in P], np.array(cues), path_ok


def fit_predict(Xtr, ytr, Xte, lam=1e-2, iters=300, lr=0.5):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    w, b = np.zeros(A.shape[1]), 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w + b, -30, 30)))
        g = p - ytr
        w -= lr * (A.T @ g / len(ytr) + lam * w)
        b -= lr * g.mean()
    return (B @ w + b) > 0


def cv_acc(X, y, folds=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    parts = np.array_split(idx, folds)
    hit = 0
    for k in range(folds):
        te = parts[k]
        tr = np.concatenate([parts[j] for j in range(folds) if j != k])
        hit += int((fit_predict(X[tr], y[tr], X[te]) == y[te].astype(bool)).sum())
    return hit / len(y)


def floor(X, y, n=20):
    rng = np.random.default_rng(12345)
    return float(np.percentile([cv_acc(X, rng.permutation(y), seed=i) for i in range(n)], 95))


def readings(H, E, P, y):
    return [{"d": d, "enc_acc": round(cv_acc(E[d], y), 3), "post_acc": round(cv_acc(P[d], y), 3),
             "h_acc": round(cv_acc(H[d], y), 3), "h_floor": round(floor(H[d], y), 3)} for d in range(len(H))]


def probe(run_dir, episodes, untrained):
    ov = json.load(open(os.path.join(run_dir, "overlay.json")))
    os.environ["PORT_OVERLAY"] = json.dumps(ov)
    seed = int(run_dir.rstrip("/").rsplit("_s", 1)[1])
    import brain_portability as BP
    scratch = tempfile.mkdtemp(prefix="hprobe_")
    try:
        root = os.path.join(scratch, "b")
        if not untrained:
            src = os.path.join(run_dir, "tour", "brain")
            if not os.path.isdir(os.path.join(src, "logs", "checkpoints")):
                raise RuntimeError(f"{src}: no kept brain (logs/checkpoints)")
            shutil.copytree(src, root, ignore=shutil.ignore_patterns("replay_buffer", "*.lock"))
        os.makedirs(root, exist_ok=True)
        ai = BP.build(BP.runnable("ref_cue", root, seed=seed + 4242))
        resumed = list(getattr(ai, "_resumed_ok", None) or [])
        if not untrained and "world_model" not in resumed:
            raise RuntimeError(f"the world model was not restored (restored: {resumed})")
        cue_delay = 1 if find_maze(ai.env).variant == "forced" else 0
        H, E, P, y, path_ok = collect(ai, episodes)
        BP._close(ai)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    out = {"run": run_dir, "untrained": untrained, "episodes": episodes, "red_share": round(float(y.mean()), 3),
           "at_junction": path_ok, "restored": resumed, "h_dim": int(H[0].shape[1]), "enc_dim": int(E[0].shape[1]),
           "delays": readings(H, E, P, y)}
    out["instrument_ok"] = bool(out["delays"][cue_delay]["enc_acc"] >= 0.9)   # lint: key-ok (this probe's own keys)
    out["junction"] = out["delays"][-1]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--output", help="result file for an alternate probe variant")
    a = ap.parse_args(argv)
    res = probe(a.run_dir, a.episodes, a.untrained)
    name = "hprobe_untrained.json" if a.untrained else "hprobe.json"
    with open(a.output or os.path.join(a.run_dir, name), "w") as f:
        json.dump(res, f, indent=1)
    print("HPROBE " + json.dumps({k: res[k] for k in ("run", "untrained", "at_junction", "instrument_ok", "junction")}))
    return 0 if res["instrument_ok"] and res["at_junction"] == a.episodes else 1


if __name__ == "__main__":
    sys.exit(main())
