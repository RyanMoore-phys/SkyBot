#!/usr/bin/env python3
"""GOV-030 Phase 1, AF-03: has the world model LEARNED this world? (measurement only; never a reward)

Owner: move up "when prediction error reaches a low value". Raw error is not enough (RES-018 I-6: the arms with the least
information in the latent had the lowest open-loop error), so a world is passed on three readings, all on HELD-OUT episodes:

  action_effect  = 1 - open-loop error with the TRUE actions / the same with the actions SHUFFLED. A model that does not use
                   what its own buttons do reads about 0 (the causal part: RES-018 section 3.3);
  open_loop_rel  = open-loop error / the error of "the frame never changes" (copy-last). Below 1 = it predicts change;
  z_info         = nats per frame the posterior carries beyond the prior. A collapsed latent reads about 0.

graduated = action_effect >= A_MIN and open_loop_rel <= REL_MAX and z_info >= Z_MIN. The thresholds are set in ASS-034
before a host stage uses them; the defaults below are the values the local contracts were calibrated on (2026-11-11).

    python3 tools/graduation.py record --world dot --steps 4000 --seed 0 --out data/dot.npz [--size 32]
    python3 tools/graduation.py pilot --data data/dot.npz --steps 600 --out dot_pilot.json [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

A_MIN, REL_MAX, Z_MIN = 0.10, 0.90, 1.0
# A reading needs this many held-out windows, each inside ONE life. Worlds whose lives are short under random play (the chaser
# ends most lives within 10 to 20 steps) get the longest window that still leaves enough on both sides (ASS-034 Amendment 2;
# the first host run scored NaN on an empty set and trained to the budget against it, ASS-034 Result 1).
MIN_WINDOWS = 32            # = the windows a reading scores; 8 let the chaser be read on its few long lives only (median 14 steps)
SEQ_CHOICES = (32, 24, 16, 12, 8)


def record(world: str, steps: int, seed: int = 0, size: int = 32, games_dir: str = None) -> Dict[str, np.ndarray]:
    """Random play (uniform over the 5 slots) in a minimal world; the pictures the brain would get, as uint8 CHW."""
    import yaml
    from developmental_ai.environments.minimal_worlds import MinimalWorldAdapter
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = yaml.safe_load(open(os.path.join(games_dir or os.path.join(root, "configs", "games", "minimal"), world + ".yaml")))["game"]
    env = MinimalWorldAdapter(g, image_size=size, seed=seed)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    O, A, E, ep = [], [], [], 0
    for _ in range(int(steps)):
        a = int(rng.integers(0, 5))
        O.append((obs.reshape(3, size, size) * 255.0 + 0.5).astype(np.uint8))
        A.append(a)
        E.append(ep)
        obs, _r, term, trunc, _ = env.step(a)
        if term or trunc:
            ep += 1
            obs, _ = env.reset()
    return {"obs": np.stack(O), "act": np.asarray(A, np.int64), "ep": np.asarray(E, np.int64)}


def split(ep: np.ndarray, held: float = 0.15) -> Tuple[set, set]:
    eps = np.unique(ep)
    n = max(1, int(round(len(eps) * held)))
    return set(eps[:-n].tolist()), set(eps[-n:].tolist())


def pick_seq(ep: np.ndarray, held: float = 0.15, min_windows: int = MIN_WINDOWS):
    """The longest window in SEQ_CHOICES with at least `min_windows` windows inside one life in BOTH the training and the
    held-out lives; None when even the shortest has too few (the world cannot be measured from this recording)."""
    from tools import rssm_size_experiment as X
    tr, he = split(ep, held)
    for L in SEQ_CHOICES:
        if len(X.windows(ep, L, he)) >= min_windows and len(X.windows(ep, L, tr)) >= min_windows:
            return L
    return None


def unmeasurable(why: str, seq=None, windows: int = 0) -> Dict:
    """A reading that could not be taken. Never graduates, and says why (never a NaN that only looks like a failure)."""
    return {"graduated": False, "unmeasurable": True, "why_not": [why], "seq": seq, "windows": int(windows),
            "action_effect": None, "open_loop_rel": None, "z_info": None}


def score(m, obs, act, ep, device, seq: int = None, held: float = 0.15, n_eval: int = 32, seed: int = 0) -> Dict[str, float]:
    import torch
    from tools import rssm_size_experiment as X
    from tools import wm_calibration as C
    seq = seq or pick_seq(ep, held)
    if seq is None:
        return unmeasurable(f"fewer than {MIN_WINDOWS} windows inside one life at every length {SEQ_CHOICES}")
    _, held_eps = split(ep, held)
    starts = X.windows(ep, seq, held_eps)
    if len(starts) < MIN_WINDOWS:
        return unmeasurable(f"{len(starts)} held-out windows of {seq} frames (< {MIN_WINDOWS})", seq, len(starts))
    ev = starts[np.random.default_rng(99 + seed).choice(len(starts), min(n_eval, len(starts)), replace=False)]
    shuffled = np.random.default_rng(7 + seed).permutation(act)
    ctx, hor = seq // 2, min(12, seq // 2 - 1)
    torch.manual_seed(seed)
    true = X.evaluate(m, obs, act, ev, seq, device, context=ctx, horizon=hor)
    torch.manual_seed(seed)
    shuf = X.evaluate(m, obs, shuffled, ev, seq, device, context=ctx, horizon=hor)
    z = C.z_info_quick(m, obs, act, ev, seq, device, X)
    out = {"open_loop_true": true["open_loop_mse"], "open_loop_shuffled": shuf["open_loop_mse"],
           "copy_last": true["copy_last_mse"], "open_loop_rel": true["open_loop_rel"],
           "action_effect": 1.0 - true["open_loop_mse"] / max(1e-12, shuf["open_loop_mse"]), "z_info": float(z),
           "recon": true["recon"], "windows": int(len(ev)), "seq": int(seq)}
    bad = [k for k in ("action_effect", "open_loop_rel", "z_info") if not np.isfinite(out[k])]
    if bad:
        return unmeasurable(f"non-finite {bad}", seq, len(ev))
    out.update(graduated(out))
    return out


def graduated(r: Dict[str, float], a_min: float = A_MIN, rel_max: float = REL_MAX, z_min: float = Z_MIN) -> Dict:
    why = []
    if not r["action_effect"] >= a_min:
        why.append(f"action_effect {r['action_effect']:.3f} < {a_min}")
    if not r["open_loop_rel"] <= rel_max:
        why.append(f"open_loop_rel {r['open_loop_rel']:.3f} > {rel_max}")
    if not r["z_info"] >= z_min:
        why.append(f"z_info {r['z_info']:.2f} < {z_min}")
    return {"graduated": not why, "why_not": why, "thresholds": {"a_min": a_min, "rel_max": rel_max, "z_min": z_min}}


def train(m, obs, act, ep, steps: int, device, seq: int = None, held: float = 0.15, seed: int = 0, batch: int = 8):
    import torch
    from tools import rssm_size_experiment as X
    seq = seq or pick_seq(ep, held)
    if seq is None:
        raise ValueError("no window fits inside one life in this recording: nothing to train on")
    tr, _ = split(ep, held)
    starts = X.windows(ep, seq, tr)
    rng = np.random.default_rng(1234 + seed)
    torch.manual_seed(seed)
    for _ in range(int(steps)):
        o, a, r, c = X.make_batch(obs, act, starts[rng.integers(len(starts), size=batch)], seq, device)
        m.train_step(o, a, r, c)
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--world", required=True)
    r.add_argument("--steps", type=int, default=4000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--size", type=int, default=32)
    r.add_argument("--out", required=True)
    p = sub.add_parser("pilot", help="train a fresh tiny world model on a recording, scoring every --every steps")
    p.add_argument("--data", required=True)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--seq", type=int, default=None, help="default: the longest window that fits (pick_seq)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "record":
        d = record(a.world, a.steps, a.seed, a.size)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        np.savez_compressed(a.out, **d)
        print(f"{a.world}: {len(d['act'])} steps, {int(d['ep'].max()) + 1} lives -> {a.out}")
        return 0
    import torch
    from tools import rssm_size_experiment as X
    d = np.load(a.data)
    dev = torch.device(a.device)
    m, _, _ = X.build("tiny", d["obs"].shape[-1], dev, seed=a.seed)
    curve = [dict(step=0, **score(m, d["obs"], d["act"], d["ep"], dev, a.seq, seed=a.seed))]
    for s in range(a.every, a.steps + 1, a.every):
        train(m, d["obs"], d["act"], d["ep"], a.every, dev, a.seq, seed=a.seed + s)
        curve.append(dict(step=s, **score(m, d["obs"], d["act"], d["ep"], dev, a.seq, seed=a.seed)))
        c = curve[-1]
        print(f"  step {s:5d}  {c}", flush=True)
    json.dump({"data": a.data, "curve": curve}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
