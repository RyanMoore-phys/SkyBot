#!/usr/bin/env python3
"""Does SkyBot's predicted remaining life fall BEFORE a death? (ASS-034 Amendment 5, descriptive only; GOV-030 Phase 2 step 3b.)

Reads an appraisal dump (`affect.dump`: one JSON row per stream per step with t, s, g = game, ev = truth label, S, K, C, N; C is
the change of log v, the life-value head's predicted remaining life). For each death, the window of the W steps BEFORE it (no
earlier death inside it, the dying step itself excluded) is compared with W-step windows of the same world that end at least
`gap` steps away from any death:

  - the sum of C over the window (a fall of predicted life adds up negative), as an AUROC of -sum (1.0 = every pre-death window
    fell more than every quiet window), with a circular-shift null of the death labels (200 shifts) for its chance band;
  - the mean C, S, K and N at each step k = 1..W before the death against the quiet mean (a profile, no test).

The death step itself is NOT used: there C is the life-value module's own death score (log v_min - last log v), which falls by
construction (Amendment 5). Measurement only; nothing here is a prediction of Amendment 4.

    python3 tools/appraisal_anticipation.py --dump DUMP.jsonl --out DIR [--window 10] [--gap 20]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from appraisal_validate import auroc, load  # noqa: E402

CH = ("C", "S", "K", "N", "R")   # R: AF-16 anticipation (GOV-030 4.3), when the dump carries it


def _windows(died: np.ndarray, W: int, gap: int):
    """Death steps t with no earlier death in the W steps before them, and quiet window ends q (window q-W+1..q) with no death
    within `gap` steps of the window."""
    n = len(died)
    d_idx = np.flatnonzero(died)
    pre = [t for t in d_idx if t >= W and not died[t - W:t].any()]
    near = np.zeros(n, bool)
    for t in d_idx:
        near[max(0, t - gap - W):min(n, t + gap + 1)] = True
    quiet = [q for q in range(W - 1, n, W) if not near[q - W + 1:q + 1].any()]
    return pre, quiet


def analyse(data, W: int = 10, gap: int = 20, n_null: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = {}
    for w, streams in sorted(data.items()):
        S = []
        for rs in streams.values():
            died = np.asarray([r.get("ev") == "died" for r in rs])
            vals = {c: np.asarray([r.get(c, np.nan) for r in rs], float) for c in CH}
            S.append((died, vals))
        if sum(int(d.sum()) for d, _ in S) < 3:
            continue

        def sums(shifts, ch="C"):
            pos, neg = [], []
            for (died, vals), k in zip(S, shifts):
                dd = np.roll(died, k) if k else died
                pre, quiet = _windows(dd, W, gap)
                c = vals[ch]
                pos += [-np.nansum(c[t - W:t]) for t in pre if np.isfinite(c[t - W:t]).sum() >= W // 2]
                neg += [-np.nansum(c[q - W + 1:q + 1]) for q in quiet if np.isfinite(c[q - W + 1:q + 1]).sum() >= W // 2]
            return pos, neg

        pos, neg = sums([0] * len(S))
        a = auroc(pos, neg) if len(pos) >= 3 and len(neg) >= 3 else None
        null = []
        for _ in range(n_null):
            p2, n2 = sums([int(rng.integers(W + gap, max(W + gap + 1, len(d) - W - gap))) for d, _ in S])
            x = auroc(p2, n2) if len(p2) >= 3 and len(n2) >= 3 else None
            if x is not None:
                null.append(x)
        prof = {}
        for c in CH:
            per_k, quiet_vals = [[] for _ in range(W)], []
            for died, vals in S:
                pre, quiet = _windows(died, W, gap)
                v = vals[c]
                quiet_vals += [x for q in quiet for x in v[q - W + 1:q + 1] if np.isfinite(x)]
                for k in range(1, W + 1):
                    per_k[k - 1] += [v[t - k] for t in pre if np.isfinite(v[t - k])]
            prof[c] = {"quiet_mean": float(np.mean(quiet_vals)) if quiet_vals else None,
                       "before_k": [float(np.mean(x)) if x else None for x in per_k]}
        lo, hi = (float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))) if null else (None, None)
        # AF-16 (ASS-034 Amendment 12): the same test for channel R, the anticipation recalled memories give, against its own
        # circular-shift null (its own seeded draws), when the dump carries R
        r_res = None
        if any(np.isfinite(v["R"]).any() for _, v in S):
            rng_r = np.random.default_rng(seed + 1)
            pr, nr = sums([0] * len(S), "R")
            ar = auroc(pr, nr) if len(pr) >= 3 and len(nr) >= 3 else None
            nullr = []
            for _ in range(n_null):
                p2, n2 = sums([int(rng_r.integers(W + gap, max(W + gap + 1, len(d) - W - gap))) for d, _ in S], "R")
                x = auroc(p2, n2) if len(p2) >= 3 and len(n2) >= 3 else None
                if x is not None:
                    nullr.append(x)
            rlo, rhi = (float(np.percentile(nullr, 2.5)), float(np.percentile(nullr, 97.5))) if nullr else (None, None)
            r_res = {"deaths_used": len(pr), "quiet_windows": len(nr), "auroc_fall_before_death": ar,
                     "null_mean": float(np.mean(nullr)) if nullr else None, "null_95": [rlo, rhi] if nullr else None,
                     "beyond_chance": bool(nullr) and ar is not None and not (rlo <= ar <= rhi),
                     "nonzero_share": float(np.mean(np.concatenate([np.nan_to_num(v["R"]) != 0 for _, v in S])))}
        out[w] = {"deaths_used": len(pos), "quiet_windows": len(neg), "auroc_fall_before_death": a,
                  "null_mean": float(np.mean(null)) if null else None, "null_95": [lo, hi] if null else None,
                  "beyond_chance": bool(null) and a is not None and not (lo <= a <= hi), "profile": prof, "R": r_res}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--gap", type=int, default=20)
    a = ap.parse_args(argv)
    if not os.path.exists(a.dump) or os.path.getsize(a.dump) == 0:
        print(f"ANTICIPATION FAIL: no dump at {a.dump}")
        return 1
    rep = analyse(load(a.dump), a.window, a.gap)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "anticipation.json"), "w"), indent=1)
    for w, r in rep.items():
        print(f"{w}: deaths {r['deaths_used']}, quiet windows {r['quiet_windows']}, AUROC of a fall of predicted life over the "
              f"{a.window} steps before a death {r['auroc_fall_before_death']}, null {r['null_mean']} {r['null_95']}, "
              f"beyond chance {r['beyond_chance']}")
        if r.get("R"):
            x = r["R"]
            print(f"   R (AF-16): deaths {x['deaths_used']}, AUROC of a fall before a death {x['auroc_fall_before_death']}, null "
                  f"{x['null_mean']} {x['null_95']}, beyond chance {x['beyond_chance']}, nonzero on {x['nonzero_share']:.3f} of steps")
        for c, p in r["profile"].items():
            ks = " ".join("na" if x is None else f"{x:+.3g}" for x in p["before_k"])
            qm = "na" if p["quiet_mean"] is None else f"{p['quiet_mean']:+.3g}"
            print(f"   {c}: quiet {qm} | k=1..{a.window} before: {ks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
