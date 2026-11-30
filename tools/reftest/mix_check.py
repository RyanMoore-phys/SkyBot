#!/usr/bin/env python3
"""Dry-run check and screen scorer for the IMP-50 screen (GOV-033; ASS-040; tools/reftest/mix_wave.sbatch).

    python3 tools/reftest/mix_check.py dry   RUN_DIR                 exit 0 if the dry run shows every switch's EFFECT
    python3 tools/reftest/mix_check.py score RUN_DIR [RUN_DIR ...]   per-seed readings and the ASS-040 predictions as written

RUN_DIR holds the harness's result.json (`brain_portability.py mixbandit`). Standard library only.

DRY (each item reads a counter the producer writes; "configured" is never enough):
  * every arm of the screen is present and finite, and its held-out leg changed the measure (curve moved);
  * the bandit played >= 2 blocks, >= 2 levels, credited >= 1 block (`mix_bandit`);
  * MEM-1 drew rows in the hand-set arm and in the bandit arm (`replay_mix.new_data_share.drawn` > 0);
  * the held-out window stayed out of training: `heldout_reserve.in_reserve` / `windows` <= 1 % in the bandit arm
    (a ratio, never "exactly zero": a sampler race can remain, CLAUDE.md lesson).
SIGNS (owner recheck 2026-11-30): every key ending in `_logratio`, `_better` or `bandit_over_shuffled_log` is positive =
BETTER (the named arm ends lower). `bandit_over_nds50_log` alone is log(bandit / MEM-1 end error), positive = WORSE; read
`bandit_vs_nds50_better` instead. `old_price_ratio` is a plain ratio (above 1 = the old games pay more).
SCORE (with the falsifier arm present, also bandit against shuffled, per seed): the measure is log(end error of the control / end error of the arm) on the held-out game (positive = the arm ends
lower = better), as in tools/newshare_report.py. Spread = max |log(aa / control)| over the seeds read.
"""
from __future__ import annotations

import json
import math
import os
import sys

ARMS = ("mixr_full", "mixr_full_aa", "mixr_nds50_w256", "mixr_bandit")


def load(d):
    return json.load(open(os.path.join(d, "result.json")))


def end(r, arm):
    c = (r.get(arm) or {}).get("curve") or []
    return float(c[-1]) if c else float("nan")


def lr(r, arm, ref="mixr_full"):
    a, b = end(r, ref), end(r, arm)
    return math.log(a / b) if a > 0 and b > 0 else float("nan")


def dry(d):
    r = load(d)
    probs = []
    for arm in ARMS:
        x = r.get(arm)
        if not isinstance(x, dict):
            probs.append(f"{arm}: missing")
            continue
        c = x.get("curve") or []
        if not x.get("finite"):
            probs.append(f"{arm}: not finite")
        if len(c) < 2 or c[0] == c[-1]:
            probs.append(f"{arm}: held-out leg did not move the measure (curve {c})")
    mb = (r.get("mixr_bandit") or {}).get("mix_bandit") or {}
    if mb.get("blocks", 0) < 2 or mb.get("levels_used", 0) < 2 or sum(mb.get("credited") or []) < 1:
        probs.append(f"bandit: blocks {mb.get('blocks')} levels_used {mb.get('levels_used')} credited {mb.get('credited')}")
    for arm in ("mixr_nds50_w256", "mixr_bandit"):
        nds = ((r.get(arm) or {}).get("replay_mix") or {}).get("new_data_share") or {}
        if nds.get("drawn", 0) <= 0:
            probs.append(f"{arm}: MEM-1 drew nothing ({nds})")
    hr = (r.get("mixr_bandit") or {}).get("heldout_reserve") or {}
    win = hr.get("windows", 0)
    leak = hr.get("in_reserve", 0) / win if win else None
    if leak is None or leak > 0.01:
        probs.append(f"bandit: held-out window leak {hr} (ratio {leak})")
    out = {"mode": "dry", "run": d, "pass": not probs, "problems": probs, "bandit": mb, "bandit_reserve": hr,
           "ends": {a: end(r, a) for a in ARMS}}
    print(("MIXDRY PASS " if not probs else "MIXDRY FAIL ") + json.dumps(out, default=str))
    return 0 if not probs else 1


def score(dirs):
    rs = {}
    for d in dirs:
        r = load(d)
        rs[int(r.get("seed", len(rs) + 1))] = r
    seeds = sorted(rs)
    aa = {s: lr(rs[s], "mixr_full_aa") for s in seeds}
    spread = max((abs(v) for v in aa.values() if math.isfinite(v)), default=float("nan"))
    nds = {s: lr(rs[s], "mixr_nds50_w256") for s in seeds}
    ban = {s: lr(rs[s], "mixr_bandit") for s in seeds}
    vs_nds = {s: math.log(end(rs[s], "mixr_bandit") / end(rs[s], "mixr_nds50_w256")) for s in seeds}

    def old(r, arm):
        v = [x for x in ((r.get(arm) or {}).get("old_end_over_learned") or {}).values() if x]
        return sum(v) / len(v) if v else float("nan")
    price = {s: old(rs[s], "mixr_bandit") / old(rs[s], "mixr_full") for s in seeds}
    mbs = {s: (rs[s].get("mixr_bandit") or {}).get("mix_bandit") for s in seeds}
    nd_b = {s: ((rs[s].get("mixr_bandit") or {}).get("replay_mix") or {}).get("new_data_share") for s in seeds}
    p0 = all((m or {}).get("levels_used", 0) >= 2 for m in mbs.values()) and all(
        (n or {}).get("asked", 0) > 0 and n.get("drawn", 0) / n["asked"] >= 0.8 for n in nd_b.values())
    out = {"mode": "score", "seeds": seeds, "aa_logratio": aa, "aa_spread": spread,
           "nds50_logratio": nds, "bandit_logratio": ban, "bandit_over_nds50_log": vs_nds, "old_price_ratio": price,
           # the same comparison in this report's convention (positive = the bandit ends LOWER = better); the key above is
           # kept for old readers and is the OPPOSITE sign (owner recheck 2026-11-30, ASS-040 section 5, correction 1)
           "bandit_vs_nds50_better": {s: -v for s, v in vs_nds.items()},
           "bandit_stats": mbs, "bandit_nds": nd_b,
           "P-IM-0": p0,
           "P-IM-1": sum(1 for v in nds.values() if v > spread) == len(seeds),
           "P-IM-2_lean": sum(1 for v in ban.values() if v > 0) >= 2,
           "P-IM-3": sum(1 for v in vs_nds.values() if v <= math.log(1.5)) >= 2,
           "P-IM-4": all(v <= 1.5 for v in price.values() if math.isfinite(v))}
    if all(isinstance(rs[s].get("mixr_bandit_shuffled"), dict) for s in seeds):   # the falsifier wave (GOV-033 P-TM-6)
        sh = {s: lr(rs[s], "mixr_bandit_shuffled") for s in seeds}
        out["shuffled_logratio"] = sh
        out["bandit_over_shuffled_log"] = {s: lr(rs[s], "mixr_bandit", "mixr_bandit_shuffled") for s in seeds}
        out["shuffled_stats"] = {s: (rs[s].get("mixr_bandit_shuffled") or {}).get("mix_bandit") for s in seeds}
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("dry", "score"):
        print(__doc__)
        sys.exit(2)
    sys.exit(dry(sys.argv[2]) if sys.argv[1] == "dry" else score(sys.argv[2:]))
