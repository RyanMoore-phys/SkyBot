#!/usr/bin/env python3
"""The reward-rung survey's reader (ASS-038 section 4.11; owner 2026-12-05: "yes go ahead with both, M-1b first").
Runs come from tools/reftest/rung_survey.sbatch: runs/<prefix>_<arm>_<map>_s<seed>, arm paid|base, seeds 1..3.

    python3 tools/reftest/rung_survey_check.py RUNS_ROOT dry      # 4 dry runs (seed 1, 4 segments): do they RUN
    python3 tools/reftest/rung_survey_check.py RUNS_ROOT survey   # 12 runs: the registered reading per map

A run is complete when its tour passed with the expected order, seed, two streams and budget (segments x 256 decisions,
legs[0].steps = 2 x budget), and its returns.jsonl holds episodes from both streams (survey: at least 20 in all). These
scenarios have no episode timeout, so a long last life may span the budget's end: completeness is read from the tour's
own step count, not from how far the last episode reached (the defend_the_center checker's 95 % rule does not apply).
Per run, first and last tenth of episodes in file order (n = max(1, episodes // 10)) of `return` (the scenario score).

REGISTERED READING (ASS-038 4.11, written before any run), per map, on the last-tenth score:
  passes  = paid above base in 3 of 3 seeds (R1, R5)
            and paid's last tenth above its first tenth in at least 2 of 3 (R1)
            and mean(paid - base) >= 3 pooled within-arm SDs, SD = sqrt((var(paid) + var(base)) / 2) (R4)
  If both pass, the larger gap in SDs goes first (to an A/A floor wave). If neither passes: a designed pixel rung.
SIGNS: `paid_vs_base_better` positive = paid higher. Exit 0 when every run read is complete, 1 otherwise.
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys

MAPS = ("take_cover", "defend_the_line")
ARMS = ("paid", "base")
SEG = 256
MODES = {"dry": ("rsdry", 4, (1,)), "survey": ("rs", 64, (1, 2, 3))}
MIN_EPISODES = {"dry": 2, "survey": 20}
GAP_SD = 3.0


def read_run(root, prefix, arm, scen, seed, segs, min_episodes):
    """The run's tenths, or raise ValueError naming what is incomplete."""
    d = os.path.join(root, f"{prefix}_{arm}_{scen}_s{seed}")
    with open(os.path.join(d, "tour", "result.json")) as f:
        res = json.load(f)
    budget = segs * SEG
    if not (res.get("pass") and res.get("order") == [f"ref_{scen}"] and res.get("seed") == seed
            and res.get("streams") == 2 and res.get("seg") == SEG and res.get("segs") == segs
            and res["legs"][0]["steps"] == 2 * budget):
        raise ValueError(f"incomplete or mismatched tour: {d}")
    rows = [json.loads(l) for l in open(os.path.join(d, "returns.jsonl")) if l.strip()]
    if {r["stream"] for r in rows} != {0, 1} or len(rows) < min_episodes:
        raise ValueError(f"returns incomplete in {d}: {len(rows)} episodes, streams {sorted({r['stream'] for r in rows})}")
    n = max(1, len(rows) // 10)
    sc = [float(r["return"]) for r in rows]
    ln = [float(r["len"]) for r in rows]
    return {"episodes": len(rows), "score_first": st.mean(sc[:n]), "score_last": st.mean(sc[-n:]),
            "len_first": st.mean(ln[:n]), "len_last": st.mean(ln[-n:])}


def peak_mb(root, prefix, arm, scen, seed):
    try:
        line = open(os.path.join(root, f"{prefix}_{arm}_{scen}_s{seed}", "peak_rss.txt")).read()
        return round(int(line.split(":")[1]) / 1024)
    except (OSError, IndexError, ValueError):
        return None


def read_map(runs):
    """The registered reading for one map from {arm: [tenths per seed 1..3]}."""
    paid = [r["score_last"] for r in runs["paid"]]
    base = [r["score_last"] for r in runs["base"]]
    gaps = [p - b for p, b in zip(paid, base)]
    sd = ((st.variance(paid) + st.variance(base)) / 2) ** 0.5
    if sd > 0:
        gap_sd = st.mean(gaps) / sd
    else:                       # no spread at all: any positive gap is beyond 3 SDs, none is not
        gap_sd = float("inf") if st.mean(gaps) > 0 else None
    paid_above = sum(g > 0 for g in gaps)
    paid_rises = sum(r["score_last"] > r["score_first"] for r in runs["paid"])
    passes = paid_above == 3 and paid_rises >= 2 and gap_sd is not None and gap_sd >= GAP_SD
    return {"paid": paid, "base": base, "paid_vs_base_better": gaps, "mean_gap": st.mean(gaps),
            "pooled_within_arm_sd": sd, "gap_in_sd": gap_sd, "paid_above_base": paid_above,
            "paid_last_above_first": paid_rises, "passes": passes}


def main(root, mode):
    prefix, segs, seeds = MODES[mode]
    out, bad = {"mode": mode, "runs": {}}, []
    readings = {m: {a: [] for a in ARMS} for m in MAPS}
    for scen in MAPS:
        for arm in ARMS:
            for seed in seeds:
                key = f"{arm}_{scen}_s{seed}"
                try:
                    r = read_run(root, prefix, arm, scen, seed, segs, MIN_EPISODES[mode])
                except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
                    bad.append(key)
                    out["runs"][key] = {"error": str(e)}
                    continue
                r["peak_mb"] = peak_mb(root, prefix, arm, scen, seed)
                out["runs"][key] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                readings[scen][arm].append(r)
    out["incomplete"] = bad
    if mode == "survey" and not bad:
        out["maps"] = {m: read_map(readings[m]) for m in MAPS}
        passing = sorted((m for m in MAPS if out["maps"][m]["passes"]), key=lambda m: -out["maps"][m]["gap_in_sd"])
        out["passing_maps"] = passing
        out["next"] = (f"A/A floor wave on {passing[0]}" if passing
                       else "neither map passes: propose a designed pixel rung")
    print(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in MODES:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
