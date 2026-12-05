#!/usr/bin/env python3
"""The A/A floor on defend_the_center (ASS-038 section 4.6; owner 2026-12-03: "keep working on adjustments right now and do a
and b"). Runs come from tools/reftest/dtc_aa_wave.sbatch (the `base` arm at seeds 1001..1005) beside the five `base` runs of
ASS-038 4.5 (seeds 1..5, jobs 292 and 321, same tree, overlay, budget and harness).

    python3 tools/reftest/dtc_aa_check.py RUNS_ROOT [--power-plan PATH_TO_tools]
    python3 tools/reftest/dtc_aa_check.py RUNS_ROOT --sizing

Per run, as ASS-038 4.5 read them (file order, first and last tenth of episodes, n = max(1, episodes // 10)):
    score   `return` (kills minus deaths)          length  `len` (decisions per life)
INSTRUMENT CHECK: the five `base` runs must reproduce ASS-038 4.5's published last-tenth values (BASE_45) to the precision
they were printed with (score 2 decimals, length 1: within 0.005 and 0.05).
The A/A: paired differences twin(s + 1000) minus base(s), one per seed, for each measure. Their SD is the A/A SD; the floor
is ASS-007 Amendment 10's t-adjusted floor (power_plan.kofn_verdict, floor_rule "t", df 4, family 10 as in ASS-038 4.2).
The claim rule applied to the A/A itself must NOT claim (P-AA1). Then 4.5's `rf0` minus `base` differences are read against
the floor (descriptive: rf0 already stopped for futility).
SIGNS (the owner's ASS-040 recheck): every comparison key ends in `_better`, positive = the FIRST-named arm higher.
Standard library only (plus tools/power_plan.py).
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys

SEEDS = (1, 2, 3, 4, 5)
SCEN = "defend_the_center"
# ASS-038 4.5, `base`, last tenth (score, length), seeds 1..5: the scorer's instrument check
BASE_45 = {1: (0.49, 86.2), 2: (1.29, 99.5), 3: (0.54, 87.9), 4: (2.88, 109.5), 5: (2.06, 104.0)}
RF0_45 = {1: (1.33, 96.0), 2: (1.64, 101.5), 3: (0.51, 85.8), 4: (0.77, 88.3), 5: (0.70, 86.7)}


def tenths(path):
    """(first-tenth, last-tenth) means of score and length, episodes, from a returns.jsonl; None if absent or short."""
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if len(rows) < 10:
        return None
    n = max(1, len(rows) // 10)
    sc = [float(r["return"]) for r in rows]
    ln = [float(r["len"]) for r in rows]
    return {"episodes": len(rows), "score_first": st.mean(sc[:n]), "score_last": st.mean(sc[-n:]),
            "len_first": st.mean(ln[:n]), "len_last": st.mean(ln[-n:])}


def run_dir(root, arm, seed):
    return os.path.join(root, f"dtc_{arm}_{SCEN}_s{seed}", "returns.jsonl")


def score(root, kofn):
    base = {s: tenths(run_dir(root, "base", s)) for s in SEEDS}
    twin = {s: tenths(run_dir(root, "base", s + 1000)) for s in SEEDS}
    out = {"base": {s: base[s] and {k: round(v, 2) for k, v in base[s].items()} for s in SEEDS},
           "twin": {s + 1000: twin[s] and {k: round(v, 2) for k, v in twin[s].items()} for s in SEEDS}}
    # ASS-038 4.5 printed score to 2 decimals and length to 1: the tolerance is half a unit of the printed precision
    # (first run 2026-12-03 used 0.01 for both and failed 4 of 5 seeds on rounding alone: 86.23 printed as 86.2)
    inst = [s for s in SEEDS if base[s] is None
            or abs(base[s]["score_last"] - BASE_45[s][0]) > 0.005 + 1e-9
            or abs(base[s]["len_last"] - BASE_45[s][1]) > 0.05 + 1e-9]
    out["instrument_ok"] = not inst   # lint: key-ok (this check's own keys)
    out["instrument_mismatch"] = inst
    ready = [s for s in SEEDS if base[s] is not None and twin[s] is not None]
    out["pairs"] = len(ready)
    out["missing_twins"] = [s + 1000 for s in SEEDS if twin[s] is None]
    if inst or len(ready) != len(SEEDS):
        print(json.dumps(out, indent=1))
        return 1
    for meas, key, i in (("length", "len_last", 1), ("score", "score_last", 0)):
        aa = [twin[s][key] - base[s][key] for s in ready]
        res = {"twin_vs_base_better": [round(x, 2) for x in aa]}
        if len(aa) >= 2:
            sd = st.stdev(aa)
            v = kofn(aa, sd, alpha=0.05, family=10, floor_rule="t", aa_df=len(aa) - 1)
            res.update(aa_sd=round(sd, 3), floor=round(v.get("floor", 0.0), 3), floor_sd=round(v.get("floor_sd", 0.0), 3),
                       aa_claims=bool(v["claim"]), aa_beyond=v.get("beyond"), k=v.get("k"))
            spread_runs = [base[s][key] for s in ready] + [twin[s][key] for s in ready]
            res["run_sd"] = round(st.stdev(spread_runs), 3)
            rf = [RF0_45[s][i] - BASE_45[s][i] for s in SEEDS]
            rv = kofn(rf, sd, alpha=0.05, family=10, floor_rule="t", aa_df=len(aa) - 1)
            res["rf0_vs_base_better"] = [round(x, 2) for x in rf]
            res["rf0_beyond_floor"] = rv.get("beyond")
            res["rf0_claims"] = bool(rv["claim"])
        out[meas] = res
    print(json.dumps(out, indent=1))
    return 0 if out["instrument_ok"] else 1


def sizing(root):
    """Compare paid versus base at two budgets using the same three seeds (ASS-038 4.7)."""
    report = {}
    for prefix, budget in (("dtc", 16384), ("dtc32k", 32768)):
        runs = {"paid": [], "base": []}
        for arm, readings in runs.items():
            for seed in (1, 2, 3):
                directory = os.path.join(root, f"{prefix}_{arm}_{SCEN}_s{seed}")
                with open(os.path.join(directory, "tour", "result.json")) as f:
                    result = json.load(f)
                readings_for_seed = tenths(os.path.join(directory, "returns.jsonl"))
                if not (result.get("pass") and result["seed"] == seed and result["streams"] == 2
                        and result["order"] == [f"ref_{SCEN}"] and result["seg"] * result["segs"] == budget
                        and result["legs"][0]["steps"] == budget * 2 and readings_for_seed):
                    raise ValueError(f"Incomplete or mismatched sizing run: {directory}")
                readings.append(readings_for_seed)
        measures = {}
        for key in ("len_last", "score_last"):
            paid = [r[key] for r in runs["paid"]]
            base = [r[key] for r in runs["base"]]
            gaps = [p - b for p, b in zip(paid, base)]
            spread = ((st.variance(paid) + st.variance(base)) / 2) ** 0.5
            measures[key] = {"paid": paid, "base": base, "paid_vs_base_better": gaps,
                             "mean_gap": st.mean(gaps), "pooled_within_arm_sd": spread,
                             "gap_in_sd": st.mean(gaps) / spread if spread else None}
        report[budget] = measures
    print(json.dumps(report, indent=2))
    return 0


def load_kofn(tools_dir=None):
    here = os.path.dirname(os.path.abspath(__file__))
    for d in ([tools_dir] if tools_dir else []) + [os.path.dirname(here), here]:
        if d and os.path.exists(os.path.join(d, "power_plan.py")):
            sys.path.insert(0, d)
            from power_plan import kofn_verdict
            return kofn_verdict
    raise RuntimeError("tools/power_plan.py not found (pass --power-plan)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    if "--sizing" in sys.argv:
        sys.exit(sizing(sys.argv[1]))
    pp = sys.argv[sys.argv.index("--power-plan") + 1] if "--power-plan" in sys.argv else None
    sys.exit(score(sys.argv[1], load_kofn(pp)))
