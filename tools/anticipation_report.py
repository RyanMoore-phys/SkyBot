#!/usr/bin/env python3
"""GOV-030 AF-16 report (owner 2026-11-18: "start building the next phase and queue it"; ASS-034 Amendment 12). Reads the `anticip`
wave of tools/portability_wave.py: one job per world and seed, each with an appraisal dump carrying channel R. For each job,
tools/appraisal_anticipation.py tests whether R FALLS in the 10 steps before a death (AUROC of -sum R against quiet windows)
beyond its circular-shift null, and how often R is not 0.

A job is INVALID when its leg did not train, its dump is missing, or the dump carries no R (the switch did nothing).

Predictions (scored as written):
  P-AF16-1  hazard: R falls before deaths beyond its null, AUROC above 0.5, in at least 2 of the 3 seeds
  P-AF16-2  chaser: the same
  P-AF16-3  mechanism: R is not 0 on at least 10 % of the steps of every valid job

    python3 tools/anticipation_report.py --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import appraisal_anticipation as T  # noqa: E402


def job_result(d):
    try:
        r = json.load(open(os.path.join(d, "result.json")))
    except (OSError, ValueError):
        return None, "no result"
    legs = [x for x in r.get("legs", []) if "game" in x]
    if not legs or any(x.get("trained") is False for x in legs):
        return None, "untrained leg"
    p = os.path.join(d, "appraisal.jsonl")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None, "no dump"
    rep = T.analyse(T.load(p))
    rs = [w.get("R") for w in rep.values() if w.get("R")]
    if not rs:
        return None, "no R in the dump (or fewer than 3 deaths)"
    return rs[0], ""


def build(wave):
    per, invalid = {}, {}
    for d in sorted(glob.glob(os.path.join(wave, "*", "tour_s*"))):
        world, job = d.split(os.sep)[-2], d.split(os.sep)[-1]
        seed = int(job.rsplit("_s", 1)[1])
        res, why = job_result(d)
        if res is None:
            invalid.setdefault(world, {})[seed] = why
        else:
            per.setdefault(world, {})[seed] = res

    def met(world):
        v = per.get(world, {})
        hits = [s for s, x in v.items() if x["beyond_chance"] and (x["auroc_fall_before_death"] or 0) > 0.5]
        return {"met": len(hits) >= 2, "seeds_beyond": sorted(hits), "valid_seeds": sorted(v),
                "auroc": {s: x["auroc_fall_before_death"] for s, x in sorted(v.items())}}
    shares = [x["nonzero_share"] for v in per.values() for x in v.values()]
    return {"jobs": per, "invalid": invalid, "predictions": {
        "P-AF16-1 hazard": met("hazard"), "P-AF16-2 chaser": met("chaser"),
        "P-AF16-3 R not 0 on >= 10 % of steps in every valid job": {"met": bool(shares) and min(shares) >= 0.10, "shares": shares}}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not os.path.isdir(a.wave):
        print(f"REPORT FAIL: no wave at {a.wave}")
        return 1
    rep = build(a.wave)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "anticipation_wave.json"), "w"), indent=1, default=str)
    print(json.dumps({"invalid": rep["invalid"], "predictions": rep["predictions"]}, indent=1, default=str))
    if not rep["jobs"]:
        print("REPORT FAIL: no valid job")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
