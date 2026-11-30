#!/usr/bin/env python3
"""GOV-030 AF-20 report (owner 2026-11-18: "start building the next phase and queue it"; ASS-034 Amendment 14). Reads the
`rumin` wave of tools/portability_wave.py (arms control, control_aa, rumin; hazard; seeds 1-5) and scores, per seed, from the
appraisal dump (rows t, s, ev):

  deaths   deaths per 1,000 decisions in the last third of the leg (lower = better; lifelong_fixes_report.emotion_measures)
  fall     log((1 + deaths per 1,000 in the first third) / (1 + deaths per 1,000 in the last third)): how far the death rate
           fell over the leg (higher = deaths fell faster). Gate G6 asks that learning from failure be faster with rumination.

Verdicts: the claim rule (power_plan.kofn_verdict, floor_rule "t", the A/A twin's SD), family 2.

A seed is INVALID when its leg did not train, its dump is missing, no dream batch was trained, or the dream distillation never
opened (dreams could not reach the policy: Phase 6 needs 0.8), or (rumin arm) no failure start was drawn.

    python3 tools/rumination_report.py --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lifelong_fixes_report import emotion_measures, score  # noqa: E402

MEASURES = ("deaths", "fall")


def thirds(dump):
    """Deaths per 1,000 decisions in the first and last third of each stream, pooled. None without rows."""
    ts = {}
    try:
        with open(dump) as fh:
            for ln in fh:
                r = json.loads(ln)
                ts.setdefault(int(r["s"]), []).append((int(r["t"]), r.get("ev") == "died"))
    except (OSError, ValueError):
        return None
    df = nf = dl = nl = 0
    for v in ts.values():
        v.sort()
        if len(v) < 3:
            continue
        a, b = len(v) // 3, len(v) * 2 // 3
        nf += a
        df += sum(1 for _, d in v[:a] if d)
        nl += len(v) - b
        dl += sum(1 for _, d in v[b:] if d)
    if not nf or not nl:
        return None
    return 1000.0 * df / nf, 1000.0 * dl / nl


def _valid(arm, r, d):
    legs = [x for x in r.get("legs", []) if "game" in x]
    if not legs or any(x.get("trained") is False for x in legs):
        return "untrained leg"
    p = os.path.join(d, "appraisal.jsonl")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return "no dump"
    dr = [x.get("dreams") or {} for x in legs]
    if not any(int(x.get("batches", 0) or 0) > 0 for x in dr):
        return "no dream batch trained"
    if not any((x.get("gate") or 0) > 0 for x in dr):
        return "the dream distillation never opened"
    if arm == "rumin" and not any(int(((x.get("failure") or {}).get("drawn", 0)) or 0) > 0 for x in dr):
        return "no failure start drawn"
    return ""


def build(wave):
    per_arm, invalid, effect = {}, {}, {}
    for d in sorted(glob.glob(os.path.join(wave, "*", "hazard_s*"))):
        arm, seed = d.split(os.sep)[-2], int(d.rsplit("_s", 1)[1])
        try:
            r = json.load(open(os.path.join(d, "result.json")))
        except (OSError, ValueError):
            invalid.setdefault(arm, {})[seed] = "no result"
            continue
        legs = [x for x in r.get("legs", []) if "game" in x]
        effect.setdefault(arm, {})[seed] = [x.get("dreams") for x in legs]     # EVERY seed that ran (cold review 2026-11-18)
        why = _valid(arm, r, d)
        p = os.path.join(d, "appraisal.jsonl")
        em = None if why else emotion_measures(p)
        th = None if why else thirds(p)
        if why or em is None or th is None:
            invalid.setdefault(arm, {})[seed] = why or "fewer than 3 rows a stream"
            continue
        per_arm.setdefault(arm, {})[seed] = {"deaths": em["deaths"], "fall": math.log((1.0 + th[0]) / (1.0 + th[1])),
                                             "first": th[0], "last": th[1]}
    keep = {a: v for a, v in per_arm.items() if a in ("control", "control_aa", "rumin")}
    fam = len(MEASURES)
    v = score(keep, "control", "control_aa", MEASURES, {"deaths": True, "fall": False}, fam)
    a = v["arms"].get("rumin", {})
    eff = effect.get("rumin", {})
    # P-AF20-3/4 are read over EVERY seed that ran, valid or not: read over valid seeds only they could not fail, because
    # validity already demands them (cold review 2026-11-18). Invalid counts per arm sit beside the verdicts: a seed dropped
    # in one arm drops the pair, and validity follows the treatment.
    preds = {
        "P-AF20-1 the death rate falls faster with failure dreams (claim)": bool((a.get("fall") or {}).get("claim")),
        "P-AF20-2 fewer deaths in the last third (claim)": bool((a.get("deaths") or {}).get("claim")),
        "P-AF20-3 failure starts drawn in every valid rumin seed": bool(eff) and all(
            any(int(((x or {}).get("failure") or {}).get("drawn", 0) or 0) > 0 for x in e) for e in eff.values()),
        "P-AF20-4 dreams reached the policy in every valid seed (instrument)": bool(effect) and all(
            any(((x or {}).get("gate") or 0) > 0 for x in e) for arm_e in effect.values() for e in arm_e.values()),
    }
    counts = {a: {"ran": len(effect.get(a, {})) + sum(1 for w in invalid.get(a, {}).values() if w == "no result"),
                  "valid": len(per_arm.get(a, {})), "invalid": len(invalid.get(a, {}))} for a in set(effect) | set(invalid)}
    return {"measures": per_arm, "invalid": invalid, "counts": counts, "effect": effect, "family": fam, "verdicts": v, "predictions": preds}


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
    json.dump(rep, open(os.path.join(a.out, "rumination.json"), "w"), indent=1, default=str)
    print(json.dumps({"counts": rep["counts"], "invalid": rep["invalid"], "predictions": rep["predictions"]}, indent=1, default=str))
    if not rep["measures"]:
        print("REPORT FAIL: no valid seed in any arm")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
