#!/usr/bin/env python3
"""GOV-030 AF-17 report (owner 2026-11-18: "start building the next phase and queue it"; ASS-034 Amendment 13). Reads the `carry`
wave of tools/portability_wave.py (arms control, control_aa, carry; hazard; seeds 1-5) and scores, per seed:

  dependence  B-1, "the new life depends on the old": for every death followed by a new life of the same stream, the similarity
              (1 - total variation) of the action histograms of the old life's LAST K decisions and the new life's FIRST K,
              minus the same similarity for shuffled pairings (each new life paired with every other ending of that stream).
              Higher = the start of a life follows how the last one ended. (Habits that drift over a run raise both terms.)
  deaths      deaths per 1,000 decisions in the last third of the leg (lower = better; tools/lifelong_fixes_report.py)
  wm_err      log of the leg's end world-model error (`curve[-1]`; lower = better)

Verdicts: the claim rule (power_plan.kofn_verdict, floor_rule "t", the A/A twin's SD), family 3. Gate G5 asks that carrying
memory "does not harm stability": `harm` scores deaths and wm_err in the reverse direction (a claim there = carry is WORSE).

A seed is INVALID when its leg did not train, its dump is missing or has no action column, or (carry arm) no death was lived
through in acting or no training window crossed a death (the switch did nothing).

    python3 tools/carry_report.py --wave DIR --out DIR [--k 10]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lifelong_fixes_report import emotion_measures, score  # noqa: E402

MEASURES = ("dependence", "deaths", "wm_err")


def _sim(a, b):
    ca, cb = Counter(a), Counter(b)
    na, nb = sum(ca.values()), sum(cb.values())
    if not na or not nb:
        return None
    keys = set(ca) | set(cb)
    return 1.0 - 0.5 * sum(abs(ca[k] / na - cb[k] / nb) for k in keys)


def dependence(dump, K=10):
    """B-1 from one appraisal dump (rows t, s, ev, a). None with fewer than 3 usable life pairs."""
    per = {}
    try:
        with open(dump) as fh:
            for ln in fh:
                r = json.loads(ln)
                if "a" in r:
                    per.setdefault(int(r["s"]), []).append((int(r["t"]), r.get("ev") == "died", int(r["a"])))
    except (OSError, ValueError):
        return None
    real, shuf = [], []
    for rows in per.values():
        rows.sort()
        lives, cur = [], []
        for _, died, a in rows:
            cur.append(a)
            if died:
                lives.append(cur)
                cur = []
        if cur:
            lives.append(cur)
        ends = [(j, lives[j][-K:]) for j in range(len(lives) - 1) if len(lives[j]) >= K]
        for j in range(len(lives) - 1):
            if len(lives[j]) < K or len(lives[j + 1]) < K:
                continue
            start = lives[j + 1][:K]
            s = _sim(lives[j][-K:], start)
            others = [_sim(e, start) for jj, e in ends if jj != j]
            others = [x for x in others if x is not None]
            if s is not None and others:
                real.append(s)
                shuf.append(sum(others) / len(others))
    if len(real) < 3:
        return None
    return sum(real) / len(real) - sum(shuf) / len(shuf)


def _valid(arm, r, d):
    legs = [x for x in r.get("legs", []) if "game" in x]
    if not legs or any(x.get("trained") is False for x in legs):
        return "untrained leg"
    p = os.path.join(d, "appraisal.jsonl")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return "no dump"
    if arm == "carry":
        c = [x.get("carry") or {} for x in legs]
        if not any((x.get("act") or {}).get("deaths_kept", 0) > 0 for x in c):
            return "no death lived through in acting"
        if not any((x.get("train") or {}).get("crossing", 0) > 0 for x in c):
            return "no training window crossed a death"
    return ""


def build(wave, K=10):
    per_arm, invalid, effect = {}, {}, {}
    for d in sorted(glob.glob(os.path.join(wave, "*", "hazard_s*"))):
        arm, seed = d.split(os.sep)[-2], int(d.rsplit("_s", 1)[1])
        try:
            r = json.load(open(os.path.join(d, "result.json")))
        except (OSError, ValueError):
            invalid.setdefault(arm, {})[seed] = "no result"
            continue
        why = _valid(arm, r, d)
        dep = None if why else dependence(os.path.join(d, "appraisal.jsonl"), K)
        em = None if why else emotion_measures(os.path.join(d, "appraisal.jsonl"))
        legs = [x for x in r.get("legs", []) if "game" in x]
        curve = (legs[-1].get("curve") or []) if legs else []
        if not why and dep is None:
            why = "no action column, or fewer than 3 life pairs"
        if why or em is None or not curve:
            invalid.setdefault(arm, {})[seed] = why or "no deaths measure or no curve"
            continue
        per_arm.setdefault(arm, {})[seed] = {"dependence": dep, "deaths": em["deaths"], "wm_err": math.log(max(float(curve[-1]), 1e-12))}
        if arm == "carry":
            effect[seed] = [x.get("carry") for x in legs]
    keep = {a: v for a, v in per_arm.items() if a in ("control", "control_aa", "carry")}
    fam = len(MEASURES)
    benefit = score(keep, "control", "control_aa", MEASURES, {"dependence": False, "deaths": True, "wm_err": True}, fam)
    harm = score(keep, "control", "control_aa", ("deaths", "wm_err"), {"deaths": False, "wm_err": False}, fam)
    v, h = benefit["arms"].get("carry", {}), harm["arms"].get("carry", {})
    preds = {
        "P-AF17-1 dependence higher with carry (claim)": bool((v.get("dependence") or {}).get("claim")),
        "P-AF17-2 deaths not worse (no harm claim)": not bool((h.get("deaths") or {}).get("claim")),
        "P-AF17-3 world-model error not worse (no harm claim)": not bool((h.get("wm_err") or {}).get("claim")),
        "P-AF17-4 mechanism in every valid carry seed": bool(effect) and all(
            any(((x or {}).get("act") or {}).get("deaths_kept", 0) > 0 for x in e) for e in effect.values()),
    }
    return {"measures": per_arm, "invalid": invalid, "effect": effect, "family": fam, "verdicts": benefit, "harm": harm,
            "predictions": preds}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args(argv)
    if not os.path.isdir(a.wave):
        print(f"REPORT FAIL: no wave at {a.wave}")
        return 1
    rep = build(a.wave, a.k)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "carry.json"), "w"), indent=1, default=str)
    print(json.dumps({"invalid": rep["invalid"], "predictions": rep["predictions"]}, indent=1, default=str))
    if not rep["measures"]:
        print("REPORT FAIL: no valid seed in any arm")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
