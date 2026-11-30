#!/usr/bin/env python3
"""GOV-032 FL-3b report (owner 2026-11-17: "start building the next phase and queue it"; ASS-036 Amendment 2). Reads the
`rehearse` wave of tools/portability_wave.py and scores the rehearsal arm against its control on GOV-031's four tour measures
(tools/lifelong_fixes_report.py lifelong_measures: learn, retain, return, savings; lower = better, log ratios), under the claim
rule (power_plan.kofn_verdict, floor_rule "t", alpha split over the 4 measures), with the A/A twin giving the noise.

Validity (ASS-029 Result 5; change-preflight rule 3): a seed is INVALID when any leg is untrained, when no leg wrote an event
record (nothing to anchor: the comparison would test nothing), or, in the rehearsal arm, when no leg DREW an anchored window
(event_rehearsal.drawn == 0).

    python3 tools/rehearsal_report.py --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lifelong_fixes_report import _load, lifelong_measures, score  # noqa: E402

MEASURES = ("learn", "retain", "return", "savings")


def _legs(r):
    return [x for x in r.get("legs", []) if "game" in x]


def valid(arm, r):
    legs = _legs(r)
    if not legs:
        return False, "no legs"
    if not any(int((x.get("events") or {}).get("added", 0)) > 0 for x in legs):
        return False, "no event record in any leg"
    if arm == "rehearse" and not any(int((x.get("event_rehearsal") or {}).get("drawn", 0)) > 0 for x in legs):
        return False, "rehearsal drew no anchored window"
    return True, ""


def build(wave):
    per_arm, invalid, effect = {}, {}, {}
    for arm, by_seed in _load(wave).items():
        for s, r in by_seed.items():
            ok, why = valid(arm, r)
            m = lifelong_measures(r) if ok else None
            if m is None:
                invalid.setdefault(arm, {})[s] = why or "untrained leg"
                continue
            per_arm.setdefault(arm, {})[s] = m
            if arm == "rehearse":
                tot = {}
                for x in _legs(r):
                    for k, v in (x.get("event_rehearsal") or {}).items():
                        tot[k] = tot.get(k, 0) + int(v)
                effect[s] = tot
    fam = len(MEASURES)
    rep = {"measures": per_arm, "invalid": invalid, "effect": effect, "family": fam,
           "verdicts": score({a: v for a, v in per_arm.items() if a in ("control", "control_aa", "rehearse")},
                             "control", "control_aa", MEASURES, {m: True for m in MEASURES}, fam)}
    v = rep["verdicts"]["arms"].get("rehearse", {})
    rep["predictions"] = {
        "P-FL3b-1 retain (claim)": bool((v.get("retain") or {}).get("claim")),
        "P-FL3b-2 learn not worse (descriptive)": (v.get("learn") or {}).get("diffs"),
        "P-FL3b-3 rehearsal drew anchored windows in every valid seed": bool(effect) and all(e.get("drawn", 0) > 0 for e in effect.values()),
    }
    return rep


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
    json.dump(rep, open(os.path.join(a.out, "rehearse.json"), "w"), indent=1, default=str)
    if not rep["measures"]:
        print("REPORT FAIL: no valid seed in any arm")
        return 1
    print(json.dumps({"invalid": rep["invalid"], "predictions": rep["predictions"],
                      "claims": {arm: {m: x.get("claim") for m, x in r.items()} for arm, r in rep["verdicts"]["arms"].items()}},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
