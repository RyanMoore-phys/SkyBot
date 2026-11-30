#!/usr/bin/env python3
"""GOV-032 FL-3a / ASS-036 Amendment 1: the hot-stove wave, scored as written. Reads the `consol` wave of tools/portability_wave.py
(arms fast, fast_aa, distill; tour hazard, hazard, hazard with the fast learner OFF in the third leg; seeds 1-10).

Legs come from each job's appraisal dump (the step counter restarts per leg). Per seed:

  H-1  stove        leg 2 (fast learner off), deaths per 1,000 decisions over the whole leg      lower = better  (P-FL3-1)
  H-2  stove_early  leg 2, deaths per 1,000 in its first half                                    lower = better  (P-FL3-2)
  H-3  mechanism: in every valid `distill` job the imitation term ran (distill_updates > 0 by the end of leg 1)  (P-FL3-3)
  H-4  acting legs: leg 0-1 deaths per 1,000, descriptive; the fast learner's acted share and agreement, descriptive

A job is INVALID when it has fewer than three legs, a leg did not train, the third leg still had the fast learner, or the third
leg did not restore the whole policy (`policy_full` in its resumed components): without that the slow policy was reset and the
hot stove tests nothing. The two claim-rule comparisons (distill against fast; A/A from fast against fast_aa) use
lifelong_fixes_report.score (kofn_verdict, floor_rule "t").

    python3 tools/fast_consolidation_report.py --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_learner_report import legs_from_dump, rate  # noqa: E402
from lifelong_fixes_report import _load, score  # noqa: E402

MEASURES = ("stove", "stove_early")
LOWER = {"stove": True, "stove_early": True}


def job_measures(dump):
    try:
        legs = legs_from_dump(dump)
    except (OSError, ValueError):
        return None
    if len(legs) < 3:
        return None
    acting = [rate(legs[i], "died", 0.0, 1.0) for i in (0, 1)]
    return {"stove": rate(legs[2], "died", 0.0, 1.0), "stove_early": rate(legs[2], "died", 0.0, 0.5),
            "acting": None if None in acting else sum(acting) / 2}


def _valid(legs):
    if len(legs) < 3 or any(x.get("trained") is False for x in legs):
        return False
    third = legs[2]
    return bool(third.get("fast_off")) and "policy_full" in (third.get("resumed") or [])


def report(wave):
    per_arm, invalid, mech, desc = {}, {}, {}, {}
    for arm, by_seed in _load(wave).items():
        for s, r in by_seed.items():
            legs = [x for x in r.get("legs", []) if "game" in x]
            m = job_measures(os.path.join(wave, arm, f"tour_s{s}", "appraisal.jsonl"))
            if m is None or not _valid(legs):
                invalid.setdefault(arm, []).append(s)
                continue
            per_arm.setdefault(arm, {})[s] = {k: m[k] for k in MEASURES}
            fl = legs[1].get("fast_learner") or {}
            desc.setdefault(arm, {})[s] = {"acting_deaths": m["acting"],
                                           "acted_share": [((x.get("fast_learner") or {}).get("acted", 0)
                                                            / max(1.0, (x.get("fast_learner") or {}).get("decisions", 1))) for x in legs[:2]],
                                           "distill_updates": fl.get("distill_updates", 0.0),
                                           "distill_agree": (fl.get("distill_agree_sum", 0.0) / fl["distill_updates"])
                                           if fl.get("distill_updates") else None}
            if arm == "distill":
                mech[s] = (fl.get("distill_updates") or 0) > 0
    rep = {"measures": per_arm, "invalid": invalid, "descriptive": desc,
           "verdicts": score(per_arm, "fast", "fast_aa", MEASURES, LOWER, len(MEASURES))}
    v = rep["verdicts"]["arms"].get("distill", {})
    rep["P-FL3-1"] = v.get("stove", {}).get("claim")
    rep["P-FL3-2"] = v.get("stove_early", {}).get("claim")
    rep["P-FL3-3"] = (all(mech.values()) if mech else None)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not os.path.isdir(a.wave):
        print(f"REPORT FAIL: no wave at {a.wave}")
        return 1
    rep = report(a.wave)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "fast_consolidation.json"), "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("P-FL3-1", "P-FL3-2", "P-FL3-3", "invalid")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
