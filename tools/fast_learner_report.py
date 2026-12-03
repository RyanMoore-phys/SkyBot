#!/usr/bin/env python3
"""GOV-032 / ASS-036: the fast learner's truth-world wave, scored as written. Reads the `fast` wave of tools/portability_wave.py
(arms slow, slow_aa, fast; tour hazard, gift, static, hazard; seeds 1-10).

Legs are read from each job's appraisal dump: its step counter `t` restarts in every leg (a new process), so a drop in `t`
starts the next leg (0 hazard, 1 gift, 2 static, 3 hazard again). Per seed:

  T-1   deaths      leg 0, deaths per 1,000 decisions in the last third                      lower = better   (P-FL-1)
  T-1b  oneshot     leg 0, deaths per 1,000 in the 2nd quarter minus the 1st quarter          lower = better   (P-FL-2)
  T-2   pickups     leg 1, pickups per 1,000 in the last third                                higher = better  (P-FL-3)
  T-4   savings     leg 3 1st-quarter deaths per 1,000 minus leg 0 1st-quarter deaths         lower = better   (P-FL-4)
  T-6   static acted share (fast arm, leg 2, from its counters): below 0.05 in every seed           (P-FL-5)
  T-9   acted share per leg (descriptive)
  T-10  seconds per leg, fast over slow, median at most 1.15                                         (P-FL-6)

The four claim-rule comparisons (fast against slow, A/A from slow against slow_aa) use lifelong_fixes_report.score (kofn_verdict,
floor_rule "t"). A job with an untrained leg, or fewer than four legs, is INVALID.

    python3 tools/fast_learner_report.py --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lifelong_fixes_report import _load, score  # noqa: E402

MEASURES = ("deaths", "oneshot", "pickups", "savings")
LOWER = {"deaths": True, "oneshot": True, "pickups": False, "savings": True}


def legs_from_dump(path):
    """List of legs; each leg is {stream: [(t, ev), ...]} in order."""
    legs, cur, last_t = [], {}, None
    with open(path) as fh:
        for ln in fh:
            r = json.loads(ln)
            t = int(r["t"])
            if last_t is not None and t < last_t:
                legs.append(cur)
                cur = {}
            last_t = t
            cur.setdefault(int(r["s"]), []).append((t, r.get("ev") or ""))
    if cur:
        legs.append(cur)
    return legs


def rate(leg, event, lo, hi):
    """Events per 1,000 decisions within the fraction [lo, hi) of each stream's steps, pooled over streams."""
    n = k = 0
    for rows in leg.values():
        a, b = int(len(rows) * lo), int(len(rows) * hi)
        part = rows[a:b]
        n += len(part)
        k += sum(1 for _, e in part if e == event)
    return 1000.0 * k / n if n else None


def job_measures(dump):
    try:
        legs = legs_from_dump(dump)
    except (OSError, ValueError):
        return None
    if len(legs) < 4:
        return None
    q1 = rate(legs[0], "died", 0.0, 0.25)
    return {"deaths": rate(legs[0], "died", 2 / 3, 1.0),
            "oneshot": None if q1 is None else rate(legs[0], "died", 0.25, 0.5) - q1,
            "pickups": rate(legs[1], "pickup", 2 / 3, 1.0),
            "savings": None if q1 is None else rate(legs[3], "died", 0.0, 0.25) - q1}


def report(wave):
    per_arm, invalid, acted, secs = {}, {}, {}, {}
    for arm, by_seed in _load(wave).items():
        for s, r in by_seed.items():
            legs = [x for x in r.get("legs", []) if "game" in x]
            m = job_measures(os.path.join(wave, arm, f"tour_s{s}", "appraisal.jsonl"))
            if m is None or len(legs) < 4 or any(x.get("trained") is False for x in legs):
                invalid.setdefault(arm, []).append(s)
                continue
            per_arm.setdefault(arm, {})[s] = m
            secs.setdefault(arm, {})[s] = statistics.mean(float(x.get("seconds", 0)) for x in legs)
            if arm == "fast":
                acted[s] = [((x.get("fast_learner") or {}).get("acted", 0) / max(1.0, (x.get("fast_learner") or {}).get("decisions", 1)))
                            for x in legs]
    rep = {"measures": per_arm, "invalid": invalid,
           "verdicts": score(per_arm, "slow", "slow_aa", MEASURES, LOWER, len(MEASURES)),
           "acted_share_by_leg": acted}
    static = [v[2] for v in acted.values() if len(v) > 2]
    rep["P-FL-5"] = (all(x < 0.05 for x in static) if static else None)
    ratio = [secs["fast"][s] / secs["slow"][s] for s in secs.get("fast", {}) if s in secs.get("slow", {}) and secs["slow"][s] > 0]
    rep["cost_ratio_median"] = statistics.median(ratio) if ratio else None
    rep["P-FL-6"] = (rep["cost_ratio_median"] <= 1.15) if ratio else None
    v = rep["verdicts"]["arms"].get("fast", {})
    for code, m in (("P-FL-1", "deaths"), ("P-FL-2", "oneshot"), ("P-FL-3", "pickups"), ("P-FL-4", "savings")):
        rep[code] = v.get(m, {}).get("claim")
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
    json.dump(rep, open(os.path.join(a.out, "fast_learner.json"), "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("P-FL-1", "P-FL-2", "P-FL-3", "P-FL-4", "P-FL-5", "P-FL-6", "invalid", "cost_ratio_median")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
