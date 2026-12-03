#!/usr/bin/env python3
"""GOV-032 FT-1/FT-2 / ASS-036 Amendment 5: the fast learner's fixes, scored as written. Reads the `fastfix` wave of
tools/portability_wave.py (arms slow, slow_aa, fast, fast_trust, fast_key, fast_both, fast_random; tour hazard, gift, static,
hazard; seeds 11-20). Legs come from each job's appraisal dump, as in tools/fast_learner_report.py.

Per seed:
  deaths         leg 0, deaths per 1,000 decisions in the last third                      lower = better
  return         leg 3, deaths per 1,000 in the 1st quarter (the second hazard visit)      lower = better
  static_share   leg 2, the fast learner's acted share (its own counters)
  hazard_share   leg 0, the fast learner's acted share
  familiar       leg 3, the share of decisions with an estimate (the memory found something like this)
  split          leg 0, deaths per 1,000 decisions the fast learner chose and per 1,000 the slow policy chose (descriptive)

Predictions (each claim-rule comparison: kofn_verdict, floor_rule "t", A/A SD of the same measure from slow against slow_aa,
family = the 5 registered comparisons):
  P-FL-1r  fast below slow on deaths (FL-1's one pass, replicated on fresh seeds)                  claim rule
  P-FR-1   fast below fast_random on deaths (the pass comes from the values, not the override)      claim rule
  P-FT-1   fast_trust: static share below 0.05 in at least 8 of 10 seeds
  P-FT-2   fast_trust: median hazard share at least 0.05 (it still acts where actions matter)
  P-FT-3   fast_trust below slow on deaths                                                         claim rule
  P-FK-1   fast_key: familiar above fast's in at least 8 of 10 seeds with a positive mean (no A/A: the slow arms have no
           fast learner, so this is a sign rule, stated as such)
  P-FK-2   fast_key below fast on return                                                           claim rule
  P-FB-1   fast_both: P-FT-1's rule AND below slow on deaths                                       claim rule
  P-FT-6   cost: fast_key and fast_both at most 1.3 x fast's seconds per leg, median
A job with an untrained leg or fewer than four legs is INVALID; a fast arm's job without its static-leg counters too.

    python3 tools/fast_fix_report.py --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_learner_report import legs_from_dump, rate  # noqa: E402
from lifelong_fixes_report import _load, kofn_verdict  # noqa: E402

FAMILY = 5
MEASURES = ("deaths", "return")


def _share(leg, num, den="decisions"):
    fl = (leg or {}).get("fast_learner") or {}
    d = float(fl.get(den, 0) or 0)
    return float(fl.get(num, 0) or 0) / d if d > 0 else None


def job(dump, legs):
    try:
        dl = legs_from_dump(dump)
    except (OSError, ValueError):
        return None
    if len(dl) < 4 or len(legs) < 4 or any(x.get("trained") is False for x in legs):
        return None
    m = {"deaths": rate(dl[0], "died", 2 / 3, 1.0), "return": rate(dl[3], "died", 0.0, 0.25),
         "seconds": statistics.mean(float(x.get("seconds", 0) or 0) for x in legs[:4])}
    if (legs[0].get("fast_learner") or None) is not None:
        f0 = legs[0]["fast_learner"]
        acted = float(f0.get("acted", 0) or 0)
        slow = float(f0.get("decisions", 0) or 0) - acted
        m.update({"static_share": _share(legs[2], "acted"), "hazard_share": _share(legs[0], "acted"),
                  "familiar": _share(legs[3], "estimates"),
                  "split_fast": 1000.0 * float(f0.get("deaths_acted", 0) or 0) / acted if acted > 0 else None,
                  "split_slow": 1000.0 * float(f0.get("deaths_slow", 0) or 0) / slow if slow > 0 else None,
                  "rekey_cos_leg3": (legs[3].get("fast_learner") or {}).get("rekey_cos"),
                  "trust_margin_static": (legs[2].get("fast_learner") or {}).get("trust_margin")})
    return m


def aa(per_arm, m):
    seeds = sorted(set(per_arm.get("slow", {})) & set(per_arm.get("slow_aa", {})))
    d = [per_arm["slow"][s][m] - per_arm["slow_aa"][s][m] for s in seeds
         if per_arm["slow"][s].get(m) is not None and per_arm["slow_aa"][s].get(m) is not None]
    return (statistics.stdev(d) if len(d) >= 2 else None), len(d)


def lower_than(per_arm, arm, ctrl, m):
    """`arm` below `ctrl` on measure m (lower = better), paired by seed, under the claim rule with the slow A/A SD."""
    sd, n = aa(per_arm, m)
    diffs = [per_arm[ctrl][s][m] - per_arm[arm][s][m] for s in sorted(per_arm.get(arm, {}))
             if s in per_arm.get(ctrl, {}) and per_arm[arm][s].get(m) is not None and per_arm[ctrl][s].get(m) is not None]
    v = (kofn_verdict(diffs, sd, family=FAMILY, floor_rule="t", aa_df=max(1, n - 1)) if sd else {"claim": False, "reason": "no A/A SD"})
    v["diffs"] = diffs
    return v


def sign_rule(xs, k=0.8):
    xs = [x for x in xs if x is not None]
    return bool(xs) and sum(x > 0 for x in xs) >= k * len(xs) and statistics.mean(xs) > 0


def report(wave):
    per_arm, invalid = {}, {}
    for arm, by_seed in _load(wave).items():
        for s, r in by_seed.items():
            legs = [x for x in r.get("legs", []) if "game" in x]
            m = job(os.path.join(wave, arm, f"tour_s{s}", "appraisal.jsonl"), legs)
            if m is None or (arm.startswith("fast") and m.get("static_share") is None):
                invalid.setdefault(arm, []).append(s)
                continue
            per_arm.setdefault(arm, {})[s] = m
    rep = {"measures": per_arm, "invalid": invalid, "family": FAMILY,
           "aa": {m: dict(zip(("sd", "n"), aa(per_arm, m))) for m in MEASURES}}
    v = {"P-FL-1r": lower_than(per_arm, "fast", "slow", "deaths"),
         "P-FR-1": lower_than(per_arm, "fast", "fast_random", "deaths"),
         "P-FT-3": lower_than(per_arm, "fast_trust", "slow", "deaths"),
         "P-FK-2": lower_than(per_arm, "fast_key", "fast", "return"),
         "P-FB-1 deaths": lower_than(per_arm, "fast_both", "slow", "deaths")}
    rep["verdicts"] = v

    def shares(arm, key):
        return [x.get(key) for x in per_arm.get(arm, {}).values() if x.get(key) is not None]

    def static_ok(arm):
        st = shares(arm, "static_share")
        return bool(st) and sum(x < 0.05 for x in st) >= 0.8 * len(st)

    def cost(arm):
        r = [per_arm[arm][s]["seconds"] / per_arm["fast"][s]["seconds"] for s in per_arm.get(arm, {})
             if s in per_arm.get("fast", {}) and per_arm["fast"][s]["seconds"] > 0]
        return statistics.median(r) if r else None
    hz = shares("fast_trust", "hazard_share")
    fam = [per_arm["fast_key"][s]["familiar"] - per_arm["fast"][s]["familiar"] for s in per_arm.get("fast_key", {})
           if s in per_arm.get("fast", {}) and per_arm["fast_key"][s].get("familiar") is not None
           and per_arm["fast"][s].get("familiar") is not None]
    rep["static_share"] = {a: shares(a, "static_share") for a in per_arm if a.startswith("fast")}
    rep["hazard_share"] = {a: shares(a, "hazard_share") for a in per_arm if a.startswith("fast")}
    rep["familiar_diff_key_vs_fast"] = fam
    rep["split_leg0"] = {a: {"fast_chose": shares(a, "split_fast"), "slow_chose": shares(a, "split_slow")}
                         for a in per_arm if a.startswith("fast")}
    rep["cost_vs_fast"] = {a: cost(a) for a in ("fast_trust", "fast_key", "fast_both", "fast_random") if a in per_arm}
    rep["P-FL-1r"] = v["P-FL-1r"].get("claim")
    rep["P-FR-1"] = v["P-FR-1"].get("claim")
    rep["P-FT-1"] = static_ok("fast_trust") if "fast_trust" in per_arm else None
    rep["P-FT-2"] = (statistics.median(hz) >= 0.05) if hz else None
    rep["P-FT-3"] = v["P-FT-3"].get("claim")
    rep["P-FK-1"] = sign_rule(fam) if fam else None
    rep["P-FK-2"] = v["P-FK-2"].get("claim")
    rep["P-FB-1"] = (static_ok("fast_both") and bool(v["P-FB-1 deaths"].get("claim"))) if "fast_both" in per_arm else None
    ck, cb = rep["cost_vs_fast"].get("fast_key"), rep["cost_vs_fast"].get("fast_both")
    rep["P-FT-6"] = (ck <= 1.3 and cb <= 1.3) if (ck is not None and cb is not None) else None
    return rep


KEYS = ("P-FL-1r", "P-FR-1", "P-FT-1", "P-FT-2", "P-FT-3", "P-FK-1", "P-FK-2", "P-FB-1", "P-FT-6", "invalid", "cost_vs_fast")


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
    json.dump(rep, open(os.path.join(a.out, "fast_fix.json"), "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in KEYS}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
