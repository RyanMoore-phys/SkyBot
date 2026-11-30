#!/usr/bin/env python3
"""GOV-031 report (owner 2026-11-16: "build fixes 1-6 and queue them"; ASS-035). Reads the `lifelong` and `emotion` waves of
tools/portability_wave.py and scores each arm against its control under the claim rule (tools/power_plan.py kofn_verdict,
floor_rule "t", alpha split over the registered comparisons), with the A/A twin giving the noise.

lifelong (gym tour, then its first two games again), per seed, lower error = better, all as log ratios (scale-free):
  learn     mean log end error of the games met for the first time after the first (how well a new game is learned: plasticity)
  retain    mean log (error on each earlier game after the LAST leg / its error when it was learned) (forgetting)
  return    mean log (error on a revisited game when SkyBot comes back / when it left it)       (fix 4, part 1)
  savings   mean log (error at the END of a revisit / at the end of the first visit): below 0 = better than the first time,
            after the same practice (fix 4, part 2: relearning is faster than learning)
  An arm with an untrained leg (an unchanged curve) is INVALID, never scored (ASS-029 Result 5).
  Effect checks: every arm's switch must show its own counter (recon_balance calls, look-strata windows, teacher updates,
  a context module); an arm whose counter is missing is INVALID.

emotion (hazard world, from the appraisal dump's truth), per seed:
  deaths    deaths per 1,000 decisions in the LAST third of the leg (lower = better)
  life      decisions per death in the last third, pooled: decisions / (deaths + one per stream) (higher = better; the +1
            per stream keeps a stream that never died finite; ASS-035 5a item 7)
  Effect check: the pain arm's life value PAID (pain_sum, the pain actually paid, is not 0 in a leg's life-value summary;
  2026-11-18: this read `pain_paid`, a key LifeValue.summary() never returns, so every pain arm was invalid; ASS-013 s. 38).

    python3 tools/lifelong_fixes_report.py lifelong --wave DIR --out DIR
    python3 tools/lifelong_fixes_report.py emotion  --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from power_plan import kofn_verdict  # noqa: E402

FIXES = {"fix1_balance": "recon_balance", "fix2_look": "look_strata", "fix3_teacher": "slow_teacher", "fix5_context": "context"}


def _lg(x):
    return math.log(max(float(x), 1e-12))


def _load(wave):
    out = {}
    for p in glob.glob(os.path.join(wave, "*", "*", "result.json")):
        arm, job = p.split(os.sep)[-3], p.split(os.sep)[-2]
        try:
            r = json.load(open(p))
        except (OSError, ValueError):
            continue
        out.setdefault(arm, {})[int(job.rsplit("_s", 1)[1])] = r
    return out


def lifelong_measures(r):
    legs = [x for x in r.get("legs", []) if "game" in x]
    if not legs or any(x.get("trained") is False for x in legs):
        return None
    first, seen = {}, []
    for i, x in enumerate(legs):
        if x["game"] not in first:
            first[x["game"]] = i
            seen.append(x["game"])
    learn = [_lg(legs[first[g]]["curve"][-1]) for g in seen[1:]]
    last = legs[-1].get("matrix") or {}
    retain = [_lg(last[g]) - _lg(legs[first[g]]["curve"][-1]) for g in seen if g in last and first[g] < len(legs) - 1]
    ret, sav = [], []
    for i, x in enumerate(legs):
        if first[x["game"]] != i:
            f = legs[first[x["game"]]]["curve"]
            ret.append(_lg(x["curve"][0]) - _lg(f[-1]))
            sav.append(_lg(x["curve"][-1]) - _lg(f[-1]))
    mean = lambda v: (sum(v) / len(v)) if v else None  # noqa: E731
    return {"learn": mean(learn), "retain": mean(retain), "return": mean(ret), "savings": mean(sav)}


def _effect(arm, r):
    if arm == "all":
        return all(_effect(a, r) for a in FIXES)
    key = FIXES.get(arm)
    legs = [x for x in r.get("legs", []) if "game" in x]
    if key is None:
        return True
    if key == "context":
        return bool(legs) and all(x.get("context") for x in legs)
    if key == "look_strata":
        return any((x.get("look_strata") or {}).get("windows", 0) > 0 for x in legs)
    if key == "slow_teacher":
        return any((x.get("slow_teacher") or {}).get("updates", 0) > 0 for x in legs)
    return any((x.get(key) or {}).get("calls", 0) > 0 for x in legs)


def score(per_arm, control, twin, measures, better_lower, family):
    seeds = sorted(set(per_arm.get(control, {})) & set(per_arm.get(twin, {})))
    out = {"aa": {}, "arms": {}}
    aa_sd, aa_n = {}, {}
    for m in measures:
        d = [per_arm[control][s][m] - per_arm[twin][s][m] for s in seeds
             if per_arm[control][s].get(m) is not None and per_arm[twin][s].get(m) is not None]
        aa_sd[m] = statistics.stdev(d) if len(d) >= 2 else None
        aa_n[m] = len(d)
        out["aa"][m] = {"n": len(d), "sd": aa_sd[m]}
    for arm, vals in per_arm.items():
        if arm in (control, twin):
            continue
        res = {}
        for m in measures:
            pairs = [(per_arm[control][s][m], vals[s][m]) for s in sorted(vals) if s in per_arm.get(control, {})
                     and vals[s].get(m) is not None and per_arm[control][s].get(m) is not None]
            diffs = [(c - x) if better_lower[m] else (x - c) for c, x in pairs]           # positive = better
            v = (kofn_verdict(diffs, aa_sd[m], family=family, floor_rule="t", aa_df=max(1, aa_n[m] - 1))
                 if aa_sd[m] else {"claim": False, "reason": "no A/A SD"})
            v["diffs"] = diffs
            res[m] = v
        out["arms"][arm] = res
    return out


def cmd_lifelong(a):
    per_arm, invalid = {}, {}
    for arm, by_seed in _load(a.wave).items():
        for s, r in by_seed.items():
            m = lifelong_measures(r)
            if m is None or not _effect(arm, r):
                invalid.setdefault(arm, []).append(s)
                continue
            per_arm.setdefault(arm, {})[s] = m
    ms = ("learn", "retain", "return", "savings")
    fam = max(1, len(per_arm) - 2) * len(ms)
    return {"measures": per_arm, "invalid": invalid, "family": fam,
            "verdicts": score(per_arm, "control", "control_aa", ms, {m: True for m in ms}, fam)}


def emotion_measures(dump):
    ts = {}
    try:
        with open(dump) as fh:
            for ln in fh:
                r = json.loads(ln)
                ts.setdefault(int(r["s"]), []).append((int(r["t"]), r.get("ev") == "died"))
    except (OSError, ValueError):
        return None
    d_last = n_last = 0
    for v in ts.values():
        v.sort()
        cut = v[len(v) * 2 // 3][0] if v else 0
        last = [x for x in v if x[0] >= cut]
        n_last += len(last)
        d_last += sum(1 for _, d in last if d)
    if not n_last:
        return None
    return {"deaths": 1000.0 * d_last / n_last, "life": n_last / (d_last + len(ts))}


def pain_was_paid(lv) -> bool:
    """The leg's LifeValue.summary() shows pain PAID over the whole leg: `pain_total` (never reset by a report) is not 0.
    ASS-035 Result 1 (2026-11-19): `pain_sum` is only the window since the last report, empty when a report fired just before
    the leg ended, so it is read only from results written before `pain_total` existed."""
    try:
        lv = lv or {}
        v = lv.get("pain_total", lv.get("pain_sum", 0.0))
        return abs(float(v or 0.0)) > 0.0
    except (TypeError, ValueError):
        return False


def cmd_emotion(a):
    per_arm, invalid = {}, {}
    for arm, by_seed in _load(a.wave).items():
        for s, r in by_seed.items():
            m = emotion_measures(os.path.join(a.wave, arm, f"hazard_s{s}", "appraisal.jsonl"))
            paid = any(pain_was_paid(x.get("life_value")) for x in r.get("legs", []) if "game" in x)
            if m is None or (arm == "pain_fear" and not paid):
                invalid.setdefault(arm, []).append(s)
                continue
            per_arm.setdefault(arm, {})[s] = m
    ms = ("deaths", "life")
    return {"measures": per_arm, "invalid": invalid, "family": len(ms),
            "verdicts": score(per_arm, "measured", "measured_aa", ms, {"deaths": True, "life": False}, len(ms))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("lifelong", "emotion"))
    ap.add_argument("--wave", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not os.path.isdir(a.wave):
        print(f"REPORT FAIL: no wave at {a.wave}")
        return 1
    rep = cmd_lifelong(a) if a.cmd == "lifelong" else cmd_emotion(a)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, f"{a.cmd}.json"), "w"), indent=1, default=str)
    print(json.dumps({"invalid": rep["invalid"], "claims": {arm: {m: v.get("claim") for m, v in r.items()}
                                                           for arm, r in rep["verdicts"]["arms"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
