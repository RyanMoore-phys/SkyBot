#!/usr/bin/env python3
"""IMP-49 report (owner 2026-11-21: "add TA-GRPO to RES-015 as a proposal ... schedule the right tests"; RES-015 IMP-49,
GOV-021 section 19, ASS-027 Amendment 5). Reads the `tagrpo` wave of tools/portability_wave.py: the hazard world with pain and
fear paid (GOV-031 fix 6, the reward PPO was shown to climb there), four arms on fresh seeds 21-30:

  ppo           the actor's advantage from the critic (GAE), today
  ppo_aa        the same, at seed + 1000 (the A/A twin: the noise floor)
  tagrpo        policy.advantage.source segment_group: no critic in the actor's update (the critic still trains)
  tagrpo_null   tagrpo with its segment advantages shuffled over the whole rollout, shuffle_scope all (diagnostic arm, ADR-011 clause 3): the falsifier

Measures per seed, from the appraisal dump's truth (as tools/lifelong_fixes_report.py `emotion`): deaths per 1,000 decisions in
the LAST third of the leg (lower = better) and decisions per death (higher = better). Claim rule: tools/power_plan.py
kofn_verdict, floor_rule "t", A/A SD from ppo - ppo_aa, family = 2 comparisons x 2 measures = 4.

Pre-registered (ASS-027 Amendment 5):
  P-TG-1 mechanism: every tagrpo and tagrpo_null job scores segments (segments_scored > 0) on at least half of its rows
         (rows_valid / rows >= 0.5; a row is valid only in a group with spread); no update fell back to the critic
         (fallback == 0); the null shuffled at every update that ran (shuffled == updates - skipped) and tagrpo never did;
         pain is paid in every arm. A job that fails this is INVALID, never scored.
  P-TG-2 tagrpo dies less than tagrpo_null (the falsifier: without it, a tagrpo "gain" is not from its advantages).
  P-TG-3 tagrpo dies less than ppo (the critic-free advantage beats the critic's). Expected: NOT met (no claim).
  P-TG-4 descriptive: the mean deaths difference tagrpo - ppo lies within one A/A SD (no worse without the critic).
Machines (OPS-012): the wave runs on the Slurm cluster, one Slurm job per seed, so a seed's four arms share a machine; each job
folder carries host.json. A seed whose jobs ran on DIFFERENT machines is INVALID in every arm (a machine effect inside a pair);
the machine of every seed is reported.

    python3 tools/ta_grpo_report.py --wave DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lifelong_fixes_report import _load, emotion_measures, pain_was_paid  # noqa: E402
from power_plan import kofn_verdict  # noqa: E402

MEASURES = ("deaths", "life")
LOWER = {"deaths": True, "life": False}
TA_ARMS = ("tagrpo", "tagrpo_null")
COMPARISONS = (("tagrpo", "tagrpo_null", "P-TG-2"), ("tagrpo", "ppo", "P-TG-3"))
FAMILY = len(COMPARISONS) * len(MEASURES)


def ta_effect(r, arm="tagrpo"):
    """(valid, readout): segments were scored, and at least half the rows carried a group advantage, summed over the legs."""
    legs = [x for x in r.get("legs", []) if "game" in x]
    st = [x.get("ta_grpo") or {} for x in legs]
    rows = sum(s.get("rows", 0) for s in st)
    valid = sum(s.get("rows_valid", 0) for s in st)
    scored = sum(s.get("segments_scored", 0) for s in st)
    segs = sum(s.get("segments", 0) for s in st)
    gn = sum(s.get("group_n_sum", 0.0) for s in st) / max(1, scored + sum(s.get("segments_flat", 0) for s in st))
    upd = sum(s.get("updates", 0) for s in st)
    shuf = sum(s.get("shuffled", 0) for s in st)
    fb = sum(s.get("fallback", 0) for s in st)
    skip = sum(s.get("skipped", 0) for s in st)
    out = {"rows": rows, "rows_valid_frac": valid / rows if rows else 0.0, "segments": segs, "segments_scored": scored,
           "group_n_mean": gn, "updates": upd, "shuffled": shuf, "fallback": fb, "skipped": skip}
    shuffled_ok = (shuf == upd - skip and upd - skip > 0) if arm == "tagrpo_null" else shuf == 0
    return (scored > 0 and rows > 0 and valid / rows >= 0.5 and shuffled_ok and fb == 0), out


def compare(per_arm, a, b, aa_sd, aa_n):
    res = {}
    for m in MEASURES:
        seeds = sorted(set(per_arm.get(a, {})) & set(per_arm.get(b, {})))
        diffs = [(per_arm[b][s][m] - per_arm[a][s][m]) if LOWER[m] else (per_arm[a][s][m] - per_arm[b][s][m]) for s in seeds]
        v = (kofn_verdict(diffs, aa_sd[m], family=FAMILY, floor_rule="t", aa_df=max(1, aa_n[m] - 1))
             if aa_sd.get(m) else {"claim": False, "reason": "no A/A SD"})
        v["diffs"] = diffs
        res[m] = v
    return res


def hosts(wave):
    """{pairing seed: set of machines} from each job's host.json (none = a single-host run, e.g. the campaign on `main`)."""
    out = {}
    for arm in (os.listdir(wave) if os.path.isdir(wave) else []):
        ad = os.path.join(wave, arm)
        for job in (os.listdir(ad) if os.path.isdir(ad) else []):
            try:
                h = json.load(open(os.path.join(ad, job, "host.json"))).get("host")
                s = int(job.rsplit("_s", 1)[1])
            except (OSError, ValueError, IndexError):
                continue
            out.setdefault(s - 1000 if arm.endswith("_aa") and s > 1000 else s, set()).add(h)
    return out


def build(wave):
    per_arm, invalid, mech = {}, {}, {}
    hs = hosts(wave)
    mixed = {s for s, h in hs.items() if len(h) > 1}
    for arm, by_seed in _load(wave).items():
        for s, r in by_seed.items():
            if s in mixed:
                invalid.setdefault(arm, []).append(s)
                continue
            m = emotion_measures(os.path.join(wave, arm, f"hazard_s{s}", "appraisal.jsonl"))
            legs = [x for x in r.get("legs", []) if "game" in x]
            paid = any(pain_was_paid(x.get("life_value")) for x in legs)
            ok, ro = ta_effect(r, arm)
            if arm in TA_ARMS:
                mech.setdefault(arm, {})[s] = ro
            elif any(x.get("ta_grpo") for x in legs):     # a control that ran the segment advantage is not a control
                ok = False
            else:
                ok = True
            if m is None or not paid or not ok:
                invalid.setdefault(arm, []).append(s)
                continue
            per_arm.setdefault(arm, {})[s] = m
    aa_sd, aa_n, aa = {}, {}, {}
    for m in MEASURES:
        seeds = sorted(set(per_arm.get("ppo", {})) & set(per_arm.get("ppo_aa", {})))
        d = [per_arm["ppo"][s][m] - per_arm["ppo_aa"][s][m] for s in seeds]
        aa_sd[m] = statistics.stdev(d) if len(d) >= 2 else None
        aa_n[m] = len(d)
        aa[m] = {"n": len(d), "sd": aa_sd[m]}
    verdicts = {pid: {"arm": a, "against": b, **compare(per_arm, a, b, aa_sd, aa_n)} for a, b, pid in COMPARISONS}
    p1 = all(arm in per_arm for arm in ("ppo", "ppo_aa", "tagrpo", "tagrpo_null")) and not any(invalid.get(a) for a in TA_ARMS)
    seeds = sorted(set(per_arm.get("tagrpo", {})) & set(per_arm.get("ppo", {})))
    md = statistics.mean([per_arm["tagrpo"][s]["deaths"] - per_arm["ppo"][s]["deaths"] for s in seeds]) if seeds else None
    p4 = (md is not None and aa_sd.get("deaths") is not None and abs(md) <= aa_sd["deaths"])
    preds = {"P-TG-1": p1, "P-TG-2": bool(verdicts["P-TG-2"]["deaths"].get("claim")),
             "P-TG-3": bool(verdicts["P-TG-3"]["deaths"].get("claim")), "P-TG-4": p4}
    return {"hosts": {s: sorted(h) for s, h in hs.items()}, "mixed_seeds": sorted(mixed),
            "measures": per_arm, "invalid": invalid, "mechanism": mech, "aa": aa, "family": FAMILY, "verdicts": verdicts,
            "tagrpo_minus_ppo_deaths_mean": md, "predictions": preds}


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
    json.dump(rep, open(os.path.join(a.out, "tagrpo.json"), "w"), indent=1, default=str)
    print(json.dumps({"invalid": rep["invalid"], "predictions": rep["predictions"], "aa": rep["aa"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
