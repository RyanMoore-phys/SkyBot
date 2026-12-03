"""Reads and scores the GOV-025 step 2 wave (MEM-1, the new-data share; `portability_wave.py newshare`) from result.json files only.

    PYTHONPATH=. python tools/newshare_report.py WAVE_DIR --out FILE      (writes FILE.json and FILE.md; exit 1 if empty)

Layout: WAVE_DIR/<held>_std/ns_s<seed>/result.json with the arms of tools/brain_portability.py NEWSHARE_ARMS: toured_full (the
control: old replay kept, no share), toured_full_aa (its A/A twin), toured_nds25_w256, toured_nds50_w256, toured_nds50_w512 (the
share at 25 % / 50 % of every world-model batch from the newest 256 / 512 rows per stream) and toured_noreplay (the reference:
how fast the new game CAN be learned here, and how much the old games are forgotten with no rehearsal at all).

The measure is the log of the held-out game's reconstruction error at the end of its leg (lower is better). The A/A floor is
the SD over seeds of log(toured_full_aa / toured_full). Claims use the owner's rule (ASS-007 Amendment 9,
`power_plan.kofn_verdict`): at least 80 % of seeds beyond a calibrated floor and a positive mean, alpha 0.05 over the FAMILY
of rule-scored predictions (P-NS-1 and P-NS-2). The predictions are those written in GOV-025 section 11 before the wave ran;
each is scored exactly as written there.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import power_plan as PP  # noqa: E402

ARMS = ("toured_full", "toured_full_aa", "toured_nds25_w256", "toured_nds50_w256", "toured_nds50_w512", "toured_noreplay")
RULE_FAMILY = 2            # P-NS-1 and P-NS-2 are scored by the claim rule
BAND = math.log(1.5)


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*", "ns_s*", "result.json"))):
        variant = os.path.basename(os.path.dirname(os.path.dirname(f)))
        seed = int(re.search(r"ns_s(\d+)", f).group(1))
        try:
            r = json.load(open(f))
        except ValueError:
            continue
        if all(isinstance(r.get(a), dict) and r[a].get("curve") for a in ARMS):
            out.setdefault(variant, {})[seed] = r
    return out


def end(r, arm):
    return float(r[arm]["curve"][-1])


def logratio(rs, a, b):
    """Per seed: log(end of a / end of b). Positive = b ends lower (b better)."""
    return {s: math.log(end(r, a) / end(r, b)) for s, r in sorted(rs.items()) if end(r, a) > 0 and end(r, b) > 0}


def aa_sd(rs):
    d = list(logratio(rs, "toured_full_aa", "toured_full").values())
    return statistics.stdev(d) if len(d) >= 2 else None


def old_mean(r, arm):
    v = [x for x in (r[arm].get("old_end_over_learned") or {}).values() if x is not None]
    return statistics.mean(v) if v else None


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def _mix(r, arm, *keys):
    x = r[arm].get("replay_mix") or {}
    for k in keys:
        x = x.get(k) if isinstance(x, dict) else None
    return x


def variant_summary(rs):
    arms = {}
    for a in ARMS:
        drawn = [_mix(r, a, "new_data_share", "drawn") for r in rs.values()]
        asked = [_mix(r, a, "new_data_share", "asked") for r in rs.values()]
        arms[a] = {"end": {s: end(r, a) for s, r in rs.items()},
                   "end_median": med([end(r, a) for r in rs.values()]),
                   "new_share_median": med([_mix(r, a, "new_share") for r in rs.values()]),
                   "new_usable_share_median": med([_mix(r, a, "usable", "new_usable_share") for r in rs.values()]),
                   "new_usable_median": med([_mix(r, a, "usable", "new_usable") for r in rs.values()]),
                   "mem1_drawn_over_asked_median": med([(d / k) if (d is not None and k) else None for d, k in zip(drawn, asked)]),
                   "old_end_over_learned_median": med([old_mean(r, a) for r in rs.values()]),
                   "open_loop_rel_k4_held_median": med([(((r[a].get("matrix_ol") or {}).get(r["held"]) or {}).get("k4") or {}).get("rel")
                                                        for r in rs.values()]),
                   "wm_frames_trained_median": med([r[a].get("wm_frames_trained") for r in rs.values()])}
    return {"seeds": sorted(rs), "aa_sd_log": aa_sd(rs), "arms": arms}


def score(data):
    out = {}
    cw, fl = data.get("cliffwalking_std", {}), data.get("frozenlake_std", {})

    def rule(rs, a, b):
        sd = aa_sd(rs)
        if not rs or sd is None or sd <= 0:
            return {"claim": False, "reason": "not scorable (fewer than 2 seeds or a zero A/A SD)"}
        d = logratio(rs, a, b)
        v = PP.kofn_verdict(list(d.values()), sd, alpha=0.05, family=RULE_FAMILY)
        v["diffs"] = d
        return v

    out["P-NS-1"] = dict(rule(cw, "toured_full", "toured_nds50_w256"),
                        statement="cliffwalking: a 50 % share over the newest 256 rows ends below the control (claim rule)")
    out["P-NS-2"] = dict(rule(cw, "toured_full", "toured_nds25_w256"),
                        statement="cliffwalking: a 25 % share over the newest 256 rows ends below the control (claim rule)")
    gain = logratio(cw, "toured_full", "toured_nds50_w256")
    gap = logratio(cw, "toured_full", "toured_noreplay")
    frac = {s: (gain[s] / gap[s]) if gap.get(s) and gap[s] > 0 else None for s in gain}
    mf = med(list(frac.values()))
    out["P-NS-3"] = {"statement": "cliffwalking: the 50 % / 256 share closes at least half of the log gap between the control and "
                                  "toured_noreplay (median over seeds)", "fraction_closed": frac, "median": mf,
                     "met": mf is not None and mf >= 0.5}
    pr = {s: (old_mean(r, "toured_nds50_w256"), old_mean(r, "toured_noreplay"), old_mean(r, "toured_full")) for s, r in cw.items()}
    ok = [s for s, (n, z, c) in pr.items() if None not in (n, z, c) and n < z and n <= 1.5 * c]
    out["P-NS-4"] = {"statement": "cliffwalking: the old games' mean end / learned with the 50 % / 256 share is below toured_noreplay's AND "
                                  "at most 1.5 x the control's, in >= 80 % of seeds (the share keeps the rehearsal)",
                     "per_seed_share_noreplay_control": pr, "seeds_ok": len(ok),
                     "met": bool(pr) and len(ok) >= math.ceil(0.8 * len(pr))}
    eq = logratio(fl, "toured_full", "toured_nds50_w256")
    band = max(aa_sd(fl) or 0.0, BAND)
    n_in = sum(1 for x in eq.values() if abs(x) < band)
    us = med([_mix(r, "toured_full", "usable", "new_usable_share") for r in fl.values()])
    da = med([(_mix(r, "toured_nds50_w256", "new_data_share", "drawn") or 0) / _mix(r, "toured_nds50_w256", "new_data_share", "asked")
              for r in fl.values() if _mix(r, "toured_nds50_w256", "new_data_share", "asked")])
    out["P-NS-5"] = {"statement": "frozenlake (the falsifier of the usable-window reading): the 50 % / 256 share does NOT change the end "
                                  "error beyond max(A/A SD, log 1.5) in >= 80 % of seeds, the new game's usable windows are < 5 % of all "
                                  "usable windows, and the share draws less than half of what it asks for",
                     "diffs": eq, "band": band, "within": n_in, "new_usable_share_median": us, "drawn_over_asked_median": da,
                     "met": bool(eq) and n_in >= math.ceil(0.8 * len(eq)) and us is not None and us < 0.05
                     and da is not None and da < 0.5}
    ns_c = med([_mix(r, "toured_full", "new_share") for r in cw.values()])
    ns_50 = med([_mix(r, "toured_nds50_w256", "new_share") for r in cw.values()])
    out["P-NS-6"] = {"statement": "cliffwalking (the instrument; amended before the run, GOV-025 section 11): the batch's new-data share "
                                  "with the 50 % / 256 share is >= 0.25 AND at least 0.10 above the control's",
                     "control": ns_c, "nds50_w256": ns_50,
                     "met": ns_c is not None and ns_50 is not None and ns_50 >= 0.25 and ns_50 - ns_c >= 0.10}
    g256 = med(list(logratio(cw, "toured_full", "toured_nds50_w256").values()))
    g512 = med(list(logratio(cw, "toured_full", "toured_nds50_w512").values()))
    out["P-NS-7"] = {"statement": "cliffwalking: a 512-row window helps less than a 256-row window (median log gain; low confidence)",
                     "w256": g256, "w512": g512, "met": g256 is not None and g512 is not None and g512 < g256}
    out["MEM1_candidate"] = {"statement": "MEM-1 becomes a candidate for a live A/B (the owner's decision) when P-NS-1 makes a claim AND "
                                          "P-NS-4 is met", "met": bool(out["P-NS-1"].get("claim") and out["P-NS-4"]["met"])}
    return out


def md(rep):
    L = ["# GOV-025 step 2: MEM-1, the new-data share", "", f"Generated {rep['generated_utc']} from result.json files only.", ""]
    for var, v in rep["variants"].items():
        L += [f"## {var} (seeds {v['seeds']}; A/A SD of log end error {v['aa_sd_log']})", "",
              "| arm | end error (median) | batch new-data share | new usable windows (share of all) | MEM-1 drawn / asked | "
              "old games end/learned | open-loop k4 rel (held) | frames trained |",
              "|---|---|---|---|---|---|---|---|"]
        for a, x in v["arms"].items():
            L.append(f"| {a} | {x['end_median']} | {x['new_share_median']} | {x['new_usable_median']} ({x['new_usable_share_median']}) | "
                     f"{x['mem1_drawn_over_asked_median']} | {x['old_end_over_learned_median']} | {x['open_loop_rel_k4_held_median']} | "
                     f"{x['wm_frames_trained_median']} |")
        L.append("")
    L += ["## Predictions (GOV-025 section 11), scored as written", ""]
    for k, p in rep["scores"].items():
        verdict = p.get("claim", p.get("met"))
        detail = json.dumps({kk: vv for kk, vv in p.items() if kk != "statement"}, default=str)[:400]
        L.append(f"- **{k}: {'MET' if verdict else 'NOT met'}.** {p.get('statement', '')} `{detail}`")
    return "\n".join(L) + "\n"


def main(argv=None):
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("wave")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    data = load(a.wave)
    rep = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "variants": {k: variant_summary(v) for k, v in sorted(data.items())}, "scores": score(data)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
    open(a.out + ".md", "w").write(md(rep))
    print(md(rep)[:4000])
    return 0 if data else 1


if __name__ == "__main__":
    sys.exit(main())
