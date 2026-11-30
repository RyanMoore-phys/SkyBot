"""Reads and scores the GOV-025 step 3 wave (MEM-1b, windows across episode ends; `portability_wave.py xep`) from result.json
files only.

    PYTHONPATH=. python tools/xep_report.py WAVE_DIR --out FILE      (writes FILE.json and FILE.md; exit 1 if empty)

Layout: WAVE_DIR/<held>_std/xe_s<seed>/result.json with the arms of tools/brain_portability.py XEP_ARMS: toured_full (the
control: old replay kept, ordinary windows), toured_full_aa (its A/A twin), toured_xep (world-model windows may cross an
episode end, the state reset at the start), toured_xep_nds50_w256 (the same plus MEM-1's 50 % share over the newest 256 rows),
toured_noreplay (step 1's reference: how fast the new game CAN be learned here, and the old games' price without rehearsal)
and toured_noreplay_xep (no old replay, with the reset: separates "the reset is right" from "the windows are usable").

The measure is the log of the held-out game's reconstruction error at the end of its leg (lower is better), read with each
model's own convention (an MEM-1b model resets where the held-out sequences start an episode; for every other model the
episode ends do not touch reconstruction). `end_noreset` is the MEM-1b models' error read WITHOUT the reset. The A/A floor is
the SD over seeds of log(toured_full_aa / toured_full). Claims use the owner's rule (ASS-007 Amendment 9,
`power_plan.kofn_verdict`): at least 80 % of seeds beyond a calibrated floor and a positive mean, alpha 0.05 over the FAMILY of
rule-scored predictions (P-XE-1 and P-XE-2). The predictions are those written in GOV-025 section 13 before the wave ran; each
is scored exactly as written there.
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

ARMS = ("toured_full", "toured_full_aa", "toured_xep", "toured_xep_nds50_w256", "toured_noreplay", "toured_noreplay_xep")
RULE_FAMILY = 2            # P-XE-1 and P-XE-2 are scored by the claim rule
BAND = math.log(1.5)


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*", "xe_s*", "result.json"))):
        variant = os.path.basename(os.path.dirname(os.path.dirname(f)))
        seed = int(re.search(r"xe_s(\d+)", f).group(1))
        try:
            r = json.load(open(f))
        except ValueError:
            continue
        if all(isinstance(r.get(a), dict) and r[a].get("curve") for a in ARMS):
            out.setdefault(variant, {})[seed] = r
    return out


def end(r, arm):
    return float(r[arm]["curve"][-1])


def end_noreset(r, arm):
    v = r[arm].get("end_noreset")
    return float(v) if v is not None else None


def logratio(rs, a, b, f=end):
    """Per seed: log(f(a) / f(b)). Positive = b ends lower (b better)."""
    out = {}
    for s, r in sorted(rs.items()):
        x, y = f(r, a), f(r, b)
        if x is not None and y is not None and x > 0 and y > 0:
            out[s] = math.log(x / y)
    return out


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


def _crossing_share(r, arm):
    x = _mix(r, arm, "cross_episode")
    return (x["crossing"] / x["windows"]) if isinstance(x, dict) and x.get("windows") else None


def variant_summary(rs):
    arms = {}
    for a in ARMS:
        arms[a] = {"end": {s: end(r, a) for s, r in rs.items()},
                   "end_median": med([end(r, a) for r in rs.values()]),
                   "end_noreset_median": med([end_noreset(r, a) for r in rs.values()]),
                   "new_share_median": med([_mix(r, a, "new_share") for r in rs.values()]),
                   "new_usable_share_median": med([_mix(r, a, "usable", "new_usable_share") for r in rs.values()]),
                   "new_usable_median": med([_mix(r, a, "usable", "new_usable") for r in rs.values()]),
                   "crossing_window_share_median": med([_crossing_share(r, a) for r in rs.values()]),
                   "old_end_over_learned_median": med([old_mean(r, a) for r in rs.values()]),
                   "open_loop_rel_k4_held_median": med([(((r[a].get("matrix_ol") or {}).get(r["held"]) or {}).get("k4") or {}).get("rel")
                                                        for r in rs.values()]),
                   "wm_frames_trained_median": med([r[a].get("wm_frames_trained") for r in rs.values()])}
    return {"seeds": sorted(rs), "aa_sd_log": aa_sd(rs), "arms": arms}


def score(data):
    out = {}
    fl, cw = data.get("frozenlake_std", {}), data.get("cliffwalking_std", {})

    def rule(rs, a, b):
        sd = aa_sd(rs)
        if not rs or sd is None or sd <= 0:
            return {"claim": False, "reason": "not scorable (fewer than 2 seeds or a zero A/A SD)"}
        d = logratio(rs, a, b)
        v = PP.kofn_verdict(list(d.values()), sd, alpha=0.05, family=RULE_FAMILY)
        v["diffs"] = d
        return v

    out["P-XE-1"] = dict(rule(fl, "toured_full", "toured_xep"),
                        statement="frozenlake: windows across episode ends (toured_xep) end below the control (claim rule)")
    out["P-XE-2"] = dict(rule(fl, "toured_full", "toured_xep_nds50_w256"),
                        statement="frozenlake: windows across episode ends with the 50 % / 256 share end below the control "
                                  "(claim rule)")
    us_x = med([_mix(r, "toured_xep", "usable", "new_usable_share") for r in fl.values()])
    us_c = med([_mix(r, "toured_full", "usable", "new_usable_share") for r in fl.values()])
    cr_x = med([_crossing_share(r, "toured_xep") for r in fl.values()])
    out["P-XE-3"] = {"statement": "frozenlake (the instrument): with MEM-1b the new game's usable windows are >= 15 % of all usable "
                                  "windows and >= 5 x the control's share, and the sampled windows holding an episode start are "
                                  "a share > 0",
                     "xep": us_x, "control": us_c, "crossing_share_xep": cr_x,
                     "met": (us_x is not None and us_x >= 0.15 and (us_c is None or us_x >= 5 * max(us_c, 1e-9))
                             and cr_x is not None and cr_x > 0)}
    gain = logratio(fl, "toured_full", "toured_xep")
    gap = logratio(fl, "toured_full", "toured_noreplay")
    frac = {s: (gain[s] / gap[s]) if gap.get(s) and gap[s] > 0 else None for s in gain}
    mf = med(list(frac.values()))
    out["P-XE-4"] = {"statement": "frozenlake: MEM-1b closes at least half of the log gap between the control and toured_noreplay "
                                  "(median over seeds)", "fraction_closed": frac, "median": mf,
                     "met": mf is not None and mf >= 0.5}
    pr = {s: (old_mean(r, "toured_xep"), old_mean(r, "toured_noreplay"), old_mean(r, "toured_full")) for s, r in fl.items()}
    ok = [s for s, (n, z, c) in pr.items() if None not in (n, z, c) and n < z and n <= 1.5 * c]
    out["P-XE-5"] = {"statement": "frozenlake: the old games' mean end / learned with MEM-1b is below toured_noreplay's AND at most "
                                  "1.5 x the control's, in >= 80 % of seeds (MEM-1b keeps the rehearsal)",
                     "per_seed_xep_noreplay_control": pr, "seeds_ok": len(ok),
                     "met": bool(pr) and len(ok) >= math.ceil(0.8 * len(pr))}
    eq = logratio(cw, "toured_full", "toured_xep")
    band = max(aa_sd(cw) or 0.0, BAND)
    n_in = sum(1 for x in eq.values() if abs(x) < band)
    out["P-XE-6"] = {"statement": "cliffwalking (the falsifier: its constraint was proportion, not the window rule): MEM-1b alone "
                                  "does NOT change the end error beyond max(A/A SD, log 1.5) in >= 80 % of seeds",
                     "diffs": eq, "band": band, "within": n_in,
                     "met": bool(eq) and n_in >= math.ceil(0.8 * len(eq))}
    nr = {}
    for s, r in fl.items():
        x = end_noreset(r, "toured_xep")
        nr[s] = math.log(end(r, "toured_full") / x) if (x and end(r, "toured_full") > 0) else None
    mnr = med(list(nr.values()))
    out["P-XE-7"] = {"statement": "frozenlake (the convention check): MEM-1b's gain over the control also holds when its model is "
                                  "read WITHOUT the reset (median log gain > 0)", "per_seed": nr, "median": mnr,
                     "met": mnr is not None and mnr > 0}
    d8 = logratio(fl, "toured_noreplay", "toured_noreplay_xep")
    out["P-XE-8"] = {"statement": "frozenlake (descriptive, no direction registered): without old replay, does the reset itself "
                                  "change the end error (log toured_noreplay / toured_noreplay_xep per seed)",
                     "diffs": d8, "median": med(list(d8.values())), "met": None}
    out["MEM1b_candidate"] = {"statement": "MEM-1b becomes a candidate for a live A/B (the owner's decision) when P-XE-1 makes a "
                                           "claim AND P-XE-5 is met",
                              "met": bool(out["P-XE-1"].get("claim") and out["P-XE-5"]["met"])}
    return out


def md(rep):
    L = ["# GOV-025 step 3: MEM-1b, windows across episode ends", "", f"Generated {rep['generated_utc']} from result.json files only.", ""]
    for var, v in rep["variants"].items():
        L += [f"## {var} (seeds {v['seeds']}; A/A SD of log end error {v['aa_sd_log']})", "",
              "| arm | end error (median) | without reset | batch new-data share | new usable windows (share of all) | "
              "windows holding a start | old games end/learned | open-loop k4 rel (held) | frames trained |",
              "|---|---|---|---|---|---|---|---|---|"]
        for a, x in v["arms"].items():
            L.append(f"| {a} | {x['end_median']} | {x['end_noreset_median']} | {x['new_share_median']} | "
                     f"{x['new_usable_median']} ({x['new_usable_share_median']}) | {x['crossing_window_share_median']} | "
                     f"{x['old_end_over_learned_median']} | {x['open_loop_rel_k4_held_median']} | {x['wm_frames_trained_median']} |")
        L.append("")
    L += ["## Predictions (GOV-025 section 13), scored as written", ""]
    for k, p in rep["scores"].items():
        verdict = p.get("claim", p.get("met"))
        label = "descriptive" if verdict is None else ("MET" if verdict else "NOT met")
        detail = json.dumps({kk: vv for kk, vv in p.items() if kk != "statement"}, default=str)[:400]
        L.append(f"- **{k}: {label}.** {p.get('statement', '')} `{detail}`")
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
