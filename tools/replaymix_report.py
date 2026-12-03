"""Reads and scores the GOV-025 step 1 wave (`portability_wave.py replaymix`) from its result.json files only.

    PYTHONPATH=. python tools/replaymix_report.py WAVE_DIR --out FILE      (writes FILE.json and FILE.md; exit 1 if empty)

Layout: WAVE_DIR/<held>_<std|long>/rm_s<seed>/result.json, each with the arms toured_full, toured_full_aa, toured_noreplay,
fresh_oldreplay, fresh (tools/brain_portability.py cmd_replaymix).

The measure is the log of the held-out game's reconstruction error at the end of its leg (lower is better); a paired difference
per seed compares two arms of the same seed. The A/A floor is the SD over seeds of log(toured_full_aa / toured_full): the same
weights and replay, only the leg's own seed differs. Claims use the owner's rule (ASS-007 Amendment 9, `power_plan.kofn_verdict`):
at least 80 % of seeds beyond a calibrated floor and a positive mean, alpha 0.05 over the FAMILY of rule-scored predictions.

Predictions are those written in GOV-025 section 8 before the wave ran; each is scored exactly as written there.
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

ARMS = ("toured_full", "toured_full_aa", "toured_noreplay", "fresh_oldreplay", "fresh")
RULE_FAMILY = 3            # P-RM-1a, P-RM-1b, P-RM-4 are scored by the claim rule


def load(d):
    """One wave directory, or several (GOV-025 rev 15: the long-leg seeds lost to a host restart were re-run in a second wave).
    A later directory's COMPLETE result replaces an earlier one for the same variant and seed; an incomplete one never does."""
    out = {}
    for dd in ([d] if isinstance(d, str) else list(d)):
        for var, seeds in _load_one(dd).items():
            out.setdefault(var, {}).update(seeds)
    return out


def _load_one(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*", "rm_s*", "result.json"))):
        variant = os.path.basename(os.path.dirname(os.path.dirname(f)))
        seed = int(re.search(r"rm_s(\d+)", f).group(1))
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


def variant_summary(rs):
    arms = {}
    for a in ARMS:
        arms[a] = {"end": {s: end(r, a) for s, r in rs.items()},
                   "end_median": med([end(r, a) for r in rs.values()]),
                   "new_share_median": med([(r[a].get("replay_mix") or {}).get("new_share") for r in rs.values()]),
                   "old_end_over_learned_median": med([old_mean(r, a) for r in rs.values()]),
                   "open_loop_rel_k4_held_median": med([(((r[a].get("matrix_ol") or {}).get(r["held"]) or {}).get("k4") or {}).get("rel")
                                                        for r in rs.values()]),
                   "srank_after_median": med([((r[a].get("plasticity") or {}).get("after") or {}).get("srank") for r in rs.values()]),
                   "dormant_after_median": med([((r[a].get("plasticity") or {}).get("after") or {}).get("dormant_frac") for r in rs.values()])}
    return {"seeds": sorted(rs), "aa_sd_log": aa_sd(rs), "arms": arms}


def score(data):
    out = {}
    fl, cw, fll = data.get("frozenlake_std", {}), data.get("cliffwalking_std", {}), data.get("frozenlake_long", {})

    def rule(rs, a, b):
        sd = aa_sd(rs)
        if not rs or sd is None or sd <= 0:
            return {"claim": False, "reason": "not scorable (fewer than 2 seeds or a zero A/A SD)"}
        d = logratio(rs, a, b)
        v = PP.kofn_verdict(list(d.values()), sd, alpha=0.05, family=RULE_FAMILY)
        v["diffs"] = d
        return v

    out["P-RM-1a"] = dict(rule(fl, "toured_full", "toured_noreplay"),
                         statement="frozenlake_std: toured weights WITHOUT the old replay end below toured weights WITH it (claim rule)")
    out["P-RM-1b"] = dict(rule(fl, "fresh_oldreplay", "fresh"),
                         statement="frozenlake_std: a fresh brain ends below a fresh brain given the old replay (claim rule)")
    eq = logratio(fl, "toured_noreplay", "fresh")
    band = max(aa_sd(fl) or 0.0, math.log(1.5))
    n_in = sum(1 for x in eq.values() if abs(x) < band)
    out["P-RM-2"] = {"statement": "frozenlake_std: toured-without-replay and fresh end within max(A/A SD, log 1.5) of each other in >= 80 % of seeds",
                     "diffs": eq, "band": band, "within": n_in, "met": bool(eq) and n_in >= math.ceil(0.8 * len(eq))}
    price = {s: (old_mean(r, "toured_noreplay"), old_mean(r, "toured_full")) for s, r in fl.items()}
    n_up = sum(1 for a, b in price.values() if a is not None and b is not None and a > b)
    out["P-RM-3"] = {"statement": "frozenlake_std: the old games' mean end/learned is HIGHER (more forgotten) without the old replay, in >= 80 % of seeds",
                     "pairs": price, "higher": n_up, "met": bool(price) and n_up >= math.ceil(0.8 * len(price))}
    out["P-RM-4"] = dict(rule(cw, "toured_full", "toured_noreplay"),
                         statement="cliffwalking_std: as P-RM-1a (generality beyond FrozenLake; claim rule)")
    gs = med(list(logratio(fl, "toured_full", "toured_noreplay").values()))
    gl = med(list(logratio(fll, "toured_full", "toured_noreplay").values()))
    out["P-RM-5"] = {"statement": "the dilution gap (median log toured_full / toured_noreplay) is smaller with the 3 x longer held-out leg",
                     "std": gs, "long": gl, "met": gs is not None and gl is not None and gl < gs}
    ns_full = med([(r["toured_full"].get("replay_mix") or {}).get("new_share") for r in fl.values()])
    ns_none = med([(r["toured_noreplay"].get("replay_mix") or {}).get("new_share") for r in fl.values()])
    out["P-RM-6"] = {"statement": "frozenlake_std: the batch's new-data share is below 0.5 with the old replay and above 0.9 without",
                     "toured_full": ns_full, "toured_noreplay": ns_none,
                     "met": ns_full is not None and ns_none is not None and ns_full < 0.5 and ns_none > 0.9}
    out["M2_gate"] = {"statement": "step 1 confirms dilution (GOV-025 M2: MEM-1 is built next) when P-RM-1a AND P-RM-1b make claims",
                      "met": bool(out["P-RM-1a"].get("claim") and out["P-RM-1b"].get("claim"))}
    return out


def md(rep):
    L = ["# GOV-025 step 1: weights x old replay", "", f"Generated {rep['generated_utc']} from result.json files only"
         f" ({', '.join(rep.get('sources') or [])}).", ""]
    for var, v in rep["variants"].items():
        L += [f"## {var} (seeds {v['seeds']}; A/A SD of log end error {v['aa_sd_log']})", "",
              "| arm | end error (median) | new-data share | old games end/learned | open-loop k4 rel (held) | srank after | dormant after |",
              "|---|---|---|---|---|---|---|"]
        for a, x in v["arms"].items():
            L.append(f"| {a} | {x['end_median']} | {x['new_share_median']} | {x['old_end_over_learned_median']} | "
                     f"{x['open_loop_rel_k4_held_median']} | {x['srank_after_median']} | {x['dormant_after_median']} |")
        L.append("")
    L += ["## Predictions (GOV-025 section 8), scored as written", ""]
    for k, p in rep["scores"].items():
        verdict = p.get("claim", p.get("met"))
        detail = json.dumps({kk: vv for kk, vv in p.items() if kk != "statement"}, default=str)[:400]
        L.append(f"- **{k}: {'MET' if verdict else 'NOT met'}.** {p.get('statement', '')} `{detail}`")
    return "\n".join(L) + "\n"


def main(argv=None):
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("wave", nargs="+", help="one or more wave directories (later complete results replace earlier ones)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    data = load(a.wave)
    rep_sources = list(a.wave)
    rep = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sources": rep_sources,
           "variants": {k: variant_summary(v) for k, v in sorted(data.items())}, "scores": score(data)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
    open(a.out + ".md", "w").write(md(rep))
    print(md(rep)[:4000])
    return 0 if data else 1


if __name__ == "__main__":
    sys.exit(main())
