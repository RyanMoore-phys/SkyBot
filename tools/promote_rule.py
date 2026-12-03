#!/usr/bin/env python3
"""The pre-registered promotion rule that sets the continuous run's switches from the two live A/B reports (GOV-027; owner,
2026-11-09, choosing "Pre-registered rule": "a switch is turned on for the run if its arm makes a claim (or, for the tail guard,
its instrument passes) AND its cost check passes; otherwise it stays off"). Written before either report exists.

    python tools/promote_rule.py --mem1 MEM1_REPORT.json --seam SEAM_REPORT.json --out DIR    (DIR/overlay.yaml, DIR/decision.json)

  MEM-1 + MEM-1b (pair)  on if P-ML-5 claims AND the pair's cost passes (P-ML-3, mem1_pair)
  MEM-1 alone            otherwise on if P-ML-1 claims AND MEM-1's cost passes (P-ML-3, mem1_nds50)
  seam margin 256        on if P-SM-1 claims AND P-SM-3 (cost) AND P-SM-4 (safety) pass
  tail guard             on if P-TG-2 (the instrument, Amendment 2) AND P-TG-3 (cost) pass; otherwise `false`, which only
                         MEASURES splices (sampling unchanged) so the run's integrity checkpoint can read them

RULE v2 (GOV-028, owner 2026-11-09, after the MEM-1 live A/B made no claim: "Keep MEM-1 with both changes on" and "Turn both
MEM-1 changes on for the 7 day run"; "find a way to fix the replay skipping"), `--rule v2 --seam2 REPORT`:
  MEM-1 + MEM-1b (pair)  ON by the owner's decision (recorded; no report decides it)
  replay fix             on (write-seam margin 256 + tail guard; GOV-028 section 8) if the fix arm's instrument P-SF-2, cost P-SF-3 and safety P-SF-4
                         pass (a correctness fix, judged like the tail guard: by its effect and by doing no harm, not by a claim)
  tail guard alone       otherwise on if P-TG-2 and P-TG-3 pass; otherwise `false` (measuring only)

A report that is missing or unreadable turns its switches OFF (never on) and says why. The run is the same run whatever this
decides; only these four keys can differ from configs/universal.yaml.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _load(p):
    if not p or not os.path.exists(p):
        return None, f"no report at {p}"
    try:
        return json.load(open(p)).get("scores", {}), None
    except ValueError as e:
        return None, f"unreadable report {p}: {e}"


def decide(mem1, seam):
    d, why = {}, {}
    if mem1 is None:
        d["mem1"] = d["pair"] = False
        why["mem1"] = why["pair"] = "no MEM-1 report"
    else:
        cost = mem1.get("P-ML-3", {})
        pair_ok = bool(mem1.get("P-ML-5", {}).get("claim")) and bool((cost.get("mem1_pair") or {}).get("met"))
        one_ok = bool(mem1.get("P-ML-1", {}).get("claim")) and bool((cost.get("mem1_nds50") or {}).get("met"))
        d["pair"] = pair_ok
        d["mem1"] = pair_ok or one_ok
        why["pair"] = f"P-ML-5 claim {mem1.get('P-ML-5', {}).get('claim')}, pair cost {(cost.get('mem1_pair') or {}).get('met')}"
        why["mem1"] = f"P-ML-1 claim {mem1.get('P-ML-1', {}).get('claim')}, cost {(cost.get('mem1_nds50') or {}).get('met')}" + \
            ("; on through the pair" if pair_ok else "")
    if seam is None:
        d["margin"] = d["tail"] = False
        why["margin"] = why["tail"] = "no replay report"
    else:
        d["margin"] = all(bool(seam.get(k, {}).get(f)) for k, f in (("P-SM-1", "claim"), ("P-SM-3", "met"), ("P-SM-4", "met")))
        d["tail"] = all(bool(seam.get(k, {}).get("met")) for k in ("P-TG-2", "P-TG-3"))
        why["margin"] = f"P-SM-1 claim {seam.get('P-SM-1', {}).get('claim')}, cost {seam.get('P-SM-3', {}).get('met')}, " \
                        f"safety {seam.get('P-SM-4', {}).get('met')}"
        why["tail"] = f"P-TG-2 {seam.get('P-TG-2', {}).get('met')}, P-TG-3 {seam.get('P-TG-3', {}).get('met')}"
    return d, why


def decide_v2(seam2):
    """Rule v2 (see the module docstring): the pair is on by the owner's decision; the replay fix by its instrument."""
    d = {"mem1": True, "pair": True, "margin": False}
    why = {"mem1": "owner, 2026-11-09: \"Turn both MEM-1 changes on for the 7 day run\" (the live A/B made no claim)",
           "pair": "owner, 2026-11-09 (as mem1)"}
    if seam2 is None:
        d["fix"] = d["tail"] = False
        why["fix"] = why["tail"] = "no replay-fix report"
        return d, why
    d["fix"] = all(bool(seam2.get(k, {}).get("met")) for k in ("P-SF-2", "P-SF-3", "P-SF-4"))
    d["tail"] = d["fix"] or all(bool(seam2.get(k, {}).get("met")) for k in ("P-TG-2", "P-TG-3"))
    why["fix"] = (f"P-SF-2 {seam2.get('P-SF-2', {}).get('met')}, P-SF-3 {seam2.get('P-SF-3', {}).get('met')}, "
                  f"P-SF-4 {seam2.get('P-SF-4', {}).get('met')}")
    why["tail"] = "on with the fix" if d["fix"] else \
        f"P-TG-2 {seam2.get('P-TG-2', {}).get('met')}, P-TG-3 {seam2.get('P-TG-3', {}).get('met')}"
    return d, why


def overlay(d):
    lines = ["# GOV-027: the continuous run's switches, set by tools/promote_rule.py from the two live A/B reports (owner's",
             "# pre-registered rule, 2026-11-09). Everything else is configs/universal.yaml unchanged.", "world_model:"]
    if d["mem1"]:
        lines += ["  new_data_share:", "    enabled: true", "    fraction: 0.5", "    window_rows: 8192"]
    if d["pair"]:
        lines += ["  cross_episode_windows: true"]
    if d.get("fix"):
        lines += ["  replay_seam_margin: 256"]
    elif d["margin"]:
        lines += ["  replay_seam_margin: 256"]
    lines += [f"  replay_tail_guard: {'true' if (d['tail'] or d.get('fix')) else 'false'}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mem1")
    ap.add_argument("--seam")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule", choices=("v1", "v2"), default="v1", help="v2: GOV-028 (the pair by the owner, the replay fix)")
    ap.add_argument("--seam2", help="rule v2: the replay-fix A/B report (tools/xfer_report.py --kind seam2)")
    a = ap.parse_args(argv)
    mem1, e1 = _load(a.mem1)
    seam, e2 = _load(a.seam)
    if a.rule == "v2":
        seam2, e2 = _load(a.seam2)
        e1 = None
        d, why = decide_v2(seam2)
    else:
        d, why = decide(mem1, seam)
    if e1:
        why["mem1_report"] = e1
    if e2:
        why["seam_report"] = e2
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "overlay.yaml"), "w").write(overlay(d))
    json.dump({"switches": d, "why": why}, open(os.path.join(a.out, "decision.json"), "w"), indent=1)
    print(json.dumps({"switches": d, "why": why}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
