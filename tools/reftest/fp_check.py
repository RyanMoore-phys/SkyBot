#!/usr/bin/env python3
"""Dry-run check and screen scorer for the posterior-probabilities screen (ASS-042; owner 2026-12-01: "go ahead with the
posterior-probabilities screen"). Runs come from tools/reftest/cue_wave.sbatch with FEED=add|replace on the hidden-cue
`hid_lat` arm; the control is the ASS-041 section 8 wave (runs/cuek_hid_lat_s*, feed_probs off, same harness), and the
floor is that wave's A/A spread (runs/cuek_hid_lat_aa_s100*).

    python3 tools/reftest/fp_check.py dry   RUNS_ROOT [--prefix cuekfpdry]   exit 0 if each arm shows its EFFECT
    python3 tools/reftest/fp_check.py score RUNS_ROOT [--prefix cuek]        per-seed readings and the ASS-042 predictions

Standard library only. SIGNS (the owner's ASS-040 recheck): every comparison key ends in `_better`, positive = the FIRST-named
arm scores higher. No key in this file uses the opposite sign.

DRY (each item reads what the run produced, never only what was configured):
  * at least 10 episodes and 95 % of the 4-segment budget;
  * the leg's result.json carries feed_probs with the arm's mode, observe_fed > 0 (the GRU was fed the probabilities in
    the live and training observe steps), and observe fallbacks (a state without zp) at most 5 % of observe calls;
  * the run log's `policy.arch=hybrid ... latent=True`;
  * both probes ran on the kept brain: hprobe.json and hprobe_visible.json with instrument_ok, 400 walks at the junction,
    the world model restored.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cue_check as CC  # noqa: E402

FEEDS = ("add", "replace")
SEEDS = (1, 2, 3)


def leg(d):
    p = os.path.join(d, "tour", "result.json")
    if not os.path.exists(p):
        return None
    legs = json.load(open(p)).get("legs") or []
    return legs[0] if legs else None


def probe(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def valid_probe(pr, untrained=False):
    return bool(pr and pr.get("instrument_ok") and pr.get("episodes", 0) > 0
                and pr.get("at_junction") == pr["episodes"] and pr.get("untrained") is untrained
                and (untrained or "world_model" in (pr.get("restored") or [])))


def dry(root, prefix="cuekfpdry"):
    probs, seen = [], {}
    for f in FEEDS:
        d = os.path.join(root, f"{prefix}_hid_lat_fp{f}_s1")
        t = CC.tenths(CC.rows(d))
        if t is None:
            probs.append(f"{f}: fewer than 10 episodes")
        elif t["decisions"] < 0.95 * 4 * 256:
            probs.append(f"{f}: reached {t['decisions']} of {4 * 256} decisions")
        lg = leg(d) or {}
        fp = lg.get("feed_probs") or {}
        seen[f] = fp
        calls = int(fp.get("observe_fed", 0)) + int(fp.get("observe_fallback", 0))
        if fp.get("mode") != f:
            probs.append(f"{f}: result.json feed_probs mode {fp.get('mode')!r}")
        if int(fp.get("observe_fed", 0)) <= 0:
            probs.append(f"{f}: observe_fed {fp.get('observe_fed')} (the GRU was never fed the probabilities)")
        elif int(fp.get("observe_fallback", 0)) > 0.05 * calls:
            probs.append(f"{f}: observe fallbacks {fp.get('observe_fallback')} of {calls} calls (over 5 %)")
        if CC.latent_logged(d) is not True:
            probs.append(f"{f}: run log latent={CC.latent_logged(d)}, the arm needs True")
        for name in ("hprobe.json", "hprobe_visible.json"):
            pr = probe(d, name)
            if pr is None:
                probs.append(f"{f}: no {name}")
            elif not valid_probe(pr):
                probs.append(f"{f}: {name} instrument_ok {pr.get('instrument_ok')} junction {pr.get('at_junction')} "
                             f"restored {pr.get('restored')}")
    print(("FPDRY PASS " if not probs else "FPDRY FAIL ") + json.dumps({"problems": probs, "feed_probs": seen}))
    return 0 if not probs else 1


def score(root, prefix="cuek"):
    last = {}
    for a in ["hid_lat", "hid_lat_aa"] + [f"hid_lat_fp{f}" for f in FEEDS]:
        for k, s in enumerate(SEEDS):
            sd = s + (1000 if a == "hid_lat_aa" else 0)
            last[(a, k)] = CC.tenths(CC.rows(os.path.join(root, f"{prefix}_{a}_s{sd}")))
    missing = [f"{arm}_s{SEEDS[k] + (1000 if arm == 'hid_lat_aa' else 0)}"
               for (arm, k), reading in last.items() if reading is None]
    if missing:
        print(json.dumps({"missing_runs": missing}, indent=1))
        return 1
    val = lambda a, k: None if last[(a, k)] is None else last[(a, k)]["last"]   # noqa: E731
    aa = {k + 1: round(val("hid_lat_aa", k) - val("hid_lat", k), 3) for k in range(3)
          if val("hid_lat_aa", k) is not None and val("hid_lat", k) is not None}
    spread = max((abs(v) for v in aa.values()), default=None)
    out = {"aa_better": aa, "aa_spread": spread, "control_last": {k + 1: val("hid_lat", k) for k in range(3)}}
    for f in FEEDS:
        arm = f"hid_lat_fp{f}"
        better = {k + 1: round(val(arm, k) - val("hid_lat", k), 3) for k in range(3)
                  if val(arm, k) is not None and val("hid_lat", k) is not None}
        p3 = (spread is not None and sum(1 for k, v in better.items() if v > spread and val(arm, k - 1) > 0.3) >= 2)
        rd = {}
        for k, s in enumerate(SEEDS):
            d = os.path.join(root, f"{prefix}_{arm}_s{s}")
            hid, vis, unt = probe(d, "hprobe.json"), probe(d, "hprobe_visible.json"), probe(d, "hprobe_untrained.json")
            for name, pr in (("hidden", hid), ("visible", vis), ("untrained", unt)):
                if not valid_probe(pr, untrained=name == "untrained"):
                    missing.append(f"{arm}_s{s}: {name} probe")
            j = lambda pr, key: None if pr is None else pr["junction"][key]   # noqa: E731
            rd[s] = {"last": val(arm, k), "goal_rate": None if last[(arm, k)] is None else last[(arm, k)]["last_goal_rate"],
                     "hidden_h5": j(hid, "h_acc"), "hidden_floor5": j(hid, "h_floor"),
                     "hidden_h1": None if hid is None else hid["delays"][1]["h_acc"],
                     "visible_h5": j(vis, "h_acc"), "untrained_hidden_h5": j(unt, "h_acc"),
                     "instrument_ok": valid_probe(hid) and valid_probe(vis)}
        p1 = sum(1 for r in rd.values() if (r["visible_h5"] or 0) >= 0.9) >= 2   # lint: key-ok (this check's own keys)
        p2 = sum(1 for r in rd.values() if r["hidden_h5"] is not None and r["hidden_h5"] > r["hidden_floor5"] + 0.10) >= 2   # lint: key-ok (this check's own keys)
        out[arm] = {"seeds": rd, f"{arm}_vs_hid_lat_better": better, "P-F1_cue_reaches_h": p1,
                    "P-F2_h_holds_one_frame_cue": p2, "P-F3_policy_uses_it": p3}
    if missing:
        out["invalid_probes"] = missing
        for f in FEEDS:
            arm = f"hid_lat_fp{f}"
            if any(item.startswith(f"{arm}_") for item in missing):
                out[arm]["P-F1_cue_reaches_h"] = None
                out[arm]["P-F2_h_holds_one_frame_cue"] = None
    print(json.dumps(out, indent=1))
    return 1 if missing else 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("dry", "score"):
        print(__doc__)
        sys.exit(2)
    pre = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else None
    if sys.argv[1] == "dry":
        sys.exit(dry(sys.argv[2], pre or "cuekfpdry"))
    sys.exit(score(sys.argv[2], pre or "cuek"))
