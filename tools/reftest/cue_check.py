#!/usr/bin/env python3
"""Calibration reader, dry-run check and screen scorer for the cue T-maze screen (ASS-041; tools/reftest/cue_wave.sbatch).

    python3 tools/reftest/cue_check.py calib RUN_DIR             where the last-tenth score first passes +0.5 (by decisions)
    python3 tools/reftest/cue_check.py dry   RUNS_ROOT           exit 0 if every dry arm shows its EFFECTS
    python3 tools/reftest/cue_check.py score RUNS_ROOT [--prefix cue]   per-seed readings and the ASS-041 predictions

Standard library only. Reads each run's returns.jsonl ({t, stream, episode, return, len, steps}) and tour/run.log.gz.
Episode return is the score: +1 the right end, -1 the wrong end, 0 a timeout.

SIGNS (the owner's ASS-040 recheck, 2026-11-30): EVERY comparison key ends in `_better` and is positive = the FIRST-named
arm is better (scores higher). No key in this file uses the opposite sign.

DRY (each item reads what the run produced, never only what was configured):
  * every arm wrote at least 10 episodes and reached 95 % of its budget;
  * episodes ended at BOTH ends (+1 and -1 both seen across the dry arms), so the outcome is reachable;
  * the run log's `policy.arch=hybrid ... latent=X` line matches the arm (latent on for *_lat*, off for *_nolat);
  * the A/A twin's episode returns are not a copy of its control's (a same-seed rerun repeats exactly on this harness).
"""
from __future__ import annotations

import gzip
import json
import os
import re
import statistics as st
import sys

ARMS = ("vis_lat", "vis_nolat", "hid_lat", "hid_nolat", "hid_lat_aa")
LATENT = {"vis_lat": True, "vis_nolat": False, "hid_lat": True, "hid_nolat": False, "hid_lat_aa": True}
SEEDS = {a: ((1001, 1002, 1003) if a.endswith("_aa") else (1, 2, 3)) for a in ARMS}


def rows(d):
    p = os.path.join(d, "returns.jsonl")
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def tenths(rs):
    """(first tenth mean, last tenth mean, n episodes, decisions reached, goal rate, correct rate among reached ends)."""
    ret = [float(r["return"]) for r in rs]
    if len(ret) < 10:
        return None
    n = len(ret) // 10
    last = ret[-n:]
    reached = [x for x in last if x != 0]
    return {"first": round(st.mean(ret[:n]), 3), "last": round(st.mean(last), 3), "episodes": len(ret),
            "decisions": max(int(r.get("steps", 0)) for r in rs), "last_goal_rate": round(len(reached) / len(last), 3),
            "last_correct_rate": round(sum(1 for x in reached if x > 0) / len(reached), 3) if reached else None}


def latent_logged(d):
    p = os.path.join(d, "tour", "run.log.gz")
    if not os.path.exists(p):
        return None
    with gzip.open(p, "rt", errors="replace") as f:
        for ln in f:
            m = re.search(r"policy\.arch=hybrid .*latent=(True|False)", ln)
            if m:
                return m.group(1) == "True"
    return None


def calib(d):
    rs = rows(d)
    out = {"run": d, "episodes": len(rs), "first_pass": None, "curve": []}
    for k in range(1, 9):                      # the screen budget candidates: 1/8 .. 8/8 of the run
        cut = max(int(r["steps"]) for r in rs) * k / 8 if rs else 0
        sub = [r for r in rs if int(r["steps"]) <= cut]
        t = tenths(sub)
        out["curve"].append({"decisions": int(cut), "last": None if t is None else t["last"],
                             "goal_rate": None if t is None else t["last_goal_rate"]})   # lint: key-ok (this check's own keys)
        if t is not None and t["last"] > 0.5 and out["first_pass"] is None:   # lint: key-ok (this check's own keys)
            out["first_pass"] = int(cut)
    print(json.dumps(out, indent=1))
    return 0


def dry(root):
    probs, seen = [], set()
    rets = {}
    for a in ARMS:
        d = os.path.join(root, f"cuedry_{a}_s{SEEDS[a][0]}")
        rs = rows(d)
        t = tenths(rs)
        if t is None:
            probs.append(f"{a}: {len(rs)} episodes (need >= 10)")
            continue
        if t["decisions"] < 0.95 * 4 * 256:
            probs.append(f"{a}: reached {t['decisions']} of {4 * 256} decisions")
        seen |= {float(r["return"]) for r in rs}
        lat = latent_logged(d)
        if lat is not LATENT[a]:
            probs.append(f"{a}: run log says latent={lat}, the arm needs {LATENT[a]}")
        rets[a] = [float(r["return"]) for r in rs]
    if not ({1.0, -1.0} <= seen):
        probs.append(f"outcomes seen {sorted(seen)}: both ends must be reached")
    if "hid_lat" in rets and "hid_lat_aa" in rets and rets["hid_lat"] == rets["hid_lat_aa"]:   # lint: key-ok (this check's own keys)
        probs.append("the A/A twin's returns are a copy of its control's")
    print(("CUEDRY PASS " if not probs else "CUEDRY FAIL ") + json.dumps({"problems": probs, "outcomes": sorted(seen)}))
    return 0 if not probs else 1


def score(root, prefix="cue"):
    t = {a: {} for a in ARMS}
    for a in ARMS:
        for s in SEEDS[a]:
            r = tenths(rows(os.path.join(root, f"{prefix}_{a}_s{s}")))
            if r is not None:
                t[a][s] = r
    missing = [f"{a}_s{s}" for a in ARMS for s in SEEDS[a] if s not in t[a]]
    if missing:
        print(json.dumps({"tenths": t, "missing_runs": missing}, indent=1))
        return 1
    last = lambda a, s: t[a][s]["last"] if s in t[a] else None
    pairs = range(3)

    def diff(x, y):                            # positive = x scores higher (better)
        out = {}
        for k in pairs:
            sx, sy = SEEDS[x][k], SEEDS[y][k]
            if last(x, sx) is not None and last(y, sy) is not None:
                out[k + 1] = round(last(x, sx) - last(y, sy), 3)
        return out
    aa = diff("hid_lat_aa", "hid_lat")
    spread = max((abs(v) for v in aa.values()), default=None)
    hid = diff("hid_lat", "hid_nolat")
    vis = diff("vis_lat", "vis_nolat")
    inter = {k: round(hid[k] - vis[k], 3) for k in hid if k in vis}
    p1 = all(sum(1 for s in SEEDS[a] if (last(a, s) or -9) > 0.5) >= 2 for a in ("vis_lat", "vis_nolat"))
    p2 = sum(1 for s in SEEDS["hid_nolat"] if last("hid_nolat", s) is not None and abs(last("hid_nolat", s)) <= 0.3) >= 2   # lint: key-ok (this check's own keys)
    p3 = (spread is not None and sum(1 for k, v in hid.items() if v > spread and last("hid_lat", SEEDS["hid_lat"][k - 1]) > 0.3) >= 2)   # lint: key-ok (this check's own keys)
    p4 = sum(1 for k in inter if inter[k] > 0) >= 2
    out = {"tenths": t, "aa_better": aa, "aa_spread": spread,
           "hid_lat_vs_hid_nolat_better": hid, "vis_lat_vs_vis_nolat_better": vis, "memory_interaction_better": inter,
           "P-M1_learnable": p1, "P-M2_nolat_at_chance": p2, "P-M3_latent_gives_memory": p3, "P-M4_not_just_features": p4}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("calib", "dry", "score"):
        print(__doc__)
        sys.exit(2)
    cmd = sys.argv[1]
    if cmd == "calib":
        sys.exit(calib(sys.argv[2]))
    if cmd == "dry":
        sys.exit(dry(sys.argv[2]))
    pre = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else "cue"
    sys.exit(score(sys.argv[2], pre))
