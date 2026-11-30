#!/usr/bin/env python3
"""Score the standing positive control (ASS-039 R-1; tools/reftest/posctl.sbatch).

PASS when, over the run's first `--decisions` decisions (the `steps` field of returns.jsonl):
  * the run reached at least 95 % of that budget (a run that stopped early is not a pass);
  * the last tenth of episodes has a mean return above `--threshold` (default -50);
  * the last tenth is above the first tenth (the measure moved; an unmoved measure is a broken instrument, ASS-029 Result 5).
Calibration (2026-11-29, hy_* runs at decision 8,192): working `hybrid`/`conv` +52 to +75 (6 of 6); non-learning default
-165 to -188 (3 of 3). At 4,096 decisions they do not separate.

    python3 tools/reftest/posctl_check.py --run RUN_DIR --code TREE [--seed 1] [--decisions 8192] [--threshold -50]

Writes RUN_DIR/posctl.json and exits 0 on PASS, 1 on FAIL. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys


def score(rows, decisions, threshold):
    rows = [r for r in rows if r.get("steps", 0) <= decisions]
    reached = max((r.get("steps", 0) for r in rows), default=0)
    ret = [float(r["return"]) for r in rows]
    out = {"decisions": reached, "episodes": len(ret), "threshold": threshold}
    if reached < 0.95 * decisions or len(ret) < 20:
        return dict(out, first_tenth=None, last_tenth=None, passed=False,
                    reason=f"run too short: {reached} of {decisions} decisions, {len(ret)} episodes")
    n = max(1, len(ret) // 10)
    first, last = st.mean(ret[:n]), st.mean(ret[-n:])
    out.update(first_tenth=round(first, 2), last_tenth=round(last, 2))
    if last <= first:
        return dict(out, passed=False, reason="the return did not rise (last tenth <= first tenth)")
    if last <= threshold:
        return dict(out, passed=False, reason=f"last tenth {last:.1f} not above {threshold}")
    return dict(out, passed=True, reason="learned basic")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--decisions", type=int, default=8192)
    ap.add_argument("--threshold", type=float, default=-50.0)
    a = ap.parse_args(argv)
    path = os.path.join(a.run, "returns.jsonl")
    rows = [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()] if os.path.exists(path) else []
    res = score(rows, a.decisions, a.threshold)
    res = {"code": a.code, "seed": a.seed, "pass": res.pop("passed"), **res}
    json.dump(res, open(os.path.join(a.run, "posctl.json"), "w"), indent=1)
    print(("POSCTL PASS " if res["pass"] else "POSCTL FAIL ") + json.dumps(res))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
