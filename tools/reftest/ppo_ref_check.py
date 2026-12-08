#!/usr/bin/env python3
"""GOV-034 rung R0: does the single-file reference PPO (tools/reftest/ppo_ref.py) reproduce SB3 before it is trusted as
the comparison? (owner 2026-12-06: "add a single-file PPO reference to the plan. Use benchmarks using a known cheap model
for comparison to make sure our learning is on the right track not broken").

    python3 tools/reftest/ppo_ref_check.py RUNS_ROOT

Runs: RUNS_ROOT/ppo_ref_maze_s{1,2,3} (32,768 junction decisions) and ppo_ref_basic_s{1,2,3} (doom:basic, 100,000
decisions), from tools/reftest/ppo_ref.sbatch. SB3's retained runs for the descriptive comparison: sb3maze_s{1,2,3}
(ASS-043 6.6.1) and sb3_basic_s{1,2,3} (ASS-037 section 3).

COMPLETE: summary.json steps >= the budget and episodes.csv non-empty, for all six.
REGISTERED READING (GOV-034 section 4, written before any run). The reference is VALIDATED if both hold:
  maze:  the last tenth of trials is above +0.5 in at least 2 of 3 seeds (the bar SB3 met 3 of 3, ASS-043 6.6.1);
  basic: the mean return of episodes ending in decisions 90,000-100,000 is above +50 in at least 2 of 3 seeds (SB3 was
         +66 / +68 already at 30,000-60,000, ASS-037 section 3; basic's best is about +95).
DESCRIPTIVE: the first 512-trial maze block above +0.9 (SB3: 6,144-7,168) and SB3's basic mean in the same window.
Exit 0 when complete, 1 otherwise.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

MAZE_STEPS, BASIC_STEPS = 32768, 100000
BAR_MAZE, BAR_BASIC = 0.5, 50.0
WINDOW = (90000, 100000)


def episodes(d: Path):
    with open(d / "episodes.csv") as f:
        return [(int(float(r["timesteps"])), float(r["return"])) for r in csv.DictReader(f)]


def maze_read(d: Path, need_steps=True) -> dict:
    if need_steps:
        s = json.loads((d / "summary.json").read_text())
        if int(s.get("steps", 0)) < MAZE_STEPS:
            raise ValueError(f"incomplete: {s.get('steps')} steps")
    ret = [r for _, r in episodes(d)]
    if len(ret) < 1000:
        raise ValueError("too few trials")
    n = len(ret) // 10
    blocks = [st.mean(ret[i:i + 512]) for i in range(0, len(ret) - 511, 512)]
    learned = next((i * 512 for i, b in enumerate(blocks) if b > 0.9), None)
    return {"last": round(st.mean(ret[-n:]), 3), "learned_at_trial": learned,
            "breaks_after_learning": 0 if learned is None else sum(b < 0.5 for b in blocks[learned // 512 + 1:])}


def window_mean(d: Path, need_steps=True):
    if need_steps:
        s = json.loads((d / "summary.json").read_text())
        if int(s.get("steps", 0)) < BASIC_STEPS:
            raise ValueError(f"incomplete: {s.get('steps')} steps")
    v = [r for t, r in episodes(d) if WINDOW[0] <= t < WINDOW[1]]
    if not v:
        raise ValueError("no episodes in the window")
    return round(st.mean(v), 2)


def main(root: str) -> int:
    R = Path(root)
    out = {"maze": {}, "basic": {}, "sb3": {"maze": {}, "basic": {}}}
    ok = True
    for s in (1, 2, 3):
        try:
            out["maze"][s] = maze_read(R / f"ppo_ref_maze_s{s}")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
            out["maze"][s] = {"error": repr(e)}
            ok = False
        try:
            out["basic"][s] = {"window_mean": window_mean(R / f"ppo_ref_basic_s{s}")}
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
            out["basic"][s] = {"error": repr(e)}
            ok = False
        for k, fn, name in (("maze", lambda d: maze_read(d, False), f"sb3maze_s{s}"),
                            ("basic", lambda d: {"window_mean": window_mean(d, False)}, f"sb3_basic_s{s}")):
            try:
                out["sb3"][k][s] = fn(R / name)
            except (OSError, ValueError, KeyError) as e:
                out["sb3"][k][s] = {"error": repr(e)}
    maze_pass = sum(1 for v in out["maze"].values() if v.get("last", -9) > BAR_MAZE)
    basic_pass = sum(1 for v in out["basic"].values() if v.get("window_mean", -999) > BAR_BASIC)
    out.update(complete=ok, maze_passing=maze_pass, basic_passing=basic_pass,
               validated=bool(ok and maze_pass >= 2 and basic_pass >= 2))
    out["next"] = ("the reference is validated: use it as the comparison on every rung" if out["validated"] else
                   "the reference does not reproduce SB3: find why before using it" if ok else "incomplete")
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
