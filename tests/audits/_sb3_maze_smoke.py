"""Contracts for SB3 PPO on the forced-visible maze (tools/reftest/sb3_maze.py and sb3_maze_check.py; ASS-043 section 6.6;
owner 2026-12-06: "go ahead with the SB3 PPO run on the maze"). SB3 itself is not needed: the wrapper is driven directly.

  A  The wrapper: reset lands at the junction (maze t = 5, the forced walk played) with the cue visible in the frame; the
     cue's side scores +1, the other -1, either ends the trial; frames are 64 x 64 x 3. Falsifier: a RED and a BLUE
     junction frame differ (the cue is visible).
  B  The reader: 3 complete seeds with last tenths +1.0 (after a 2-block dip: 2 breaks), +0.4, +0.8 hold (2 of 3); +0.5 is not above the bar; a run with
     one trial missing is incomplete (exit 1, no verdict); the matched window and break count are read from the right rows.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_sb3_maze_smoke.py
"""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import sb3_maze as SM  # noqa: E402
import sb3_maze_check as C  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def plant(root, seed, last, n=C.STEPS, early=-1.0, dip=None):
    d = Path(root) / f"sb3maze_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({"steps": C.STEPS, "seconds": 1, "host": "x"}))
    tenth = C.STEPS // 10
    with open(d / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timesteps", "return", "cue"])
        for i in range(n):
            if i >= C.STEPS - tenth:            # last tenth: a +1/-1 mix with mean `last`
                k = round((last + 1) / 2 * tenth)
                r = 1.0 if (i - (C.STEPS - tenth)) < k else -1.0
            elif dip and dip[0] <= i < dip[1]:
                r = -1.0
            else:
                r = 1.0 if i >= 1024 else early
            w.writerow((i + 1, r, "red" if i % 2 else "blue"))


def run(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(root)
    return rc, json.loads(buf.getvalue())


def main():
    # A
    env = SM.JunctionOnly(seed=7)
    frames, ok = {}, True
    for _ in range(20):
        obs, _ = env.reset()
        ok &= env.maze.t == 5 and obs.shape == (64, 64, 3)
        frames.setdefault(env.maze.cue, obs)
        good = 0 if env.maze.cue == "red" else 1
        _, r, term, trunc, info = env.step(good)
        ok &= r == 1.0 and term and not trunc and info["episode_return"] == 1.0
        env.reset()
        _, r2, term2, _, _ = env.step(1 - (0 if env.maze.cue == "red" else 1))
        ok &= r2 == -1.0 and term2
    differ = len(frames) == 2 and not np.array_equal(frames["red"], frames["blue"])
    check("A", ok and differ, f"junction at t=5, +1 on the cue's side, -1 otherwise; red/blue frames differ {differ}")

    # B
    r1 = tempfile.mkdtemp()
    plant(r1, 1, 1.0, dip=(8192, 8192 + 1024)); plant(r1, 2, 0.4); plant(r1, 3, 0.8)
    rc1, o1 = run(r1)
    r2 = tempfile.mkdtemp()
    plant(r2, 1, 0.9); plant(r2, 2, 0.5); plant(r2, 3, 0.2)
    rc2, o2 = run(r2)
    r3 = tempfile.mkdtemp()
    plant(r3, 1, 0.9); plant(r3, 2, 0.9); plant(r3, 3, 0.9, n=C.STEPS - 1)
    rc3, o3 = run(r3)
    s1 = o1["seeds"]["1"]
    check("B", rc1 == 0 and o1["sb3_holds"] and o1["passing_seeds"] == 2
          and rc2 == 0 and not o2["sb3_holds"] and o2["passing_seeds"] == 1
          and rc3 == 1 and not o3["complete"] and not o3["sb3_holds"]
          and s1["learned_at_trial"] == 1024 and s1["breaks_after_learning"] == 2
          and s1["matched_skybot_last_tenth"] == 1.0,
          f"2 of 3 hold {o1['sb3_holds']}; +0.5 not above: {o2['passing_seeds']} pass; one trial short complete "
          f"{o3['complete']}; learned at {s1['learned_at_trial']}, breaks {s1['breaks_after_learning']}")
    print(f"[sb3-maze] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
