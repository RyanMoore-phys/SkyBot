#!/usr/bin/env python3
"""Reader for SB3 PPO on the forced-visible maze (ASS-043 section 6.6; owner 2026-12-06: "go ahead with the SB3 PPO run on
the maze"). Runs: RUNS_ROOT/sb3maze_s{1,2,3}/ from tools/reftest/sb3_maze.py (episodes.csv: timesteps, return, cue).

    python3 tools/reftest/sb3_maze_check.py RUNS_ROOT

COMPLETE: summary.json says STEPS junction decisions and episodes.csv holds exactly STEPS trials, every return +1 or -1,
both cues present. REGISTERED READING (ASS-043 6.6, written before any run): per seed, the mean return over the last tenth
of trials; standard PPO HOLDS the visible control if that is above +0.5 in at least 2 of 3 seeds (the bar SkyBot's
forced-visible control failed: M-1, M-1a 0 of 6, M-1d 1 of 3).
  holds     -> the task is learnable and holdable by a standard PPO: the breaks are in SkyBot's learner.
  not holds -> a standard PPO also cannot hold it: the task's setup, not SkyBot's PPO, is the first suspect.
DESCRIPTIVE per seed: the mean over trials 4,915-5,460 (the last tenth of SkyBot's 5,460 trials, the matched budget);
the first trial at which a 512-trial block averages above +0.9 ("learned"); how many later 512-trial blocks fall below
+0.5 ("breaks", what SkyBot's runs did after learning).
Exit 0 when all three seeds are complete, 1 otherwise.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

STEPS = 32768
SEEDS = (1, 2, 3)
BAR = 0.5
BLOCK = 512
MATCHED = (4914, 5460)       # trials [4914, 5460): SkyBot's last tenth (5,460 trials, n = 546)


def read_seed(d: Path) -> dict:
    summ = json.loads((d / "summary.json").read_text())
    with open(d / "episodes.csv") as f:
        rows = list(csv.DictReader(f))
    ret = [float(r["return"]) for r in rows]
    if summ.get("steps") != STEPS or len(ret) != STEPS:
        raise ValueError(f"incomplete: summary steps {summ.get('steps')}, {len(ret)} trials (want {STEPS})")
    if any(abs(x) != 1 for x in ret) or {r["cue"] for r in rows} != {"red", "blue"}:
        raise ValueError("a return other than +-1, or a cue missing")
    n = len(ret) // 10
    blocks = [st.mean(ret[i:i + BLOCK]) for i in range(0, len(ret) - BLOCK + 1, BLOCK)]
    learned = next((i for i, b in enumerate(blocks) if b > 0.9), None)
    return {"first": round(st.mean(ret[:n]), 3), "last": round(st.mean(ret[-n:]), 3),
            "matched_skybot_last_tenth": round(st.mean(ret[MATCHED[0]:MATCHED[1]]), 3),
            "learned_at_trial": None if learned is None else learned * BLOCK,
            "breaks_after_learning": 0 if learned is None else sum(b < BAR for b in blocks[learned + 1:]),
            "seconds": summ.get("seconds"), "host": summ.get("host")}


def main(root: str) -> int:
    out, lasts = {"seeds": {}}, []
    for s in SEEDS:
        try:
            r = read_seed(Path(root) / f"sb3maze_s{s}")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            out["seeds"][s] = {"error": repr(e)}
            continue
        r["pass"] = r["last"] > BAR
        out["seeds"][s] = r
        lasts.append(r["last"])
    out["complete"] = len(lasts) == len(SEEDS)
    out["passing_seeds"] = sum(x > BAR for x in lasts)
    out["sb3_holds"] = bool(out["complete"] and out["passing_seeds"] >= 2)
    out["next"] = ("standard PPO holds the visible control: the breaks are in SkyBot's learner" if out["sb3_holds"]
                   else "standard PPO does not hold it either: the task's setup is the first suspect" if out["complete"]
                   else "incomplete")
    print(json.dumps(out, indent=1))
    return 0 if out["complete"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
