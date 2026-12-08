#!/usr/bin/env python3
"""Reader for the 5-seed confirmation of the RES-019 fix (RES-019 section 8.4, registered before the run; owner
2026-12-07: "go ahead with the 5-seed confirmation of the fix").

    python3 tools/reftest/fx5_check.py RUNS_ROOT [--prefix fx5_tour_s] [--posctl posctl_fx_20261207b_code_s1]
                                                 [--decisions 32768] [--seeds 5]

Per seed, RUNS_ROOT/<prefix><seed> holds one tour (tools/reftest/fx_tour.sbatch: one brain, maze -> basic -> maze,
32,768 decisions each), scored by the SAME registered checks as section 8 (tools/reftest/fx_check.py):
  C1 maze, first visit: last tenth above +0.5, and once a tenth is above +0.5 no later tenth is below;
  C2 basic, after the maze: last tenth above -50;
  C3 maze, second visit: last tenth above +0.5.
A seed PASSES when C1, C2 and C3 all hold. The tree's positive control (C4, posctl.json "pass") is read once.

CONFIRMED when at least 4 of 5 seeds pass AND C4 passes (the claim rule's 4 of 5; ASS-007). Each check is a bar a
learner either clears or not, so there is no A/A floor to subtract: the floor's role is played by the fixed bars, which
the old default cleared on the maze in 1 of 9 seeds (ASS-043).
DESCRIPTIVE: per seed tenths, the first tenth of the second maze (kept across the switch), and the reference PPO's
basic mean over the last 10 % of the budget (RUNS_ROOT/ppo_ref_basic_s{1,2,3}).
Exit 0 when every input is readable, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fx_check import BASIC_BAR, MAZE_BAR, keeps, ref_basic, ref_window, tenths  # noqa: E402

NEEDED = 4


def seed_result(run: Path) -> dict:
    ma, bs, mb = (tenths(run / f"returns_{k}.jsonl") for k in ("maze_a", "basic", "maze_b"))
    r = {"maze_a_tenths": ma, "basic_tenths": bs, "maze_b_tenths": mb,
         "C1": bool(ma[-1] > MAZE_BAR and keeps(ma, MAZE_BAR)),
         "C2": bool(bs[-1] > BASIC_BAR),
         "C3": bool(mb[-1] > MAZE_BAR),
         "maze_b_first_tenth_kept": mb[0]}
    r["pass"] = r["C1"] and r["C2"] and r["C3"]
    return r


def main(root: str, prefix: str = "fx5_tour_s", posctl: str = "posctl_fx_20261207b_code_s1",
         decisions: int = 32768, seeds: int = 5) -> int:
    R = Path(root)
    out = {"seeds": {}}
    try:
        for s in range(1, seeds + 1):
            out["seeds"][str(s)] = seed_result(R / f"{prefix}{s}")
        pc = json.loads((R / posctl / "posctl.json").read_text())
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        out.update(complete=False, error=repr(e))
        print(json.dumps(out, indent=1))
        return 1
    n = sum(v["pass"] for v in out["seeds"].values())
    out["passing_seeds"] = n
    out["needed"] = NEEDED
    out["C4_posctl_pass"] = bool(pc.get("pass"))
    out["posctl_last_tenth"] = pc.get("last_tenth")
    out["reference_window"] = list(ref_window(decisions))
    out["reference_basic_at_budget"] = ref_basic(R, ref_window(decisions))
    out["complete"] = True
    out["fix_confirmed"] = bool(n >= NEEDED and out["C4_posctl_pass"])
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--prefix", default="fx5_tour_s")
    ap.add_argument("--posctl", default="posctl_fx_20261207b_code_s1")
    ap.add_argument("--decisions", type=int, default=32768)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    sys.exit(main(a.root, a.prefix, a.posctl, a.decisions, a.seeds))
