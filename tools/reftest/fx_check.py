#!/usr/bin/env python3
"""Reader for the fix check (RES-019 section 8, registered before the run; owner 2026-12-07: "Please fix SkyBot first.
After you have fixed it, please confirm there are no more issues with the learning. Compare it at ViZDoom basic").

    python3 tools/reftest/fx_check.py RUNS_ROOT [--tour NAME] [--posctl NAME] [--decisions N]

Defaults are the 8,192-decision check of section 8 (fx_tour_s1, posctl_fx_20261207_code_s1, 8192). RES-019 8.2 re-runs it at
32,768 decisions with the same bars; --decisions moves only the reference window to the last 10 % of that budget.

Reads RUNS_ROOT/fx_tour_s1 (tools/reftest/fx_tour.sbatch: one brain, maze -> basic -> maze, 8,192 decisions each), the
fixed tree's positive control RUNS_ROOT/posctl_fx_20261207_code_s1/posctl.json, and the reference PPO's basic runs
(RUNS_ROOT/ppo_ref_basic_s{1,2,3}/episodes.csv) for comparison. Per leg, the trained episodes (held-out random-play rows
dropped, as rung_survey_check.trained_rows does) are cut into tenths in file order.

REGISTERED CHECKS (one seed: a check of the fix, not a claim):
  C1 maze, first visit: learns AND keeps it: last tenth above +0.5, and once a tenth is above +0.5 no later tenth is below.
  C2 basic, after the maze: learns a new game: last tenth above -50 (the positive control's bar).
  C3 maze, second visit: relearns: last tenth above +0.5. The FIRST tenth (what was kept across the switch) is reported.
  C4 the fixed tree's positive control passes (fresh brain, basic, 8,192 decisions; posctl.json "pass").
  NO LEARNING ISSUE FOUND if C1 to C4 all hold.
DESCRIPTIVE: basic beside the reference PPO at the same budget (its mean over episodes ending in decisions 7,372-8,192),
and beside the old default's positive control (+52.17 at 8,192, a fresh brain).
Exit 0 when every input is readable, 1 otherwise.
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rung_survey_check import trained_rows  # noqa: E402

MAZE_BAR, BASIC_BAR = 0.5, -50.0
OLD_POSCTL = 52.17
REF_WINDOW = (7372, 8192)


def ref_window(decisions: int) -> tuple:
    return (int(round(decisions * 0.9)) - 1, decisions) if decisions != 8192 else REF_WINDOW


def tenths(path: Path) -> list:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows, _ = trained_rows(rows)
    ret = [float(r["return"]) for r in rows]
    if len(ret) < 20:
        raise ValueError(f"{path.name}: {len(ret)} episodes")
    n = len(ret) // 10
    return [round(st.mean(ret[i * n:(i + 1) * n]), 3) for i in range(10)]


def keeps(t: list, bar: float) -> bool:
    first = next((i for i, v in enumerate(t) if v > bar), None)
    return first is not None and all(v >= bar for v in t[first:])


def ref_basic(root: Path, window=REF_WINDOW):
    vals = []
    for s in (1, 2, 3):
        f = root / f"ppo_ref_basic_s{s}" / "episodes.csv"
        if f.exists():
            with open(f) as h:
                v = [float(r["return"]) for r in csv.DictReader(h) if window[0] <= int(float(r["timesteps"])) < window[1]]
            if v:
                vals.append(round(st.mean(v), 1))
    return vals


def main(root: str, tour: str = "fx_tour_s1", posctl: str = "posctl_fx_20261207_code_s1", decisions: int = 8192) -> int:
    R = Path(root)
    run = R / tour
    out = {}
    try:
        ma, bs, mb = (tenths(run / f"returns_{k}.jsonl") for k in ("maze_a", "basic", "maze_b"))
        pc = json.loads((R / posctl / "posctl.json").read_text())
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(json.dumps({"complete": False, "error": repr(e)}, indent=1))
        return 1
    out["maze_a_tenths"], out["basic_tenths"], out["maze_b_tenths"] = ma, bs, mb
    out["C1_maze_learns_and_keeps"] = bool(ma[-1] > MAZE_BAR and keeps(ma, MAZE_BAR))
    out["C2_basic_learns_after_maze"] = bool(bs[-1] > BASIC_BAR)
    out["C3_maze_relearned"] = bool(mb[-1] > MAZE_BAR)
    out["maze_b_first_tenth_kept"] = mb[0]
    out["C4_posctl_pass"] = bool(pc.get("pass"))
    out["posctl_last_tenth"] = pc.get("last_tenth")
    out["old_default_posctl_last_tenth"] = OLD_POSCTL
    out["decisions_per_leg"] = decisions
    out["reference_window"] = list(ref_window(decisions))
    out["reference_basic_at_8192" if decisions == 8192 else "reference_basic_at_budget"] = ref_basic(R, ref_window(decisions))
    out["complete"] = True
    out["no_learning_issue_found"] = all(out[k] for k in ("C1_maze_learns_and_keeps", "C2_basic_learns_after_maze",
                                                          "C3_maze_relearned", "C4_posctl_pass"))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--tour", default="fx_tour_s1")
    ap.add_argument("--posctl", default="posctl_fx_20261207_code_s1")
    ap.add_argument("--decisions", type=int, default=8192)
    a = ap.parse_args()
    sys.exit(main(a.root, a.tour, a.posctl, a.decisions))
