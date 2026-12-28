#!/bin/bash
#SBATCH --job-name=gentle_gate
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=1500
#SBATCH --time=01:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/gate_%x_%j.out
# ASS-047 5.2: open only if TOUR learned `basic` after the maze (fx_check.py's C2) and its maze began at 0.75 or more on return.
cd /srv/openmc/skybot/reftest_20261123
/workspace/devai/venv_py315/bin/python /srv/openmc/skybot/code/fixd_20261221_code/tools/reftest/fx_check.py runs --tour "${TOUR:?}" --decisions 32768 | /workspace/devai/venv_py315/bin/python -c '
import json, sys
t = sys.stdin.read(); d = json.JSONDecoder().raw_decode(t[t.index("{"):])[0]
ok = bool(d["complete"] and d["C2_basic_learns_after_maze"] and d["maze_b_first_tenth_kept"] >= 0.75)
print("GATE basic", "OPEN" if ok else "CLOSED", d["basic_tenths"][-1], d["maze_b_first_tenth_kept"]); sys.exit(0 if ok else 1)'
