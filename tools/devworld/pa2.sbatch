#!/bin/bash
#SBATCH --job-name=pa2_body
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=3000
#SBATCH --array=1-3%1
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/pa2_%A_%a.out
# GOV-038 3.1.6 (P-A2): P-A's saved 200,000-decision models, held plans, 40 fresh targets (target seed 100 + model seed):
# the see-and-feel score, the picture score, then the mismatched-pairs control. Read-only on the models.
set -euo pipefail
S=$SLURM_ARRAY_TASK_ID
T=/srv/openmc/skybot/code/wm2pa2_20261222_code
PY=/workspace/devai/venv_py315/bin/python
R=/srv/openmc/skybot/reftest_20261123/runs
OUT=$R/pa2_s$S
[ ! -d "$OUT" ] || mv "$OUT" "${OUT}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir "$OUT"
export MUJOCO_GL=egl OMP_NUM_THREADS=2 PYTHONPATH=.
cd "$T"
[ "$S" = 1 ] && $PY tests/devworld/_body_match_smoke.py
/usr/bin/time -v -o "$OUT/time.txt" $PY tools/devworld/body_match.py "$R/pa_reach_b200000_s$S" --seed "$S" --arms body,picture --out "$OUT/true.json"
$PY tools/devworld/body_match.py "$R/pa_reach_b200000_s$S" --seed "$S" --arms body --shuffle --out "$OUT/shuffled.json"
echo PA2_DONE
