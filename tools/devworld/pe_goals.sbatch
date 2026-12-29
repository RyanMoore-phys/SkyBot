#!/bin/bash
#SBATCH --job-name=pe_goals
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=3000
#SBATCH --time=7-00:00:00
#SBATCH --array=1-3%1
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/pe_%x_%A_%a.out
# GOV-038 3.5 (P-E, MODE=goals: SkyBot chooses its own goals) and 3.6 (P-G, MODE=plannable: the inverse-dynamics lesson).
# One seed a task, every arm of a seed in one process from the same newborn. Needs about 2.3 GB of GPU memory: it waits for it.
set -euo pipefail
S=$SLURM_ARRAY_TASK_ID
MODE=${MODE:-goals}
T=${TREE:?set TREE to an immutable code tree}
PY=/workspace/devai/venv_py315/bin/python
R=/srv/openmc/skybot/reftest_20261123/runs
export MUJOCO_GL=egl OMP_NUM_THREADS=2 PYTHONPATH=.
cd "$T"
case $MODE in
  goals)     OUT=$R/pe_s$S; TEST=_play_goals_smoke; CMD="tools/devworld/play_goals.py" ;;
  plannable) OUT=$R/pg_s$S; TEST=_plannable_smoke; CMD="tools/devworld/plannable.py train" ;;
  *) echo "MODE goals|plannable" >&2; exit 2 ;;
esac
[ ! -d "$OUT" ] || mv "$OUT" "${OUT}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2600 ]; do echo "waiting for GPU memory"; sleep 60; done
if [ "$S" = 1 ]; then $PY tests/devworld/$TEST.py; fi
/usr/bin/time -v -o "$R/$(basename "$OUT").time" $PY $CMD --seed "$S" --out "$OUT"
echo PE_DONE
