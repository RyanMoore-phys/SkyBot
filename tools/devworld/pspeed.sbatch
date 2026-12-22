#!/bin/bash
#SBATCH --job-name=p_speed
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=4500
#SBATCH --time=7-00:00:00
#SBATCH --array=1-3%1
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/pspeed_%A_%a.out
# GOV-038 3.7 (P-S): does WM2 learn the arm as well when its training clips are cut into pieces of 8 walked side by side, one moment
# compiled? The same 50,000 babbling decisions, seeds and 20,000 updates as P-A's runs, which are the control; both read on the same targets.
set -euo pipefail
S=$SLURM_ARRAY_TASK_ID
T=${TREE:?set TREE to an immutable code tree}
PY=/workspace/devai/venv_py315/bin/python
R=/srv/openmc/skybot/reftest_20261123/runs
OUT=$R/ps_s$S
export MUJOCO_GL=egl OMP_NUM_THREADS=4 PYTHONPATH=.
cd "$T"
[ -d "$OUT" ] && mv "$OUT" "${OUT}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}"
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2600 ]; do echo "waiting for GPU memory"; sleep 60; done
if [ "$S" = 1 ]; then $PY tests/world_model/_wm2_speed_smoke.py; fi
/usr/bin/time -v -o "$R/ps_s$S.time" $PY tools/devworld/reach_plan.py --babble 50000 --steps 20000 --seed "$S" --eval 2 --stride 8 --compile --out "$OUT"
$PY tools/devworld/body_match.py "$OUT" --seed "$S" --arms body --out "$OUT/fast.json"
$PY tools/devworld/body_match.py "$R/pa_reach_b50000_s$S" --seed "$S" --arms body --out "$OUT/plain.json"
echo PS_DONE
