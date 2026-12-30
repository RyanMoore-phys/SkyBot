#!/bin/bash
#SBATCH --job-name=seen_rest
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=12000
#SBATCH --gres=vram:2150
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/seen_rest_%j.out
# GOV-038 3.9.12: how long WM2 must rest (tools/devworld/reach_seen_rest.py, copied beside this script with reach_seen_few.py and reach_seen_probe.py).
# SEED=2|4; DRY=1: a few balls, to see that every line runs, never a result.
set -uo pipefail
T=${TREE:?set TREE to the tree the life was lived in}; s=${SEED:?}
PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
L=$B/runs/reach_seen_keep_s$s/seen_s$s
cd "$T" || exit 1
export MUJOCO_GL=egl PYTHONPATH=.:tools OMP_NUM_THREADS=2
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2300 ]; do sleep 30; done
/usr/bin/time -v -o "$L/rest${DRY:+_dry}.time" $PY $B/rw/reach_seen_rest.py "$L" --out "$L/rest${DRY:+_dry}.json" ${DRY:+--dry} || exit 1
echo REST_DONE
