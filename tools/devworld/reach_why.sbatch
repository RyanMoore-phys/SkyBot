#!/bin/bash
#SBATCH --job-name=reach_why
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=12000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/reach_why_%x_%j.out
# GOV-038 3.9.19: 3.9.4's questions (tools/devworld/reach_seen_probe.py, unchanged) asked of the kept brains of 3.9.18, on the processor. TREE  LIFE=plain_s6
set -uo pipefail
T=${TREE:?}; L=/srv/openmc/skybot/reftest_20261123/runs/reach_young/${LIFE:?}; O=/srv/openmc/skybot/reftest_20261123/runs/reach_why; mkdir -p $O; cd "$T" || exit 1
export MUJOCO_GL=egl PYTHONPATH=.:tools OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
/usr/bin/time -v -o "$O/$LIFE.time" /workspace/devai/venv_py315/bin/python tools/devworld/reach_seen_probe.py "$L" --out "$O/$LIFE.json" || exit 1
echo WHY_DONE
