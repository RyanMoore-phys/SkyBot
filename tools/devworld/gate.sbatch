#!/bin/bash
#SBATCH --job-name=gate
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=1000
#SBATCH --time=01:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/gate_%x_%j.out
# A gate or a score between queued tests (tools/devworld/gates.py, or another reader named in RUN). TREE=<code tree> RUN="tools/devworld/gates.py lb4 DIR"
set -uo pipefail
cd "${TREE:?}" || exit 1; export PYTHONPATH=.:tools CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
IFS=';' read -ra all <<< "${RUN:?}"
for r in "${all[@]}"; do /workspace/devai/venv_py315/bin/python $r || exit 1; done
