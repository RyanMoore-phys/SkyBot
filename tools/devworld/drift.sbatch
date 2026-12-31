#!/bin/bash
#SBATCH --job-name=drift
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=4000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/drift_%x_%j.out
set -euo pipefail
cd "${TREE:?}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH=.:tools/devworld
py=/workspace/devai/venv_py315/bin/python
base=/srv/openmc/skybot/reftest_20261123/runs
if [[ ${ARM:?} == dry ]]; then
    "$py" tests/devworld/_drift_smoke.py
fi
"$py" -u tools/devworld/drift.py "$base" "${OUT:?}" "$ARM" --case "${CASE:-C}"
echo DRIFT_DONE
