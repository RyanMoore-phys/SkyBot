#!/bin/bash
#SBATCH --job-name=wm_reread
#SBATCH --cpus-per-task=2
#SBATCH --mem=3000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node2,main
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/wm_reread_%j.out
# ASS-046 8.2 (owner 2026-12-16: "Fix measure, re-read"): gap-size permanence re-read of the saved bench models, CPU node.
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
T=/srv/openmc/skybot/code/${CODE:?}/tools/devworld
for P in ${PREFIXES:-wmb wmbs}; do
  /srv/openmc/skybot/venv_py315/bin/python $T/wm_bench_reread.py $B/runs --prefix $P --cpu \
    --novel /srv/openmc/skybot/devworld/d0b_clips_20261215.npz --out $B/runs/${P}_reread82.json
done
