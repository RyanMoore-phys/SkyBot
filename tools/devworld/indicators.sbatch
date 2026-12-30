#!/bin/bash
#SBATCH --job-name=indicators
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=8000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# ASS-050: four of GOV-041's indicators, asked of five opened-eye brains, their newborns and two blind brains; then read. Processor only.   TREE
set -uo pipefail
T=${TREE:?}; R=/srv/openmc/skybot/reftest_20261123/runs; o=$R/indicators; PY=/workspace/devai/venv_py315/bin/python
[ ! -e "$o" ] || mv "$o" "${o}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || exit 1; mkdir -p "$o"; cd "$T" || exit 1
export PYTHONPATH=.:tools:tools/devworld PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2
{ for s in 21 22 23 24 25; do echo "open_s$s open/plain_s$s"; echo "newborn_s$s open/plain_s$s --newborn"; done; echo "blind_s22 plain/plain_s22"; echo "blind_s24 plain/plain_s24"; } |
  xargs -P 4 -L 1 sh -c 'n=$0; l=$1; shift; '"/usr/bin/time -v -o $o/\$n.time $PY tools/devworld/indicators.py ask $R/eye_life/\$l --out $o/\$n.json"' "$@" > '"$o"'/$n.log 2>&1' || { tail -n 3 "$o"/*.log; exit 1; }
$PY tools/devworld/indicators.py score "$o" --out "$o/read.json" && grep -h "Maximum resident" "$o"/*.time | sort -n | tail -1 && echo INDICATORS_DONE
