#!/bin/bash
#SBATCH --job-name=study_on
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=6000
#SBATCH --gres=vram:1500
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/study_%x_%j.out
# GOV-038 3.10.7: a finished life's WM2 studies on, and its sight is asked every 1,000 lessons.   TREE  LIFE=<life folder>  NAME=<name>  [START=<snap_N.pt>]  [LESSONS=20000]  [HARDER=8] (GOV-038 3.15)  [MORE="--open-eye --newborn --seed 2"] (3.17)
set -uo pipefail
T=${TREE:?}; L=${LIFE:?}; o=/srv/openmc/skybot/reftest_20261123/runs/study_on/${NAME:?}; PY=/workspace/devai/venv_py315/bin/python
[ ! -e "$o" ] || mv "$o" "${o}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }; mkdir -p "$o"; cd "$T" || exit 1
export PYTHONPATH=.:tools:tools/devworld PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OMP_NUM_THREADS=3 /usr/bin/time -v -o "$o/time.txt" $PY tools/devworld/study_on.py "$L" --into "$o" ${START:+--from "$START"} --lessons "${LESSONS:-20000}" --every "${EVERY:-1000}" ${HARDER:+--harder $HARDER} ${MORE:-} || exit 1
ls "$o"/snap_*.pt | CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 xargs -P 4 -I{} sh -c 'f={}; '"$PY tools/devworld/sight.py $L"' --at $f --out ${f%.pt}.json' || exit 1
grep "Maximum resident" "$o/time.txt"; echo STUDY_ON_DONE
