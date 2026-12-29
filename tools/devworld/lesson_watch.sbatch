#!/bin/bash
#SBATCH --job-name=lesson_watch
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=3000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/lesson_%x_%j.out
# GOV-039 8.18: LB-4's study again with every lesson written down (tree-local recorder). Throwaway copies of throwaway brains.
#   TREE  SEED=5|6|7  WAY=right  NAME=<name of this run>  MORE="--stop 8000"  SNAP=500 (keep the study every 500 lessons)      DEV=cuda asks --gres=vram:1500 --mem=4500; else the processor alone
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; y=${WAY:-right}; n=${NAME:?}; PY=/workspace/devai/venv_py315/bin/python
B=/srv/openmc/skybot/reftest_20261123; d=$B/runs/lb34/s${s}_d100; o=$B/runs/lesson_watch/${n}_s$s; D=/mnt/temp_drive/skybot_diary_dev
[ ! -e "$o" ] || mv "$o" "${o}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }; mkdir -p "$o"; cd "$T" || exit 1
export PYTHONPATH=.:tools/devworld PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
[ "${DEV:-cpu}" = cuda ] && export OMP_NUM_THREADS=3 || export CUDA_VISIBLE_DEVICES=
b=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['brain'])" "$d/truth_1.json") || exit 1
G="--diary $D --brain $b --moments 20000 --delay 100 --seed $s"
/usr/bin/time -v -o "$o/time.txt" $PY tools/devworld/lesson_watch.py --log "$o/lessons.npz" ${MORE:-} ${SNAP:+--snap $SNAP --into "$o"} -- learn $G --truth "$d/truth_1.jsonl" --wm "$d/wm.pt" --way "$y" --steps 20000 --out "$o/wm.pt" || exit 1
[ -e "$o/wm.pt" ] && { $PY tools/devworld/look_back.py foresee $G --truth "$d/truth_2.jsonl" --wm "$o/wm.pt" --out "$o/foresee.json" || exit 1; }
[ -e "$o/wm.pt" ] && { CUDA_VISIBLE_DEVICES= $PY $B/rw/blind.py lamp $B/runs/lb34 "$s" "$o/wm.pt" | tee "$o/sees.json" || exit 1; }
echo LESSON_DONE
