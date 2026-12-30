#!/bin/bash
#SBATCH --job-name=collapse
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=3000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-039 8.31: where a collapse starts, and whether it follows seed 5's life or its brain. Throwaway copies of throwaway brains.
#   TREE  MODE=replay  FROM=<kept study .pt>  STOP=<lesson>  KEEP=A:B  NAME                 the processor, lesson for lesson
#   TREE  MODE=gain    LIFE=5|6|7  NAME  BRAINS="a.pt b.pt ..."                               the processor
#   TREE  MODE=swap    LIFE=5|6|7  BRAIN=5|6|7  NAME                                          the card: --gres=vram:1500 --cpus-per-task=3 --mem=4500
set -uo pipefail
cd "${TREE:?}" || exit 1; n=${NAME:?}; PY=/workspace/devai/venv_py315/bin/python; D=/mnt/temp_drive/skybot_diary_dev
B=/srv/openmc/skybot/reftest_20261123/runs; o=$B/collapse/$n; s=${LIFE:-5}; d=$B/lb34/s${s}_d100
[ -e "$o" ] && mv "$o" "${o}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}"; mkdir -p "$o"
export PYTHONPATH=.:tools:tools/devworld PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
b=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['brain'])" "$d/truth_1.json") || exit 1
G="--diary $D --brain $b --moments 20000 --delay 100 --seed $s"
case ${MODE:?} in
replay) export CUDA_VISIBLE_DEVICES=
  /usr/bin/time -v -o "$o/time.txt" $PY tools/devworld/collapse_where.py replay --out "$o/where.npz" --keep "${KEEP:?}" -- --log "$o/lessons.npz" --from "${FROM:?}" --stop "${STOP:?}" -- learn $G --truth "$d/truth_1.jsonl" --wm "$d/wm.pt" --way right --steps 20000 --out "$o/wm.pt" || exit 1 ;;
gain) export CUDA_VISIBLE_DEVICES=
  /usr/bin/time -v -o "$o/time.txt" $PY tools/devworld/collapse_where.py gain --lb34 "$B/lb34" --life "$s" --out "$o/gain.json" ${BRAINS:?} || exit 1 ;;
swap) export OMP_NUM_THREADS=3
  /usr/bin/time -v -o "$o/time.txt" $PY tools/devworld/lesson_watch.py --log "$o/lessons.npz" -- learn $G --truth "$d/truth_1.jsonl" --wm "$B/lb34/s${BRAIN:?}_d100/wm.pt" --way right --steps 20000 --out "$o/wm.pt" || exit 1
  CUDA_VISIBLE_DEVICES= $PY tools/devworld/blind.py lamp "$B/lb34" "$s" "$o/wm.pt" | tee "$o/sees.json" || exit 1 ;;
*) exit 1 ;;
esac
echo COLLAPSE_DONE
