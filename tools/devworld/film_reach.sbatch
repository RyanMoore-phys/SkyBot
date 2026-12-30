#!/bin/bash
#SBATCH --job-name=film_reach
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=5000
#SBATCH --gres=vram:2400
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/film_reach_%j.out
# README footage: one more life with the settings of GOV-038 3.8.2's studied lives, its diary on, so that the clip shows moments SkyBot lived.
# NOT a counted test: one life, on a later tree. DRY=1: a few minutes on the processor, to see that every line runs.
#   TREE=<code tree> SEED=11
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python
O=/srv/openmc/skybot/reftest_20261123/runs/film_reach${DRY:+_dry}_s$s; R=/mnt/temp_drive/skybot_diary/film${DRY:+_dry}_$SLURM_JOB_ID
[ ! -d "$O" ] || mv "$O" "${O}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$O/games" "$R"; cd "$T" || exit 1
SEGS=20 STUDY=128; [ -n "${DRY:-}" ] && { SEGS=1 STUDY=1; export PORT_DEVICE=cpu CUDA_VISIBLE_DEVICES=; }
export PYTHONPATH=.:tools MUJOCO_GL=egl OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 PORT_IMAGE=64 \
  PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_TRAIN_ITERS=$STUDY PORT_GAMES_DIR=$O/games \
  PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"film_reach"},"world_model":{"batch_size":4,"wm2":{"record":true}},"diary":{"enabled":true,"root":"'$R'"}}'
sed "s#^game:#game:\n  return_log: $O/returns.jsonl#; s#body_planner: {enabled: true}#body_planner: {enabled: true, birth: 2000}#" \
  configs/games/body/reach_imagine.yaml > "$O/games/reach_imagine.yaml"
grep -q "birth: 2000" "$O/games/reach_imagine.yaml" || exit 1
/usr/bin/time -v -o "$O/time.txt" $PY tools/brain_portability.py tour --order reach_imagine --seed "$s" --out "$O/out" --keep > "$O/log.txt" 2>&1 \
  || { echo "the life failed"; tail -n 5 "$O/log.txt"; exit 1; }
pages=$(find "$R" -name '*.dy' -size +0 | wc -l); wc -l "$O/returns.jsonl"; echo "$pages pages in the diary"
[ "$pages" -gt 0 ] || { echo "the life kept no page: there is nothing to film"; exit 1; }
echo "$R" > "$O/diary.txt"; echo FILM_DONE
