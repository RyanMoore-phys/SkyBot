#!/bin/bash
#SBATCH --job-name=longer_stay
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=14000
#SBATCH --gres=vram:2700
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-038 3.24.4: a brain of 3.22 stays on in the rich play world, three stays more. A copy; nothing in the life it comes from is changed.
#   TREE=<code tree> SEED=5   [FROM=<folder of whole lives>] [OUT=<folder>]   DRY=1: a few minutes, never a result
# The settings of one_brain.sbatch, line for line, but for the memory: 36,000 moments a stream hold the whole life. A requeued job goes on from the last stay it finished.
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
F=${FROM:-$B/runs/one_brain${DRY:+_dry}}/life_s$s; L=${OUT:-$B/runs/longer_stay${DRY:+_dry}}/life_s$s; cd "$T" || exit 1
[ -z "${DRY:-}" ] || [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] || [ ! -e "$L" ] || mv "$L" "${L}_old_$(date +%s)" || exit 1
mkdir -p "$L"; [ -s "$L/code.txt" ] || basename "$T" > "$L/code.txt"
[ "$(cat "$L/code.txt")" = "$(basename "$T")" ] || { echo "this life began on $(cat "$L/code.txt"), not on $(basename "$T")"; exit 1; }
for n in 3_lids 4_play; do [ -e "$L/$n" ] || { [ -e "$F/$n/lived" ] && ln -s "$F/$n" "$L/$n"; } || { echo "no $n to go on from"; exit 1; }; done
export PYTHONPATH=.:tools:tools/devworld MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEGS=20 STUDY=128 SNAP=2000 NEW=2048; [ -n "${DRY:-}" ] && SEGS=2 STUDY=64 SNAP=100 NEW=256
names=(x x x 4_play 5_play 6_play 7_play); M=36000
for k in 5 6 7; do
  d=$L/${names[$((k - 1))]}; old=$L/${names[$((k - 2))]}
  [ ! -e "$d/lived" ] || continue
  [ ! -e "$d" ] || mv "$d" "${d}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
  mkdir -p "$d/games" "$d/snaps" "$d/out/brain/logs"
  $PY tools/devworld/one_brain.py game --world play --seed "$s" --log "$d/returns.jsonl" --out "$d/games/reach_seen.yaml" ${DRY:+--dry} || exit 1
  for x in "$old"/out/brain/*; do [ "${x##*/}" = logs ] || cp -r "$x" "$d/out/brain/" || exit 1; done
  for x in "$old"/out/brain/logs/*; do [ "${x##*/}" = saves ] || cp -r "$x" "$d/out/brain/logs/" || exit 1; done
  $PY tools/devworld/one_brain.py door "$d/out/brain" || exit 1
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2400 ]; do sleep 10; done
  OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_RING=$M \
    PORT_NDS='{"fraction":0.5,"window_rows":'"$NEW"'}' \
    PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_seen"},"world_model":{"batch_size":4,"buffer_persist_max_gb":4.0,"wm2":{"record":true,"scene_token":false,"open_eye":true}}}' \
    PORT_GAMES_DIR=$d/games PORT_TRAIN_ITERS=$STUDY /usr/bin/time -v -o "$d/time.txt" $PY tools/devworld/lesson_watch.py --log "$d/lessons.npz" --snap $SNAP --into "$d/snaps" --life -- \
    tour --order reach_seen --seed "$((s + 1000 * k))" --out "$d/out" --keep > "$d/log.txt" 2>&1
  $PY tools/devworld/one_brain.py lived "$d" --stretch "$k" --memory "$M" ${DRY:+--dry} || { echo "the life failed in $d"; tail -n 8 "$d/log.txt"; exit 1; }
  # the memory must still hold the whole life: nothing of it may have been pushed out
  n=$($PY -c 'import numpy as np, sys; print(len(np.load(sys.argv[1], mmap_mode="r")))' "$d/out/brain/logs/checkpoints/replay_buffer/stream_0/dones.npy")
  [ "$n" = $((k * SEGS * 256)) ] || { echo "the memory holds $n moments a stream, not $((k * SEGS * 256))"; exit 1; }
  touch "$d/lived"; echo "$(date -u +%H:%M) stayed: $(grep WATCHED "$d/log.txt")"
done
OMP_NUM_THREADS=2 $PY tools/devworld/rich_study.py stay "$L" --seed "$s" --out "$L/stay.json" ${DRY:+--dry} || exit 1
for n in 4_play 7_play; do CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY tools/devworld/sight.py "$L/$n" --world-of "$F/1_table" --out "$L/sight_ball_$n.json" || exit 1; done      # told: is the first table's ball still seen
echo LONGER_STAY_DONE
