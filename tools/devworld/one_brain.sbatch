#!/bin/bash
#SBATCH --job-name=onebrain
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=10
#SBATCH --mem=12000
#SBATCH --gres=vram:3700
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-038 3.22: one brain lives in five worlds in a row and is never reset. Throwaway brains ("touch it" is an exam).
#   TREE=<code tree> SEED=5      DRY=1: a few minutes, to see that every line runs; never a result
# The same settings in every world: the opened eye, the cure for the collapse (the tree's own default), a memory that holds the whole life (PORT_RING), half of every lesson from the
# newest 2,048 moments of each stream (MEM-1). With the usual memory the brain would hardly study the third world and those after it (3.22).
# MEMORY=3000 (GOV-038 3.26): a life longer than its memory. FROM=<folder of whole lives>: it goes on from that life's first world, and only the memory is smaller from then on.
# While it lives in the next world, a copy is asked what it can do after the last one. A requeued job goes on from the last world it finished.
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
L=${OUT:-$B/runs/one_brain${DRY:+_dry}}/life_s$s; cd "$T" || exit 1
# a practice life is always a new one; a life goes on only on the code it began with
[ -z "${DRY:-}" ] || [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] || [ ! -e "$L" ] || mv "$L" "${L}_old_$(date +%s)" || exit 1
mkdir -p "$L"; [ -s "$L/code.txt" ] || basename "$T" > "$L/code.txt"
[ "$(cat "$L/code.txt")" = "$(basename "$T")" ] || { echo "this life began on $(cat "$L/code.txt"), not on $(basename "$T")"; exit 1; }
export PYTHONPATH=.:tools:tools/devworld MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEGS=20 STUDY=128 SNAP=2000 NEW=2048; [ -n "${DRY:-}" ] && SEGS=2 STUDY=64 SNAP=100 NEW=256
[ -n "${DRY:-}" ] && [ "${MEMORY:-30000}" != 30000 ] && SEGS=5 STUDY=16 NEW=768      # a practice with a small memory (MEMORY=1000, no FROM) must fill it in every world
M=${MEMORY:-30000} MX=; [ "$M" = 30000 ] || MX=',"replay_seam_margin":256,"replay_tail_guard":true'      # a full memory keeps its newest 4,192 moments out of every lesson unless told otherwise
[ -z "${FROM:-}" ] || [ -e "$L/1_table" ] || { [ -e "$FROM/life_s$s/1_table/lived" ] && ln -s "$FROM/life_s$s/1_table" "$L/1_table"; } || { echo "no first world to go on from"; exit 1; }
names=(1_table 2_rails 3_lids 4_play 5_table)
ask() {      # $1 = the stretch. Reads a finished stretch; the life never writes to that folder again
  local d=$L/${names[$(($1 - 1))]}
  OMP_NUM_THREADS=2 /usr/bin/time -v -o "$d/read.time" $PY tools/devworld/one_brain.py read "$L" --stretch "$1" --memory "$M" ${DRY:+--dry} > "$d/read.txt" 2>&1 || return 1
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY tools/devworld/sight.py "$d" --out "$d/sight.json" >> "$d/read.txt" 2>&1 || return 1
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY tools/devworld/sight.py "$d" --world-of "$L/1_table" --out "$d/sight_table.json" >> "$d/read.txt" 2>&1 || return 1
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY tools/devworld/sight.py "$d" --world-of "$L/1_table" --at "$d"/snaps/snap_*.pt --out "$d/sight_path.json" >> "$d/read.txt" 2>&1
}
pids=()
for k in 1 2 3 4 5; do
  n=${names[$((k - 1))]}; d=$L/$n; w=${n#*_}
  if [ ! -e "$d/lived" ]; then
    [ ! -e "$d" ] || mv "$d" "${d}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
    mkdir -p "$d/games" "$d/snaps" "$d/out"
    $PY tools/devworld/one_brain.py game --world "$w" --seed "$s" --log "$d/returns.jsonl" --out "$d/games/reach_seen.yaml" ${DRY:+--dry} || exit 1
    if [ "$k" -gt 1 ]; then      # a copy wakes; the brain as it was stays. Its sealed save is a second copy of the same moment and is not taken along
      mkdir -p "$d/out/brain/logs" && for x in "$L/${names[$((k - 2))]}"/out/brain/*; do [ "${x##*/}" = logs ] || cp -r "$x" "$d/out/brain/" || exit 1; done
      for x in "$L/${names[$((k - 2))]}"/out/brain/logs/*; do [ "${x##*/}" = saves ] || cp -r "$x" "$d/out/brain/logs/" || exit 1; done
      $PY tools/devworld/one_brain.py door "$d/out/brain" || exit 1
    fi
    until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2400 ]; do sleep 10; done
    # every world has balls of its own: another seed a stretch
    OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_RING=$M \
      PORT_NDS='{"fraction":0.5,"window_rows":'"$NEW"'}' \
      PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_seen"},"world_model":{"batch_size":4,"buffer_persist_max_gb":2.0'"$MX"',"wm2":{"record":true,"scene_token":false,"open_eye":true}}}' \
      PORT_GAMES_DIR=$d/games PORT_TRAIN_ITERS=$STUDY /usr/bin/time -v -o "$d/time.txt" $PY tools/devworld/lesson_watch.py --log "$d/lessons.npz" --snap $SNAP --into "$d/snaps" --life -- \
      tour --order reach_seen --seed "$((s + 1000 * k))" --out "$d/out" --keep > "$d/log.txt" 2>&1
    $PY tools/devworld/one_brain.py lived "$d" --stretch "$k" --memory "$M" ${DRY:+--dry} || { echo "the life failed in $n"; tail -n 8 "$d/log.txt"; exit 1; }
    touch "$d/lived"; echo "$(date -u +%H:%M) lived in $n: $(grep WATCHED "$d/log.txt")"
  fi
  if [ ! -s "$d/sight_path.json" ]; then ask "$k" & pids+=($!); fi
done
bad=0; for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
[ "$bad" = 0 ] || { echo "a reading failed"; tail -n 5 "$L"/*/read.txt; exit 1; }
$PY tools/devworld/one_brain.py score "$L" --seed "$s" --memory "$M" ${DRY:+--dry} || exit 1
echo ONE_BRAIN_DONE
