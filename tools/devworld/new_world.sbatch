#!/bin/bash
#SBATCH --job-name=neww
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=6000
#SBATCH --gres=vram:2400
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/neww_%x_%j.out
# GOV-038 3.12: does experience help in a world never seen? Throwaway brains.
#   WAY=grow SEED=5                               a brain's life of 10,240 decisions in the UNRELATED world (kept)
#   WAY=raised|newborn|elsewhere CHANGE=ball|table|arm SEED=5     an exam in the changed world, 2,560 decisions there, an exam, 2,560 more, an exam
#   KIND=five (GOV-038 3.27): every way of growing up learns as the brains of 3.22 did (opened eye, cure, half of each lesson new, goals by learning progress); RAISED holds five_sSEED,
#       links to their first world
#   LIMIT=2|100 RECORD=true|false = how WM2 studies, the same in every arm (GOV-039 8.21)
#   TREE, RAISED=<folder of the kept reach lives, KIND_sSEED>, KIND=young|plain.   DRY=1: a few minutes, never a result
set -uo pipefail
T=${TREE:?}; w=${WAY:?}; s=${SEED:?}; c=${CHANGE:-none}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
K=${KIND:-$(cat $B/runs/reach_kind.txt)}      # which kept brains reach (gates.py reach), unless told
O=${OUT:-$B/runs/new_world${DRY:+_dry}}; L=$O/${w}_${c}_s$s; [ "$w" = grow ] && L=$O/grow_${K}_s$s
cd "$T" || exit 1
export PYTHONPATH=.:tools MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
room() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2400 ]; do sleep 30; done; }
[ ! -d "$L" ] || mv "$L" "${L}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$L/games" "$L/out"
SEGS=5 STUDY=128; [ "$w" = grow ] && SEGS=20; [ -n "${DRY:-}" ] && SEGS=2 STUDY=16
case $K in young) sw=", birth: 2000, touch_young: 5120" ;; plain) sw=", birth: 2000" ;; five) sw= ;; *) echo "KIND is young, plain or five"; exit 2 ;; esac
case $c in none) world="" ;; ball) world="world: {ball_rgb: [0.1, 0.25, 0.9]}" ;; table) world="world: {table_rgb: [0.35, 0.42, 0.5]}" ;; arm) world="world: {forearm: 0.26}" ;; *) exit 2 ;; esac
[ "$w" = grow ] && world="place: rails"
AGAIN=0; [ "$K" = five ] && AGAIN=10      # the brains of 3.22 lived their first world with seed s + 1000: the same balls again would favour them (3.27.1)
EYE=false; [ "$K" = five ] && EYE=true && export PORT_RING=30000 PORT_NDS='{"fraction":0.5,"window_rows":'"$([ -n "${DRY:-}" ] && echo 256 || echo 2048)"'}'
if [ "$K" = five ]; then
  W=table; [ "$w" = grow ] && W=rails
  $PY tools/devworld/one_brain.py game --world $W --change "$c" --seed "$s" --log "$L/returns.jsonl" --out "$L/games/reach_seen.yaml" ${DRY:+--dry} || exit 1
else
sed "s#^game:#game:\n  return_log: $L/returns.jsonl\n  ${world:-ball: seen}#; s#touch: 6}#touch: 6$sw}#" configs/games/body/reach_seen.yaml > "$L/games/reach_seen.yaml"
grep -qF "touch: 6$sw}" "$L/games/reach_seen.yaml" && grep -qF "${world:-ball: seen}" "$L/games/reach_seen.yaml" || { echo "the switches are not in the life's own config"; exit 1; }
fi
case $w in raised) from=${RAISED:?}/${K}_s$s ;; elsewhere) from=$O/grow_${K}_s$s ;; *) from="" ;; esac
if [ -n "$from" ]; then cp -r "$from/out/brain" "$L/out/brain" && rm -rf "$L/out/brain/logs/checkpoints/replay_buffer" "$L/out/brain/logs/saves" || exit 1; fi      # all three study only the new world
must=--not-blind; [ -n "${DRY:-}" ] && must=
look() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=.:tools:tools/devworld $PY tools/devworld/sight.py "$2" --world-of "$3" --out "$L/$1.json" ${4:-} || { echo "this brain does not see, or could not be asked"; exit 1; }; }      # GOV-038 3.10.5
limit() { grep -q "\"grad_clip\": ${LIMIT}[,.}]" "$L/out/brain/logs/checkpoints/world_model_arch.json" || { echo "the limit did not reach WM2"; exit 1; }; }
live() {      # a stretch of life; every stretch has balls of its own, the same for all three ways of growing up
  room
  OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO \
    PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_seen"},"world_model":{"batch_size":4,"wm2":{"record":'"${RECORD:?}"',"grad_clip":'"${LIMIT:?}"',"scene_token":false,"open_eye":'"$EYE"'}}}' \
    PORT_GAMES_DIR=$L/games PORT_TRAIN_ITERS=$STUDY /usr/bin/time -v -o "$L/time_$1.txt" $PY tools/brain_portability.py tour --order reach_seen \
    --seed "$((s + 1000 * ($1 + AGAIN)))" --out "$L/out" --keep > "$L/log_$1.txt" 2>&1      # its own verdict asks whether drawing got better in this stretch: not asked here (3.27.2)
  $PY tools/devworld/one_brain.py finished "$L" --segs "$SEGS" || { echo "the life failed"; tail -n 5 "$L/log_$1.txt"; exit 1; }
}
exam() { room; OMP_NUM_THREADS=2 $PY tools/devworld/new_world.py exam "$L" --change "$c" --seed "$s" --out "$L/exam_$1.json" ${DRY:+--dry} || exit 1; }
if [ "$w" = grow ]; then live 1; limit; look sight "$L" "$L" $must; echo NEWW_DONE; exit 0; fi
[ "$w" = raised ] && look sight_0 "$from" "$from" $must      # in the world it grew up in: a new colour is the test, not blindness
[ -n "$from" ] && exam 0
live 1; exam 1; $PY tools/devworld/one_brain.py door "$L/out/brain" || exit 1      # no clip may run from one stretch into the next
live 2; exam 2; limit; look sight "$L" "$L"; [ "$w" = raised ] && look sight_old "$L" "$from"
need=1; [ -n "$from" ] && need=2      # both stretches write to the one run.log: a raised brain wakes twice, a newborn once
n=$(grep -c "body planner resumed" "$L/out/run.log"); [ "$n" = "$need" ] || { echo "the brain woke with its planner $n times, not $need"; exit 1; }
rm -rf "$L/out/brain/logs/checkpoints/replay_buffer" "$L/out/brain/logs/saves"
echo NEWW_DONE
