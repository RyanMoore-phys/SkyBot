#!/bin/bash
#SBATCH --job-name=hidden
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=6000
#SBATCH --gres=vram:2400
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/hidden_%x_%j.out
# GOV-038 3.13: a kept brain that reaches lives 10,240 decisions more, WAY=lids (every second ball gets covered; only its hand uncovers it) or WAY=table (the world it
# knows), and is examined before and after: which of two equal lids does it lift? Throwaway brains.
#   LIMIT=2|100 RECORD=true|false = how WM2 studies, the same in every arm (GOV-039 8.21)
#   TREE, WAY, SEED, RAISED=<folder of the kept reach lives, KIND_sSEED>, KIND=young|plain.   DRY=1: a few minutes, never a result
set -uo pipefail
T=${TREE:?}; w=${WAY:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
K=${KIND:-$(cat $B/runs/reach_kind.txt)}      # which kept brains reach (gates.py reach), unless told
O=${OUT:-$B/runs/hidden${DRY:+_dry}}; L=$O/${w}_s$s; from=${RAISED:?}/${K}_s$s
cd "$T" || exit 1
export PYTHONPATH=.:tools MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
room() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2400 ]; do sleep 30; done; }
[ ! -d "$L" ] || mv "$L" "${L}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$L/games" "$L/out"
case $K in young) sw=", birth: 2000, touch_young: 5120" ;; plain) sw=", birth: 2000" ;; *) echo "KIND is young or plain"; exit 2 ;; esac
case $w in lids|table) ;; *) echo "WAY is lids or table"; exit 2 ;; esac
sed "s#^game:#game:\n  return_log: $L/returns.jsonl\n  place: $w#; s#touch: 6}#touch: 6$sw}#" configs/games/body/reach_seen.yaml > "$L/games/reach_seen.yaml"
grep -qF "touch: 6$sw}" "$L/games/reach_seen.yaml" && grep -qF "place: $w" "$L/games/reach_seen.yaml" || { echo "the switches are not in the life's own config"; exit 1; }
cp -r "$from/out/brain" "$L/out/brain" || exit 1
must=--not-blind; [ -n "${DRY:-}" ] && must=
look() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=.:tools:tools/devworld $PY tools/devworld/sight.py "$2" --world-of "$3" --out "$L/$1.json" ${4:-} || { echo "this brain does not see, or could not be asked"; exit 1; }; }      # GOV-038 3.10.5
limit() { grep -q "\"grad_clip\": ${LIMIT}[,.}]" "$L/out/brain/logs/checkpoints/world_model_arch.json" || { echo "the limit did not reach WM2"; exit 1; }; }
exam() { room; OMP_NUM_THREADS=2 $PY tools/devworld/hidden.py exam "$L" --seed "$s" --wait "$2" --out "$L/hidden_$1.json" ${DRY:+--dry} || exit 1; }
look sight_0 "$from" "$from" $must; exam before 0
EYE=$($PY -c "import json, sys; print(str(bool(json.load(open(sys.argv[1])).get('open_eye', False))).lower())" "$L/out/brain/logs/checkpoints/world_model_arch.json") || exit 1      # it wakes only with the eye it was saved with (GOV-038 3.25)
SEGS=20 STUDY=128; [ -n "${DRY:-}" ] && SEGS=2 STUDY=16
room
OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO \
  PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_seen"},"world_model":{"batch_size":4,"wm2":{"record":'"${RECORD:?}"',"grad_clip":'"${LIMIT:?}"',"scene_token":false,"open_eye":'"$EYE"'}}}' \
  PORT_GAMES_DIR=$L/games PORT_TRAIN_ITERS=$STUDY /usr/bin/time -v -o "$L/time.txt" $PY tools/brain_portability.py tour --order reach_seen \
  --seed "$((s + 3000))" --out "$L/out" --keep > "$L/log.txt" 2>&1 || { echo "the life failed"; tail -n 5 "$L/log.txt"; exit 1; }
grep -q "body planner resumed" "$L/out/run.log" || { echo "the raised brain did not carry over"; exit 1; }
[ "$w" = table ] || grep -q '"lifted": "' "$L/returns.jsonl" || { echo "no lid was ever lifted in this life"; exit 1; }
exam after 0; exam after_wait10 10; limit; look sight "$L" "$from"
rm -rf "$L/out/brain/logs/checkpoints/replay_buffer" "$L/out/brain/logs/saves"
echo HIDDEN_DONE
