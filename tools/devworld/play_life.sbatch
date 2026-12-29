#!/bin/bash
#SBATCH --job-name=play
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=6000
#SBATCH --gres=vram:2400
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/play_%x_%j.out
# ASS-047 5.3 (TOYS=lamps) and GOV-038 3.11 (TOYS=rich): one life of 10,240 decisions in the play world, choosing its goals by WAY, then read. Throwaway brains.
#   LIMIT=2|100 RECORD=true|false = how WM2 studies, the same in every arm (GOV-039 8.21)
#   TREE=<code tree> TOYS=lamps|rich WAY=progress|random SEED=11        DRY=1: a few minutes, to see that every line runs; never a result
set -uo pipefail
T=${TREE:?}; k=${TOYS:?}; w=${WAY:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
O=${OUT:-/srv/openmc/skybot/reftest_20261123/runs/play_${k}${DRY:+_dry}}; L=$O/${w}_s$s
case $w in progress|random) ;; *) echo "WAY must be progress or random (GOV-038 3.15)"; exit 2 ;; esac
cd "$T" || exit 1
export PYTHONPATH=.:tools MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
room() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2400 ]; do sleep 30; done; }
look() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=.:tools:tools/devworld $PY tools/devworld/sight.py "$2" --world-of "$3" --out "$L/$1.json" ${4:-} || { echo "this brain does not see, or could not be asked"; exit 1; }; }      # GOV-038 3.10.5
limit() {
  "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["grad_clip"] == float(sys.argv[2]) else 1)' \
    "$L/out/brain/logs/checkpoints/world_model_arch.json" "$LIMIT" || { echo "the limit did not reach WM2"; exit 1; }
}
live() {
room
[ ! -d "$L" ] || mv "$L" "${L}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$L/games"
SEGS=20 STUDY=128 BIRTH=2000 LAG=500; [ -n "${DRY:-}" ] && SEGS=4 STUDY=16 BIRTH=600 LAG=40
sed "s#^game:#game:\n  return_log: $L/returns.jsonl\n  world_seed: $s#; s#^  toys: lamps#  toys: $k#; s#wm_progress: {enabled: true}#wm_progress: {enabled: true, lag: $LAG}#; s#goals: progress}#goals: $w, birth: $BIRTH}#" \
  configs/games/body/reach_play.yaml > "$L/games/reach_seen.yaml"      # the readers look for a game of this name
sed -i 's/name: reach_play/name: reach_seen/' "$L/games/reach_seen.yaml"
grep -qF "goals: $w, birth: $BIRTH}" "$L/games/reach_seen.yaml" && grep -q "^  toys: $k$" "$L/games/reach_seen.yaml" && grep -q "lag: $LAG" "$L/games/reach_seen.yaml" \
  || { echo "the switches are not in the life's own config"; exit 1; }
SNAP=${SNAP:-5000}; mkdir -p "$L/snaps"      # every lesson is written down (the score needs it: GOV-038 3.10.6) and the brain kept every SNAP lessons; its sight is asked at each
RUN="tools/devworld/lesson_watch.py --log $L/lessons.npz --snap $SNAP --into $L/snaps ${CAP:+--cap $CAP} --life -- "
OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO \
  PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_play"},"world_model":{"batch_size":4,"wm2":{"record":'"${RECORD:?}"',"grad_clip":'"${LIMIT:?}"',"scene_token":false}}}' \
  PORT_GAMES_DIR=$L/games PORT_TRAIN_ITERS=$STUDY /usr/bin/time -v -o "$L/time.txt" $PY $RUN tour --order reach_seen \
  --seed "$s" --out "$L/out" --keep > "$L/log.txt" 2>&1 || { echo "the life failed"; tail -n 5 "$L/log.txt"; exit 1; }
room
limit
OMP_NUM_THREADS=2 $PY tools/devworld/play_life.py read "$L" --toys "$k" --seed "$s" --out "$L/play.json" \
  --settings "{\"limit\": $LIMIT, \"record\": $RECORD, \"cap\": ${CAP:-null}, \"tree\": \"$(basename "$T")\"}" || exit 1
}
# a life that ended is never lived again because its job was requeued: lives do not repeat, and nobody would see that one was replaced
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -s "$L/play.json" ]; then echo "this life ended before the requeue: only its sight is asked"; else live; fi
look sight "$L" "$L"
grep "wm_progress" "$L/out/run.log" | tail -n 1; grep "Maximum resident" "$L/time.txt"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
{ ls "$L"/snaps/snap_*.pt | CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=.:tools:tools/devworld xargs -P 4 -I{} sh -c 'f={}; '"$PY tools/devworld/sight.py $L"' --at $f --out ${f%.pt}.json' || exit 1; }
if [ -n "${DRY:-}" ]; then
  # The short run ends before FROM. Inspect the actual choices over the entire dry life.
  "$PY" - "$L" "$w" "$s" "$k" <<'PYDRY' || exit 1
import json, sys, torch
from pathlib import Path
from tools.devworld.play_life import upset
folder, way, seed, toys = sys.argv[1:]
life = json.loads((Path(folder) / "play.json").read_text())
why = upset(folder)
if why or (life["way"], life["seed"], life["toys"], life["decisions"]) != (way, int(seed), toys, 2048):
    raise SystemExit(why or "wrong dry run identity or budget")
aims = torch.load(Path(folder) / "out/brain/logs/checkpoints/body_planner.pt", map_location="cpu", weights_only=False)["aims"]
paid = sum(bool(a[2]) for a in aims)
print("DRY", way, "paid", paid, "of", len(aims), "lessons", life["lessons"])
if not aims or (paid > 0) != (way != "random"):
    raise SystemExit("dry run did not exercise the registered goal source")
PYDRY
fi
echo PLAY_DONE
