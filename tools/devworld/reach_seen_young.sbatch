#!/bin/bash
#SBATCH --job-name=young
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=6000
#SBATCH --gres=vram:2400
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/young_%x_%j.out
# GOV-038 3.9.15: a young touch reader beside the old one. One job is one life and its exam at the end, or one `proof` on an old kept brain (--mem=12000).
#   TREE=<code tree> WHAT=young|plain SEED=5     the life (10,240 decisions; `young`: touch_young 5120 with the first reader kept beside it), then `read`
#   TREE=<code tree> WHAT=proof SEED=2|4         would a life's comparison pick the better reader
# OPEN=1: the life is born with wm2.open_eye (GOV-038 3.18); OPEN=0 or unset: without it, said out loud, because since 2027-01-02 it is the default (3.25).
# LR=0.0001: WM2's own step size (GOV-039 8.28); unset = the default.
# SAFE (GOV-039 8.40): SAFE=1 asks that the life was born with the cure for the collapse, and sets nothing: the tree's own default must do it. SAFE=0 = without it. Unset = whatever the tree gives.
# CPU=1 with DRY=1: the short life on the processor, and no exam after it (submit with --gres=none). It does NOT repeat to the last bit there (GOV-039 8.40.1).
# DRY=1: a few minutes, to see that every line runs; never a result. Throwaway brains ("touch it" is an exam).
set -uo pipefail
T=${TREE:?}; w=${WHAT:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
O=${OUT:-$B/runs/reach_young${DRY:+_dry}}; L=$O/${w}_s$s
EYEW=false; [ "${OPEN:-0}" = 1 ] && EYEW=true || OPEN=
case ${SAFE:-} in ""|1) CURE= ;; 0) CURE=',"calm_sort":false,"part_limit":0.0,"trusted_parts":false' ;; *) echo "SAFE must be 0 or 1"; exit 2 ;; esac
REC=true; if [ -n "${CPU:-}" ]; then [ -n "${DRY:-}" ] && [ "$w" = plain ] && [ -n "${SNAP:-}" ] || { echo "CPU goes with DRY, SNAP and WHAT=plain"; exit 2; }; REC=false; export CUDA_VISIBLE_DEVICES= PORT_DEVICE=cpu; fi
cd "$T" || exit 1
export PYTHONPATH=.:tools MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
room() { [ -z "${CPU:-}" ] || return 0; until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2400 ]; do sleep 30; done; }
room
if [ "$w" = proof ]; then
  K=$B/runs/reach_seen_keep_s$s/seen_s$s; mkdir -p "$O"
  OMP_NUM_THREADS=2 /usr/bin/time -v -o "$L.time" $PY tools/devworld/reach_seen_young.py proof "$K" --out "$L.json" ${DRY:+--dry} || exit 1
  echo YOUNG_DONE; exit 0
fi
case $w in young) sw=", touch_young: ${DRY:+100}"; [ -n "${DRY:-}" ] || sw=", touch_young: 5120"; sw="$sw, touch_elder: true" ;; plain) sw="" ;; *) echo "WHAT must be young, plain or proof"; exit 2 ;; esac
[ ! -d "$L" ] || mv "$L" "${L}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$L/games"
SEGS=20 STUDY=128; [ -n "${DRY:-}" ] && SEGS=5 STUDY=16
sed "s#^game:#game:\n  return_log: $L/returns.jsonl#; s#body_planner: {enabled: true, touch: 6}#body_planner: {enabled: true, touch: 6, birth: 2000$sw}#; s#^  exam: touch#  ball: seen\n  exam: touch#" \
  configs/games/body/reach_seen.yaml > "$L/games/reach_seen.yaml"
grep -qF "body_planner: {enabled: true, touch: 6, birth: 2000$sw}" "$L/games/reach_seen.yaml" && grep -q "ball: seen" "$L/games/reach_seen.yaml" || { echo "the switches are not in the life's own config"; exit 1; }
RUN="tools/brain_portability.py"      # SNAP=1000: every lesson is written down and the brain kept every 1,000 lessons; its sight is then asked at each (GOV-038 3.10.6)
[ -n "${SNAP:-}" ] && { mkdir -p "$L/snaps"; RUN="tools/devworld/lesson_watch.py --log $L/lessons.npz --snap $SNAP --into $L/snaps ${CAP:+--cap $CAP} --life -- "; }
OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO \
  PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_seen"},"world_model":{"batch_size":4,"wm2":{"record":'"$REC"',"scene_token":false'"$CURE${EYEW:+,\"open_eye\":$EYEW}${LR:+,\"learning_rate\":$LR}"'}}}' \
  PORT_GAMES_DIR=$L/games PORT_TRAIN_ITERS=$STUDY /usr/bin/time -v -o "$L/time.txt" $PY $RUN tour --order reach_seen \
  --seed "$s" --out "$L/out" --keep > "$L/log.txt" 2>&1 || { echo "the life failed"; tail -n 5 "$L/log.txt"; exit 1; }
born=$(grep -c '"open_eye": true' "$L/out/brain/logs/checkpoints/world_model_arch.json")
[ "$born" = "${OPEN:-0}" ] || { echo "the life was not born with the eye it was asked"; exit 1; }
[ -z "${SAFE:-}" ] || "$PY" -c "import json, sys; got = json.load(open(sys.argv[1])); sys.exit([got.get('calm_sort', False), got.get('part_limit', 0), got.get('trusted_parts', False)] != ([True, 5, True] if sys.argv[2] == '1' else [False, 0, False]))" \
  "$L/out/brain/logs/checkpoints/world_model_arch.json" "$SAFE" || { echo "the life was not born with the cure it was asked, or without it"; exit 1; }
[ -z "${CPU:-}" ] || { echo YOUNG_DONE; exit 0; }
[ -z "${LR:-}" ] || "$PY" -c "import json, sys, numpy as np; got = json.loads(str(np.load(sys.argv[1])['how']))['adam'][0]['lr']; sys.exit(got != float(sys.argv[2]))" "$L/lessons.npz" "$LR" || { echo "WM2 did not learn at the step it was asked"; exit 1; }
if [ -n "${CHECK_TRANSFER:-}" ]; then
  [ "$w" = plain ] && [ -n "${SNAP:-}" ] || exit 1
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 $PY tools/devworld/sight.py "$L" --out "$L/sight.json" || exit 1
  "$PY" - "$L" "$s" "${CAP:-0}" "${DRY:-}" <<'PYMETA' || exit 1
import json, sys, torch
from pathlib import Path
folder, seed, cap, dry = sys.argv[1:]
path = Path(folder)
state = torch.load(path / "out/brain/logs/checkpoints/body_planner.pt", map_location="cpu", weights_only=False)
(path / "treatment.json").write_text(json.dumps(dict(seed=int(seed), cap=float(cap), dry=bool(dry), decisions=int(state["lived"]))))
PYMETA
fi
room
OMP_NUM_THREADS=2 /usr/bin/time -v -o "$L/read.time" $PY tools/devworld/reach_seen_young.py read "$L" --out "$L/young.json" ${DRY:+--dry} || exit 1
[ -n "${SNAP:-}" ] && { ls "$L"/snaps/snap_*.pt | CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONPATH=.:tools:tools/devworld xargs -P 4 -I{} sh -c 'f={}; '"$PY tools/devworld/sight.py $L"' --at $f --out ${f%.pt}.json' || exit 1; }
echo YOUNG_DONE
