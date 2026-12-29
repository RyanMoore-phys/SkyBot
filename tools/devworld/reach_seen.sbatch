#!/bin/bash
#SBATCH --job-name=reach_seen
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=5000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/reach_seen_%j.out
# GOV-038 3.9, counted: SkyBot sees a ball and reaches for it. Three fresh lives, and beside each the same life with a GLASS ball: there, and
# felt when touched, but not seen. KEEP=1: the brain stays on disk; ONLY_SEEN=1: no glass twin and no score (GOV-038 3.9.4). Throwaway brains ("touch it" is an exam). DRY=1: a few minutes on the CPU, to see that every line of this file runs; never a result.
set -uo pipefail
T=${TREE:?set TREE to an immutable code tree}
PY=/workspace/devai/venv_py315/bin/python
O=${OUT:-/srv/openmc/skybot/reftest_20261123/runs/reach_seen}
[ ! -d "$O" ] || mv "$O" "${O}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$O"; cd "$T"
SEGS=20 STUDY=128 FROM=80; [ "${DRY:-0}" = 1 ] && { SEGS=1 STUDY=1 FROM=0; export PORT_DEVICE=cpu; }
export PYTHONPATH=.:tools MUJOCO_GL=egl OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 \
  PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_seen"},"world_model":{"batch_size":4,"wm2":{"record":true,"scene_token":false}}}'
life() { # NAME SEED seen|glass
  [ "${DRY:-0}" = 1 ] || until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 3400 ]; do sleep 30; done
  mkdir -p "$O/$1/games"
  sed "s#^game:#game:\n  return_log: $O/$1/returns.jsonl#; s#body_planner: {enabled: true, touch: 6}#body_planner: {enabled: true, touch: 6, birth: 2000}#; s#^  exam: touch#  ball: $3\n  exam: touch#" \
    configs/games/body/reach_seen.yaml > "$O/$1/games/reach_seen.yaml"
  grep -q "birth: 2000" "$O/$1/games/reach_seen.yaml" && grep -q "ball: $3" "$O/$1/games/reach_seen.yaml" || return 1
  PORT_GAMES_DIR=$O/$1/games PORT_TRAIN_ITERS=$STUDY /usr/bin/time -v -o "$O/$1/time.txt" $PY tools/brain_portability.py tour --order reach_seen \
    --seed "$2" --out "$O/$1/out" ${KEEP:+--keep} > "$O/$1/log.txt" 2>&1; }
rc=0
for s in ${SEEDS:-2 3 4}; do
  life "seen_s$s" "$s" seen || { echo "life seen_s$s failed"; rc=1; }
  [ -n "${ONLY_SEEN:-}" ] || life "glass_s$s" "$s" glass || { echo "life glass_s$s failed"; rc=1; }
done
[ -n "${ONLY_SEEN:-}" ] || $PY tools/devworld/reach_seen_score.py "$O" --from "$FROM" --seeds ${SEEDS:-2 3 4} || rc=1
echo "REACH_DONE rc $rc"; exit $rc
