#!/bin/bash
#SBATCH --job-name=lb1_diary
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=5000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/lb1_%j.out
# GOV-039 LB-1, counted (section 8.1's frozen rules): is the life kept exactly, and cheaply? Throwaway brains; diaries go to the 5.5 TB drive.
set -uo pipefail
T=${TREE:?set TREE to an immutable code tree}
PY=/workspace/devai/venv_py315/bin/python
ONLY=${ONLY:-}                                                             # ONLY=twice: the two wakings alone (8.8)
O=/srv/openmc/skybot/reftest_20261123/runs/lb1${ONLY:+_$ONLY}; R=/mnt/temp_drive/skybot_diary/lb1_$SLURM_JOB_ID
[ ! -d "$O" ] || mv "$O" "${O}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$O/games" "$R"; cd "$T"
export PYTHONPATH=.:tools MUJOCO_GL=egl OMP_NUM_THREADS=4 PORT_GAMES_DIR=$O/games PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=16 PORT_STREAMS=2 \
  PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
room() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 3400 ]; do sleep 30; done; }      # a life takes about 2.8 GB of the card
room
$PY tests/world_model/_diary_smoke.py || exit 1
ov() { [ "$1" = on ] && D=',"diary":{"enabled":true,"root":"'$2'"}' || D=""; echo '{"diagnostic":{"enabled":true,"label":"lb1"},"world_model":{"wm2":{"record":true}}'"$D"'}'; }
game() { sed "s#name: reach_imagine#name: $1#; s#^game:#game:\n  return_log: $O/$2/returns.jsonl#" configs/games/body/reach_imagine.yaml > "$O/games/$1.yaml"; }
life() { # NAME on|off SEED ORDER
  room; mkdir -p "$O/$1" "$R/$1"; for g in ${4//,/ }; do game "$g" "$1"; done
  PORT_OVERLAY=$(ov "$2" "$R/$1") LB1_LOG=$O/$1/world.jsonl exec /usr/bin/time -v -o "$O/$1/time.txt" $PY tools/devworld/diary_live.py tour --order "$4" --seed "$3" --out "$O/$1/out" > "$O/$1/log.txt" 2>&1; }
rc=0; P=""
if [ -z "$ONLY" ]; then
for s in 1 2 3; do
  if [ $((s % 2)) = 1 ]; then A="on off"; else A="off on"; fi              # each comes first in turn
  for a in $A; do (life "${a}_s$s" "$a" "$s" reach_imagine) || { echo "life ${a}_s$s failed"; rc=1; }; done
  $PY tools/devworld/diary_live.py check "$R/on_s$s" "$O/on_s$s/world.jsonl" || rc=1
  P="$P $O/on_s$s/returns.jsonl $O/off_s$s/returns.jsonl"
done
$PY tools/devworld/diary_live.py pace $P || rc=1
fi
PORT_SEGS=4 bash -c "$(declare -f ov game life room); O=$O R=$R PY=$PY; life twice on 4 reach_imagine,reach_again" || { echo "life twice failed"; rc=1; }
$PY tools/devworld/diary_live.py check "$R/twice" "$O/twice/world.jsonl" --sessions 2 || rc=1        # one brain, two wakings, one diary
if [ -z "$ONLY" ]; then
(life killed on 5 reach_imagine) &
until [ "$(find "$R/killed" -name '*.dy' 2>/dev/null | wc -l)" -ge 40 ] || ! kill -0 $! 2>/dev/null; do sleep 1; done
pkill -KILL -f "seed 5 --out $O/killed/out"; wait
echo "killed with $(find "$R/killed" -name '*.dy' | wc -l) of 64 pages written"
$PY tools/devworld/diary_live.py check "$R/killed" "$O/killed/world.jsonl" --killed || rc=1
fi
du -sh "$R"; echo "LB1_DONE rc $rc"; exit $rc
