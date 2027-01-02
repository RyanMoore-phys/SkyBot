#!/bin/bash
#SBATCH --job-name=use_memory
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=10
#SBATCH --mem=14000
#SBATCH --gres=vram:3700
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-038 3.28: what would let SkyBot use what it remembers? Asked of copies of the kept brains; WM2 stands still, only a touch sense is taught.
# and 3.28.2, TOOL=tell_lids LIVE="--teach 12800 --fresh 3200 --first 7300 --parts hidden_teach hidden_fresh unseen_fresh": is the ball missing from what WM2 imagines, or were there too few moments that could teach it?
#   TREE=<code tree>   SEEDS="5 6 7"   OF=<folder with life_s*/>   OUT=<folder>   DRY=1: few balls, never a result
set -uo pipefail
T=${TREE:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123; TOOL=${TOOL:-use_memory}
OF=${OF:-$B/runs/one_brain}; OUT=${OUT:-$B/runs/$TOOL${DRY:+_dry}}; SEEDS=${SEEDS:-5 6 7}; cd "$T" || exit 1
export PYTHONPATH=.:tools:tools/devworld MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p "$OUT" && set -- $SEEDS
L=/workspace/use_memory_job_${SLURM_JOB_ID:?}; [ ! -e "$L" ] || rm -r "$L"; mkdir "$L" || exit 1; trap 'rm -r "$L"' EXIT
/usr/bin/time -v -o "$OUT/live.time" $PY tools/devworld/where_lost.py live --life "$OF/life_s$1/1_table" --out "$L" ${LIVE:-} ${DRY:+--dry} || exit 1
rm -f "$OUT/score.json"; bad=0
ask() {
  rm -f "$OUT/s$1.json"      # never an older answer in place of one that failed
  /usr/bin/time -v -o "$OUT/s$1.time" $PY tools/devworld/$TOOL.py ask "$OF/life_s$1/3_lids" --lived "$L" --seed "$1" --out "$OUT/s$1.json" ${DRY:+--dry} > "$OUT/s$1.log" 2>&1 || { echo "$TOOL could not ask seed $1"; tail -n 5 "$OUT/s$1.log"; return 1; }
  grep -E "ROWS|ARM|SWAPPED|ASKED|MOMENTS|HOLDS|FEW|RANK|EXAM" "$OUT/s$1.log"
}
# two brains at a time: each has eight renderers of its own, and too many at once hang the card's driver
pids=(); finish() { for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done; pids=(); }
for s in $SEEDS; do ask "$s" & pids+=($!); [ ${#pids[@]} -lt 2 ] || finish; done; finish
$PY tools/devworld/$TOOL.py score "$OUT" --seeds $SEEDS ${DRY:+--dry} && [ "$bad" = 0 ] && echo "${TOOL^^}_DONE"
