#!/bin/bash
#SBATCH --job-name=where_lost
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=10
#SBATCH --mem=18000
#SBATCH --gres=vram:3700
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-038 3.23: where does a hidden ball get lost? Asked of the kept brains of 3.22; nothing is learned and nothing in them changes.
#   TREE=<code tree>      SEEDS="5 6 7" WHENS="after before end"      OF=<runs folder with life_s*/>      OUT=<folder>      DRY=1: few balls, never a result
set -uo pipefail
T=${TREE:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
OF=${OF:-$B/runs/one_brain}; OUT=${OUT:-$B/runs/where_lost${DRY:+_dry}}; SEEDS=${SEEDS:-5 6 7}; cd "$T" || exit 1
declare -A AT=([before]=2_rails [after]=3_lids [end]=5_table)
export PYTHONPATH=.:tools:tools/devworld MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p "$OUT" && basename "$T" > "$OUT/code.txt" && set -- $SEEDS
# what is seen is the same for every brain: lived once, kept on the local drive, gone afterwards (a requeued job finds and clears its own)
L=/workspace/where_lost_job_${SLURM_JOB_ID:?}; [ ! -e "$L" ] || rm -r "$L"; mkdir "$L" || exit 1; trap 'rm -r "$L"' EXIT
/usr/bin/time -v -o "$OUT/live.time" $PY tools/devworld/where_lost.py live --life "$OF/life_s$1/1_table" --out "$L" ${DRY:+--dry} || exit 1
rm -f "$OUT/newborn.json" "$OUT/score.json"
ask() {      # $1 = the answer's name, $2 = the brain, $3 = --newborn or nothing
  rm -f "$OUT/$1.json"      # never an older answer in place of one that failed
  /usr/bin/time -v -o "$OUT/$1.time" $PY tools/devworld/where_lost.py ask "$2" $3 --lived "$L" --out "$OUT/$1.json" ${DRY:+--dry} > "$OUT/$1.log" 2>&1 || { echo "WHERE_LOST could not ask $1"; tail -n 3 "$OUT/$1.log"; return 1; }
  grep ASKED "$OUT/$1.log"
}
# three brains at a time; they only read what was lived. `after` comes first: it decides. The newborn is told beside them: what the design gives before the first lesson
bad=0; pids=(); n=0
turn() { ask "$@" & pids+=($!); n=$((n + 1)); [ $((n % 3)) != 0 ] || finish; }
finish() { for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done; pids=(); }
for w in ${WHENS:-after before end}; do for s in $SEEDS; do turn "s${s}_$w" "$OF/life_s$s/${AT[$w]}" ""; done; done
turn newborn "$OF/life_s$1/${AT[after]}" --newborn; finish
$PY tools/devworld/where_lost.py score "$OUT" --seeds $SEEDS ${DRY:+--dry} && [ "$bad" = 0 ] && echo WHERE_LOST_DONE
