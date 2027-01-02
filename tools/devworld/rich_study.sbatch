#!/bin/bash
#SBATCH --job-name=rich_study
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=6000
#SBATCH --gres=vram:2000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-038 3.24: a brain of 3.22 studies on what it lived in the rich play world.   TREE=<code tree> SEED=5   [DRY=1]      OF=<runs folder with life_s*/>
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
L=${OF:-$B/runs/one_brain}/life_s$s/4_play; O=$B/runs/rich_study${DRY:+_dry}; o=$O/s$s; cd "$T" || exit 1
[ ! -e "$o" ] || mv "$o" "${o}_old_$(date +%s)" || exit 1; mkdir -p "$o"; basename "$T" > "$o/code.txt"
export PYTHONPATH=.:tools:tools/devworld PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# from the last kept lesson, its learning momentum with it; 5,120 moments of each of the two streams were lived in this world
/usr/bin/time -v -o "$o/time.txt" $PY tools/devworld/study_on.py "$L" --into "$o" --from "$L/snaps/snap_${START:-20000}.pt" --newest "${NEWEST:-5120}" --lessons "${LESSONS:-20000}" --every "${EVERY:-2500}" --seed "$s" || exit 1
$PY tools/devworld/rich_study.py ask "$L" --seed "$s" --at "$o"/snap_*.pt --out "$o/lamps.json" ${DRY:+--dry} || exit 1
CUDA_VISIBLE_DEVICES= $PY tools/devworld/sight.py "$L" --at "$o"/snap_*.pt --out "$o/sight_lamps.json" || exit 1
CUDA_VISIBLE_DEVICES= $PY tools/devworld/sight.py "$L" --world-of "${L%/*}/1_table" --at "$o"/snap_*.pt --out "$o/sight_ball.json" || exit 1
echo RICH_STUDY_DONE
