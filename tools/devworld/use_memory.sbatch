#!/bin/bash
#SBATCH --job-name=use_memory
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=10
#SBATCH --mem=12000
#SBATCH --gres=vram:2000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-038 3.28: what would let SkyBot use what it remembers? Asked of copies of the kept brains; WM2 stands still, only a touch sense is taught.
#   TREE=<code tree>   SEEDS="5 6 7"   OF=<folder with life_s*/>   OUT=<folder>   DRY=1: few balls, never a result
set -uo pipefail
T=${TREE:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
OF=${OF:-$B/runs/one_brain}; OUT=${OUT:-$B/runs/use_memory${DRY:+_dry}}; SEEDS=${SEEDS:-5 6 7}; cd "$T" || exit 1
export PYTHONPATH=.:tools:tools/devworld MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p "$OUT" && set -- $SEEDS
L=/workspace/use_memory_job_${SLURM_JOB_ID:?}; [ ! -e "$L" ] || rm -r "$L"; mkdir "$L" || exit 1; trap 'rm -r "$L"' EXIT
/usr/bin/time -v -o "$OUT/live.time" $PY tools/devworld/where_lost.py live --life "$OF/life_s$1/1_table" --out "$L" ${DRY:+--dry} || exit 1
rm -f "$OUT/score.json"; bad=0
for s in $SEEDS; do
  rm -f "$OUT/s$s.json"
  /usr/bin/time -v -o "$OUT/s$s.time" $PY tools/devworld/use_memory.py ask "$OF/life_s$s/3_lids" --lived "$L" --seed "$s" --out "$OUT/s$s.json" ${DRY:+--dry} || { echo "USE_MEMORY could not ask seed $s"; bad=1; }
done
$PY tools/devworld/use_memory.py score "$OUT" --seeds $SEEDS ${DRY:+--dry} && [ "$bad" = 0 ] && echo USE_MEMORY_DONE
