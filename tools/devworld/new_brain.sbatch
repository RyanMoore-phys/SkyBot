#!/bin/bash
#SBATCH --job-name=new_brain
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=3
#SBATCH --mem=3800
#SBATCH --gres=vram:1500
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-039 8.36: a brain never tried before, for LB-4's room: its two lives (lb34.sbatch PART=live) and its first study, the usual one, with every lesson written down. A throwaway brain.
#   TREE  SEED=8|9|10...      LESSONS=20 OUT=<folder>: a few minutes, to see that every line runs; never a result.
# Ends well only if the newborn sees the lamp: a blind one is passed over, and what waits for it does not run.
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; O=${OUT:-/srv/openmc/skybot/reftest_20261123/runs/lb34}; d=$O/s${s}_d100
[ "$s" -ge 8 ] || { echo "seeds 5 to 7 are LB-4's own brains"; exit 2; }
cd "$T" || exit 1
TREE=$T SEED=$s DELAY=100 PART=live OUT=$O bash tools/devworld/lb34.sbatch || exit 1
export PYTHONPATH=.:tools:tools/devworld PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
b=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['brain'])" "$d/truth_1.json") || exit 1
/usr/bin/time -v -o "$d/birth.time" $PY tools/devworld/lesson_watch.py --log "$d/birth.npz" --birth -- study --diary /mnt/temp_drive/skybot_diary_dev --brain "$b" --moments 20000 --seed "$s" --session 1 --steps "${LESSONS:-20000}" --out "$d/wm.pt" || exit 1
CUDA_VISIBLE_DEVICES= $PY tools/devworld/blind.py lamp "$O" "$s" "$d/wm.pt" > "$d/birth_sees.json" || exit 1
cat "$d/birth_sees.json"
$PY -c "import json,sys; x=json.loads(open(sys.argv[1]).read())['lamp_seen']; print('BIRTH_DONE', x); sys.exit(0 if x >= .8 else 3)" "$d/birth_sees.json"
