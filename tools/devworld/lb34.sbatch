#!/bin/bash
#SBATCH --job-name=lb34
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=3
#SBATCH --mem=4500
#SBATCH --gres=vram:2200
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/lb34_%x_%j.out
# GOV-039 8.16: LB-3 (does looking back find the true cause) and LB-4 (does studying the pair teach the link). Throwaway brains.
#   PART=live DELAY=600|100 SEED=5       a fresh brain lives twice in its own room (the processor; ask no --gres)
#   PART=base DELAY=... SEED=5           WM2 studies the first life, walks the second; `find` (LB-3)
#   PART=arm WAY=ordinary|right|wrong|own SEED=5      the brain of DELAY=100 goes on studying one way, then `foresee` on the second life (LB-4)
# TREE=<code tree>  STEPS=<study steps>  DRY=1: a few minutes, to see that every line runs; never a result.
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; w=${DELAY:-100}; PY=/workspace/devai/venv_py315/bin/python
O=${OUT:-/srv/openmc/skybot/reftest_20261123/runs/lb34${DRY:+_dry}}; D=${DIARY:-/mnt/temp_drive/skybot_diary_dev}; d=$O/s${s}_d$w
case $w in 100) N=20000 ;; 600) N=60000 ;; *) echo "DELAY is 100 or 600"; exit 2 ;; esac
ST=${STEPS:-20000}; [ -n "${DRY:-}" ] && { N=$((w == 600 ? 6000 : 3000)); ST=20; }
cd "$T" || exit 1; export PYTHONPATH=. MUJOCO_GL=egl OMP_NUM_THREADS=3
room() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2200 ]; do sleep 30; done; }
born() { $PY -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['brain'])" "$d/truth_1.json"; }
aside() { [ ! -e "$1" ] || mv "$1" "$1_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }; }
case ${PART:?} in
live)
  aside "$d"; mkdir -p "$d"
  live() { local t=$1 k=$2; shift 2; $PY tools/devworld/lamp_room.py live --seed "$k" --delay "$w" --layout $((s % 8)) --moments $N --diary "$D" --truth "$d/$t.jsonl" "$@" > "$d/$t.json" 2>> "$d/live.err"; }
  live truth_1 "$s" || { tail -n 3 "$d/live.err"; exit 1; }
  live truth_2 $((s + 100)) --brain "$(born)" || { tail -n 3 "$d/live.err"; exit 1; } ;;
base)
  b=$(born) || exit 1; for f in wm.pt ask.json ask.json.npz find.json; do aside "$d/$f"; done; room
  /usr/bin/time -v -o "$d/base.time" $PY tools/devworld/open_questions.py study --diary "$D" --brain "$b" --session 1 --moments $N --steps $ST --seed "$s" --out "$d/wm.pt" > "$d/study.log" 2>&1 || { tail -n 5 "$d/study.log"; exit 1; }
  $PY tools/devworld/open_questions.py ask --diary "$D" --brain "$b" --session 2 --moments $N --wm "$d/wm.pt" --truth "$d/truth_2.jsonl" --out "$d/ask.json" > "$d/ask.log" 2>&1 || { tail -n 5 "$d/ask.log"; exit 1; }
  $PY tools/devworld/look_back.py find --walked "$d/ask.json.npz" --truth "$d/truth_2.jsonl" --delay "$w" --moments $N --seed "$s" --out "$d/find.json" || exit 1 ;;
arm)
  y=${WAY:?}; b=$(born) || exit 1; for f in "wm_$y.pt" "foresee_$y.json"; do aside "$d/$f"; done; room
  G="--diary $D --brain $b --moments $N --delay $w --seed $s"
  /usr/bin/time -v -o "$d/$y.time" $PY tools/devworld/look_back.py learn $G --truth "$d/truth_1.jsonl" --wm "$d/wm.pt" --way "$y" --steps $ST --out "$d/wm_$y.pt" || exit 1
  $PY tools/devworld/look_back.py foresee $G --truth "$d/truth_2.jsonl" --wm "$d/wm_$y.pt" --out "$d/foresee_$y.json" || exit 1 ;;
*) echo "PART is live, base or arm"; exit 2 ;;
esac
echo LB34_DONE
