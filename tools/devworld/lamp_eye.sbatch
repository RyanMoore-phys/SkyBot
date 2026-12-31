#!/bin/bash
#SBATCH --job-name=lamp_eye
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=3
#SBATCH --mem=3800
#SBATCH --gres=vram:1500
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/%x_%j.out
# GOV-039 8.29: is WM2 calm in the lamp room when it is BORN with the opened eye? A birth study, then LB-4's `right` study, every lesson of both written down. Throwaway brains.
#   TREE  SEED=5|6|7  NAME=eyeA|eyeB|eyeC|eye|usual  EYE=open|usual      LESSONS=20 OUT=<folder>: a few minutes, to see that every line runs (with SLOW, give a SLOW below LESSONS); never a result.
#   SLOW=10000 (8.30): the first study goes at the usual step for so many lessons and at 1e-4 after; the second at 1e-4 throughout. Left out: the usual step in both (8.29).
#   SAFE=1 (8.37): both studies with the cure for the collapse (calm_sort, part_limit 5, trusted_parts), at the usual step.
# The lives are LB-4's own (runs/lb34, the diary): nothing is lived anew.
set -uo pipefail
T=${TREE:?}; s=${SEED:?}; PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123; N=${LESSONS:-20000}
case ${EYE:?} in open) eye=--open-eye ;; usual) eye= ;; *) echo "EYE is open or usual"; exit 2 ;; esac
young=; old=; [ -z "${SLOW:-}" ] || { young="--slow-after $SLOW --slow-lr 1e-4"; old="--lr 1e-4"; }
[ "${SAFE:-0}" = 1 ] || { [ "${SAFE:-0}" = 0 ] || { echo "SAFE is 0 or 1"; exit 2; }; SAFE=; }
[ -z "$SAFE" ] || { [ -z "${SLOW:-}" ] || { echo "SAFE and SLOW do not mix"; exit 2; }; young="--calm-sort --part-limit 5 --trusted-parts"; old=$young; }
d=$B/runs/lb34/s${s}_d100; w=lamp_eye; [ -z "${SLOW:-}" ] || w=lamp_slow; [ -z "$SAFE" ] || w=lamp_safe; o=${OUT:-$B/runs/$w}/${NAME:?}_s$s
[ ! -e "$o" ] || mv "$o" "${o}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$o"; cd "$T" || exit 1
export PYTHONPATH=.:tools:tools/devworld PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
b=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['brain'])" "$d/truth_1.json") || exit 1
D="--diary /mnt/temp_drive/skybot_diary_dev --brain $b --moments 20000 --seed $s"
sees() { CUDA_VISIBLE_DEVICES= $PY tools/devworld/blind.py lamp $B/runs/lb34 "$s" "$o/$1.pt" > "$o/$1_sees.json"; }
/usr/bin/time -v -o "$o/birth.time" $PY tools/devworld/lesson_watch.py --log "$o/birth.npz" --birth $young -- study $D --session 1 --steps "$N" $eye --out "$o/birth.pt" || exit 1
sees birth || exit 1
[ -z "$young" ] || $PY tools/devworld/look_back.py foresee $D --delay 100 --truth "$d/truth_2.jsonl" --wm "$o/birth.pt" --out "$o/foresee_birth.json" || exit 1      # is the link really new to it?
/usr/bin/time -v -o "$o/right.time" $PY tools/devworld/lesson_watch.py --log "$o/right.npz" $old -- learn $D --delay 100 --truth "$d/truth_1.jsonl" --wm "$o/birth.pt" --way right --steps "$N" --out "$o/right.pt" || exit 1
sees right || exit 1
$PY tools/devworld/look_back.py foresee $D --delay 100 --truth "$d/truth_2.jsonl" --wm "$o/right.pt" --out "$o/foresee.json" || exit 1
echo LAMP_EYE_DONE
