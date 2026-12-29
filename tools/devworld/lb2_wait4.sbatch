#!/bin/bash
#SBATCH --job-name=lb2_wait4
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=3
#SBATCH --mem=4500
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/lb2_wait4_%j.out
# GOV-039 8.12, counted: does WM2 learn the 16-moment wait with 4 times the study? The SAME lives, seeds, lessons and tool as 8.7: only the number of
# steps differs (the first 20,000 lessons are the very same ones). One job, one brain, one arm: SEED=2|3|4 ARM=off|on, SRC=the 8.7 run that holds its truth.
# Nothing lives again: the diaries of 8.7 are read, never written. DRY=1: a few steps on the processor, to see that every line runs; never a result.
set -uo pipefail
T=${TREE:?set TREE to the tree of 8.7}; s=${SEED:?}; ARM=${ARM:?}; SRC=${SRC:?}
PY=/workspace/devai/venv_py315/bin/python
D=${DIARY:-/mnt/temp_drive/skybot_diary_dev}
O=${OUT:-/srv/openmc/skybot/reftest_20261123/runs/lb2_wait4}/s${s}_d16_$ARM
case $ARM in off) flag="" ;; on) flag=--scene-token ;; *) echo "ARM must be off or on"; exit 2 ;; esac
[ ! -d "$O" ] || mv "$O" "${O}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$O"; cd "$T" || exit 1
N=20000 STEPS=80000; [ "${DRY:-0}" = 1 ] && { N=1500 STEPS=5; export CUDA_VISIBLE_DEVICES=""; }
export PYTHONPATH=. OMP_NUM_THREADS=3
b=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['brain'])" "$SRC/s${s}_d16/truth_1.json") || exit 1
[ -d "$D/$b" ] || { echo "no diary for brain $b"; exit 1; }
[ "${DRY:-0}" = 1 ] || until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 1900 ]; do sleep 30; done
/usr/bin/time -v -o "$O/time.txt" $PY tools/devworld/open_questions.py study $flag --diary "$D" --brain "$b" --session 1 --moments $N --steps $STEPS --seed "$s" --out "$O/wm.pt" > "$O/study.log" 2>&1 || { tail -5 "$O/study.log"; exit 1; }
$PY tools/devworld/open_questions.py ask --diary "$D" --brain "$b" --session 2 --moments $N --wm "$O/wm.pt" --truth "$SRC/s${s}_d16/truth_2.jsonl" --out "$O/ask.json" > "$O/ask.log" 2>&1 || { tail -5 "$O/ask.log"; exit 1; }
$PY - "$O" "$ARM" "$STEPS" <<'PYEOF' || exit 1
import json, sys
import torch
O, arm, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
r = json.load(open(O + "/ask.json"))
assert bool(torch.load(O + "/wm.pt", map_location="cpu", weights_only=False)["init"]["scene_token"]) == (arm == "on")
last = [json.loads(x)["step"] for x in open(O + "/study.log") if x.startswith('{"step"')][-1]
assert last == steps, (last, steps)
q = r["surprise_over_quiet"]
v = q["lawful"] / q["random"] if q["lawful"] and q["random"] else None
out = {"arm": arm, "steps": last, "lawful_over_random": None if v is None else round(v, 3), "wait_learned": v is not None and v <= 0.5,
       "surprise_over_quiet": q, "asked": r["looking"]}
json.dump(out, open(O + "/score.json", "w"), indent=1)
print("WAIT4 " + json.dumps(out))
PYEOF
echo WAIT4_DONE
