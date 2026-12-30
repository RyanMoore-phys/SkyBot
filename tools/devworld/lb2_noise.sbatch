#!/bin/bash
#SBATCH --job-name=lb2_noise
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=3
#SBATCH --mem=4500
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/lb2_noise_%j.out
# GOV-039 8.7, counted: does SkyBot ask about the mystery and not the flicker (LB-2), and does a prediction that reads the scene memory learn a
# wait inside one lesson? Three fresh brains in rooms of their own, each living twice; WM2 studies the first life with wm2.scene_token off and on.
# Throwaway brains. DRY=1: a few minutes, to see that every line of this file runs; never a result.
set -uo pipefail
T=${TREE:?set TREE to an immutable code tree}
PY=/workspace/devai/venv_py315/bin/python
O=${OUT:-/srv/openmc/skybot/reftest_20261123/runs/lb2_noise}
D=${DIARY:-/mnt/temp_drive/skybot_diary_dev}
[ ! -d "$O" ] || mv "$O" "${O}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$O"; cd "$T"
N=20000 STEPS=20000; [ "${DRY:-0}" = 1 ] && { N=1500 STEPS=20; }
export PYTHONPATH=. MUJOCO_GL=egl OMP_NUM_THREADS=3
rc=0
live() { # DIR SEED DELAY LAYOUT TRUTH [--brain B]
  local d=$1 s=$2 w=$3 l=$4 t=$5; shift 5
  $PY tools/devworld/lamp_room.py live --seed "$s" --delay "$w" --layout "$l" --moments $N --diary "$D" --truth "$d/$t.jsonl" "$@" > "$d/$t.json" 2>> "$d/live.err"; }
one() { # SEED DELAY
  local s=$1 w=$2 d="$O/s$1_d$2" b arm flag
  mkdir -p "$d"
  live "$d" "$s" "$w" $((s % 8)) truth_1 || return 1
  b=$($PY -c "import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])['brain'])" "$d/truth_1.json") || return 1
  live "$d" $((s + 100)) "$w" $((s % 8)) truth_2 --brain "$b" || return 1
  for arm in off on; do
    flag=""; [ $arm = on ] && flag=--scene-token
    until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2600 ]; do sleep 30; done
    $PY tools/devworld/open_questions.py study $flag --diary "$D" --brain "$b" --session 1 --moments $N --steps $STEPS --seed "$s" --out "$d/wm_$arm.pt" > "$d/study_$arm.log" 2>&1 || return 1
    $PY tools/devworld/open_questions.py ask --diary "$D" --brain "$b" --session 2 --moments $N --wm "$d/wm_$arm.pt" --truth "$d/truth_2.jsonl" --out "$d/ask_$arm.json" > "$d/ask_$arm.log" 2>&1 || return 1
  done; }
for s in ${SEEDS:-2 3 4}; do for w in 16 100; do one "$s" "$w" || { echo "seed $s delay $w failed"; rc=1; }; done; done
$PY - "$O" ${SEEDS:-2 3 4} <<'PYEOF' || rc=1
import json, sys
import torch
O, seeds, out = sys.argv[1], sys.argv[2:], {}
for s in seeds:
    r = {}
    for arm in ("off", "on"):
        near, far = (json.load(open(f"{O}/s{s}_d{w}/ask_{arm}.json")) for w in (16, 100))
        for w in (16, 100):
            assert bool(torch.load(f"{O}/s{s}_d{w}/wm_{arm}.pt", map_location="cpu", weights_only=False)["init"]["scene_token"]) == (arm == "on")
        q = near["surprise_over_quiet"]
        r[arm] = {"near_lawful_over_random": round(q["lawful"] / q["random"], 3) if q["lawful"] and q["random"] else None,
                  "near_lawful_asked": near["looking"]["lawful"], "far_looking": far["looking"], "far_asked": far["looking_asked"], "far_size": far["size"],
                  "asks_well": bool(far["looking_asked"] and far["looking"]["lawful"] >= 0.75 and far["looking"]["lawful"] > far["size"]["lawful"])}
    a, b = r["on"]["near_lawful_over_random"], r["off"]["near_lawful_over_random"]
    r["wait_learned_on"], r["wait_learned_off"] = a is not None and a <= 0.5, b is not None and b <= 0.5
    out[s] = r
count = lambda f: sum(bool(f(out[s])) for s in seeds)
out["scene_memory_met"] = count(lambda r: r["wait_learned_on"] and not r["wait_learned_off"]) >= 2
out["lb2_met"] = {arm: count(lambda r: r[arm]["asks_well"]) >= 2 for arm in ("off", "on")}
json.dump(out, open(O + "/score.json", "w"), indent=1)
print(json.dumps(out, indent=1))
PYEOF
echo "LB2_DONE rc $rc"; exit $rc
