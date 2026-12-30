#!/bin/bash
#SBATCH --job-name=reach_imagine
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=5000
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/reach_imagine_%j.out
# GOV-038 3.8.2, counted: SkyBot reaches by imagining first, in its own loop. Three fresh lives, and beside each one that hardly studies.
# Throwaway brains (the told goals are an exam). DRY=1: a few minutes on the CPU, to see that every line of this file runs; never a result.
set -uo pipefail
T=${TREE:?set TREE to an immutable code tree}
PY=/workspace/devai/venv_py315/bin/python
O=${OUT:-/srv/openmc/skybot/reftest_20261123/runs/reach_imagine}
[ ! -d "$O" ] || mv "$O" "${O}_requeued_$(date +%s)_r${SLURM_RESTART_COUNT:-0}" || { echo "the old folder could not be moved aside"; exit 1; }
mkdir -p "$O"; cd "$T"
SEGS=20 STUDY=128 FROM=80; [ "${DRY:-0}" = 1 ] && { SEGS=1 STUDY=1 FROM=0; export PORT_DEVICE=cpu; }
export PYTHONPATH=.:tools MUJOCO_GL=egl OMP_NUM_THREADS=4 PORT_IMAGE=64 PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_WM_EVERY=32 \
  PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PORT_OVERLAY='{"diagnostic":{"enabled":true,"label":"reach_imagine"},"world_model":{"batch_size":4,"wm2":{"record":true}}}'
life() { # NAME SEED STUDY
  [ "${DRY:-0}" = 1 ] || until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 3400 ]; do sleep 30; done
  mkdir -p "$O/$1/games"
  sed "s#^game:#game:\n  return_log: $O/$1/returns.jsonl#; s#body_planner: {enabled: true}#body_planner: {enabled: true, birth: 2000}#" \
    configs/games/body/reach_imagine.yaml > "$O/$1/games/reach_imagine.yaml"
  grep -q "birth: 2000" "$O/$1/games/reach_imagine.yaml" || return 1
  PORT_GAMES_DIR=$O/$1/games PORT_TRAIN_ITERS=$3 /usr/bin/time -v -o "$O/$1/time.txt" $PY tools/brain_portability.py tour --order reach_imagine \
    --seed "$2" --out "$O/$1/out" > "$O/$1/log.txt" 2>&1; }
rc=0
for s in ${SEEDS:-2 3 4}; do
  life "imagine_s$s" "$s" $STUDY || { echo "life imagine_s$s failed"; rc=1; }
  life "unstudied_s$s" "$s" 1 || { echo "life unstudied_s$s failed"; rc=1; }
done
$PY - "$O" "$FROM" ${SEEDS:-2 3 4} <<'PYEOF' || rc=1
import json, os, re, sys
import numpy as np
O, start, seeds, out = sys.argv[1], int(sys.argv[2]), sys.argv[3:], {}
for s in seeds:
    r = {}
    for arm in ("imagine", "unstudied"):
        d = f"{O}/{arm}_s{s}"
        rows = [json.loads(x) for x in open(d + "/returns.jsonl")]
        f = np.array([x["final"] for i, x in enumerate(rows) if x["told"] and i >= start])
        line = re.search(r"body planner: ([^\"]*)", open(d + "/out/result.json").read())
        r[arm] = {"told": len(f), "mean_m": float(f.mean()), "within_0.10": int((f <= 0.10).sum()), "episodes": len(rows),
                  "minutes": (rows[-1]["t"] - rows[0]["t"]) / 60, "planner": line and line[1]}
    a, b = r["imagine"], r["unstudied"]
    r["valid"] = a["told"] >= 20 and b["told"] >= 20 and all(int(re.search(r"told (\d+)", x["planner"])[1]) > 0 for x in (a, b)) and \
        all(lo <= int(re.search(r"learned (\d+)", x["planner"])[1]) <= hi for x, lo, hi in ((a, 70000, 90000), (b, 1, 2000)))
    r["passes"] = bool(r["valid"] and a["mean_m"] <= 0.10 and a["mean_m"] <= 0.5 * b["mean_m"])
    out[s] = r
out["met"] = sum(out[s]["passes"] for s in seeds) >= 2 and all(out[s]["valid"] for s in seeds)
json.dump(out, open(O + "/score.json", "w"), indent=1)
print(json.dumps(out, indent=1))
PYEOF
echo "REACH_DONE rc $rc"; exit $rc
