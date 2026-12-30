#!/bin/bash
#SBATCH --job-name=seen_probe
#SBATCH --nodelist=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=12000
#SBATCH --gres=vram:2300
#SBATCH --time=7-00:00:00
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/seen_probe_%j.out
# GOV-038 3.9.4: asks a kept see-it-and-reach brain what it can see (tools/devworld/reach_seen_probe.py, copied beside this script). SEED=2|4. About 15 minutes.
set -uo pipefail
T=${TREE:?set TREE to the tree the life was lived in}; s=${SEED:?}
PY=/workspace/devai/venv_py315/bin/python; B=/srv/openmc/skybot/reftest_20261123
L=$B/runs/reach_seen_keep_s$s/seen_s$s
cd "$T" || exit 1
export MUJOCO_GL=egl PYTHONPATH=.:tools OMP_NUM_THREADS=2
$PY - "$L/returns.jsonl" "$B/runs/reach_seen_all/seen_s$s/returns.jsonl" <<'PYEOF' || exit 1
import json, sys
a, b = ([json.loads(x) for x in open(f)] for f in sys.argv[1:])
k = lambda r: (r["stream"], r["episode"], r["final"], r["told"])
same = next((i for i, (x, y) in enumerate(zip(a, b)) if k(x) != k(y)), min(len(a), len(b)))
late = lambda r: [x["final"] for i, x in enumerate(r) if x["told"] and i >= 80]
print("SAME_LIFE", json.dumps({"episodes": [len(a), len(b)], "first_difference_at": same, "identical": same == len(a) == len(b),
                               "mean_exam_m": [round(sum(late(r)) / len(late(r)), 4) for r in (a, b)]}))
PYEOF
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 2400 ]; do sleep 30; done
$PY $B/rw/reach_seen_probe.py "$L" --out "$L/probe.json" || exit 1
echo PROBE_DONE
