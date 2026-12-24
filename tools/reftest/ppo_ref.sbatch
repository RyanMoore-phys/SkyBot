#!/bin/bash
#SBATCH --job-name=ppo_ref
#SBATCH --cpus-per-task=4
#SBATCH --mem=3500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/ppo_ref_%A_%a.out
# GOV-034 rung R0 (owner 2026-12-06: "add a single-file PPO reference to the plan"): the single-file reference PPO
# (tools/reftest/ppo_ref.py) on the forced-visible maze (index 0-2, seeds 1-3, 32,768 junction decisions) and ViZDoom basic
# (index 3-5, seeds 1-3, 100,000 decisions), CPU. Run from a reader directory holding tools/reftest/.
#   sbatch --array=0-5 --export=ALL,READER=<dir> tools/reftest/ppo_ref.sbatch
#   score: python3 tools/reftest/ppo_ref_check.py RUNS_ROOT
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
HERE=${READER:?READER must name the reader directory}/tools/reftest
i=$SLURM_ARRAY_TASK_ID; seed=$(( i % 3 + 1 ))
if (( i < 3 )); then ENV=maze; KIND=maze; STEPS=32768; else ENV=doom:basic; KIND=basic; STEPS=100000; fi
out=$B/runs/ppo_ref_${TAG:-}${KIND}_s${seed}      # TAG=bootfix_ : a rerun under its own name (ASS-013 51.4)
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi   # requeued by Slurm (AI/gaming mode): keep the partial run aside, start fresh (GOV-036 L4 harness finding)
mkdir "$out"   # never overwrite a retained run
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi   # CPU nodes: the shared 3.15 venv (OPS-012 13)
W=$(mktemp -d /tmp/ppo_ref_XXXX)
cp $HERE/ppo_ref.py $HERE/sb3_maze.py $HERE/cue_tmaze_env.py $HERE/vizdoom_scenario_env.py $W/
"$PY" -c 'import torch, vizdoom; print("versions torch", torch.__version__, "vizdoom", vizdoom.__version__)'
echo "host $(hostname) env $ENV seed $seed steps $STEPS"
rc=0
PYTHONPATH=$W /usr/bin/time -v -o $out/time.txt "$PY" $W/ppo_ref.py --env $ENV --steps $STEPS --seed $seed --out $out || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
rm -r "$W"
echo "rc=$rc"
exit $rc
