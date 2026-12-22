#!/bin/bash
#SBATCH --job-name=ppo_mg
#SBATCH --cpus-per-task=4
#SBATCH --mem=3500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/ppo_mg_%A_%a.out
# GOV-036 L5a, the reference first (owner 2026-12-15: "Okay follow you recommended 1-5 in order", step 3): the
# single-file reference PPO (tools/reftest/ppo_ref.py, SB3's recipe) on MiniGrid Memory S7 seen first person
# (tools/reftest/bench_envs.py: Bench-MiniGrid-MemoryS7-v0, 56 x 56, 7 actions), CPU, Python 3.15.
#   index 0-2: --memory lstm, seeds 1-3   -> runs/<PFX>_lstm_s<seed>
#   index 3-5: --memory none, seeds 1-3   -> runs/<PFX>_none_s<seed>   (memory-less: success near chance, 0.5)
# PFX (default mg) and STEPS (required; set by the registration after the dry run) name and size the runs.
#   sbatch --array=0-5 --export=ALL,READER=<tree>,STEPS=<n> tools/reftest/ppo_minigrid.sbatch
#   score: python3 tools/reftest/minigrid_check.py RUNS_ROOT --prefix <PFX> --steps <STEPS>
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
HERE=${READER:?READER must name the reader directory}/tools/reftest
i=$SLURM_ARRAY_TASK_ID
case $i in
  0|1|2) MEM=lstm; seed=$(( i + 1 )) ;;
  3|4|5) MEM=none; seed=$(( i - 2 )) ;;
  *) echo "index must be 0-5"; exit 2 ;;
esac
STEPS=${STEPS:?STEPS must be set}
ENV=gym:Bench-MiniGrid-MemoryS7-v0
out=$B/runs/${PFX:-mg}_${MEM}_s${seed}
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi   # requeued by Slurm (AI/gaming mode): keep the partial run aside, start fresh (GOV-036 L4 harness finding)
mkdir "$out"   # never overwrite a retained run
# main: Python 3.15 (venv_py315); the CPU nodes (skybot, node1; owner 2026-12-15: "Can't we place less important jobs on
# them") use the shared CPU venv venv_py315 (Python 3.15, torch 2.15 CPU; OPS-012 section 13). A seed's lstm and none runs share one node (pairs never
# split across machines, OPS-012 section 2).
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi
W=$(mktemp -d /tmp/ppo_mg_XXXX)
cp $HERE/ppo_ref.py $HERE/sb3_maze.py $HERE/cue_tmaze_env.py $HERE/vizdoom_scenario_env.py $HERE/bench_envs.py $W/
export PYTHONPATH=$W:$B/pylib_bench
"$PY" -c 'import sys, torch, minigrid; print("python", sys.version.split()[0], "torch", torch.__version__, "minigrid", minigrid.__version__)'
echo "host $(hostname) env $ENV memory $MEM seed $seed steps $STEPS"
rc=0
/usr/bin/time -v -o $out/time.txt "$PY" $W/ppo_ref.py --env $ENV --memory $MEM --steps $STEPS --seed $seed --out $out || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
rm -r "$W"
echo "rc=$rc"
exit $rc
