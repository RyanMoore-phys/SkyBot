#!/bin/bash
#SBATCH --job-name=sb3_maze
#SBATCH --cpus-per-task=4
#SBATCH --mem=3500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/sb3maze_%A_%a.out
# SB3 PPO on the forced-visible cue maze (ASS-043 section 6.6; owner 2026-12-06: "go ahead with the SB3 PPO run on the
# maze"). The reference recipe (tools/reftest/sb3_reference.py) on the junction-only wrapper (tools/reftest/sb3_maze.py),
# seeds 1..3, 32,768 junction decisions each, CPU. Run from a reader directory that holds tools/reftest/.
#   sbatch --array=0-2 --export=ALL,READER=<dir> tools/reftest/sb3_maze.sbatch
#   score: python3 tools/reftest/sb3_maze_check.py RUNS_ROOT
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
HERE=${READER:?READER must name the reader directory}/tools/reftest
seed=$(( SLURM_ARRAY_TASK_ID + 1 ))
out=$B/runs/sb3maze_s${seed}
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi   # requeued by Slurm (AI/gaming mode): keep the partial run aside, start fresh (GOV-036 L4 harness finding)
mkdir "$out"   # never overwrite a retained run
if [ -x /workspace/devai/venv_mc/bin/python ]; then
  PY=/workspace/devai/venv_mc/bin/python; LIB=/workspace/experiments/reftest_20261123/pylib
else
  PY=/srv/openmc/skybot/venv/bin/python; LIB=$B/pylib
fi
W=$(mktemp -d /tmp/sb3maze_XXXX)
cp $HERE/sb3_maze.py $HERE/cue_tmaze_env.py $HERE/vizdoom_scenario_env.py $W/
"$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import stable_baselines3, torch; print("versions sb3", stable_baselines3.__version__, "torch", torch.__version__)' "$LIB"
echo "host $(hostname) seed $seed py $PY"
rc=0
PYTHONPATH=$LIB:$W /usr/bin/time -v -o $out/time.txt "$PY" $W/sb3_maze.py --steps 32768 --seed $seed --out $out || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
rm -r "$W"
echo "rc=$rc"
exit $rc
