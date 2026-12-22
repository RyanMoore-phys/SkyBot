#!/bin/bash
#SBATCH --job-name=ppo_lstm
#SBATCH --cpus-per-task=4
#SBATCH --mem=3500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/ppo_lstm_%A_%a.out
# ASS-043 section 9 (owner 2026-12-10: "yes, go ahead with the LSTM reference after 3.15"): the recurrent reference PPO
# (tools/reftest/ppo_ref.py --memory lstm) on the forced cue maze played frame by frame, CPU, Python 3.15.
#   index 0-2: LSTM, hidden cue, seeds 1-3       -> runs/ppo_lstm_hid_s<seed>
#   index 3:   LSTM, visible cue, seed 1         -> runs/ppo_lstm_vis_s1       (positive control)
#   index 4:   no memory (4 frames), hidden, s1  -> runs/ppo_stack_hid_s1      (negative control: no leak)
# 196,608 frames each (32,768 trials of 6 frames). PFX (default ppo) and STEPS override them for the dry run.
#   sbatch --array=0-4 --export=ALL,READER=<dir> tools/reftest/ppo_lstm.sbatch
#   score: python3 tools/reftest/lstm_ref_check.py RUNS_ROOT
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
HERE=${READER:?READER must name the reader directory}/tools/reftest
i=$SLURM_ARRAY_TASK_ID
case $i in
  0|1|2) ENV=maze_seq:hidden;  MEM=lstm;  NAME=lstm_hid; seed=$(( i + 1 )) ;;
  3)     ENV=maze_seq:visible; MEM=lstm;  NAME=lstm_vis; seed=1 ;;
  4)     ENV=maze_seq:hidden;  MEM=stack; NAME=stack_hid; seed=1 ;;
  *) echo "index must be 0-4"; exit 2 ;;
esac
STEPS=${STEPS:-196608}
# WAIT (GOV-036 L5b): unset = the maze exactly as before. WAIT=10: 10 forced waits before the walk (cue gone 14 frames,
#   trials of 16 frames; give PFX=ppow10 and STEPS=524288 for the same 32,768 trials). Read: lstm_ref_check.py --prefix.
case ${WAIT:-} in "") ;; 10) ENV=${ENV}_w10 ;; *) echo "WAIT must be 10"; exit 2 ;; esac
out=$B/runs/${PFX:-ppo}_${NAME}_s${seed}
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi   # requeued by Slurm (AI/gaming mode): keep the partial run aside, start fresh (GOV-036 L4 harness finding)
mkdir "$out"   # never overwrite a retained run
PY=/workspace/devai/venv_py315/bin/python
W=$(mktemp -d /tmp/ppo_lstm_XXXX)
cp $HERE/ppo_ref.py $HERE/sb3_maze.py $HERE/cue_tmaze_env.py $HERE/vizdoom_scenario_env.py $W/
"$PY" -c 'import sys, torch; print("python", sys.version.split()[0], "torch", torch.__version__)'
echo "host $(hostname) env $ENV memory $MEM seed $seed steps $STEPS"
rc=0
PYTHONPATH=$W /usr/bin/time -v -o $out/time.txt "$PY" $W/ppo_ref.py --env $ENV --memory $MEM --steps $STEPS --seed $seed \
  --out $out || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
rm -r "$W"
echo "rc=$rc"
exit $rc
