#!/bin/bash
#SBATCH --job-name=fx_tour
#SBATCH --cpus-per-task=4
#SBATCH --mem=6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/fx_tour_%j.out
# The fix check (RES-019 section 8; owner 2026-12-07: "Please fix SkyBot first. After you have fixed it, please confirm
# there are no more issues with the learning ... Please try to do one run for this, check it across multiple envs, as well
# as the transition across multiple environments. Do this in as brief of a test as possible").
# ONE brain, ONE seed, three legs in a row (8,192 decisions each, PORT_SEGS 32), tree fx_20261207_code (the fixed defaults):
#   leg 1 ref_maze_a   the visible-cue T-maze (ASS-041's control): learn it AND keep it
#   leg 2 ref_basic    ViZDoom basic (the positive control's game): learn a new game after the maze
#   leg 3 ref_maze_b   the same maze again: is the skill kept across the switch, and relearned?
# Each leg writes its own return log. The `hybrid` policy is paid the score as a DIAGNOSTIC reward (ADR-011), as
# posctl.sbatch and cue_wave.sbatch pay it.
#   sbatch --export=ALL,CODE=fx_20261207_code fx_tour.sbatch ; score: python3 fx_check.py RUNS_ROOT
#   RES-019 8.2 (4x budget): --export=ALL,CODE=fx_20261207_code,SEGS=128,OUTNAME=fx_tour32k_s1 ;
#   score: python3 fx_check.py RUNS_ROOT --tour fx_tour32k_s1 --posctl posctl_fx_20261207_code_s1 --decisions 32768
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:?set CODE}
seed=${SEED:-1}; SEGS=${SEGS:-32}
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi   # CPU nodes: the shared 3.15 venv (OPS-012 13)
unset PORT_DEVICE
W=$(mktemp -d /tmp/fx_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
for f in tools/reftest/ref_gym_adapter.py tools/reftest/vizdoom_scenario_env.py tools/reftest/cue_tmaze_env.py; do
  test -s $W/code/$f || { echo "fx: $CODE lacks $f"; exit 2; }
done
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/vizdoom_scenario_env.py $W/code/tools/reftest/cue_tmaze_env.py \
   $B/ladder/probe.py $W/
out=$B/runs/${OUTNAME:-fx_tour_s${seed}}   # OUTNAME: a new name per re-run (RES-019 8.2: fx_tour32k_s1)
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi   # requeued by Slurm (AI/gaming mode): keep the partial run aside, start fresh (GOV-036 L4 harness finding)
mkdir "$out"   # never overwrite a retained run
mkdir -p $W/games
for leg in maze_a maze_b; do
cat > $W/games/ref_${leg}.yaml <<EOG
game:
  name: ref_${leg}
  env_name: Gym-CueTMaze-visible-v0
  backend: plugin
  adapter: ref_gym_adapter:RefGymAdapter
  gym_id: "cue_tmaze_env:CueTMaze-visible-v0"
  timing: synchronous
  streams: 2
  death: info
  audio: {enabled: false, sample_rate: 22050}
  controller:
  - {}
  - {A0: 1}
  - {A1: 1}
  - {A2: 1}
  - {A3: 1}
  - {A4: 1}
  diagnostic_reward: {native: 1.0}
  return_log: $out/returns_${leg}.jsonl
primary: {}
EOG
done
cat > $W/games/ref_basic.yaml <<EOG
game:
  name: ref_basic
  env_name: Gym-RefDoom-basic-v0
  backend: plugin
  adapter: ref_gym_adapter:RefGymAdapter
  gym_id: "vizdoom_scenario_env:RefDoom-basic-v0"
  timing: synchronous
  streams: 2
  death: info
  audio: {enabled: false, sample_rate: 22050}
  controller:
  - {}
  - {A0: 1}
  - {A1: 1}
  - {A2: 1}
  - {A3: 1}
  diagnostic_reward: {native: 0.01}
  return_log: $out/returns_basic.jsonl
primary: {}
EOG
OVL='{"diagnostic":{"enabled":true,"label":"fx_tour"},"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0,"arch":"hybrid","hybrid":{"latent":true,"latent_dropout":0.0}}}'
# MEM (GOV-036 L3): unset = the overlay exactly as before. MEM=lstm adds policy.memory lstm (give OUTNAME, e.g.
#   fxlstm_tour32k_s1, so the run never shares a folder with a memory-off tour).
case ${MEM:-} in "") ;; lstm) OVL=${OVL/'"arch":"hybrid",'/'"arch":"hybrid","memory":"lstm",'} ;; *) echo "MEM must be lstm"; exit 2 ;; esac
# KEEP=1 (ASS-047 5.2): a changed game keeps the action head and critic. Unset = the overlay exactly as before.
case ${KEEP:-} in "") ;; 1) OVL="{\"loop\":{\"keep_policy_on_reward_change\":true},${OVL#\{}" ;; *) echo "KEEP must be 1"; exit 2 ;; esac
# BOOST=60 (ASS-047 5.2, gentler way): with KEEP=1, exploration stays raised for that many updates after a changed game (20 before).
case ${BOOST:-} in "") ;; *[!0-9]*) echo "BOOST must be a number"; exit 2 ;; *) OVL=${OVL/"keep_policy_on_reward_change\":true"/"keep_policy_on_reward_change\":true,\"policy_features_boost\":{\"updates\":$BOOST}"}; grep -q "policy_features_boost" <<< "$OVL" || { echo "BOOST needs KEEP=1"; exit 2; } ;; esac
echo "$OVL" > $out/overlay.json
"$PY" -c 'import torch; print("versions torch", torch.__version__)'
echo "fx host $(hostname) code $CODE seed $seed segs per leg $SEGS"
cd $W/code
# The tour deletes its brain folder when it ends, and with it the ledger of who chose each action (policy or saved skill;
# ASS-047 3.3). A second hard link keeps that one file; it never touches the run.
LED=$out/tour/brain/paths/runlogs/learning.jsonl
( while [ ! -e "$LED" ]; do sleep 20; done; ln "$LED" "$out/learning.jsonl" ) & LINKER=$!
rc=0
BOOST_LOG=$out/boost.txt PROBE_OUT=$out/probe.jsonl PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 \
PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_OVERLAY="$OVL" \
/usr/bin/time -v -o $out/time.txt $PY ${BOOST:+$B/rw/boost_probe.py} $W/probe.py tour --order ref_maze_a,ref_basic,ref_maze_b --seed $seed --out $out/tour || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
gzip -f $out/tour/run.log || true
kill "$LINKER" 2>/dev/null || true
[ -z "${BOOST:-}" ] || { n=$(grep -c " $BOOST$" $out/boost.txt); echo "boosts started $n"; [ "$n" -ge 2 ] || rc=3; }
rm -r "$W"
echo "rc=$rc"
exit $rc
