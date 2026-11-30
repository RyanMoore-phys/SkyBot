#!/bin/bash
#SBATCH --job-name=posctl
#SBATCH --cpus-per-task=4
#SBATCH --mem=5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/posctl_%j.out
# STANDING POSITIVE CONTROL (ASS-039 R-1; owner, 2026-11-30: "Go ahead with R-1 to R-6").
# Before ANY wave from a new code tree is read, that tree must reproduce a known result: the PAID `hybrid` policy learns
# ViZDoom `basic` (ASS-037 section 3.6). One seed, 16,384 decisions. Calibration (hy_* runs, 2026-11-29, at decision 16,384):
# hybrid last tenth +74 to +76 (3 of 3), the old latent-only default -84 to -216. Threshold -50 (posctl_check.py).
# A FAIL means the tree's learner, harness or instrument is broken: read nothing from that tree until it is found.
# The score is a DIAGNOSTIC reward (ADR-011): it tests the learner, it never teaches SkyBot the game.
#
#   sbatch --export=ALL,CODE=<tree under /srv/openmc/skybot/code> /srv/openmc/skybot/reftest_20261123/rw/posctl.sbatch
#   the check lives beside this script (rw/posctl_check.py, a copy of tools/reftest/posctl_check.py), so ANY tree can be tested.
#   result: runs/posctl_<CODE>_s1/posctl.json ("pass": true|false); the job exits 1 on FAIL.
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:?set CODE to a tree under /srv/openmc/skybot/code}
seed=${SEED:-1}; SEGS=${SEGS:-64}; SCEN=basic; NB=3
if [ -x /workspace/devai/venv_mc/bin/python ]; then PY=/workspace/devai/venv_mc/bin/python; else PY=/srv/openmc/skybot/venv/bin/python; fi
W=$(mktemp -d /tmp/posctl_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
for f in tools/reftest/ref_gym_adapter.py tools/reftest/vizdoom_scenario_env.py; do
  test -s $W/code/$f || { echo "posctl: $CODE lacks $f"; exit 2; }
done
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/vizdoom_scenario_env.py $B/ladder/probe.py $W/
CTRL="  - {}"; for k in $(seq 0 $NB); do CTRL="$CTRL
  - {A$k: 1}"; done; CTRL=$(printf "$CTRL")
out=$B/runs/posctl_${CODE}_s${seed}
rm -rf $out; mkdir -p $W/games $out
cat > $W/games/ref_${SCEN}.yaml <<EOG
game:
  name: ref_${SCEN}
  env_name: Gym-RefDoom-${SCEN}-v0
  backend: plugin
  adapter: ref_gym_adapter:RefGymAdapter
  gym_id: "vizdoom_scenario_env:RefDoom-${SCEN}-v0"
  timing: synchronous
  streams: 2
  death: info
  audio: {enabled: false, sample_rate: 22050}
  controller:
$CTRL
  diagnostic_reward: {native: 0.01}
  return_log: $out/returns.jsonl
primary: {}
EOG
OVL='{"diagnostic":{"enabled":true,"label":"posctl"},"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0,"arch":"hybrid","hybrid":{"latent":true,"latent_dropout":0.0}}}'
echo "posctl host $(hostname) code $CODE seed $seed segs $SEGS"
cd $W/code
PROBE_OUT=$out/probe.jsonl PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 \
PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_OVERLAY="$OVL" \
$PY $W/probe.py tour --order ref_${SCEN} --seed $seed --out $out/tour
gzip -f $out/tour/run.log || true
rc=0; $PY $B/rw/posctl_check.py --run $out --code $CODE --seed $seed --decisions $(( SEGS * 256 )) || rc=$?
rm -rf $W
exit $rc
