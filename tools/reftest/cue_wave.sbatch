#!/bin/bash
#SBATCH --job-name=cue_ab
#SBATCH --cpus-per-task=4
#SBATCH --mem=4300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/cue_%A_%a.out
# ASS-041, does the world model's latent give the policy memory? (owner 2026-11-30: "approve the T-maze design, build it and
# the follow through with everything else"). The cue T-maze (tools/reftest/cue_tmaze_env.py) through the positive control's
# harness: `hybrid` policy, the score paid as a DIAGNOSTIC reward (ADR-011), synchronous, 2 streams.
# Arms (index a = array id / 3, seed = array id % 3 + 1 + offset):
#   0 vis_lat     cue visible, latent on        1 vis_nolat   cue visible, latent off
#   2 hid_lat     cue hidden,  latent on        3 hid_nolat   cue hidden,  latent off
#   4 hid_lat_aa  cue hidden,  latent on, seed + 1000 (the A/A twin; a same-seed rerun repeats exactly on this harness)
# MODE=calib: arm 0 seed 1, SEGS (default 64 = 16,384 decisions), into runs/cuecal_*  (sets the screen's budget)
# MODE=dry:   4 segments, into runs/cuedry_*      MODE=full: SEGS segments (set from the calibration), into runs/cue_*
#   sbatch --array=0 --export=ALL,MODE=calib rw/cue_wave.sbatch
#   sbatch --array=0,3,6,9,12 --export=ALL,MODE=dry rw/cue_wave.sbatch        (seed 1 of each arm)
#   sbatch --array=0-14 --export=ALL,MODE=full,SEGS=<n> rw/cue_wave.sbatch
# `main` only (its GPU; never mixed with CPU nodes), 3 at a time (--mem 4300; peak RSS recorded).
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:-cue_20261130_code}
ARMS=(vis_lat vis_nolat hid_lat hid_nolat hid_lat_aa); VARS=(visible visible hidden hidden hidden)
LATS=(true false true false true); OFFS=(0 0 0 0 1000)
i=$SLURM_ARRAY_TASK_ID; a=$(( i / 3 )); s=$(( i % 3 + 1 ))
ARM=${ARMS[$a]}; VAR=${VARS[$a]}; LAT=${LATS[$a]}; seed=$(( s + ${OFFS[$a]} ))
MODE=${MODE:-full}
case $MODE in
  calib) SEGS=${SEGS:-64}; P=cuecal;;
  dry)   SEGS=4; P=cuedry;;
  full)  SEGS=${SEGS:?set SEGS from the calibration}; P=cue;;
  *) echo "MODE must be calib, dry or full"; exit 2;;
esac
if [ -x /workspace/devai/venv_mc/bin/python ]; then PY=/workspace/devai/venv_mc/bin/python; else PY=/srv/openmc/skybot/venv/bin/python; fi
W=$(mktemp -d /tmp/cueab_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
for f in tools/reftest/ref_gym_adapter.py tools/reftest/cue_tmaze_env.py; do
  test -s $W/code/$f || { echo "cue: $CODE lacks $f"; exit 2; }
done
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/cue_tmaze_env.py $B/ladder/probe.py $W/
out=$B/runs/${P}_${ARM}_s${seed}
rm -rf $out; mkdir -p $W/games $out
cat > $W/games/ref_cue.yaml <<EOG
game:
  name: ref_cue
  env_name: Gym-CueTMaze-${VAR}-v0
  backend: plugin
  adapter: ref_gym_adapter:RefGymAdapter
  gym_id: "cue_tmaze_env:CueTMaze-${VAR}-v0"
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
  return_log: $out/returns.jsonl
primary: {}
EOG
OVL='{"diagnostic":{"enabled":true,"label":"cue_'$ARM'"},"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0,"arch":"hybrid","hybrid":{"latent":'$LAT',"latent_dropout":0.0}}}'
echo "cue host $(hostname) code $CODE arm $ARM variant $VAR latent $LAT seed $seed mode $MODE segs $SEGS"
echo "$OVL" > $out/overlay.json
cd $W/code
rc=0
PROBE_OUT=$out/probe.jsonl PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 \
PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_OVERLAY="$OVL" \
/usr/bin/time -v -o $out/time.txt $PY $W/probe.py tour --order ref_cue --seed $seed --out $out/tour || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
gzip -f $out/tour/run.log || true
rm -rf $W
echo "rc=$rc"
exit $rc
