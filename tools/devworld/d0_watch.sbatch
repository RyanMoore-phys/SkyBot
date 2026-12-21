#!/bin/bash
#SBATCH --job-name=d0_watch
#SBATCH --cpus-per-task=4
#SBATCH --mem=6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/d0_%A_%a.out
# GOV-035 stage D0 (ASS-044; owner 2026-12-06: "keep building D0"): SkyBot WATCHES physical events through its own eyes
# (first person only, ADR-015 item 6) in tools/devworld/watch_env.py. One do-nothing action, no reward. Its world model
# trains on what it sees through the normal harness (probe.py tour, 2 streams, `hybrid` policy). Then
# tools/devworld/voe_probe.py asks whether it is more surprised by impossible events than possible ones, beside the same
# architecture untrained and a pixel-change baseline.
#   dry:   sbatch --array=0 --export=ALL,MODE=dry,READER=<dir> d0_watch.sbatch     (seed 1, 4 segments, prefix d0dry, kept)
#   keep:  sbatch --array=0-2 --export=ALL,MODE=keep,READER=<dir> d0_watch.sbatch  (seeds 1-3, SEGS default 64, prefix d0)
#   probe: sbatch --array=0-2 --export=ALL,MODE=probe,PFX=d0,READER=<dir> d0_watch.sbatch  (trained and untrained)
#   score: python3 tools/devworld/d0_check.py RUNS_ROOT
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:-rf_20261206_code}
CLIPS=${CLIPS:-/srv/openmc/skybot/devworld/d0_clips_20261206.npz}
HERE=${READER:?READER must name the reader directory}/tools/devworld
seed=$(( SLURM_ARRAY_TASK_ID + 1 ))
case ${MODE:?MODE must be dry, keep or probe} in
  dry)   SEGS=4; P=d0dry ;;
  keep)  SEGS=${SEGS:-64}; P=${PFX:-d0} ;;
  probe) SEGS=0; P=${PFX:-d0} ;;
  *) echo "MODE must be dry, keep or probe"; exit 2 ;;
esac
test -s "$CLIPS" || { echo "d0: no clip set at $CLIPS"; exit 2; }
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi   # CPU nodes: the shared 3.15 venv (OPS-012 13)
unset PORT_DEVICE
W=$(mktemp -d /tmp/d0_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
cp $W/code/tools/reftest/ref_gym_adapter.py $HERE/watch_env.py $HERE/voe_probe.py $B/ladder/probe.py $W/
out=$B/runs/${P}_watch_s${seed}
if [ $MODE = probe ]; then
  test -d $out/tour/brain/logs/checkpoints || { echo "probe: $out has no kept brain"; exit 2; }
else
  mkdir "$out"   # never overwrite a retained run
fi
mkdir -p $W/games
RETLOG="  return_log: $out/returns.jsonl"; [ $MODE = probe ] && RETLOG=""
cat > $W/games/dev_watch.yaml <<EOG
game:
  name: dev_watch
  env_name: Gym-DevWorld-Watch-v0
  backend: plugin
  adapter: ref_gym_adapter:RefGymAdapter
  gym_id: "watch_env:DevWorld-Watch-v0"
  timing: synchronous
  streams: 2
  death: info
  audio: {enabled: false, sample_rate: 22050}
  controller:
  - {}
  - {A0: 1}
  diagnostic_reward: {native: 0.0}
$RETLOG
primary: {}
EOG
OVL='{"diagnostic":{"enabled":true,"label":"d0_watch"},"policy":{"arch":"hybrid","hybrid":{"latent":true,"latent_dropout":0.0}}}'
"$PY" -c 'import torch; print("versions torch", torch.__version__)'
echo "d0 host $(hostname) code $CODE mode $MODE seed $seed segs $SEGS clips $CLIPS"
export DEVWORLD_CLIPS=$CLIPS
cd $W/code
rc=0
if [ $MODE = probe ]; then
  # D0b (ASS-045): TAG names the outputs (voe_probe[_untrained]_<TAG>.json; unset = D0's names) and UNTRAINED=0 skips the
  #   untrained probe (the A/A set needs only the trained brain). Both unset = D0 exactly.
  tagarg=(); [ -n "${TAG:-}" ] && tagarg=(--tag "$TAG")   # one argument even with spaces (ASS-013 section 51)
  for u in "" --untrained; do
    [ "$u" = --untrained ] && [ "${UNTRAINED:-1}" = 0 ] && continue
    DEVWORLD_MODE=probe PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=1 PORT_STREAMS=2 \
    PORT_THREADS=4 PORT_LOG_LEVEL=WARNING $PY $W/voe_probe.py "$out" $u ${tagarg[@]+"${tagarg[@]}"} || rc=$?
  done
else
  echo "$OVL" > $out/overlay.json
  DEVWORLD_MODE=train PROBE_OUT=$out/probe.jsonl PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 \
  PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO \
  PORT_OVERLAY="$OVL" /usr/bin/time -v -o $out/time.txt $PY $W/probe.py tour --order dev_watch --seed $seed --out $out/tour --keep || rc=$?
  grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
  gzip -f $out/tour/run.log || true
fi
rm -r "$W"
echo "rc=$rc"
exit $rc
