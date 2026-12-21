#!/bin/bash
#SBATCH --job-name=dtc_aa
#SBATCH --cpus-per-task=4
#SBATCH --mem=5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/dtcaa_%A_%a.out
# THE A/A FLOOR ON defend_the_center (ASS-038 section 4.6; owner 2026-12-03: "keep working on adjustments right now and do a
# and b"). ASS-038 4.5 found that `base` seeds alone spread as wide as the effects screened for; no reward screen on this
# map can be read before its A/A floor is measured.
# A copy of rw/dtc_s45_wave.sbatch (jobs 292 and 321) that differs ONLY in the seeds: the `base` arm's twin at seeds
# 1001..1005 (seed + 1000, CLAUDE.md: an A/A twin differs from its control in the noise the floor measures). Same code tree
# (dl_20261129_code, whose positive control passed as job 304), same overlay, same budget (64 segments x 256 = 16,384
# decisions), same harness, `main` only (its GPU; the five `base` seeds ran there). Peak RSS is recorded (time.txt).
#   sbatch --array=0-4 rw/dtc_aa_wave.sbatch          (index i -> seed 1001 + i; out runs/dtc_base_defend_the_center_s100N)
# D-1 (ASS-038 4.7): sbatch --array=0-5%2 --mem=6300 --export=ALL,MODE=sizing tools/reftest/dtc_aa_wave.sbatch
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
i=$SLURM_ARRAY_TASK_ID
SCEN=defend_the_center; NB=3
CTRL="  - {}"; for k in $(seq 0 $NB); do CTRL="$CTRL
  - {A$k: 1}"; done; CTRL=$(printf "$CTRL")
case ${MODE:-aa} in
  aa)
    (( i >= 0 && i < 5 )) || exit 2
    ARM=base; seed=$((1001 + i)); SEGS=64; P=dtc ;;
  sizing)
    (( i >= 0 && i < 6 )) || exit 2
    if (( i < 3 )); then ARM=paid; else ARM=base; fi
    seed=$((1 + i % 3)); SEGS=128; P=dtc32k ;;
  floor32k)
    (( i >= 0 && i < 7 )) || exit 2
    ARM=base; P=dtc32k; SEGS=128
    if (( i < 2 )); then seed=$((4+i)); else seed=$((999+i)); fi ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
if [[ $ARM == paid ]]; then
  EXTRA='{"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0}}'
else
  EXTRA='{"policy":{"extrinsic_reward_weight":0.0,"intrinsic_reward_weight":0.7}}'
fi
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi   # CPU nodes: the shared 3.15 venv (OPS-012 13)
if [[ ${MODE:-aa} != aa ]]; then
  "$PY" -c 'import torch; assert torch.cuda.is_available(), "sizing requires the historical CUDA backend"'
fi
W=$(mktemp -d /tmp/rwaa_XXXX)
cp -r /srv/openmc/skybot/code/dl_20261129_code $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/vizdoom_scenario_env.py $B/ladder/probe.py $W/
out=$B/runs/${P}_${ARM}_${SCEN}_s${seed}
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi   # requeued by Slurm (AI/gaming mode): keep the partial run aside, start fresh (GOV-036 L4 harness finding)
mkdir "$out"  # retain evidence if the same arm and seed already exist
mkdir -p "$W/games"
cat > $W/games/ref_${SCEN}.yaml <<EOG
game:
  name: ref_${SCEN}
  env_name: Gym-RefDoom-${SCEN}-v0
  backend: plugin
  adapter: ref_gym_adapter:RefGymAdapter
  gym_id: "vizdoom_scenario_env:RefDoom-${SCEN}-v0"
  timing: synchronous
  streams: 2
  audio: {enabled: false, sample_rate: 22050}
  controller:
$CTRL
  diagnostic_reward: {native: 0.01}
  return_log: $out/returns.jsonl
primary: {}
EOG
OVL=$($PY -c "import json,sys;b={'diagnostic':{'enabled':True,'label':'dtc_$ARM'},'policy':{'arch':'hybrid','hybrid':{'latent':True}}}
e=json.loads(sys.argv[1])
def m(a,c):
  for k,v in c.items(): a[k]=m(a.get(k,{}),v) if isinstance(v,dict) and isinstance(a.get(k),dict) else v
  return a
print(json.dumps(m(b,e)))" "$EXTRA")
echo "host $(hostname) arm $ARM scen $SCEN seed $seed mode ${MODE:-aa} segments $SEGS overlay $OVL"
echo "$OVL" > $out/overlay.json
cd $W/code
rc=0
PROBE_OUT=$out/probe.jsonl PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 \
PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_OVERLAY="$OVL" \
/usr/bin/time -v -o $out/time.txt $PY $W/probe.py tour --order ref_${SCEN} --seed $seed --out $out/tour || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
gzip -f $out/tour/run.log || true
rm -rf $W
echo "rc=$rc"
exit $rc
