#!/bin/bash
#SBATCH --job-name=rung_survey
#SBATCH --cpus-per-task=4
#SBATCH --mem=6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/rs_%A_%a.out
# THE REWARD-RUNG SURVEY (ASS-038 section 4.11; owner 2026-12-05: "yes go ahead with both, M-1b first"). Which of two
# never-run ViZDoom scenarios can separate reward terms: `paid` (score only) against `base` (the default intrinsic reward,
# score never paid), `hybrid` policy, seeds 1..3, 64 segments x 256 = 16,384 decisions, `main` only (its GPU).
# A copy of tools/reftest/dtc_aa_wave.sbatch (the defend_the_center harness) that differs in: the scenario per index, the
# controller width per scenario (slot 0 + one per native action: no-op + buttons), `death: info` written explicitly (the
# tree's "auto" reads the same flag), and the code tree rs_20261205_code (dl_20261129_code + the two scenario names and the
# no-timeout death fix: without it every death in these maps read as a truncation, ASS-013 section 46).
# Peak RSS of these runs is about 5.0 GB, so 2 at a time on main (%2): three would exceed its 12,952 MB.
#   index i: map = i / 6 (0 take_cover, 1 defend_the_line), arm = (i % 6) / 3 (0 paid, 1 base), seed = i % 3 + 1
#   dry:    sbatch --array=0,3,6,9%2 --export=ALL,MODE=dry tools/reftest/rung_survey.sbatch      (4 segments, prefix rsdry)
#   survey: sbatch --array=0-11%2 --export=ALL,MODE=survey tools/reftest/rung_survey.sbatch     (prefix rs)
#   score:  python3 tools/reftest/rung_survey_check.py RUNS_ROOT dry|survey
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=rs_20261205_code
i=$SLURM_ARRAY_TASK_ID
(( i >= 0 && i < 12 )) || exit 2
MAPS=(take_cover defend_the_line); NBS=(2 3)
SCEN=${MAPS[$(( i / 6 ))]}; NB=${NBS[$(( i / 6 ))]}
if (( (i % 6) / 3 == 0 )); then ARM=paid; else ARM=base; fi
seed=$(( i % 3 + 1 ))
case ${MODE:?MODE must be dry or survey} in
  dry)    SEGS=4;  P=rsdry ;;
  survey) SEGS=64; P=rs ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
CTRL="  - {}"; for k in $(seq 0 $NB); do CTRL="$CTRL
  - {A$k: 1}"; done; CTRL=$(printf "$CTRL")
if [[ $ARM == paid ]]; then
  EXTRA='{"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0}}'
else
  EXTRA='{"policy":{"extrinsic_reward_weight":0.0,"intrinsic_reward_weight":0.7}}'
fi
if [ -x /workspace/devai/venv_mc/bin/python ]; then PY=/workspace/devai/venv_mc/bin/python; else PY=/srv/openmc/skybot/venv/bin/python; fi
"$PY" -c 'import torch; assert torch.cuda.is_available(), "the survey runs on the CUDA backend (main)"'
W=$(mktemp -d /tmp/rs_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
grep -q '"take_cover", "defend_the_line"' $W/code/tools/reftest/vizdoom_scenario_env.py || { echo "rs: $CODE lacks the survey scenarios"; exit 2; }
grep -q 'timeout = done and T > 0 and' $W/code/tools/reftest/vizdoom_scenario_env.py || { echo "rs: $CODE lacks the no-timeout death fix (ASS-013 46)"; exit 2; }
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/vizdoom_scenario_env.py $B/ladder/probe.py $W/
out=$B/runs/${P}_${ARM}_${SCEN}_s${seed}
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
  death: info
  audio: {enabled: false, sample_rate: 22050}
  controller:
$CTRL
  diagnostic_reward: {native: 0.01}
  return_log: $out/returns.jsonl
primary: {}
EOG
OVL=$($PY -c "import json,sys;b={'diagnostic':{'enabled':True,'label':'rs_$ARM'},'policy':{'arch':'hybrid','hybrid':{'latent':True}}}
e=json.loads(sys.argv[1])
def m(a,c):
  for k,v in c.items(): a[k]=m(a.get(k,{}),v) if isinstance(v,dict) and isinstance(a.get(k),dict) else v
  return a
print(json.dumps(m(b,e)))" "$EXTRA")
echo "host $(hostname) code $CODE arm $ARM scen $SCEN nb $NB seed $seed mode $MODE segments $SEGS overlay $OVL"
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
