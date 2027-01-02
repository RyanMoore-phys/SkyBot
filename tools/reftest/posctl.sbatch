#!/bin/bash
#SBATCH --job-name=posctl
#SBATCH --cpus-per-task=4
#SBATCH --mem=6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/posctl_%j.out
# STANDING POSITIVE CONTROL (ASS-039 R-1; owner, 2026-11-30: "Go ahead with R-1 to R-6").
# Before ANY wave from a new code tree is read, that tree must reproduce a known result: the PAID `hybrid` policy learns
# ViZDoom `basic` (ASS-037 section 3.6). One seed, 8,192 decisions (~18 min on `main`; owner 2026-11-30: no run longer than it
# needs). Calibration (hy_* runs, 2026-11-29): at 8,192 working learners (hybrid, conv) +52 to +75 (6 of 6), the old latent-only
# default -165 to -188 (3 of 3); at 4,096 they do NOT separate (hybrid -115 to -200), so 8,192 is the smallest safe budget.
# A 1-minute run (~500 decisions) can only show the tree RUNS, never that it learns. Threshold -50 (posctl_check.py).
# `skybot` runs these jobs ~6-7x slower than `main` (6,120 decisions in 115 min, 2026-11-30): it is excluded.
# Memory 5,000 MB: this control's measured peak is 4.10 to 4.14 GB (jobs 326, 336), over the 3.9 GB line in CLAUDE.md, so it
# takes a bigger slot and shares `main` with at most one 4,300 MB job. Slurm does NOT enforce the request (a 16,384-decision
# cue run peaked at 4.97 GB under a 4,300 MB request, job 337): what matters is that the peaks on `main` sum under 12,952 MB.
# The peak of THIS run is written to peak_rss.txt.
# A FAIL means the tree's learner, harness or instrument is broken: read nothing from that tree until it is found.
# The score is a DIAGNOSTIC reward (ADR-011): it tests the learner, it never teaches SkyBot the game.
#
#   sbatch --export=ALL,CODE=<tree under /srv/openmc/skybot/code> /srv/openmc/skybot/reftest_20261123/rw/posctl.sbatch
#   the check lives beside this script (rw/posctl_check.py, a copy of tools/reftest/posctl_check.py), so ANY tree can be tested.
#   result: runs/posctl_<CODE>_s1/posctl.json ("pass": true|false); the job exits 1 on FAIL.
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:?set CODE to a tree under /srv/openmc/skybot/code}
seed=${SEED:-1}; SEGS=${SEGS:-128}; SCEN=basic; NB=3      # 32,768 decisions since 2026-12-28 (GOV-038 3.15): the calm learner of 2026-12-07 fails at 8,192 when it is healthy (RES-019 8.1)
# ARCH (GOV-036 section 6.1; owner 2026-12-10: "yes, queue the rssm check after the LSTM reference"): the policy arch
#   under test. Unset = hybrid, the control exactly as before (same overlay, same output folder). ARCH=rssm: the
#   latent-only default; output runs/posctl_rssm_<CODE>_s<seed>.
ARCH=${ARCH:-hybrid}
case $ARCH in hybrid) TAG="" ;; rssm) TAG=rssm_ ;; *) echo "ARCH must be hybrid or rssm"; exit 2 ;; esac
# MEM (GOV-036 L1/L3): unset = no memory key in the overlay (the control exactly as before). MEM=lstm adds
#   policy.memory lstm; output runs/posctl_<TAG>lstm_<CODE>_s<seed>.
MEMX=""
case ${MEM:-} in "") ;; lstm) MEMX=',"memory":"lstm"'; TAG=${TAG}lstm_ ;; *) echo "MEM must be lstm"; exit 2 ;; esac
# WM (GOV-037 5.3 E-1..E-3, 2026-12-17): unset = no world_model key in the overlay (the control exactly as before).
#   WM=wm2 adds world_model.kind wm2; output runs/posctl_<TAG>wm2_<CODE>_s<seed>.
WMX=""
case ${WM:-} in "") ;; wm2) WMX=',"world_model":{"kind":"wm2"}'; TAG=${TAG}wm2_ ;; *) echo "WM must be wm2"; exit 2 ;; esac
# LEAN (GOV-037 5.7.3, 2026-12-24): unset = the control exactly as before. LEAN=1 adds world_model.wm2.lean (the pictures' workings drawn again
#   instead of kept); output runs/posctl_<TAG>lean_<CODE>_s<seed>. NAME=x puts x_ in front of the folder's code name, so a short check never
#   overwrites a whole run.
# Since 2026-12-25 `lean` is the DEFAULT (configs/universal.yaml): on a tree from then on, unset = lean, and LEAN=0 is the plain control (.._plain_..).
case ${LEAN:-} in "") ;; 0) [ -z "$WMX" ] || { echo "LEAN and WM do not mix"; exit 2; }
  WMX=',"world_model":{"wm2":{"lean":false}}'; TAG=${TAG}plain_ ;; 1) [ -z "$WMX" ] || { echo "LEAN and WM do not mix"; exit 2; }
  WMX=',"world_model":{"wm2":{"lean":true}}'; TAG=${TAG}lean_ ;; *) echo "LEAN must be 0 or 1"; exit 2 ;; esac
# LR (GOV-039 8.28) and OPEN (GOV-038 3.18), 2026-12-29: unset = the control exactly as before. LR=0.0001 is WM2's own step size, OPEN=1 a brain born with
#   wm2.open_eye; output runs/posctl_<TAG>[lr0.0001_][open_]<CODE>_s<seed>.
# Since 2027-01-02 the opened eye is the DEFAULT (GOV-038 3.25): on a tree from then on unset = opened, OPEN=0 = without it (.._shut_..).
case ${OPEN:-} in "") EYEW= ;; 0) EYEW=false ;; 1) EYEW=true ;; *) echo "OPEN must be 0 or 1"; exit 2 ;; esac
if [ -n "${LR:-}${OPEN:-}" ]; then [ -z "$WMX" ] || { echo "LR and OPEN do not mix with LEAN or WM"; exit 2; }
  WMX=',"world_model":{"wm2":{'"${LR:+\"learning_rate\":$LR}${LR:+${OPEN:+,}}${OPEN:+\"open_eye\":$EYEW}"'}}'; TAG=${TAG}${LR:+lr${LR}_}$([ -z "${OPEN:-}" ] || { [ "$OPEN" = 1 ] && echo open_ || echo shut_; }); fi
# SAFE (GOV-039 8.37), 2026-12-31: unset = the control exactly as before. SAFE=1 is a brain with the cure for the collapse (wm2.calm_sort, part_limit 5, trusted_parts);
#   output runs/posctl_<TAG>safe_<CODE>_s<seed>. GIVE=1.1 with it adds wm2.part_give (8.38): .._safegive1.1_..
# Since 2027-01-01 the cure is the DEFAULT (configs/universal.yaml; GOV-039 8.39): on a tree from then on, unset = with the cure (LR and OPEN too), and SAFE=0 is
#   the brain without it (.._raw_..). On an older tree unset and SAFE=0 teach the same.
case ${SAFE:-} in "") [ -z "${GIVE:-}" ] || { echo "GIVE goes with SAFE=1"; exit 2; } ;; 0) [ -z "$WMX${GIVE:-}" ] || { [ "${OPEN:-}" = 0 ] && [ -z "${LR:-}${GIVE:-}" ]; } || { echo "SAFE=0 mixes with OPEN=0 only (the brain of before 2027)"; exit 2; }
  WMX=',"world_model":{"wm2":{"calm_sort":false,"part_limit":0.0,"trusted_parts":false'"${OPEN:+,\"open_eye\":false}"'}}'; TAG=${TAG}raw_ ;; 1) [ -z "$WMX" ] || { echo "SAFE does not mix with LEAN, WM, LR or OPEN"; exit 2; }
  WMX=',"world_model":{"wm2":{"calm_sort":true,"part_limit":5.0,"trusted_parts":true'"${GIVE:+,\"part_give\":$GIVE}"'}}'; TAG=${TAG}safe${GIVE:+give$GIVE}_ ;; *) echo "SAFE must be 0 or 1"; exit 2 ;; esac
TAG=${NAME:+${NAME}_}$TAG
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi   # CPU nodes: the shared 3.15 venv (OPS-012 13)
W=$(mktemp -d /tmp/posctl_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
for f in tools/reftest/ref_gym_adapter.py tools/reftest/vizdoom_scenario_env.py; do
  test -s $W/code/$f || { echo "posctl: $CODE lacks $f"; exit 2; }
done
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/vizdoom_scenario_env.py $B/ladder/probe.py $W/
CTRL="  - {}"; for k in $(seq 0 $NB); do CTRL="$CTRL
  - {A$k: 1}"; done; CTRL=$(printf "$CTRL")
out=$B/runs/posctl_${TAG}${CODE}_s${seed}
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
OVL='{"diagnostic":{"enabled":true,"label":"posctl"},"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0,"arch":"'$ARCH'","hybrid":{"latent":true,"latent_dropout":0.0}'"$MEMX"'}'"$WMX"'}'
echo "posctl host $(hostname) code $CODE seed $seed segs $SEGS"
cd $W/code
PROBE_OUT=$out/probe.jsonl PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 \
PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_OVERLAY="$OVL" \
/usr/bin/time -v -o $out/time.txt $PY $W/probe.py tour --order ref_${SCEN} --seed $seed --out $out/tour --keep
cp $out/tour/brain/logs/checkpoints/world_model_arch.json $out/ && rm -rf $out/tour/brain      # how WM2 was born stays (its step, its eye); the brain is a throwaway (2026-12-29)
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
gzip -f $out/tour/run.log || true
rc=0; $PY $B/rw/posctl_check.py --run $out --code $CODE --seed $seed --decisions $(( SEGS * 256 )) || rc=$?
rm -rf $W
exit $rc
