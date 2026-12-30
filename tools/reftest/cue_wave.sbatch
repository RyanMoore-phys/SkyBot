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
# MODE=keep (owner 2026-12-01: "go ahead with the 16k wave and the probe"; ASS-041 section 8): the hidden-cue arms only
#   (array 6-14), SEGS default 64 (16,384 decisions), into runs/cuek_*, the trained brain KEPT in tour/brain (its replay
#   dropped). Peaks reach ~5 GB at this length, so 2 at a time: sbatch --mem=6000 on the command line.
#   sbatch --array=6-14 --mem=6000 --export=ALL,MODE=keep rw/cue_wave.sbatch
# MODE=probe: no training; tools/reftest/cue_hprobe.py on runs/cuek_<arm>_s<seed> (the kept brain, then the same
#   architecture untrained), writing hprobe.json and hprobe_untrained.json beside it.
#   sbatch --array=6-14 --export=ALL,MODE=probe rw/cue_wave.sbatch
#   PROBE_VAR=visible: the same kept brain probed on the VISIBLE maze (cue on every frame), trained brain only, written as
#   hprobe_visible.json: the positive control that h takes up frame content at all (ASS-041 section 8).
# FEED=add|replace (ASS-042; owner 2026-12-01: "go ahead with the posterior-probabilities screen"): adds
#   world_model.feed_probs to the arm's overlay and names the arm <arm>_fp<FEED> (e.g. runs/cuek_hid_lat_fpadd_s1). Needs a
#   tree holding the switch (CODE=fp_20261201_code). Probe mode reads the run's own overlay, so the probe builds the same RSSM.
#   sbatch --array=6-8 --mem=6000 --export=ALL,MODE=keep,FEED=replace,CODE=fp_20261201_code rw/cue_wave.sbatch
# MODE=otprobe (ASS-042 section 7; owner 2026-12-03: "keep working on adjustments right now and do a and b"): no training;
#   tools/reftest/cue_otprobe.py lets a scratch copy of the kept brain of runs/cuek_<arm>_s<seed> PLAY inside the real
#   loop (DECS decisions over both streams, default 6144) and probes where it keeps the cue on its own path, writing
#   otprobe.json beside it. Needs a tree holding version 3 of the tool (CODE=ot_20261203_code_v3). FEED as above.
#   sbatch --array=6-8,12-14 --export=ALL,MODE=otprobe,CODE=ot_20261203_code_v3 rw/cue_wave.sbatch
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:-cue_20261201_code}   # cue_20261130_code + tools/reftest/cue_hprobe.py (evaluation only)
ARMS=(vis_lat vis_nolat hid_lat hid_nolat hid_lat_aa); VARS=(visible visible hidden hidden hidden)
LATS=(true false true false true); OFFS=(0 0 0 0 1000)
i=$SLURM_ARRAY_TASK_ID; a=$(( i / 3 )); s=$(( i % 3 + 1 ))
ARM=${ARMS[$a]}; VAR=${VARS[$a]}; LAT=${LATS[$a]}; seed=$(( s + ${OFFS[$a]} ))
PROBE_VAR=${PROBE_VAR:-}; [ -n "$PROBE_VAR" ] && VAR=$PROBE_VAR
FEED=${FEED:-}; WMO=""
if [ -n "$FEED" ]; then
  case $FEED in add|replace) ;; *) echo "FEED must be add or replace"; exit 2;; esac
  ARM=${ARM}_fp${FEED}; WMO=',"world_model":{"feed_probs":"'$FEED'"}'
fi
# KLE=n (ASS-043 6.5, M-1d; owner 2026-12-06: "go ahead with both, the floor wave first"): adds policy.kl_check_every n
#   to the arm's overlay and names the arm <arm>_kle<n> (e.g. runs/m1d_vis_lat_kle1_s1). An existing key; no code change.
#   sbatch --array=0-2 --mem=6000 --export=ALL,CODE=m1_47f878f_code,FORCED_WALK=1,PFX=m1d,MODE=keep,KLE=1 cue_wave.sbatch
KLE=${KLE:-}; POLX=""
if [ -n "$KLE" ]; then
  [[ $KLE =~ ^[1-9][0-9]*$ ]] || { echo "KLE must be a positive integer"; exit 2; }
  ARM=${ARM}_kle${KLE}; POLX=',"kl_check_every":'$KLE
fi
# PPO=sb3 (ASS-043 6.7; owner 2026-12-06: "go ahead with SkyBot on the maze using SB3's settings"): the arm's PPO settings
#   become tools/reftest/sb3_reference.py's (lr 2.5e-4, clip 0.1, 4 epochs, minibatch 256, entropy 0.01, gamma 0.99, no
#   KL stop, no logit bound); arm <arm>_sb3ppo. Existing keys only; no code change. Off (unset) = the overlay unchanged.
# PPO=nocap|mb256|tanh|advvalid (RES-019 T-2, T-4, T-3, T-6; owner 2026-12-06: "Do all of T-1 to T-6"): ONE setting each,
#   arm <arm>_<PPO>. tanh and advvalid need a tree holding the switches (CODE=rf_20261206_code). TEL=1 adds
#   policy.telemetry.ppo_extra (RES-019 F-4 / F-5; measurement only, same tree); the arm name is unchanged.
if [ -n "${PPO:-}" ]; then
  case $PPO in
    sb3)      POLX=$POLX',"learning_rate":0.00025,"clip_range":0.1,"n_epochs":4,"minibatch_size":256,"entropy_coef":0.01,"gamma":0.99,"target_kl":0.0,"logit_range":0.0'; ARM=${ARM}_sb3ppo ;;
    nocap)    POLX=$POLX',"logit_range":0.0'; ARM=${ARM}_nocap ;;
    mb256)    POLX=$POLX',"minibatch_size":256,"n_epochs":4'; ARM=${ARM}_mb256 ;;
    tanh)     POLX=$POLX',"logit_bound_mode":"tanh"'; ARM=${ARM}_tanh ;;
    advvalid) POLX=$POLX',"adv_norm_scope":"valid"'; ARM=${ARM}_advvalid ;;
    *) echo "PPO must be sb3, nocap, mb256, tanh or advvalid"; exit 2 ;;
  esac
fi
if [[ ${TEL:-0} == 1 ]]; then POLX=$POLX',"telemetry":{"ppo_extra":true}'; fi
# ARCH=rssm (ASS-043 section 8; owner 2026-12-08: "go ahead with the one-switch diagnostic"): policy.arch becomes 'rssm',
#   so the policy reads the world model's latent ALONE (no CNN of its own). Arm <arm>_rssm. An existing key; no code
#   change. The later "arch" key wins when the overlay is parsed (json.loads); probe.jsonl's "arch" is the effect counter.
if [ -n "${ARCH:-}" ]; then
  case $ARCH in rssm) POLX=$POLX',"arch":"rssm"'; ARM=${ARM}_rssm ;; *) echo "ARCH must be rssm"; exit 2 ;; esac
fi
# MEM=lstm (GOV-036 L1-L4; owner 2026-12-10: "Follow through with the L0-L4 plan"): policy.memory becomes 'lstm' (the
#   working-memory switch; needs a tree that has it, e.g. mem_20261210_code). Arm <arm>_lstm. probe.jsonl's "memory" and
#   "mem_chunks" (copied from the update record) are the effect counters.
if [ -n "${MEM:-}" ]; then
  case $MEM in lstm) POLX=$POLX',"memory":"lstm"'; ARM=${ARM}_lstm ;; *) echo "MEM must be lstm"; exit 2 ;; esac
fi
MODE=${MODE:-full}
driver_args=()
if [[ ${FORCED_WALK:-0} == 1 ]]; then
  case "$MODE" in keep|probe) ;; *) echo "forced walk requires keep or probe"; exit 2;; esac
  case "$VAR" in hidden) VAR=forced;; visible) VAR=forced_visible;; *) exit 2;; esac
  : "${PFX:?choose a separate forced-walk output prefix}"
  seed=$(( seed + ${FORCED_SEED_OFFSET:-0} ))
  driver_args=(tools/reftest/forced_walk.py)
fi
case $MODE in
  calib) SEGS=${SEGS:-64}; P=cuecal;;
  dry)   SEGS=4; P=cuedry;;
  full)  SEGS=${SEGS:?set SEGS from the calibration}; P=cue;;
  keep)  SEGS=${SEGS:-64}; P=${PFX:-cuek};;     # PFX=cuekdry for the dry run (a few segments, then probed)
  probe) SEGS=0; P=${PFX:-cuek};;
  otprobe) SEGS=0; P=${PFX:-cuek};;
  *) echo "MODE must be calib, dry, full, keep, probe or otprobe"; exit 2;;
esac
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi   # CPU nodes: the shared 3.15 venv (OPS-012 13)
W=$(mktemp -d /tmp/cueab_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
for f in tools/reftest/ref_gym_adapter.py tools/reftest/cue_tmaze_env.py $( [ $MODE = probe ] && echo tools/reftest/cue_hprobe.py ) $( [ $MODE = otprobe ] && echo tools/reftest/cue_otprobe.py ); do
  test -s $W/code/$f || { echo "cue: $CODE lacks $f"; exit 2; }
done
cp $W/code/tools/reftest/ref_gym_adapter.py $W/code/tools/reftest/cue_tmaze_env.py $B/ladder/probe.py $W/
out=$B/runs/${P}_${ARM}_s${seed}
if [ $MODE = probe ] || [ $MODE = otprobe ]; then
  test -d $out/tour/brain/logs/checkpoints || { echo "probe: $out has no kept brain"; exit 2; }
  mkdir -p $W/games
else
  if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi   # requeued by Slurm (AI/gaming mode): keep the partial run aside, start fresh (GOV-036 L4 harness finding)
  if [[ ${FORCED_WALK:-0} == 1 ]]; then mkdir "$out"; else rm -rf "$out"; mkdir -p "$out"; fi
  mkdir -p "$W/games"
fi
RETLOG="  return_log: $out/returns.jsonl"; { [ $MODE = probe ] || [ $MODE = otprobe ]; } && RETLOG=""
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
$RETLOG
primary: {}
EOG
OVL='{"diagnostic":{"enabled":true,"label":"cue_'$ARM'"},"policy":{"extrinsic_reward_weight":1.0,"intrinsic_reward_weight":0.0,"arch":"hybrid","hybrid":{"latent":'$LAT',"latent_dropout":0.0}'"$POLX"'}'"$WMO"'}'
echo "cue host $(hostname) code $CODE arm $ARM variant $VAR latent $LAT seed $seed mode $MODE segs $SEGS feed ${FEED:-off}"
cd $W/code
rc=0
if [ $MODE = otprobe ]; then
  # the run's own overlay (cue_otprobe.py reads it); evaluation only, nothing trains
  # version 3 (ASS-042 7.1): the brain plays inside the real loop, with the training run's own settings
  PYTHONPATH=$W/code:$W:$W/code/tools:$W/code/tools/reftest PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=1 PORT_STREAMS=2 \
  PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=WARNING \
  /usr/bin/time -v -o $out/otprobe_time.txt $PY tools/reftest/cue_otprobe.py $out --decisions ${DECS:-6144} || rc=$?
  grep -E "Maximum resident" $out/otprobe_time.txt > $out/otprobe_peak_rss.txt || true
  rm -rf $W
  echo "rc=$rc"
  exit $rc
fi
if [ $MODE = probe ]; then
  # the run's own overlay (cue_hprobe.py reads it); evaluation only, nothing trains
  UNT=--untrained
  output_args=()
  if [ -n "$PROBE_VAR" ]; then
    UNT=""
    output_args=(--output "$out/hprobe_${PROBE_VAR}.json")
  fi
  for u in "" $UNT; do
    PYTHONPATH=$W/code:$W:$W/code/tools:$W/code/tools/reftest PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=1 PORT_STREAMS=2 \
    PORT_THREADS=4 PORT_LOG_LEVEL=WARNING $PY tools/reftest/cue_hprobe.py "$out" $u "${output_args[@]}" || rc=$?
  done
  rm -rf $W
  echo "rc=$rc"
  exit $rc
fi
echo "$OVL" > $out/overlay.json
KEEP=""; [ $MODE = keep ] && KEEP=--keep
PROBE_OUT=$out/probe.jsonl PYTHONPATH=$W/code:$W:$W/code/tools PORT_GAMES_DIR=$W/games PORT_SEG=256 PORT_SEGS=$SEGS PORT_STREAMS=2 \
PORT_TRAIN_ITERS=16 PORT_WM_EVERY=32 PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_OVERLAY="$OVL" \
/usr/bin/time -v -o $out/time.txt $PY "${driver_args[@]}" $W/probe.py tour --order ref_cue --seed $seed --out $out/tour $KEEP || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
if [ $MODE = keep ]; then   # the probe needs the weights, not the replay
  rm -rf $out/tour/brain/logs/checkpoints/replay_buffer $out/tour/brain/logs/saves
  du -sh $out/tour/brain > $out/brain_size.txt || true
fi
gzip -f $out/tour/run.log || true
rm -rf $W
echo "rc=$rc"
exit $rc
