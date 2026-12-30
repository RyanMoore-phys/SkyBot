#!/bin/bash
#SBATCH --job-name=wm_bench
#SBATCH --cpus-per-task=3
#SBATCH --mem=3500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/wmb_%A_%a.out
# GOV-037 phase P1 (ASS-046; ADR-017; owner 2026-12-16: "start implementing and queuing as many runs as necessary"):
# the WM2 reference bench. Four small world models from scratch on SkyBot's own D0 clips; every run reads D0 VoE, D0b
# (novelty control) and the hidden-object probe at several steps of ONE training run (step 0 = untrained reference).
# Array index i -> model MODELS[i % 4], seed i / 4 + 1, so the first four tasks give every design's seed 1.
#   dry:    sbatch --array=0-3 --export=ALL,MODE=dry,CODE=<tree> wm_bench.sbatch      (200 steps, prefix wmbdry)
#   screen: sbatch --array=0-11%1 --export=ALL,MODE=screen,CODE=<tree> wm_bench.sbatch (STEPS default 15000, prefix wmb)
#   read:   python3 tools/devworld/wm_bench_check.py RUNS_ROOT --prefix wmb
# P1b (ASS-046 section 8): STREAM=<fresh-clip .npy> trains on the stream (readouts unchanged); MODEL_LIST="a b" limits the
#   designs (index i -> MODEL_LIST[i % n], seed i / n + 1); dry accepts STEPS/EVALS/PFX overrides; K sets the open-loop
#   horizon (default 8, as before; ASS-046 8.4 uses 16). TARGET=motion (ASS-046 section 9, slot designs only) makes
#   the slot designs' pixel target the frame change; unset = colour, the bench as before.
#   stability dry: sbatch --array=0-2 --export=ALL,MODE=dry,MODEL_LIST=slotlat,STEPS=2500,EVALS=0,PFX=wmbsdry,STREAM=..,CODE=..
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:?CODE must name the code tree}
CLIPS=${CLIPS:-/srv/openmc/skybot/devworld/d0_clips_20261206.npz}
NOVEL=${NOVEL:-/srv/openmc/skybot/devworld/d0b_clips_20261215.npz}
POS=${POS:-/srv/openmc/skybot/devworld/d0_pos_20261216b.npz}
read -r -a MODELS <<< "${MODEL_LIST:-pixel latent slots slotlat}"
n=${#MODELS[@]}
i=$SLURM_ARRAY_TASK_ID
model=${MODELS[$(( i % n ))]}
seed=$(( i / n + 1 ))
case ${MODE:?MODE must be dry or screen} in
  dry)    STEPS=${STEPS:-200}; EVALS=${EVALS:-0,100}; P=${PFX:-wmbdry} ;;
  screen) STEPS=${STEPS:-15000}; EVALS=${EVALS:-0,100,500,2000,6000}; P=${PFX:-wmb} ;;
  *) echo "MODE must be dry or screen"; exit 2 ;;
esac
test -s "$CLIPS" && test -s "$NOVEL" || { echo "wm_bench: clip sets missing"; exit 2; }
SARG=()
if [ -n "${STREAM:-}" ]; then test -s "$STREAM" || { echo "wm_bench: stream $STREAM missing"; exit 2; }; SARG=(--stream "$STREAM"); fi
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi
T=/srv/openmc/skybot/code/$CODE/tools/devworld
test -s $T/wm_bench.py || { echo "wm_bench: $CODE has no wm_bench.py"; exit 2; }
# the evaluator's true positions, computed once (physics only, no rendering; never a learner input)
flock "$POS.lock" bash -c "[ -s '$POS' ] || MUJOCO_GL=egl PYTHONPATH=$T '$PY' $T/wm_bench.py positions --out '$POS'"
out=$B/runs/${P}_${model}_s${seed}
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && [ -e "$out" ]; then d="${out}_requeued_$(date +%Y%m%d%H%M%S)_j${SLURM_JOB_ID:-x}_r${SLURM_RESTART_COUNT}"; while [ -e "$d" ]; do d="${d}x"; done; mv "$out" "$d"; fi
mkdir "$out"
echo "code=$CODE model=$model seed=$seed steps=$STEPS evals=$EVALS stream=${STREAM:-none} target=${TARGET:-colour} occlude=${OCCLUDE:-0} host=$(hostname)" > $out/job.txt
rc=0
/usr/bin/time -v -o $out/time.txt "$PY" $T/wm_bench.py train --model $model --seed $seed --clips "$CLIPS" \
  --novel "$NOVEL" --pos "$POS" --steps $STEPS --evals $EVALS --K ${K:-8} --target ${TARGET:-colour} $([ "${OCCLUDE:-0}" = 0 ] || echo --occlude ${OCCLUDE:-0}) "${SARG[@]}" --out $out > $out/run.log 2>&1 || rc=$?
echo "rc=$rc" >> $out/job.txt
grep -E "Maximum resident|Elapsed" $out/time.txt >> $out/job.txt || true
exit $rc
