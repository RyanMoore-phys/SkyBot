#!/bin/bash
#SBATCH --job-name=mix_ab
#SBATCH --cpus-per-task=4
#SBATCH --mem=4300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=7-00:00:00
#SBATCH --exclude=node1,node2,skybot
#SBATCH --output=/srv/openmc/skybot/reftest_20261123/slurm/mix_%A_%a.out
# GOV-033 IMP-50 screen, the smallest learned replay mix (owner 2026-11-30: "go with the small IMP-50, build it"; ASS-040).
# One array task = one seed: the MEM-1 tour (cartpole, acrobot, mountaincar), then the held-out CliffWalking leg from each arm
# (tools/brain_portability.py MIX_ARMS: mixr_full, mixr_full_aa, mixr_nds50_w256, mixr_bandit; every arm heldout_reserve 0).
# Sizing = the MEM-1 wave (tools/portability_wave.py BASE: 128-decision segments, 2 per leg, synchronous) EXCEPT the block
# grain: 4 iterations every 8 steps instead of 16 every 32 (the same training per leg, in 4 x as many blocks), because at
# 16/32 a held-out leg has about 8 blocks and a 4-level bandit would spend 4 of them on its first round. Same in every arm.
# `main` only (the loop uses its GPU; never mix devices); 3 at a time (--mem 4300; peak RSS recorded in peak_rss.txt).
#   sbatch --array=1-3 --export=ALL,MODE=full rw/mix_wave.sbatch       seeds = array index
#   sbatch --array=1 --export=ALL,MODE=dry rw/mix_wave.sbatch          1 segment per leg, into runs/mixdry_cliffwalking_s1
#   PORT_MIX_FALSIFIER=1 in --export adds mixr_bandit_shuffled (only after the bandit leans favourably).
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
CODE=${CODE:-mix_20261130_code}
seed=$SLURM_ARRAY_TASK_ID
MODE=${MODE:-full}; if [ "$MODE" = dry ]; then SEGS=1; P=mixdry; else SEGS=2; P=mix; fi
# the falsifier wave writes its own folders (runs/mixf_*), so it never overwrites the screen's seeds 1 to 3
if [ "${PORT_MIX_FALSIFIER:-0}" = 1 ]; then P=${P/mix/mixf}; fi
if [ -x /workspace/devai/venv_py315/bin/python ]; then PY=/workspace/devai/venv_py315/bin/python; else PY=/srv/openmc/skybot/venv_py315/bin/python; fi   # CPU nodes: the shared 3.15 venv (OPS-012 13)
W=$(mktemp -d /tmp/mixab_XXXX)
cp -r /srv/openmc/skybot/code/$CODE $W/code
find $W/code -name __pycache__ -type d -prune -exec rm -r {} +
out=$B/runs/${P}_cliffwalking_s${seed}
rm -rf $out; mkdir -p $out
echo "host $(hostname) code $CODE seed $seed mode $MODE segs $SEGS falsifier ${PORT_MIX_FALSIFIER:-0}"
cd $W/code
rc=0
PYTHONPATH=$W/code:$W/code/tools PORT_PORTABLE=1 PORT_SEG=128 PORT_SEGS=$SEGS PORT_STREAMS=2 PORT_TRAIN_ITERS=4 PORT_WM_EVERY=8 \
PORT_ASYNC_WM=0 PORT_THREADS=4 PORT_LOG_LEVEL=INFO PORT_MIX_FALSIFIER=${PORT_MIX_FALSIFIER:-0} \
/usr/bin/time -v -o $out/time.txt $PY tools/brain_portability.py mixbandit --order cartpole,acrobot,mountaincar \
  --held cliffwalking --seed $seed --out $out > $out/stdout.txt 2> $out/stderr.txt || rc=$?
grep -E "Maximum resident" $out/time.txt > $out/peak_rss.txt || true
gzip -f $out/stderr.txt || true
rm -rf $W
echo "rc=$rc"
exit $rc
