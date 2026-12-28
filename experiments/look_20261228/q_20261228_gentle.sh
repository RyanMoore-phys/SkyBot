#!/bin/bash
# ASS-047 5.2, the gentler way: the two seeds that lost basic, exploration raised for 60 updates. Behind everything about sight.
set -euo pipefail
cd /srv/openmc/skybot/reftest_20261123; p=4098700000
for s in 8 9; do [ ! -e runs/fxgentle_tour32k_s$s ]
j=$(CODE=keep_20261226_code SEED=$s SEGS=128 KEEP=1 BOOST=60 OUTNAME=fxgentle_tour32k_s$s sbatch --parsable --gres=vram:3700 --job-name=gentle_s$s ${prev:+--dependency=afterok:$prev --kill-on-invalid-dep=yes} rw/fx_tour_gentle.sbatch)
sudo -n scontrol update jobid=$j priority=$p; echo "$j gentle_s$s" | tee -a runs/q_20261228_gentle_ids.txt; p=$((p-1000)); prev=$j; done
