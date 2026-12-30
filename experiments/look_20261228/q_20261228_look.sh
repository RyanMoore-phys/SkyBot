#!/bin/bash
# GOV-038 3.15. Order: trial, looking harder (4 studies + reader), then the rich play lives: random first, a ceiling gate, progress, score.
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123; R=$B/runs; T=/srv/openmc/skybot/code/look_20261228_code; Q=$R/q_20261228_look_ids.txt
[ ! -e $Q ] && [ ! -e $R/play_rich4 ]; cd $B; : > $Q; export TREE=$T PYTHONDONTWRITEBYTECODE=1
put() { echo "$1 $2 $3" >> $Q; sudo -n scontrol update jobid=$1 priority=$3; }
S="sbatch --parsable --kill-on-invalid-dep=yes"
pre=$($S rw/look_preflight.sbatch); put $pre look_pre 4098999900
W=$R/watched_reach; p=4098949000; hard=
on() { j=$(LIFE=$2 NAME=hard_$1 START=${3:-} HARDER=8 $S --job-name=hard_$1 --dependency=afterok:$pre $T/tools/devworld/study_on.sbatch); put $j hard_$1 $p; p=$((p-1000)); hard=$hard:$j; }
on control_p9 $W/plain_s9 $W/plain_s9/snaps/snap_10000.pt
on blind_w6 $W/plain_s6 $W/plain_s6/snaps/snap_20000.pt
on blind_y6 $R/reach_young/plain_s6
on blind_s4 $R/reach_seen_keep_s4/seen_s4
O=$R/ordered_20261228
j=$(RUN="tools/devworld/learning_checks.py harder $R --out $O/harder.json" $S --mem=2500 --job-name=read_harder --dependency=afterok$hard:1340:1342:1344:1346 $T/tools/devworld/gate.sbatch); put $j read_harder 4098949900
export TOYS=rich LIMIT=100 RECORD=true; P=$R/play_rich4
dry=$(OUT=$R/play_rich4_dry DRY=1 WAY=progress SEED=91 $S --job-name=rich_dry --dependency=afterok:$pre $T/tools/devworld/play_life.sbatch); put $dry rich_dry 4098810000
p=4098809000; first=; second=
for s in 11 12 13; do j=$(OUT=$P WAY=random SEED=$s $S --job-name=rich_random_$s --dependency=afterok:$dry $T/tools/devworld/play_life.sbatch); put $j rich_random_$s $p; p=$((p-1000)); first=$first:$j; done
gate=$(RUN="tools/devworld/play_life.py ceiling $P --toys rich" $S --mem=2500 --job-name=rich_ceiling --dependency=afterok$first $T/tools/devworld/gate.sbatch); put $gate rich_ceiling 4098809900
for s in 11 12 13; do j=$(OUT=$P WAY=progress SEED=$s $S --job-name=rich_progress_$s --dependency=afterok:$gate $T/tools/devworld/play_life.sbatch); put $j rich_progress_$s $p; p=$((p-1000)); second=$second:$j; done
j=$(RUN="tools/devworld/play_life.py score $P --toys rich --seeds 11 12 13" $S --mem=2500 --job-name=rich_score --dependency=afterok:$gate,afterany$second $T/tools/devworld/gate.sbatch); put $j rich_score 4098809800
cat $Q; sleep 2; squeue -o "%i %j %T %Q %E" | sort -k4 -nr | grep -v "nw_\|hidden\|grow" | cut -c1-150
