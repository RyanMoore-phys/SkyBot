#!/bin/bash
# ASS-043 section 7: M-1 on the fixed learner, queued behind the fx5 reading (job 584).
set -euo pipefail
cd /srv/openmc/skybot
CODE=fx_20261207b_code
T=/srv/openmc/skybot/code/$CODE/tools/reftest
W=$T/cue_wave.sbatch
D=/srv/openmc/skybot/runs/m1fx_dispatch  # absolute: readers cd into $T first (ASS-013 2026-12-08 defect)
R=/srv/openmc/skybot/reftest_20261123/runs
test -d $D && { echo "dispatch exists"; exit 3; }
mkdir -p $D
for p in m1fxdry m1fx; do ls -d $R/${p}_* 2>/dev/null && { echo "outputs exist for $p"; exit 3; }; done
PY=/workspace/devai/venv_py315/bin/python
SC="--mem=2000 --cpus-per-task=1 --exclude=node1,node2,skybot"
RD="cd $T && PYTHONPATH=$T:/srv/openmc/skybot/code/$CODE/tools:/srv/openmc/skybot/code/$CODE $PY forced_check.py $R"
E="ALL,CODE=$CODE,FORCED_WALK=1,MODE=keep"
d1=$(sbatch --parsable --dependency=afterany:584 --array=6,12 --mem=6000 --export=$E,PFX=m1fxdry,SEGS=4 $W)
d2=$(sbatch --parsable --dependency=afterany:584 --array=6 --mem=6000 --export=$E,PFX=m1fxdry,SEGS=4,FEED=replace $W)
d3=$(sbatch --parsable --dependency=afterany:$d1:$d2 --job-name=m1fx_dry $SC -o $D/dry.err --wrap "$RD dry --prefix m1fxdry > $D/dry.json")
v1=$(sbatch --parsable --dependency=afterok:$d3 --array=0 --mem=6000 --export=$E,PFX=m1fx $W)
v2=$(sbatch --parsable --dependency=afterany:$v1 --job-name=m1fx_visible $SC -o $D/visible.err --wrap "$RD visible --prefix m1fx > $D/visible.json")
s1=$(sbatch --parsable --dependency=afterok:$v2 --array=6-8,12-14 --mem=6000 --export=$E,PFX=m1fx $W)
s2=$(sbatch --parsable --dependency=afterok:$v2 --array=6-8 --mem=6000 --export=$E,PFX=m1fx,FEED=replace $W)
s3=$(sbatch --parsable --dependency=afterany:$s1:$s2 --job-name=m1fx_screen $SC -o $D/screen.err --wrap "$RD screen --prefix m1fx > $D/screen.json")
p1=$(sbatch --parsable --dependency=afterok:$s2 --array=6-8 --export=ALL,CODE=$CODE,FORCED_WALK=1,MODE=probe,PFX=m1fx,FEED=replace $W)
p2=$(sbatch --parsable --dependency=afterany:$p1 --job-name=m1fx_memory $SC -o $D/memory.err --wrap "$RD memory --prefix m1fx > $D/memory.json")
printf "dry_runs %s %s\ndry_read %s\nvisible %s\nvisible_read %s\nscreen_off_twin %s\nscreen_replace %s\nscreen_read %s\nprobes %s\nmemory_read %s\n" $d1 $d2 $d3 $v1 $v2 $s1 $s2 $s3 $p1 $p2 | tee $D/jobs.txt
