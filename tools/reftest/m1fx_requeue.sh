#!/bin/bash
# ASS-043 section 7.1: steps 2-4 of the M-1 chain, requeued UNCHANGED after the 2026-12-08 queue defect (readers wrote to
# a relative path after cd'ing into the tree; ASS-013 section 9). The dry runs (585, 586) were valid and the dry reading,
# run by hand, passed, so the chain resumes at the visible control. The only difference from m1fx_queue.sh: D is absolute.
#   AFTER=<job> (optional) makes the first step wait for that job.
set -euo pipefail
cd /srv/openmc/skybot
CODE=fx_20261207b_code
T=/srv/openmc/skybot/code/$CODE/tools/reftest
W=$T/cue_wave.sbatch
D=/srv/openmc/skybot/runs/m1fx_dispatch
R=/srv/openmc/skybot/reftest_20261123/runs
test -s $D/dry.json || { echo "no dry reading"; exit 3; }
ls -d $R/m1fx_* 2>/dev/null && { echo "outputs exist for m1fx"; exit 3; }
PY=/workspace/devai/venv_py315/bin/python
SC="--mem=2000 --cpus-per-task=1 --exclude=node1,node2,skybot"
RD="cd $T && PYTHONPATH=$T:/srv/openmc/skybot/code/$CODE/tools:/srv/openmc/skybot/code/$CODE $PY forced_check.py $R"
E="ALL,CODE=$CODE,FORCED_WALK=1,MODE=keep"
DEP=${AFTER:+--dependency=afterany:$AFTER}
v1=$(sbatch --parsable $DEP --array=0 --mem=6000 --export=$E,PFX=m1fx $W)
v2=$(sbatch --parsable --dependency=afterany:$v1 --job-name=m1fx_visible $SC -o $D/visible.err --wrap "$RD visible --prefix m1fx > $D/visible.json")
s1=$(sbatch --parsable --dependency=afterok:$v2 --array=6-8,12-14 --mem=6000 --export=$E,PFX=m1fx $W)
s2=$(sbatch --parsable --dependency=afterok:$v2 --array=6-8 --mem=6000 --export=$E,PFX=m1fx,FEED=replace $W)
s3=$(sbatch --parsable --dependency=afterany:$s1:$s2 --job-name=m1fx_screen $SC -o $D/screen.err --wrap "$RD screen --prefix m1fx > $D/screen.json")
p1=$(sbatch --parsable --dependency=afterok:$s2 --array=6-8 --export=ALL,CODE=$CODE,FORCED_WALK=1,MODE=probe,PFX=m1fx,FEED=replace $W)
p2=$(sbatch --parsable --dependency=afterany:$p1 --job-name=m1fx_memory $SC -o $D/memory.err --wrap "$RD memory --prefix m1fx > $D/memory.json")
printf "requeue 2026-12-08 (dry read by hand: dry.json)\nvisible %s\nvisible_read %s\nscreen_off_twin %s\nscreen_replace %s\nscreen_read %s\nprobes %s\nmemory_read %s\n" $v1 $v2 $s1 $s2 $s3 $p1 $p2 | tee -a $D/jobs.txt
