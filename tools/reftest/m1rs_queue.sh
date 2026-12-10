#!/bin/bash
# ASS-043 section 8: the latent-only diagnostic (policy.arch rssm), queued after the matched Python check.
#   AFTER=<job:job:...> makes the dry runs wait for those jobs (afterany).
# Every path is ABSOLUTE: the readers cd into the tree first (ASS-013 section 9, 2026-12-08 defect).
set -euo pipefail
cd /srv/openmc/skybot
CODE=fx_20261207b_code
T=/srv/openmc/skybot/code/$CODE/tools/reftest
RW=/srv/openmc/skybot/reftest_20261123/rw
W=$RW/cue_wave_arch.sbatch
D=/srv/openmc/skybot/runs/m1rs_dispatch
R=/srv/openmc/skybot/reftest_20261123/runs
test -s $W && test -s $RW/rssm_check.py || { echo "missing wave or reader"; exit 3; }
grep -q 'ARCH=rssm' $W || { echo "wave lacks the ARCH switch"; exit 3; }
test -d $D && { echo "dispatch exists"; exit 3; }
for p in m1rsdry m1rs; do ls -d $R/${p}_* 2>/dev/null && { echo "outputs exist for $p"; exit 3; }; done
mkdir -p $D
PY=/workspace/devai/venv_py315/bin/python
SC="--mem=2000 --cpus-per-task=1 --exclude=node1,node2,skybot"
RD="cd $T && PYTHONPATH=$T:/srv/openmc/skybot/code/$CODE/tools:/srv/openmc/skybot/code/$CODE $PY $RW/rssm_check.py $R"
E="ALL,CODE=$CODE,FORCED_WALK=1,MODE=keep,FEED=replace,ARCH=rssm"
DEP=${AFTER:+--dependency=afterany:$AFTER}
d1=$(sbatch --parsable $DEP --array=0,6 --mem=6000 --export=$E,PFX=m1rsdry,SEGS=4 $W)
d2=$(sbatch --parsable --dependency=afterany:$d1 --job-name=m1rs_dry $SC -o $D/dry.err --wrap "$RD dry --prefix m1rsdry > $D/dry.json")
v1=$(sbatch --parsable --dependency=afterok:$d2 --array=0 --mem=6000 --export=$E,PFX=m1rs $W)
v2=$(sbatch --parsable --dependency=afterany:$v1 --job-name=m1rs_visible $SC -o $D/visible.err --wrap "$RD visible --prefix m1rs > $D/visible.json")
s1=$(sbatch --parsable --dependency=afterok:$v2 --array=6-8 --mem=6000 --export=$E,PFX=m1rs $W)
s2=$(sbatch --parsable --dependency=afterany:$s1 --job-name=m1rs_screen $SC -o $D/screen.err --wrap "$RD screen --prefix m1rs > $D/screen.json")
printf "dry_runs %s\ndry_read %s\nvisible %s\nvisible_read %s\nscreen_hidden %s\nscreen_read %s\n" $d1 $d2 $v1 $v2 $s1 $s2 | tee $D/jobs.txt
