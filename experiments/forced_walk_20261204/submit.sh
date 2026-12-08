#!/bin/bash
# Run on the Slurm controller after a passing preflight.
set -euo pipefail
B=/srv/openmc/skybot/reftest_20261123
C=m1_47f878f_code
tree=/srv/openmc/skybot/code/$C
receipt=/srv/openmc/skybot/runs/m1_47f878f_dispatch
mkdir "$receipt"
cd "$receipt"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CODE=$C FORCED_WALK=1
dry=m1dry_47f878f
full=m1_47f878f
wave=$tree/tools/reftest/cue_wave.sbatch
check=/srv/openmc/skybot/runs/m1_reader_0f5f4ee/tools/reftest/forced_check.py
PY=/srv/openmc/skybot/venv/bin/python
submit() {
    local name=$1
    shift
    local job
    job=$(sbatch --parsable --kill-on-invalid-dep=yes --job-name="$name" "$@")
    echo "$name $job" >> jobs.txt
    echo "$job"
}
tour() {
    local label=$1 array=$2 prefix=$3 segments=$4 mode=$5 feed=$6 after=$7
    local deps=()
    if [[ -n "$after" ]]; then deps=(--dependency="afterok:$after"); fi
    submit "$label" "${deps[@]}" --array="$array" --mem=6000 --export="ALL,CODE=$C,FORCED_WALK=1,PFX=$prefix,SEGS=$segments,MODE=$mode,FEED=$feed" "$wave"
}
score() {
    submit "m1_$1" --dependency="afterok:$3" --exclude=main,node2 --cpus-per-task=1 --mem=1000 --time=7-00:00:00 --output="$receipt/$1.json" --error="$receipt/$1.err" --wrap="$PY $check $B/runs $1 --prefix $2"
}
a=$(tour m1dry_off 6,12 "$dry" 4 keep '' '')
b=$(tour m1dry_replace 6 "$dry" 4 keep replace '')
d=$(score dry "$dry" "$a:$b")
dh=$(tour m1dry_hprobe 6 "$dry" 4 probe replace "$d")
pc=$(submit m1_basic --dependency="afterok:$dh" --mem=6000 --export="ALL,CODE=$C" "$B/rw/posctl.sbatch")
v=$(tour m1_visible 0 "$full" 64 keep '' "$pc")
vis=$(score visible "$full" "$v")
off=$(tour m1_off 6-8,12-14 "$full" 64 keep '' "$vis")
rep=$(tour m1_replace 6-8 "$full" 64 keep replace "$vis")
screen=$(score screen "$full" "$off:$rep")
hp=$(tour m1_hprobe 6-8 "$full" 64 probe replace "$screen")
score memory "$full" "$hp"
cat jobs.txt
