#!/bin/bash
# Submit this script on the controller with an afterok dependency on the named report.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
B=/srv/openmc/skybot/reftest_20261123
PY=/srv/openmc/skybot/venv/bin/python
C=m1_47f878f_code
M=/srv/openmc/skybot/runs/m1_47f878f_dispatch
R=/srv/openmc/skybot/runs/m1_reader_0f5f4ee/tools/reftest
case "${1:?choose doom or maze}" in
doom)
  cd "${2:?path to the versioned sizing reader}"
  "$PY" tools/reftest/dtc_budget_check.py "$B/runs" --sizing-report /srv/openmc/skybot/runs/verify_20261204_S47Uxa/final/dtc32k_447.json > sizing-decision.json
  if [[ $("$PY" -c 'import json; print(json.load(open("sizing-decision.json"))["measure_floor"])') != True ]]; then
    echo "Neither measure improved. Stop reward work on this map at this budget."
    exit 0
  fi
  j=$(sbatch --parsable --job-name=dtc32k_floor --array=0-6%2 --mem=6300 --export=ALL,MODE=floor32k tools/reftest/dtc_aa_wave.sbatch)
  echo "floor $j"
  sbatch --parsable --job-name=dtc32k_floor_report --dependency="afterok:$j" --kill-on-invalid-dep=yes --nodelist=skybot --mem=400 --time=7-00:00:00 --output=floor.json --error=floor.err --wrap="$PY tools/reftest/dtc_budget_check.py $B/runs"
  ;;
maze)
  cd "$M"
  if ! "$PY" -c 'import json,sys; v=json.load(open("screen.json")); assert v["phase"]=="screen" and len(v["results"])==3; sys.exit(0 if v["favourable_seeds"]>=2 else 3)'; then
    # Only a valid screen below threshold is a scientific stop.
    "$PY" -c 'import json; v=json.load(open("screen.json")); assert v["phase"]=="screen" and len(v["results"])==3 and v["favourable_seeds"]<2'
    echo "Three-seed screen stopped for futility. Read memory.json for the policy-versus-encoding decision."
    exit 0
  fi
  wave=/srv/openmc/skybot/code/$C/tools/reftest/cue_wave.sbatch
  common="ALL,CODE=$C,FORCED_WALK=1,FORCED_SEED_OFFSET=3,PFX=m1_47f878f,SEGS=64,MODE=keep"
  off=$(sbatch --parsable --job-name=m1_confirm_off --array=6,7,12,13 --mem=6000 --export="$common,FEED=" "$wave")
  rep=$(sbatch --parsable --job-name=m1_confirm_replace --array=6,7 --mem=6000 --export="$common,FEED=replace" "$wave")
  echo "controls $off replace $rep"
  sbatch --parsable --job-name=m1_confirm_score --dependency="afterok:$off:$rep" --kill-on-invalid-dep=yes --nodelist=skybot --mem=800 --time=7-00:00:00 --output=confirm.json --error=confirm.err --wrap="$PY $R/forced_check.py $B/runs confirm --prefix m1_47f878f"
  ;;
*) exit 2 ;;
esac
