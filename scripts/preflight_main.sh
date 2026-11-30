#!/usr/bin/env bash
# Quick pre-flight suites on `main`, detached so they survive the Mac closing (owner, 2026-11-30: "r-5 approved but do local
# quick tests on main (making sure that you are actively watching), I want this incase my laptop closes so quick test suites
# can continue for pre-flight"; ASS-039 R-5, ASS-013 section 9).
#
# A pre-flight is NEVER evidence: it finds defects of a test or of the code before a queue slot is spent.
# Runs in an isolated copy (never /workspace/devai, never a campaign snapshot), CPU only, nice 19, one suite at a time.
#
#   on the Mac:   COPYFILE_DISABLE=1 tar czf - FILES... | ssh <login>@main "mkdir -p TREE && tar xzf - -C TREE"
#   on main:      nohup bash TREE/scripts/preflight_main.sh TREE SUITE [SUITE ...] >/dev/null 2>&1 &
#   watch:        cat TREE/preflight/summary.txt      (one line per suite, then "DONE pass=N fail=M")
#
# The agent that starts it must watch it until DONE and record every run (date, command, wall time, outcome) in
# ASS-013 section 9; a failure is recorded with its cause before it is fixed.
set -u
TREE=${1:?usage: preflight_main.sh TREE SUITE...}; shift
PY=${PREFLIGHT_PY:-/workspace/devai/venv_mc/bin/python}
OUT="$TREE/preflight"; mkdir -p "$OUT"
SUM="$OUT/summary.txt"
: > "$SUM"
echo "START $(date -u +%FT%TZ) host=$(hostname) suites=$#" >> "$SUM"
cd "$TREE" || { echo "DONE pass=0 fail=1 (no tree)" >> "$SUM"; exit 1; }
pass=0; fail=0
for s in "$@"; do
  log="$OUT/$(basename "$s" .py).log"
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. OMP_NUM_THREADS=2 nice -n 19 "$PY" "$s" > "$log" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  if [ $rc -eq 0 ] && grep -q "ALL PASS" "$log"; then r=PASS; pass=$((pass+1)); else r=FAIL; fail=$((fail+1)); fi
  echo "$r rc=$rc ${dt}s $s :: $(grep -E 'ALL PASS|FAIL|Error|Traceback' "$log" | tail -1 | cut -c1-160)" >> "$SUM"
done
echo "DONE $(date -u +%FT%TZ) pass=$pass fail=$fail" >> "$SUM"
