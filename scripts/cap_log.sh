#!/usr/bin/env bash
# Size-cap a growing log: once it exceeds MAX_KB, keep the newest KEEP bytes
# in <file>.1 and truncate the live file.
#
# du (allocated blocks), NOT stat -c%s: a writer that opened the file with a
# truncate-mode `>` redirect keeps its byte offset after truncation, leaving
# a sparse file whose APPARENT size never shrinks — allocated blocks are
# what actually fill the disk, so blocks are what this guard measures.
# Truncating under an append-mode (`>>`) writer is fully safe: its next
# write lands at the new EOF.
#
# Born 2026-08-16: runlogs/ollama.log hit 581 MB in 5 days (llama-server at
# log-verbosity 4). Same lesson as the 18 GB java log, generalised into a
# reusable guard instead of a third one-off.
#
# A GLOB (quoted) caps every matching file (2026-10-18): MineRL writes one
# `logs/mc_<port>.log` per client, named at launch. Two of them reached
# 6.1 GB on `main` (2026-10-08) and nothing capped them -- the stat-name
# filter (patch_minerl_log_filter.py) fixed that spam, this caps anything
# else. MineRL opens them 'wb+' (not append): truncation leaves a sparse
# file whose blocks, which du measures, are freed.
#   cap_log.sh 'logs/mc_*.log' 512000
# CAP_LOG_ONCE=1 runs one check and exits (tests).
FILE=${1:?usage: cap_log.sh <file|'glob'> [max_kb] [keep_bytes] [interval_s]}
MAX_KB=${2:-102400}      # cap: 100 MB
KEEP=${3:-10485760}      # rotate away keeping the newest 10 MB
EVERY=${4:-600}          # check every 10 min
cap_one() {
    [ -f "$1" ] || return 0
    kb=$(du -k "$1" 2>/dev/null | cut -f1)
    if [ "${kb:-0}" -gt "$MAX_KB" ]; then
        tail -c "$KEEP" "$1" > "$1.1" 2>/dev/null || true
        : > "$1"
        echo "$(date -u +%FT%TZ) capped $1 (${kb} KB; newest $KEEP bytes kept in $1.1)"
    fi
}
while true; do
    [ -n "${CAP_LOG_ONCE:-}" ] || sleep "$EVERY"
    for f in $FILE; do cap_one "$f"; done     # unquoted: expands a glob
    [ -z "${CAP_LOG_ONCE:-}" ] || exit 0
done
