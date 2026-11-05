#!/bin/bash
# Campaign board push (owner request 2026-11-04; ASS-013 section 20): every 5 minutes, from cron on `main`.
#   1. tools/campaign_board.py writes a read-only snapshot of the test campaign as SQLite (it starts and stops nothing);
#   2. the file goes to the monitor host (node1) and into the monitor stack's data volume through the ingest container,
#      which mounts that volume read-write; Grafana (dashboard "SkyBot Tests") reads it there, read-only;
#   3. the rename inside the volume is atomic, so Grafana never reads a half-copied file.
# The monitor host's address is NOT in this repository: it is BOARD_HOST in $OBS/board.env on `main` (OPS-008).
# Install (on main), two crontab lines: every 5 minutes, and once 90 s after every boot so the board is true again as soon as
# `main` is back:
#   */5 * * * * /usr/bin/flock -n /tmp/campaign_board.lock /bin/bash <OBS>/campaign_board_push.sh
#   @reboot sleep 90 && /usr/bin/flock -n /tmp/campaign_board.lock /bin/bash <OBS>/campaign_board_push.sh
# <OBS> also holds tools/campaign_board.py and tools/campaign_history_merge.py (copied there).
set -euo pipefail
ROOT=${CAMPAIGN_ROOT:-/workspace/experiments/campaign_20261022}
OBS=${BOARD_DIR:-$ROOT/observer}
V=${EVAL_VENV:-/workspace/devai/venv_mc}
LOG=$OBS/push.log
# shellcheck disable=SC1091
. "$OBS/board.env"
: "${BOARD_HOST:?set BOARD_HOST in $OBS/board.env}"
INGEST=${BOARD_CONTAINER:-skybot-ingest}
# keep the log short: the last 2,000 lines
if [ -f "$LOG" ] && [ "$(wc -l < "$LOG")" -gt 4000 ]; then tail -n 2000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"; fi
exec >> "$LOG" 2>&1
T0=$(date +%s)
"$V/bin/python" "$OBS/campaign_board.py" --root "$ROOT" --out "$OBS/campaign_board.db"
SSH=(-o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR)
scp -q "${SSH[@]}" "$OBS/campaign_board.db" "$BOARD_HOST:/tmp/campaign_board.db.tmp"
ssh "${SSH[@]}" "$BOARD_HOST" "docker cp /tmp/campaign_board.db.tmp $INGEST:/data/campaign_board.db.tmp \
  && docker exec $INGEST sh -c 'chmod 644 /data/campaign_board.db.tmp && mv /data/campaign_board.db.tmp /data/campaign_board.db' \
  && rm -f /tmp/campaign_board.db.tmp"
# 4. fold the snapshot into the PERMANENT history database beside it (runs are added or updated, never deleted); the merge
#    script is piped in, so nothing is installed on the monitor host
MERGE=$(ssh "${SSH[@]}" "$BOARD_HOST" "docker exec -i $INGEST python - /data/campaign_board.db /data/campaign_history.db" \
        < "$OBS/campaign_history_merge.py")
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) pushed in $(( $(date +%s) - T0 )) s; $MERGE"
