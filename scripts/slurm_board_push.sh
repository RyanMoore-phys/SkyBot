#!/usr/bin/env bash
# Slurm jobs onto the SkyBot Tests board (owner 2026-11-21; OPS-012 section 7). Runs on the MONITOR HOST (node1) from the owner's
# crontab every 2 minutes, right after the collector (tools/slurm_board_collect.py, also on node1): copies its snapshot into the
# ingest container and merges it into the permanent history database with tools/slurm_board_merge.py (standard library, piped
# in; nothing installed). A missing or unchanged snapshot is a no-op. node1's crontab line:
#   */2 * * * * flock -n /tmp/slurm_board.lock sh -c "python3 /srv/openmc/skybot/tools/slurm_board_collect.py --out
#     $HOME/.slurm_board/slurm_snapshot.json >> $HOME/.slurm_board/collect.log 2>&1 && SLURM_SNAPSHOT=$HOME/.slurm_board/slurm_snapshot.json
#     bash /srv/openmc/skybot/tools/slurm_board_push.sh"
set -euo pipefail
SNAP=${SLURM_SNAPSHOT:-/srv/openmc/skybot/board/slurm_snapshot.json}
MERGE=${SLURM_MERGE:-/srv/openmc/skybot/tools/slurm_board_merge.py}
INGEST=${BOARD_CONTAINER:-skybot-ingest}
LOG=${SLURM_BOARD_LOG:-$HOME/.slurm_board_push.log}
STAMP=$HOME/.slurm_board_push.last
if [ -f "$LOG" ] && [ "$(wc -l < "$LOG")" -gt 4000 ]; then tail -n 2000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"; fi
exec >> "$LOG" 2>&1
[ -s "$SNAP" ] || { echo "$(date -u +%FT%TZ) no snapshot at $SNAP"; exit 0; }
M=$(stat -c %Y "$SNAP")
[ "$M" = "$(cat "$STAMP" 2>/dev/null || true)" ] && exit 0
docker cp "$SNAP" "$INGEST:/data/slurm_snapshot.json.tmp"
docker exec "$INGEST" sh -c 'mv /data/slurm_snapshot.json.tmp /data/slurm_snapshot.json'
OUT=$(docker exec -i "$INGEST" python - /data/slurm_snapshot.json /data/campaign_history.db < "$MERGE")
echo "$M" > "$STAMP"
echo "$(date -u +%FT%TZ) $OUT"
