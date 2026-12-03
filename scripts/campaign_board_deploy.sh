#!/bin/bash
# Deploy the "SkyBot Tests" dashboard with its Start / Pause / Stop buttons (owner request 2026-11-04; ASS-013 section 20).
# Runs on `main`. The dashboard in the repository carries two PLACEHOLDERS, __CONTROL_URL__ and __CONTROL_TOKEN__; this script
# fills them from $OBS/control.env (CONTROL_PUBLIC_URL, CONTROL_TOKEN; chmod 600, never in the repository) and copies the result
# to the monitor host's provisioning folder, where Grafana reloads it within a minute. Nothing else is changed.
#   bash <OBS>/campaign_board_deploy.sh <OBS>/skybot_tests.json
set -euo pipefail
ROOT=${CAMPAIGN_ROOT:-/workspace/experiments/campaign_20261022}
OBS=${BOARD_DIR:-$ROOT/observer}
SRC=${1:-$OBS/skybot_tests.json}
# shellcheck disable=SC1091
. "$OBS/board.env"
# shellcheck disable=SC1091
set -a; . "$OBS/control.env"; set +a
: "${BOARD_HOST:?set BOARD_HOST in $OBS/board.env}"
: "${CONTROL_TOKEN:?set CONTROL_TOKEN in $OBS/control.env}"
: "${CONTROL_PUBLIC_URL:?set CONTROL_PUBLIC_URL (how the browser reaches the control service) in $OBS/control.env}"
DEST=${BOARD_DASHBOARD_DIR:-skybot-monitor/grafana/provisioning/dashboards}
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
grep -q "__CONTROL_TOKEN__" "$SRC" || { echo "no placeholders in $SRC: refusing (already filled?)"; exit 2; }
python3 - "$SRC" "$TMP" <<'PY'
import os, sys
s = open(sys.argv[1]).read()
s = s.replace("__CONTROL_URL__", os.environ["CONTROL_PUBLIC_URL"].rstrip("/")).replace("__CONTROL_TOKEN__", os.environ["CONTROL_TOKEN"])
open(sys.argv[2], "w").write(s)
PY
chmod 644 "$TMP"
SSH=(-o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR)
scp -q "${SSH[@]}" "$TMP" "$BOARD_HOST:$DEST/skybot_tests.json.tmp"
ssh "${SSH[@]}" "$BOARD_HOST" "mv $DEST/skybot_tests.json.tmp $DEST/skybot_tests.json"
echo "dashboard deployed with the control address and token filled in (values not printed)"
