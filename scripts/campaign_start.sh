#!/bin/bash
# Start (or re-attach) the unattended test campaign (tools/campaign.py, ASS-013). Idempotent:
# the driver holds a flock on <root>/campaign.lock, so a second start exits at once.
# Run at boot by the systemd unit (scripts/campaign.service) or a cron @reboot line.
#   bash scripts/campaign_start.sh <campaign-root>
set -u
ROOT=${1:?usage: campaign_start.sh <campaign-root>}
V=${EVAL_VENV:-/workspace/devai/venv_mc}
cd "$ROOT/code" || { echo "no staged code at $ROOT/code"; exit 2; }
exec "$V/bin/python" tools/campaign.py --root "$ROOT" --code "$ROOT/code" --venv "$V" run >> "$ROOT/campaign.out" 2>&1
