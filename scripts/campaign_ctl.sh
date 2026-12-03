#!/bin/bash
# Stop and start the unattended test campaign on `main` (ASS-013 section 14).
#
#   campaign_ctl.sh status       what is running, whether it is stopped, what holds work back, GPU use
#   campaign_ctl.sh stop         stop NOW and free the GPU (about 5 minutes). The interrupted seed or worker repeats from
#                                its beginning when you start again; it is recorded as an interruption, not a crash.
#   campaign_ctl.sh stop-after   let the current stage finish, then stop (this can take many hours)
#   campaign_ctl.sh start        start again. A stop survives a reboot: nothing runs until this is called.
#   campaign_ctl.sh retired      the owner's retire register (ASS-013 section 39)
#   campaign_ctl.sh retire ID "reason"   deny a task (an id, or a prefix ending in *): it leaves the board and its counters, the
#                                driver never starts it, and what can only follow it goes with it. Nothing is deleted.
#   campaign_ctl.sh restore ID   undo a retire (give the exact pattern `retired` lists)
#
# Safe to repeat. Runs ON `main`. Never deletes a result.
set -u
ROOT=${CAMPAIGN_ROOT:-/workspace/experiments/campaign_20261022}
V=${EVAL_VENV:-/workspace/devai/venv_mc}
SERVICE=${CAMPAIGN_SERVICE:-skybot-campaign}
read -r -a SYSTEMCTL <<< "${CAMPAIGN_SYSTEMCTL:-sudo -n systemctl}"

driver_dir() {
  [ -n "${CAMPAIGN_DRIVER:-}" ] && { echo "$CAMPAIGN_DRIVER"; return; }
  "${SYSTEMCTL[@]}" cat "$SERVICE" 2>/dev/null \
    | sed -n 's|^ExecStart=/bin/bash \(.*\)/scripts/campaign_start.sh .*|\1|p' | tail -1
}
gpu() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  echo "GPU: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/  /'
}
show_status() {
  echo "service: $("${SYSTEMCTL[@]}" is-active "$SERVICE" 2>/dev/null)"
  [ -e "$ROOT/CAMPAIGN_STOP" ] && echo "stop requested: yes (nothing new starts until: campaign_ctl.sh start)" || echo "stop requested: no"
  [ -e "$ROOT/CAMPAIGN_HALT.json" ] && echo "stopped mid-stage: yes (the interrupted work repeats on start)"
  "$V/bin/python" - "$ROOT/campaign_state.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["stages"]
running = [k for k, v in s.items() if v.get("status") == "running"]
print("running stage:", ", ".join(running) if running else "none")
PY
  pgrep -f '(run_minecraft|scripts/run)[.]py --config runlogs/run_config.yaml' >/dev/null && echo "trainer: alive" || echo "trainer: none"
  gpu
  sed -n 3p "$ROOT/CAMPAIGN_STATUS.md" 2>/dev/null
  grep -E '^\*\*(STOPPED|NOTHING LEFT|PAUSED)' "$ROOT/CAMPAIGN_STATUS.md" 2>/dev/null
  awk '/^\*\*FAILED STAGES HOLDING WORK BACK/{f=1} f&&/^\| stage \| state/{f=0} f' "$ROOT/CAMPAIGN_STATUS.md" 2>/dev/null
  echo "recent:"; tail -n 5 "$ROOT/campaign.log" 2>/dev/null | cut -c1-170
}

case "${1:-status}" in
  status)
    show_status ;;
  stop)
    D=$(driver_dir)
    [ -n "$D" ] || { echo "could not find the campaign driver from the service definition"; exit 1; }
    touch "$ROOT/CAMPAIGN_STOP"
    "${SYSTEMCTL[@]}" stop "$SERVICE" || { echo "could not stop the service"; exit 1; }
    echo "driver stopped; ending the current stage (the trainer saves and exits, usually within 5 minutes)..."
    "$V/bin/python" "$D/tools/campaign.py" --root "$ROOT" --code "$ROOT/code" --venv "$V" halt; rc=$?
    gpu
    [ "$rc" = 0 ] && echo "STOPPED. Start again with: campaign_ctl.sh start" || echo "stop incomplete (rc=$rc): run campaign_ctl.sh status, then stop again"
    exit "$rc" ;;
  stop-after)
    touch "$ROOT/CAMPAIGN_STOP"
    echo "will stop after the current stage. To cancel: campaign_ctl.sh start" ;;
  start)
    rm -f "$ROOT/CAMPAIGN_STOP"
    if [ "$("${SYSTEMCTL[@]}" is-active "$SERVICE" 2>/dev/null)" = active ]; then
      echo "already running; any pending stop-after is cancelled"
    else
      "${SYSTEMCTL[@]}" start "$SERVICE" || { echo "could not start the service"; exit 1; }
      echo "STARTED. The driver begins about 20 seconds after the service starts."
    fi
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ "${used:-0}" -gt 1024 ] 2>/dev/null && echo "WARNING: ${used} MiB of GPU memory is already in use. A local model left running slows the real-time runs and changes their results."
    exit 0 ;;
  retired)
    "$V/bin/python" "$ROOT/observer/campaign_retire.py" --root "$ROOT" list; exit $? ;;
  retire)
    [ -n "${2:-}" ] && [ -n "${3:-}" ] || { echo 'usage: campaign_ctl.sh retire ID_OR_PREFIX* "reason"'; exit 2; }
    "$V/bin/python" "$ROOT/observer/campaign_retire.py" --root "$ROOT" --by "owner (campaign_ctl)" retire "$2" --reason "$3"; rc=$?
    [ "$rc" = 0 ] && /usr/bin/flock -w 120 /tmp/campaign_board.lock /bin/bash "$ROOT/observer/campaign_board_push.sh" >/dev/null 2>&1
    exit "$rc" ;;
  restore)
    [ -n "${2:-}" ] || { echo "usage: campaign_ctl.sh restore ID_OR_PREFIX*"; exit 2; }
    "$V/bin/python" "$ROOT/observer/campaign_retire.py" --root "$ROOT" --by "owner (campaign_ctl)" restore "$2"; rc=$?
    [ "$rc" = 0 ] && /usr/bin/flock -w 120 /tmp/campaign_board.lock /bin/bash "$ROOT/observer/campaign_board_push.sh" >/dev/null 2>&1
    exit "$rc" ;;
  *)
    echo "usage: campaign_ctl.sh status|stop|stop-after|start|retired|retire ID \"reason\"|restore ID"; exit 2 ;;
esac
