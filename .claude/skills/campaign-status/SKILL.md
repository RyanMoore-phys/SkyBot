---
name: campaign-status
description: Read the unattended test campaign on the training host `main` (what runs, its progress, what finished, the queue, the board) without changing anything. Use when the owner asks how the tests on main are going, what is queued, or whether something is stuck.
---

# Campaign status on `main` (read-only)

Nothing here starts, stops or edits anything. Evidence for a decision still comes from `main` (CLAUDE.md section 0).

## Connect
- Host values are NOT in this public repo. Read `CLAUDE.local.md` (gitignored) and `docs/operations/ops-008-host-access.md`.
- Try the LAN address first; off the LAN it times out, so fall back to Tailscale: `ssh <host-login>@main` (MagicDNS).
- Never print an address, login or token into a tracked file.

## What to read (campaign root `/workspace/experiments/campaign_20261022`)
1. `systemctl is-active skybot-campaign`; `ls $R/CAMPAIGN_STOP` (a pending pause).
2. The active driver: `/etc/systemd/system/skybot-campaign.service.d/wmfix-driver.conf` (its `ExecStart` names `driver_<rev>/scripts/campaign_start.sh`).
3. `tail -n 20 $R/campaign.log`: START / END / ATTACH lines with rc.
4. `campaign_state.json`: per-stage `status`, `pid`, `attempts`, `started`, `ended`. A stage's record matters more than its status: read `stages/<id>/stage.log` and `exit_code` (a stage once ended `done` with `FAIL exit code 3` inside).
5. Wave stages keep `stages/<id>/wave/progress.txt`: `START <wave>: N jobs, P at a time`, then one `rc=` line per job. Count jobs after the newest START; `result=NO` is a lost job. `rc=1` with `result=yes` is a job whose own pass rule failed, not a crash.
6. Is the process alive: `ps -p <pid> -o pid,etime,pcpu,cmd`, plus its children (`pgrep -P`).
7. `free -g`, `uptime`; GPU only matters for `eval` stages (`nvidia-smi`). Many stages are CPU-only by design.
8. The board: `$R/observer/push.log` (a push every 5 min); the merged calendar lives in `/data/campaign_history.db` inside the `skybot-ingest` container on the monitor host (tables `calendar`, `stages`, `meta`). Grafana dashboard uid `skybot-tests`.
9. Control, if the owner asks: `bash $R/campaign_ctl.sh status|stop|start|stop-after` (ASS-013 section 14). `stop` interrupts the running seed; never retry a refused stop.

## How to report
- Running task, its elapsed time and progress (jobs done of N), and whether the calendar forecast still holds.
- What finished since the last look, with rc and whether each left its results.
- What is next in the queue, from the driver's order (`campaign.py ... plan`).
- Anything that looks wrong, with the evidence. Do not explain a number you have not validated (CLAUDE.md section 5).
- No task has a time limit (owner, 2026-11-04): an overrun is reported, never "fixed" by a timeout.
