# scripts/

Operational entry points stay at the top of this folder because systemd units, workflows, the supervisor and the launcher name them by path
(`run.py`, `launch_skybot.sh`, `supervise_skybot.sh`, `game_ctl.sh`, `connect_server.sh`, `deploy_*.sh`, `host_exec.sh`, `host_stop_wait.sh`,
`cap_log.sh`, `depot_sync.sh`, `fetch_roms.sh`, `incident_bundle.sh`, `campaign_start.sh`, `campaign.service`, `brain_mirror/`, `systemd/`).
The one-off and offline tools were grouped on 2026-10-28:

| Folder | Scripts |
|---|---|
| `host_checks/` | `host_stage0.py`, `host_stage2_integration.py`, `host_stage3_loop.py`, `host_falsifiers.py`, `host_profile_step.py`, `host_run_stages.sh`, `host_memory_report.sh` ([ASS-005](../docs/assurance/ass-005-testing-plan.md)) |
| `game_server/` | `mc_ping.py`, `rcon.py` ([OPS-002](../docs/operations/ops-002-game-server.md)) |
| `provisioning/` | `provision_host.sh`, `setup_host_env.sh`, `setup_runner.sh`, `install_host_exporters.sh`, `host_hardening.sh`, `node1_monitor_sync.sh`, `patch_minerl_log_filter.py` ([OPS-006](../docs/operations/ops-006-replication.md)) |
| `maintenance/` | `retire_fossil_skills.py` |

A script that finds the repository root from its own location (`cd "$(dirname "$0")/../.."`) uses one more `..` in a subfolder.
