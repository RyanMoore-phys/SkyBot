# Monitoring

> **Document control:** [OPS-004](../README.md#operations) · Operations / monitoring · **State:** Active reference · **Custodian:** Repository maintainer · Revision history: Git.

Two stacks that share a Grafana and nothing else. Knowing which is which saves
a lot of confusion.

| stack | answers | path |
|---|---|---|
| **Prometheus + exporters** | *How are the machines?* CPU, RAM, disk, VRAM, temperature — for every host. | exporters on each host → Prometheus (controller) → Grafana |
| **SQLite + collector** | *How is the agent?* Steps/s, breaks, logs, reward shares, world-model loss. | agent writes JSONL → collector rsyncs → `ingest.py` → SQLite → Grafana |

They are separate because they answer different questions at different
cadences, and because the raw JSONL is the agent's system of record. Delete
`skybot.db` and `ingest.py` rebuilds it identically from the log.

---

## The trap worth knowing first

The `node-exporter` and `gpu-metrics` containers in `docker/monitor/` run on
**the controller** and report **the controller**:

```yaml
node-exporter:
  hostname: ${MONITOR_HOSTNAME:-node1}
  volumes: [ /:/host:ro,rslave ]     # the CONTROLLER's filesystem

gpu-metrics:
  devices: [ /dev/dri:/dev/dri ]      # an INTEL iGPU, via intel_gpu_top
```

Neither has ever seen the training host's NVIDIA GPU. That is
`nvidia_gpu_exporter` on the training host, installed by
`scripts/provisioning/install_host_exporters.sh` and scraped as a separate Prometheus job.

Confusing the two costs a day: you watch a GPU graph, conclude the training GPU
is healthy, and it is a different machine's integrated graphics.

---

## Adding a host

```bash
# on the new host
bash scripts/provisioning/install_host_exporters.sh
```

`node_exporter` on :9100 always; `nvidia_gpu_exporter` on :9835 only where
`nvidia-smi` exists. Both are systemd units with `Restart=always`, bound to the
LAN address, capped at 10% CPU and 128 MB.

Then add it to `docker/monitor/prometheus.yml` and restart Prometheus.

**If a target shows DOWN with `context deadline exceeded`**, that is a timeout,
not a refusal — the packets are being dropped. A closed port refuses
*immediately*. That distinction points straight at a firewall:

```bash
sudo ufw allow from <MONITORING_SUBNET> to any port 9100 proto tcp
sudo ufw allow from <MONITORING_SUBNET> to any port 9835 proto tcp
```

If traffic reaches the host over a VPN interface rather than the LAN, the
source address will not match a LAN-scoped rule. Allow on the interface
instead.

---

## The agent feed

Three files on the training host, pulled by the collector:

| file | cadence | holds |
|---|---|---|
| `runlogs/metrics.jsonl` | per segment (~7 min) | the authoritative closed observation: losses, break counts, reward shares |
| `runlogs/heartbeat.jsonl` | ~15 s | running totals, live income shares — for "what is it doing *right now*" |
| `server.jsonl` | ~30 s | written by the controller: how many players the game server actually sees |

`server.jsonl` is a **falsifier**, not a second source. Its value is
*contradicting* the agent's self-report: the agent believing it is playing and
the server seeing nobody is a real failure mode, and only the server can tell
you.

### Reading `players_online: -1`

`-1` is not a bug. It is recorded deliberately when the server is unreachable —
a down server is a data point, and skipping the write would leave a gap
indistinguishable from the poller itself dying. **The reason is in the
`version` column**, which reads `unreachable: <ExceptionName>`.

A sustained `-1` almost always means `MC_HOST` in the monitor `.env` is stale.

---

## Reward shares

The panel shows each income source as a fraction of gross reward, plus an
**`other`** residual.

**`other` is the point.** It is `1 − sum(named sources)`, so a non-zero value
means the agent is being paid by something the dashboard cannot name. The
earlier version of this panel hardcoded six keys and silently dropped the rest,
which is how a channel reached 69% of all income while being invisible.

If you add a reward source, add it to the panel. The residual will tell you if
you forget.

---

## Idempotency and schema

`ingest.py` is `INSERT OR IGNORE` keyed on a monotonic `seq`, so re-reading the
whole JSONL is safe and is how you rebuild after a bad ingest. Nested maps
(`reward_shares`, `breaks_by_type`, `income_now`) are stored as JSON columns so
a new source needs no migration.

Scalar columns do need one, and it is **add-only** — every column is nullable
and nothing is ever dropped or renamed. A table created before a column exists
otherwise fails every insert with `no such column`, which presents as frozen
panels and healthy containers, with nothing in any log.

---

## Deploying monitor changes

The compose files pin their project names (`name: skybot-monitor`,
`name: skybot-runner`). Compose otherwise derives the project from the
*directory*, and named volumes are `<project>_<volume>` — so running the same
file from a different path would create **empty** volumes and look exactly like
total data loss. The pin is what makes the directory irrelevant.

Check your volumes survived a move:

```bash
docker volume ls | grep skybot-monitor
```

You want the existing volumes reattached, not new ones.

## Learning, exploration and incident telemetry (2026-10-07)

The collector's evidence mirror drops `learning.jsonl*`, `position_trace.jsonl*`,
`memory_census.jsonl*` and `incidents/` flat into `/data`; `ingest.py` reads them
beside `metrics.jsonl` (override with `DATA_DIR` or the per-feed `*_PATH` vars).

| Table | From | Key (INSERT OR IGNORE) |
|---|---|---|
| `learning_kv(run_id, seq, wall_time, key, value)` | `learning.jsonl` (`skybot.learning` v1), every numeric leaf as a dotted key, e.g. `reward.stream-0.gui_dwell`, `exploration.stream-1.steps_since_new_cell`, `ppo.approx_kl` | run_id, seq, key |
| `positions(run_id, stream, step, t_wall, x, y, z, yaw, pitch)` | `position_trace.jsonl` (`skybot.position` v1) — **evaluator-only** | run_id, stream, step, t_wall |
| `incidents(dir, class, exit_code, signal, t_start, t_end, run_id, git_rev, config_hash)` | `incidents/<ts>-<class>/summary.json` + `index.jsonl` (keeps pruned bundles); times are **epoch s** | dir |
| `memory_census(wall_time, key, value)` | `memory_census.jsonl`, numeric leaves except the unbounded `objects` / `deep_tensors` | wall_time, key |

Same rule as `segments`: the JSONL is the record. `rm skybot.db` and one pass
rebuilds identical rows; rotated `.N` siblings are read too. Booleans become
0/1; lists, strings and `null` (a missing producer) produce **no row** — a gap,
not a zero. A torn last line waits for its newline; a corrupt line or an
unknown `(schema, v)` is skipped and counted in the ingest log line
(`ingest telemetry skipped ...`). Key names are the producer's; there is no
mapping layer to drift.

**Dashboards** (`grafana/provisioning/dashboards/`): *SkyBot Learning*
(scoreboard, signed reward by source, mix, behaviour), *SkyBot Exploration*
(X/Z scatter, Y over time, steps/seconds since new cell, cells/hour, path,
displacement, radius), *SkyBot ML Health* (PPO, WM, curiosity gate, replay,
timing, health), *SkyBot Host* (memory, swap, PSI, GPU, census, incidents).

**Alerts** (`grafana/provisioning/alerting/skybot_alerts.yml`, folder SkyBot):
main down (`up == 0` 5 m), memory thrash (swap-in > 500 pages/s or PSI-full >
10 %, 5 m), heartbeat stale (> 15 min), crash loop (≥ 3 `crash` incidents in
30 min), collector blind (newest `learning_kv` row > 15 min old), stuck
(`steps_since_new_cell` > 5000 for 1 h, per stream). All auto-resolve. A
deliberate STOP fires *heartbeat stale* and *collector blind* until relaunch.
Delivery goes to the default policy; `contact_points.yml` is a **placeholder**
(`skybot-oncall`, a dead localhost webhook) — put the real receiver in a local,
uncommitted copy on node1 and route the default policy to it.

**Offline:** `PYTHONPATH=. python tools/learning_report.py --learning
runlogs/learning.jsonl --positions runlogs/position_trace.jsonl --png` writes
`runlogs/learning_report/report.md` (+ PNGs) from the raw JSONL alone.

*Note (2026-10-28).* `tools/learning_report.py` was silently overwritten on 2026-10-20 by an unrelated per-segment tool and has been restored from the 2026-10-08 version; the other tool is `tools/segment_report.py` ([GOV-015](../governance/gov-015-corrective-plan-categorical-findings.md) section 9.12; guarded by `tests/campaign/_report_tools_smoke.py`).

`tests/infra/_telemetry_ingest_smoke.py` runs **every** dashboard and alert query
against a synthetic producer-shaped ingest: a renamed key fails CI instead of
showing an empty panel.

## SkyBot Tests: the test-campaign board (2026-11-04)

The dashboard **SkyBot Tests** (uid `skybot-tests`) shows the unattended test campaign on `main` from the driver's own records:
- the system's status;
- what is running;
- the queue, in the driver's order, with its estimates;
- a week calendar of every task that actually ran;
- history, crashes, and what waits for a person or is blocked.

There are no predictions, and it refreshes every 5 minutes.

**The data path.**
- `main`'s crontab runs `scripts/campaign_board_push.sh` every 5 minutes and 90 s after every boot.
- The script runs `tools/campaign_board.py`, which writes a read-only snapshot.
- It copies the snapshot into the monitor stack's data volume through the ingest container.
- It pipes `tools/campaign_history_merge.py` into that container, which folds the snapshot into the permanent `/data/campaign_history.db`. Runs are never deleted.
- Grafana's datasource `Campaign` reads that file.
- The monitor host's address lives only in `observer/board.env` on `main`. The scripts and `push.log` are in `/workspace/experiments/campaign_20261022/observer/`.

**When the system is unavailable.** The campaign stopped or paused, or no update for 15 minutes, makes the System tile red. "Running now" is then unknown and the calendar leaves out the campaign's running and planned tasks, but its finished tasks and the Slurm jobs stay, and counts and queue time keep their last values (until 2026-12-24 the whole calendar was empty, so it showed nothing from 2026-12-03 on, when the campaign stopped and all work ran straight on Slurm). The next push after `main` returns restores everything.

**Editing.** The dashboard JSON is generated by `tools/campaign_board_dashboard.py`; edit that, not the JSON.

**Plugin.** The calendar plugin is pinned to 3.9.1, because 4.2.4 needs Grafana 12.3 and this is 11.1.0. It cannot be told not to overlap events, so the merge builds non-overlapping blocks.

**Calendar.** It shows the Slurm jobs of the machine picked in the System menu that ran 5 minutes or longer (2026-12-24; OPS-012 section 7), side by side when they ran together, and on `main` also the campaign: past runs, then the running task and every queued task in the driver's order, each over its estimated window (gold), rebuilt at every merge. When the running task keeps a progress record (a wave's `progress.txt`), its block ends at the forecast from the jobs done so far if that is later than its estimate, and the whole queue moves back at once; otherwise an overrunning block stretches to now. "Running now" shows the progress (for example "27 of 87 jobs done"). A window is a plan, not a limit: tasks have no time limit (ASS-013 sections 20.2 and 20.3).

**Buttons: Start, Pause, Stop now.** They call `scripts/campaign_control.py` (systemd `skybot-campaign-control` on `main`, port 8765), which runs `campaign_ctl.sh start | stop-after | stop`.
- Each asks first and is logged in `observer/control.log`.
- The token is only in `observer/control.env` on `main` and in the deployed dashboard file. Redeploy the dashboard with `bash observer/campaign_board_deploy.sh observer/skybot_tests.json` on `main`; never copy the repository JSON directly, because it has placeholders.
- **The merge goes first (2026-12-29).** The calendar reads the table `calendar_done`, which only the newer merge script makes. Copy `tools/campaign_history_merge.py` to `observer/`, let `campaign_board_push.sh` run once without an error, and only then redeploy the dashboard. The other way round the calendar panel shows an error, Slurm jobs included. **Installed in this order on 2026-12-30** (owner); all 27 queries of the deployed board were run on the live data for each machine, none failed. To go back: `campaign_history_merge.py.bak_20261230` and `skybot_tests.json.before-20261230` in `observer/`, the dashboard first.
- To disable the buttons: `sudo systemctl disable --now skybot-campaign-control`. To change the token, edit `control.env`, restart the service and redeploy.
- The Business Forms plugin is pinned to 5.1.0.

**Crash alerts.** Nothing pages anyone yet: the alerting provisioning folder is not deployed on the monitor host.

Record: ASS-013 section 20. Contracts: `tests/campaign/_campaign_board_smoke.py`.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-003](../assurance/ass-003-policy-learning.md): Why the policy stayed random, the fixes, and how learning is verified (2026-10-18)
- [OPS-006](ops-006-replication.md): Replication guide
<!-- backlinks:end -->
