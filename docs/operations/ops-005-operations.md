# Operations

> **Document control:** [OPS-005](../README.md#operations) · Operations / runtime · **State:** Active reference · **Custodian:** Repository maintainer · Revision history: Git.

Day-to-day running of a live agent. For first-time setup see
[`ops-006-replication.md`](ops-006-replication.md).

---

## The three actions

Everything routes through the `host` workflow (Actions → host), which needs no
SSH from you.

| action | what it does |
|---|---|
| `status` | read-only. Run, bridge, GPU, host health, stream health, crash reasons, supervisor log. |
| `connect` | (re)establishes the socat bridge to the game server. |
| `launch` | clears the stop-file and starts the supervisor. **Moves no code.** |
| `stop` | writes `runlogs/STOP` and *waits* for a graceful exit. |
| `provision` | self-seeding: rsyncs the repo and runs the full build. For a cold host. |

## The ordering that matters

```
code change  →  stop  →  deploy  →  launch
```

`launch` starts whatever is already on the host. `deploy` is the only step that
syncs code, and it **refuses while training is live** — deliberately, so a push
can never interrupt a run. Skipping `deploy` is the single most common way to
spend an hour wondering why a fix had no effect.

`deploy` runs with `DEPLOY_LAUNCH=0`: it syncs and smoke-tests, and never
starts training. Starting is always a deliberate act.

## Per-game actions (universal brain, 2026-10-11)

SkyBot is one brain that plays several games at once, each game as concurrent
streams (design: [`arc-004-universal-games.md`](../architecture/arc-004-universal-games.md)). Each game has its
own action: **Actions → Minecraft** and **Actions → Doom** (Doom has an
`engine` input: `vizdoom` = game `doom`, `player` = game `doom_player`). There is
still exactly **one** trainer and **one** brain. Enabling a game adds its
streams to that brain; it never starts a second agent.

| action | Doom | Minecraft | what it does |
|---|---|---|---|
| `status` | ✓ | ✓ | read-only: mode (universal, or no game enabled), enabled games, live pid and config, Doom's save-state rings and its last evaluator lines. |
| `install` | ✓ | — | whatever the game's YAML `install:` lists, from the game depot first (see "Game depot"). `vizdoom`: `libopenal1` + `vizdoom==1.3.1` + Freedoom. `player`: pulseaudio + chocolate-doom + mss + python-xlib + Freedoom. Idempotent; nothing already installed is fetched again. **Never stops a run** — it uses the code the last deploy synced. |
| `enable` | ✓ | ✓ | adds the game to `runlogs/games.enabled`. |
| `disable` | ✓ | ✓ | removes it. **Refused for the last enabled game.** Enable another one first, or `stop`. (The `legacy` action was removed 2026-10-21, ADR-004.) |

`restart` (on by default) makes `enable`/`disable` take effect now:
**stop (graceful) → deploy (sync + host smoke tests) → change the games file →
launch**. That is the same order as above, done for you. With `restart` off,
the change waits for the next launch.

How the host decides what to run, at every launch (`launch_skybot.sh`):

| `runlogs/games.enabled` | runs |
|---|---|
| absent | **the launch REFUSES** (no legacy brain on this branch, ADR-004); `enable` of any game creates the file. |
| present | the universal brain under `brain_universal/`, from `runlogs/run_config.yaml`, composed fresh from the listed games by `tools/compose_run_config.py`. |

Things to know:

* **The first `enable` switches the host to the universal brain**, which starts
  fresh. There is no legacy brain to return to on this branch (ADR-004).
* **Doom alone needs no game server.** The bridge, server ping and X display
  checks run only when Minecraft is enabled. A Doom-only run starts with the
  Paper server down.
* **Doom rewinds itself.** Every 5 minutes each Doom stream saves its game
  state (ring of 3, under `brain_universal/snapshots/stream_<i>/`). When its
  reward stagnates (window mean ≤ 25% of its own long-run baseline for 3
  minutes, after a 10-minute warmup), the stream rewinds to the oldest save.
  After 3 rewinds without a recovery, it starts a fresh episode instead, so
  rewinding cannot become a loop. Only the game rewinds; the brain keeps
  learning. The run log shows `doom stream N: stuck (...) — rewind`.
* **Doom must be installed before it is enabled.** The launcher refuses a
  Doom-enabled launch without `vizdoom` and prints which action to run.
* **Doom audio needs `libopenal1`.** Without it the sound buffer is silent and
  the run log warns after 5,000 steps: `SILENT audio — is OpenAL installed`.
* **A mixed fleet runs at Minecraft's pace.** Streams step in lockstep, so Doom
  streams wait for Minecraft's ~3–10 steps/s. A Doom-only run is limited by the
  GPU instead.
* **These actions appear in the Actions tab only once their files are on the
  default branch** (`main`), the same rule as `deploy.yml` (CLAUDE.md §6).


## Game depot (2026-10-14)

Game files, `.deb`s and pip wheels cross the internet **once**. After that
they come from the **game depot** on the LAN (design:
[`arc-004-universal-games.md`](../architecture/arc-004-universal-games.md) §12).

| where | what |
|---|---|
| host `main`: `/workspace/devai/depot/` | what installs read. Gitignored; deploys never touch it. |
| runner `node1`: `/home/runner/_work/depot/` | the LAN copy. Inside the runner's existing volume — **no setup needed**. |

Every `install` action runs **depot → host**, the install, then **host →
depot** (`scripts/depot_sync.sh`), so whatever one install downloads, the next
host gets over the LAN. Neither sync can fail the install.

Layout (same on both sides): `apt/` (apt's download cache), `wheels/`,
`debs/` (drop-in `.deb`s), `files/<anything>/` (game files).

**Adding things by hand** (a Chrome or Steam `.deb`, a copied Steam library,
your own game files): use a folder you can see instead of the volume. On
node1, create it owned by uid 1000, uncomment the depot line in
`docker/runner/docker-compose.yml`, set `GAME_DEPOT_HOST_PATH=<that folder>`
and `GAME_DEPOT=/home/runner/depot` in `docker/runner/.env`, then
`docker compose up -d`. Recreating the container re-registers the runner —
automatic with a `GITHUB_PAT`, otherwise it needs a fresh token. The folder
can be a mount of node2's disk. Then list the files in the game's YAML:
`install.debs: [file.deb]` or `install.files: [{src: mygame/, dest: games/mygame/}]`.

`bash scripts/depot_sync.sh status` (on the runner) prints both sides' sizes.
The depot only grows; prune it by hand.

## Stopping and starting the test campaign (2026-10-31)

`bash /workspace/experiments/campaign_20261022/campaign_ctl.sh status|stop|start|stop-after`, on `main`. `stop` frees the GPU, usually within 5 minutes; the interrupted seed repeats on `start` and nothing else is lost. A stop survives a reboot. Details, limits and what has not been verified live: [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 14. `touch runlogs/STOP` below is for a trainer outside the campaign.

## Stopping takes about 13 minutes

A healthy graceful stop is ~5 minutes to finish the current segment plus ~8.5
minutes to save the replay buffer. The wait budget is 20 minutes and it
**fails** if it expires rather than reporting success — an earlier version
waited 5 minutes, gave up, and exited 0, so "I stopped waiting and it is still
training" showed as a green check.

A stop that returns *instantly* means there was no live process: the agent had
already died. Check `runlogs/crashes.log`.

---

## Reading `status`

```
== run ==
training LIVE (pid 27261)        supervisor: 1 proc       STOP file: absent
== bridge ==
socat bridge UP                  tailscaled up
== gpu ==
NVIDIA GeForce RTX 5050, 5632 MiB, 8151 MiB, 30 %
== host ==
    RAM  9959 used / 15341 total, 5381 avail
    SWAP 1863 / 4095
    DISK 81G used of 232G (37%)
    java clients: 2  (want 2)
```

What each line is actually telling you:

- **`supervisor: 2 proc`** — you launched twice. The second one cannot start a
  competing agent (the `REFUSED: run alive` guard) but it will retry every 60
  seconds forever and race the first at the next restart.
- **`java clients: 3`** — a client leaked. A hung reset is abandoned and
  rebuilt; the abandoned process is reaped on a daemon thread, and a count
  above `num_envs` means that failed.
- **GPU at 3%** — usually means training has not started yet (the buffer is
  filling), *or* you sampled between training blocks. GPU use here is bursty by
  design; a single `nvidia-smi` reading is a point sample of a spiky workload.
  Use the Grafana time series instead.
- **`zero-filled stream events`** — the number that should always be 0. A
  stream whose rebuild is exhausted is zero-filled and the run **continues**:
  steps accumulate and the dashboard looks healthy while half the world model's
  input is blank frames.

---

## When it crashes

The supervisor restarts on crash with backoff, and **stops relaunching**
after the same fault three times — that message is a diagnosis, not a failure:

```
[supervisor] STOPPING RELAUNCHES: kind=crash sig=SIGABRT 3x within 1800s — this is
[supervisor]   deterministic and will not fix itself; wrote runlogs/CRASHLOOP
```

### Exit classes, incident bundles, the crash-loop latch (2026-10-07)

The agent runs under a wrapper (`launch_skybot.sh`) that writes
`runlogs/skybot_run.exit` (`exit_code`, `signal`, `t_end`); `skybot_run.pid`
is still the agent's own pid. Every exit is classified:

| STOP | rc / log tail | class |
|---|---|---|
| yes | 0, no `terminate called` / `Traceback` | `clean` |
| yes | anything else, or no `.exit` | `abnormal_under_stop` (the 2026-10-06 class) |
| no | any | `crash` |

rc > 128 is a signal: 134 ABRT, 137 KILL (OOM / earlyoom), 139 SEGV, 143 TERM.
Each exit writes `runlogs/incidents/<UTC>-<class>/` (`scripts/incident_bundle.sh`:
`summary.json`, run-log tail, memory/PSI, top RSS, GPU, kernel journal,
earlyoom, disk; `clean` gets a short one) and a line in
`runlogs/incidents/index.jsonl`. Kept: newest 50 / 100 MB on `main`; node1's
collector mirrors them every 60 s and keeps 180 d.

**Crash-loop latch.** Same class + signal (or `rc=N`) 3x within 30 min, or the
same Python exception 3x in a row, writes `runlogs/CRASHLOOP` and the
supervisor stops relaunching (it stays alive, idle). **To re-open** — any one:

- `rm runlogs/CRASHLOOP` — the idle supervisor resumes within 60 s;
- run `bash scripts/launch_skybot.sh` by hand — it clears the latch and the
  supervisor adopts that agent;
- `host.yml` → `launch` (starting a supervisor clears it);
- `touch runlogs/STOP` ends the idle supervisor cleanly.

`runlogs/supervisor.log` is still truncated by every launcher (`>`); the
supervisor keeps the last 5 sessions as `supervisor.log.1..5`.

**Kernel log off-box.** `sudo bash scripts/provisioning/host_hardening.sh --apply
--netconsole node1` streams kernel messages as UDP to a LAN receiver; on node1
run `nc -u -l 6666 >> netconsole.log`.

Start here:

```bash
grep -hoE "[A-Za-z_.]*(Error|Exception)" runlogs/crashes.log | sort | uniq -c | sort -rn
```

Common classes and what they mean:

| exception | meaning |
|---|---|
| `TimeoutError` (MineRL socket) | a client hung. Expected occasionally; the rebuild path absorbs it. |
| `torch.OutOfMemoryError` | VRAM. Reduce `world_model.batch_size`, or set `grad_checkpoint: true`. |
| OOM-killer in `dmesg` | system RAM. Check what is resident — a local VLM is usually the largest consumer. |
| `NameError` / `AttributeError` | a code bug, usually on a rarely-taken path. |

**Memory diagnosis is two separate questions.** A system-RAM OOM shows as swap
climbing then a process dying. A CUDA OOM shows as nothing at all in system
memory — the process dies and releases its VRAM. If the host memory graph is
flat across a crash, the cause is not host memory.

---

## Backups

Brain state lives **only on the training host**, on one disk, with no
redundancy:

```
world_model.pt   symbolizer.pt   familiarity.pt   magnet.pt
knowledge_graph.json   options_state.json   skill_bank_*/   runlogs/breaks_by_type.json
```

Nothing automates copying these. Pull them to a second machine periodically
during long runs. Code always flows controller → host, so code is never at
risk; the brain is the irreplaceable part.

**On restore, match the directory layout first.** `break_memory_path` lives
under `runlogs/`. Restoring a backup whose paths differ silently starts the
break memory *empty* rather than erroring — and an agent with empty break
memory re-opens every mastered block tier at full reward.

*Correction, 2026-12-24.* "Nothing automates copying these" is out of date. The
lab's nightly encrypted backup (homelab-infra ADR-0010) copies `/workspace` on
the training host to `node1` and `node2` and keeps 7 daily, 4 weekly and 6
monthly copies. **Not covered:** the 5.5 TB drive, which holds the diaries
(GOV-039) and the archived stages. No SkyBot brain has been restored from these
backups as a test. The permanent brain gets its own 12-hour backups and restore
tests before it is born ([GOV-040](../governance/gov-040-ready-for-birth-plan.md)).

## Start at boot (WP-17, built, untested)

`scripts/systemd/skybot-supervisor.service.template` is a systemd unit that starts
`supervise_skybot.sh` at boot. **Nothing installs it**; to use it, on the host,
by hand: copy it to `/etc/systemd/system/skybot-supervisor.service`, replace
`@SKYBOT_USER@` and `@SKYBOT_ROOT@`, then `sudo systemctl daemon-reload` and
`sudo systemctl enable --now skybot-supervisor`. Rules built into it:

- A deliberate `touch runlogs/STOP` is never undone by a reboot (the unit refuses
  to start while STOP exists; the supervisor exits 0 on STOP and is not restarted).
  To re-open: `rm runlogs/STOP`, then `systemctl start skybot-supervisor` or a
  normal `host -> launch`.
- Exit 3 (another supervisor holds the lock) is not restarted.
- A shutdown stops the agent without a graceful STOP (no final checkpoint). Set
  `loop.checkpoint_wall_minutes` (default 0 = off) to bound the loss; each save
  writes the replay buffer, so choose 30 or more.
- Torch parity: CI pins torch 2.11.0 (CPU build) to match the host's
  2.11.0+cu128 `venv_mc` (read off the host 2026-10-18). When the host is
  upgraded, change `ci.yml` in the same change.

---

## Routine checks

| frequency | what |
|---|---|
| per run | `status`: restart count stable, `java clients` correct, bridge UP |
| daily | disk headroom; the replay buffer and logs grow |
| weekly | pull brain state to a second machine |
| after any config change | confirm it reached the host — `grep` the value in `/workspace/devai/configs/` |

That last one is worth the habit. A config change that never deployed is
indistinguishable from a config change that did not work.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-011](../assurance/ass-011-main-evaluation-readiness.md): Main evaluation readiness and run record
- [GOV-017](../governance/gov-017-cluster-and-aiops-proposal.md): Containerization, Kubernetes and AIOps proposal
- [OPS-003](ops-003-minerl-build.md): Building MineRL — the traps
- [OPS-008](ops-008-host-access.md): Host access: how to reach `main`, and what is never in this repository
- [OPS-010](ops-010-cluster-storage-and-recovery.md): Cluster storage, retention and recovery plan
- [OPS-012](ops-012-slurm-cluster.md): Slurm cluster for CPU harness waves
- [SEC-001](../security/sec-001-security-policy.md): Security policy and threat model
<!-- backlinks:end -->
