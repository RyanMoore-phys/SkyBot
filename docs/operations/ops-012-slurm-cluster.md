# Slurm cluster for CPU harness waves

> **Document control:** OPS-012 · Operations / runbook · **State:** Active for the three cluster nodes; `main` joins, uncapped, after the owner's steps in section 5 · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-21. **Owner's instructions (verbatim):** "if you need to schedule any more jobs, you can use slurm which is on the skybot node (ssh <login>@skybot; login in CLAUDE.local.md) which can use 12 threads and 24 gb of combined memory"; then "You can write into the shared NFS storage ... You can share the python environment through placing in the NFS ... I want you to use slurm for dividing these 40 jobs and any future jobs between main and this slurm cluster for increased speed. I want you to use all three machine." Owner decisions the same day: **add `main` to Slurm** (the owner installs it, section 5); **future CPU harness waves go to Slurm**, GPU and real-time Doom stages stay on `main`'s campaign. Then (verbatim): "I want main to not be capped. I don't want the gpu runs to be limited because we've had issues with campaigns and large runs with OOMing ... I want the grafana board to show main's jobs as well as the jobs of any other skybot, node1, node2 job through a button like in node exporter ... Make sure this is documented in the homelab-infra folder ... Add main to NFS export still, but for specific runs which need the ssd's fast speed, please don't limit the speeds through placing in the NFS if it actually does limit".

Host values (addresses) are never written here; they are in the untracked `CLAUDE.local.md` ([OPS-008](ops-008-host-access.md)).

## 1. What the cluster is

| Node | Other role (keep in mind) | Slurm size | Python |
|---|---|---|---|
| `skybot` | the Paper server's machine; Slurm controller; serves the NFS share | 4 CPUs, 6,000 MB | 3.14.4 |
| `node1` | the Actions runner and the monitor stack (Grafana) | 4 CPUs, 6,000 MB | 3.14.4 |
| `node2` | the GOV-027 node queue (cron; idle since 2026-11-11); the brain mirror is retired (2026-12-03, `scripts/brain_mirror/README.md`) | 4 CPUs, 6,000 MB; **an older CPU without AVX2 or FMA (SSE4.2 only): torch jobs run about 2.7 x slower than on the others, and 2 of 4 hazard jobs died at start-up with SIGILL (illegal instruction; not reproduced by a plain torch matmul). Keep torch waves off it (`--exclude=node2`) until that is understood** | 3.14.4 |
| `main` (after section 5) | the gateway (router, firewall, Tailscale) and the campaign's host, the GPU | uncapped: 12 CPUs, 15,000 MB with 2,048 MB held back for the gateway (`MemSpecLimit`), `gpu:rtx5050:1` | 3.10 (its own `venv_mc`) |

One partition, `compute`, `OverSubscribe=NO`, time limit 7 days (default 1 h: always ask for the maximum). `MaxMemPerNode=6000` today; removed when `main` joins (each 6 GB node is still bounded by its `RealMemory`). Submit from `skybot`. The cluster's configuration is Ansible in the owner's `homelab-infra` repository (roles `slurm`, `nfs_server`; decision ADR-0007 there).

**Shared storage.** `skybot` exports `/srv/openmc` over NFS, and every node mounts it at the same path. SkyBot uses only `/srv/openmc/skybot/`:

```
/srv/openmc/skybot/venv/                    Python 3.14 + torch 2.11 CPU (a copy of node2's ~/skybot_cpu/venv)
/srv/openmc/skybot/code/<name>_code/        immutable code trees: a campaign snapshot from main + one change's files
/srv/openmc/skybot/runs/<name>/             one folder per wave: slurm/ scripts and logs, wave/ results, progress/
```

Small-file writes over NFS are slow (the 1.2 GB environment copied at about 0.4 MB/s over the mount, and as slowly when relayed through the Mac). Write large trees on `skybot` itself, where `/srv/openmc` is a local disk, or stream them node to node with `srun -w <node> ... tar cf - | tar xf -` run on `skybot`. Jobs work in node-local scratch and copy only results to the share.

## 2. How a wave runs: `tools/slurm_wave.py`

One Slurm job per SEED GROUP: every job of the wave that shares a seed (the arms and the A/A twin at seed + 1000) runs inside one Slurm job, so every paired comparison is made on one machine. The nodes differ in CPU, and `main` in Python and torch build, and a CPU tour is deterministic per machine; a pair split across machines would carry a machine effect. Each job folder gets `host.json`; a report must refuse a seed whose arms ran on different machines (`tools/ta_grpo_report.py` does).

```
ssh <login>@skybot
C=/srv/openmc/skybot/code/<name>_code; R=/srv/openmc/skybot/runs/<name>
/srv/openmc/skybot/venv/bin/python $C/tools/slurm_wave.py plan   WAVE --code $C --root $R
/srv/openmc/skybot/venv/bin/python $C/tools/slurm_wave.py submit WAVE --code $C --root $R [--after <preflight job ids, colon-separated>]
/srv/openmc/skybot/venv/bin/python $C/tools/slurm_wave.py status --root $R
squeue; sacct -j <id>
```

Defaults: 4 CPUs and 5,800 MB per group (in the script's header too, so a hand resubmission keeps it), two jobs of the group at a time (2 threads each), and the partition's maximum time (`--time 7-00:00:00`; the default 1 hour would kill a group). A hazard job peaks at about 2.4 GB. **Nothing touches NFS during a run** (owner: the SSD's speed must not be limited): the group copies the code tree to node-local scratch, runs `portability_wave.py WAVE --only <its jobs> --par 2` there (`main` uses its own NVMe and its own venv), copies finished job folders to `$R/wave/<arm>/<job>/`, its progress file and host record to `$R/progress/`, and removes the scratch (kept on any failure). Contracts: `tests/campaign/_slurm_wave_smoke.py`.

**Before every wave: a pre-flight on EVERY node** (one job pinned per node with `-w`): the change's suites and a shortened real run of the new arms whose effect counters are read by the report's own rule; the wave's groups are submitted with `--after` on all of them, so a defect costs minutes. Never queue a wave without its pre-flight.

**Evidence rule.** Runs on the cluster are recorded like campaign runs (ASS-013) and scored by the same rules. Every paired comparison is within one machine. A result that depends on the machine (Python 3.14 against 3.10) is read with that in mind. The board shows Slurm jobs per machine (section 7).

## 3. Stopping and cleaning

`scancel <id>` (one group) or `scancel -n sw_<wave>_<seed>`; `scancel -u <login>` stops all of SkyBot's jobs. A cancelled group leaves its scratch on its node (`~/.skybot_slurm_scratch/`); delete it after reading. Results on the share are kept.

## 4. Which jobs go where (owner, 2026-11-21)

- **Slurm:** CPU harness waves (gym and minimal-world tours, portability and memory waves), offline reports and test suites, split by seed.
- **`main`'s campaign only:** anything that needs the GPU or real-time Doom, and the stages that write `main`'s board.
- With `main` in Slurm (section 5), Slurm divides CPU waves across all four machines, `main` uncapped (owner). **OOM risk, stated:** the campaign is not a Slurm job, so Slurm cannot see its memory; Slurm may fill `main` up to 13 GB while a large GPU stage runs, the pattern behind earlier OOM kills. Every Slurm job is cgroup-fenced to its own request (no swap), so a Slurm job can only kill itself; the campaign's processes are not fenced. Until campaign stages are submitted as Slurm jobs (then Slurm arbitrates GPU and memory), drain `main` before a large GPU or real-time stage: `scontrol update nodename=main state=drain reason="gpu stage"`; `state=resume` after.

**First use, 2026-11-22: the risk happened on day one.** Released, Slurm put TWO groups on `main` (8 of its 12 CPUs) beside the campaign's fast-learner wave (three jobs, 1.6 to 2.5 GB): `main` had 4.0 GB available with every job still growing toward about 2.4 GB, so the kernel's OOM killer would have struck within the hour, most likely a campaign job. One group was moved (`scontrol requeuehold`, `ExcNodeList=main`, release; it had run 55 s) and the waiting groups were kept off `main` (`ExcNodeList=main`): 6.2 GB available with one group. **Rule until campaign stages are Slurm jobs: while the campaign runs a wave on `main`, at most ONE SkyBot group on `main`; submit the rest with `--exclude=main` (or `scontrol update jobid=<id> ExcNodeList=main`).** Users can do this to their own jobs; draining the node needs the owner.

## 5. Adding `main` as a Slurm node (owner's steps; system changes, not made by the agent)

The authoritative, command-by-command runbook is in the owner's `homelab-infra` repository: `docs/runbooks/add-gateway-to-slurm.md`, with decision `docs/decisions/0007-gateway-joins-slurm.md` (`main` is the lab's gateway, so joining Slurm changes its security boundary: only the controller may reach its slurmd on 6818/tcp; jobs run with the owner's rights on the router). The private inventory already carries `main`'s values (12 CPUs, `RealMemory=15000`, `MemSpecLimit=2048`, `Gres=gpu:rtx5050:1`, no `MaxMemPerNode`), its export client line and its firewall rule; the role writes `slurm.conf` to all four machines and `gres.conf` to `main`. Steps: same Slurm release (25.11.2), `apt install slurmd munge nfs-common` on `main`, the munge key copied `skybot` to `main` (never via a laptop), an Ansible dry run then apply limited to `slurm_nodes:nfs_server`, the NFS mount on `main` with `nofail`, test jobs (`srun -w main --gres=gpu:1 nvidia-smi -L`), and the CI inventory secret refreshed. The batch script picks `main`'s own venv by hostname, and groups already waiting start on `main` as soon as it is idle.

## 6. Record of use

| Date | Wave | Code tree (manifest) | Groups | Notes |
|---|---|---|---|---|
| 2026-11-21 | `tagrpo` (RES-015 IMP-49, ASS-027 Amendment 5) | v1 `tagrpo_20261121_code` (`fe2651500ab5`), never ran a group | 10 groups submitted twice, cancelled before any started | first submission had no time request (1 h default); the pre-flight then failed on a path of mine and found the parent lacked the `pain_total` fix. ASS-013 section 40 |
| 2026-11-22 | `tagrpo` | v2 `tagrpo_20261121_code_v2` (`364b119bb192`): v1 + `lf_20261119_code`'s `life_value.py` and `lifelong_fixes_report.py` (the `pain_total` fix) + the local-copy `slurm_wave.py` | 10 (jobs 43-52) behind pre-flights 40-42 | ASS-013 section 40 |

## 7. The board: jobs per machine (owner, 2026-11-21)

SkyBot Tests has a **System** menu (`main`, `skybot`, `node1`, `node2`, like node exporter's host menu) and a section under the controls: the machine's Slurm state, CPUs in use, free memory, running jobs, the Slurm wait list, and "Jobs on <system>": every Slurm job that ran there, permanently, and on `main` also the campaign's tasks. Data path: node1's crontab every 2 minutes runs `tools/slurm_board_collect.py` (`squeue -t all`, `sinfo -N`, times to UTC; node1 has the Slurm client and `skybot` has no cron) and `scripts/slurm_board_push.sh` (into `skybot-ingest`, merged by `tools/slurm_board_merge.py` into `/data/campaign_history.db`: `slurm_jobs` never deleted, `slurm_nodes`, `slurm_meta`). The scripts run from `/srv/openmc/skybot/tools/`. Contracts: `tests/campaign/_slurm_board_smoke.py` (A to C), and `_campaign_board_smoke.py` runs every panel. Deployed 2026-11-22 with `campaign_board_deploy.sh` (previous dashboard kept as `skybot_tests.json.bak_system_20261122` on `main`). The homelab-side description: `homelab-infra/docs/runbooks/slurm-dashboard.md`.

**Paused jobs and the calendar (2026-12-24).** While gaming mode had three jobs suspended, the collector stored Slurm's end for them, which is start plus time limit, and that end stayed after they resumed: five jobs claimed to end up to a week ahead. A job that has not ended now has no end, the merge repairs those already stored, and "Slurm jobs running here" also counts paused ones. The calendar now draws these jobs for the machine in the System menu (5 minutes or longer; a job's end is when it was last seen running). Tests: `tests/campaign/_slurm_board_smoke.py` D and E. Installed the same day (owner: "Yes, apply"): the two scripts on the shared storage and the dashboard through `campaign_board_deploy.sh`; the five wrong ends were repaired at the next updates, all 1,395 stored jobs kept, and Grafana loaded the dashboard without errors.

## 8. Campaign waves on the cluster (owner, 2026-11-23; revision 41)

Owner: "yes, build it and queue it after the seeds. Care not to schedule certain tasks to node2, just specific nontorch ones, if node2 cannot handle it". From revision 41 a campaign wave stage runs `tools/slurm_wave.py campaign` on `main` (ASS-013 section 41): the driver keeps its order, board and retire register, and the stage's tours run on the cluster, one Slurm job per seed group, node2 excluded (`--exclude` default `node2`; pass `--exclude ""` only for work without torch). Each group runs its node's pre-flight first (once per node and wave); a failed group is retried once, whole, on another node. Slurm commands and authoritative reads go through `skybot` over ssh (`main` has no Slurm client, and its NFS client can miss a file another node just wrote for up to a minute). Run folder: `/srv/openmc/skybot/runs/campaign/<stage id>/` (`dispatch.json`, `slurm/`, `progress/`, `preflight/`, `wave/`); the stage's own folder on `main` gets the results and `slurm_hosts.json`.

- **Status of a running wave stage:** `slurm_wave.py status --root /srv/openmc/skybot/runs/campaign/<stage id>` on `skybot`, or the stage's `progress.txt`.
- **Stopping:** `campaign_ctl.sh stop` (the driver's halt sends SIGTERM; the dispatcher cancels its Slurm jobs and records them `cancelled`; a start resumes and re-runs them without using their retry). Never `scancel` a campaign group by hand while its stage runs: the dispatcher would read it as a failure and retry it.
- **Memory on `main`:** during a wave stage the campaign runs nothing else on `main`, so Slurm owns its memory (up to two groups). Ad hoc Slurm work beside a running campaign stage that is NOT a wave (a dry run, a test stage) still follows section 4's one-group rule.
- **Not yet built:** GPU and real-time Doom stages as Slurm jobs (none is queued); stage-level parallelism (two independent stages at once).

## 9. Related records

[OPS-008](ops-008-host-access.md), [OPS-005](ops-005-operations.md), [ASS-013](../assurance/ass-013-unattended-test-campaign.md), [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md), [GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [ASS-027](../assurance/ass-027-learning-ladder-protocol.md).

## 10. Gaming mode pauses jobs on main (2026-12-01)

The homelab's gaming mode (homelab-infra ADR-0012) lends `main`'s GPU to a games container. When the owner presses
Start it:
- refuses while a campaign stage runs on `main` or a campaign job (`sw_*`) is on it, because the dispatcher cancels jobs
  it finds suspended or requeued;
- drains `main` (reason `gaming mode`) and suspends its running jobs (`scontrol suspend`); `gpubench` is requeued,
  because a pause would falsify its timing; while too little memory is free, the most recently started suspended job is
  requeued too (and released: a job requeued while suspended is otherwise held);
- resumes them and undrains `main` (only if it drained it) when play ends, retrying every minute, with a phone alert if
  jobs stay suspended.

A resumed job can have one episode cut short: the training loop's 120 s step timeout fires when a frozen process wakes.
The switch counts `step hung/failed` lines in the job's open `run.log` before and after, and marks the job affected or
clean. Job states while gaming: SUSPENDED, or PENDING (BeginTime) for a requeued one, which restarts by itself about
two minutes after release. Records on `main`: `sudo homelab-gaming status`, `/var/log/homelab-gaming.log`.

## 11. Reference-test waves from a committed request: the `reftest` workflow (2026-12-07)

**Owner (verbatim):** "Is it a possibility to keep these runs as workflows (without anything exposed in the logs)?", then
"ok, build the run workflow meanwhile".

**Why.** Until now each wave was a hand-written queue script copied to the share (for example
`tools/reftest/m1fx_queue.sh`), so a result was tied to its code only through notes. With the workflow, a wave is a JSON
**request** committed under `tools/reftest/requests/`. The run that submits it records the commit and the Actions run in
`/srv/openmc/skybot/runs/<name>_dispatch/receipt.json`, and with `"snapshot": true` it builds the code tree from that same
commit (`git archive`; `SNAPSHOT_NOTE` names the commit; an existing tree is never overwritten).

**Use.** Actions → `reftest` → Run workflow, choose the branch, then:
- `plan`: validate the request and show what would run (GitHub's machine only; nothing on the cluster);
- `submit`: build the tree if asked, then queue the jobs. A request runs ONCE: its dispatch folder must not exist, so a
  re-run is a new request name;
- `status`: the request's job ids, what is still queued or running, and which outputs exist;
- `collect`: the readers' JSON results.

**Request format** (`tools/reftest/dispatch.py` docstring). Waves are `tools/reftest/*.sbatch` scripts and readers are
`tools/reftest/*.py` tools, both taken from the tree, with `--array`, `--mem`, `KEY=value` exports and dependencies on
earlier jobs (`afterok`/`afterany`) or on already-queued Slurm jobs. Every job gets `--exclude=node1,node2,skybot`
(section 4, CLAUDE.md section 3). The first request, `wf_first_posctl`, builds a tree from the dispatched commit and runs
its positive control (R-1) at 32,768 decisions.

**Safety on a public repository** (contracts `tests/ops/_reftest_dispatch_smoke.py` A-F, each with falsifiers):
- `workflow_dispatch` is the only trigger, and both jobs run only for the repository owner, so no pull request or fork
  reaches the self-hosted runner;
- the request NAME is the only free input. It is matched against a pattern and passed through the environment, never
  pasted into a script. Every value from the request that reaches a shell (tree, exports, arrays, reader arguments, job
  names) is matched against a character allowlist; injection attempts are refused (contract B);
- the runner's host settings are masked, and every line from the cluster passes through `tools/reftest/log_scrub.py`.
  It removes addresses, e-mails, home folders, tailnet names and the runner's host values, and keeps version strings
  and job numbers (contract D);
- only GitHub-owned actions are used (repository policy).

**Before first use:** the workflow file must be on the default branch (GitHub lists a `workflow_dispatch` workflow only
from there), so it becomes usable when the `Adjustments` pull request is merged. Hand-written queue scripts stay valid;
waves already queued (jobs 578-594) are unaffected.

## 12. Python environments on `main` (2026-12-07)

**Owner (verbatim):** "Can you possibly update the python to the latest if nothing breaks?"

| Environment | Python | Key versions | Used by |
|---|---|---|---|
| `/workspace/devai/venv_mc` | 3.10.22 | torch 2.11.0+cu128, numpy 2.2.6, ViZDoom 1.3.1, Pillow 12.3.0, MineRL | every wave and tree today (the `*.sbatch` scripts name it), MineRL |
| `/workspace/devai/venv_py315` | 3.15.2 (deadsnakes package `python3.15`) | torch 2.15.0 (CUDA 13.2), numpy 2.5.5, ViZDoom 1.3.3, MuJoCo 4.1.0, Pillow 13.0.0, Crafter, MiniGrid | the learning check only (job 595), until the switch |
| `/srv/openmc/skybot/venv` (shared) | 3.14 | torch 2.11.0 CPU | cluster CPU nodes |

- **Built beside, not over.** `venv_py315` was built next to `venv_mc`, which is untouched, so waves already queued
  read nothing new. Its exact package list is `requirements-py315.lock.txt`; the build script is
  `/workspace/devai/build_venv_py315.sh` on `main`.
- **Checks passed** (ASS-013 section 9): all 138 unit and contract suites give the same outcomes under 3.10 and 3.15.
  The ViZDoom, benchmark-env and MuJoCo suites pass under 3.15 once the game files and `MUJOCO_GL=egl` are in place.
  The GPU runs torch 2.15.
- **Still to pass:** the positive control under 3.15 (job 595: `rw/posctl_py315.sbatch`, a copy of `rw/posctl.sbatch`
  that differs only in its Python and its output folder, `runs/posctl_py315_fx_20261207b_code_s1`). Bar: `pass` true,
  as under 3.10 (+76.7). A new torch and CUDA do not reproduce a run bit for bit, so the comparison is the bar, not
  equality.
- **The switch, after 595 passes and jobs 578-594 end:** new trees and waves use `venv_py315`; then CI and the Mac
  venv move to 3.15, and the Python 3.10 markers in `requirements.txt` are removed. Pillow 13 then closes the
  Dependabot alerts (SEC-001). `venv_mc` stays for MineRL and for re-reading old trees.
- **Job 595, read (2026-12-08): FAILS the bar. No switch.** Under 3.15 the positive control ends at **-54.6** in its
  last tenth (bar: above -50; the same tree under 3.10 ended at +76.7, job 578). Mean return by tenth: 3.15 -143, -133,
  -117, -114, -86, -83, -48, -45, -75, -54 (1,876 episodes); 3.10 -134, -91, +33, +55, +73, +73, +73, +76, +76, +77
  (4,655 episodes). It improves, but about 4 times more slowly, and never holds. Peak memory 5.40 GB, 1 h 10 min on
  `main`. Gaming mode was off; no `step hung` lines.
  Not established: whether 3.15 causes this. It is one seed, the GPU harness does not repeat per seed (ASS-040
  section 5), and the reference PPO's own seeds spread from -132 to +48 at this budget (RES-019 8.3). Python, torch
  (2.11 to 2.15), CUDA (12.8 to 13.2) and numpy all changed at once.
  Under the owner's rule "if nothing breaks", the hosts, CI and the Mac stay on 3.10 and `venv_mc`. The requirements
  files keep their 3.10 markers. The next check is the owner's call: matched seeds under both environments after jobs
  578-594 end, or leave 3.10 in place. `venv_py315` stays on disk, unused.
- **Matched Python check** (registered 2026-12-08 before any run; owner: "ok, run the matched python seeds after it").
  - **Question:** does 595's failure come from the Python 3.15 environment, or from chance in one seed?
  - **Runs:** the same positive control on the same tree (`fx_20261207b_code`, 32,768 decisions, `SEGS=128`) for seeds
    **2, 3 and 4** under each environment. Under 3.10 it is `rw/posctl.sbatch` (`venv_mc`); under 3.15 it is
    `rw/posctl_py315.sbatch`. The two scripts differ only in the Python and the output folder.
  - **Scheduling:** queued after the memory test's last job (594, `afterany`). Each seed's two runs share `main`
    (`--mem=6000`, so 2 at a time; peaks 5.0 and 5.4 GB).
  - **Seed 1 counts as well:** +76.7 under 3.10 (job 578), -54.6 under 3.15 (job 595). That makes 4 seeds per
    environment. GPU runs do not repeat per seed (ASS-040 section 5), so a "matched" seed is a fresh draw under the
    same settings, not an exact pair.
  - **Bar per run:** as before, last tenth above -50 (`posctl.json` `pass`).
  - **Reading** (fixed now):
    - **Informative** only if 3.10 passes in at least 3 of its 4 seeds. Otherwise the bar does not separate at this
      budget, and the owner decides.
    - **3.15 does not break learning** if it passes in at least 3 of 4. The switch planned above may then go ahead
      (owner's call).
    - **3.15 is slower:** if it passes in 2 or fewer while 3.10 passes in 3 or more. The hosts stay on 3.10.
  - **Descriptive:** per seed, the last tenth and the first tenth above -50. Also the mean last tenth under each
    Python.
  - This is a go/no-go check for a tool change. It is not a claim under ASS-007, so there is no A/A floor.
  - **Queued 2026-12-08:** 3.10 jobs 597, 599, 601 and 3.15 jobs 598, 600, 602 (seeds 2, 3, 4), all `afterany:594`.
  - **Requeued the same day:** the memory chain was requeued (ASS-043 7.1), and its last job is now 610. Cancelling 594
    released 597 and 598 early, so they were cancelled after seconds. Seed 2 is now 611 (3.10) and 612 (3.15). Every
    job now waits on `afterany:610`. The job
    list is in `runs/pymatch_dispatch/jobs.txt`.
  - **Interrupted 2026-12-09:** `main` was switched off during seed 4 (601, 602). Slurm requeued it and seed 2 (611,
    612); both scripts begin with `rm -rf $out`, so every reading below comes from one whole run (ASS-013 section 9).
- **Matched Python check, read** (2026-12-10; `runs/posctl_*fx_20261207b_code_s{1..4}/posctl.json`):

  | Seed | 3.10 last tenth | 3.15 last tenth | 3.10 first tenth above -50 | 3.15 first tenth above -50 |
  |---|---|---|---|---|
  | 1 | +76.72 pass | -54.63 FAIL | 3rd | 7th (falls back below) |
  | 2 | +78.57 pass | +78.04 pass | 2nd | 2nd |
  | 3 | +77.64 pass | +78.98 pass | 2nd | 2nd |
  | 4 | +78.08 pass | +78.32 pass | 2nd | 2nd |

  - **Informative:** 3.10 passes 4 of 4. **3.15 passes 3 of 4, so by the registered rule 3.15 does not break
    learning.** The switch may go ahead; that is the owner's call.
  - Mean last tenth: 3.10 +77.75; 3.15 +45.18 (seed 1 included), +78.45 over seeds 2-4.
  - Seeds 2-4 under 3.15 are indistinguishable from 3.10. Seed 1 (job 595) stays the only slow run in 8; its cause is
    not established (a bad draw is consistent with the rest, not proven).
  - First tenths above -50 are counted over episodes in time order, as `posctl_check.py` makes its tenths.
  - Peak memory: 3.15 runs peak 4.87-5.50 GB against 3.10's 5.00-5.02 GB. A 3.15 wave keeps `--mem=6000`, 2 at a time.
- **PINNED TO 3.15** (2026-12-10; owner: "I want you to pin skybot and the lab to 3.15 python"):
  - **Lab:** every active job script uses `/workspace/devai/venv_py315` (repo `tools/reftest/*.sbatch`, `tools/devworld/
    d0_watch.sbatch`, the queue scripts, `tools/reftest/dispatch.py`; on NFS `rw/` and `ladder/ladder.sbatch`, each with a
    backup `*.py310_20261210`). `rw/cue_wave.sbatch` on NFS is an OLDER copy without the forced walk; the current script
    is `rw/cue_wave_arch.sbatch` (= the repo's `cue_wave.sbatch`).
  - **Stay on 3.10 (`venv_mc`):** MineRL and the live Minecraft launchers, `tools/reftest/sb3_maze.sbatch`,
    `sb3_array.sbatch`, `sky_basic.sbatch` (SB3 is not installed for 3.15; `ppo_ref.py` replaced it), and old trees when
    re-read. The shared CPU venv (`/srv/openmc/skybot/venv`, 3.14) is unchanged: reference waves do not use CPU nodes.
  - **CI** (`ci.yml`, `cluster.yml`): Python 3.15, torch 2.15.0 CPU and the versions of `venv_py315`. **Mac:** a new venv
    from `requirements-py315.lock.txt` minus the Linux-only CUDA packages (`nvidia-*`, `triton`).
  - **Checks:** the forced-walk maze dry run under 3.15 (job 634, `py315dryb_*`): complete, no errors, peak 3.9 GB, visible
    +0.77 at 1,024 decisions. Unit and contract tiers on the Mac: ASS-013 section 9 (2026-12-10), including the
    `opensimplex` shadowing defect this switch found and fixed (`tests/__init__.py`).

## 13. Python 3.15 on the CPU nodes, and what may run there (owner, 2026-12-15)

Owner (verbatim): "Why are we still not using the nodes for additional jobs even though they might be slower. Can't we
place less important jobs on them if they are quick tests", then "yes, set up the 3.15 environment on the nodes".

- **Installed:** Python 3.15.3 on `skybot` and `node1` from the deadsnakes PPA (the source `main`'s 3.15.2 came from;
  `python3.15`, `python3.15-venv`, `python3.15-dev`). Not on `node2` (its CPU lacks AVX2/FMA; torch jobs stay off it).
- **Shared venv `/srv/openmc/skybot/venv_py315`** (2.1 GB, built on `skybot`): `main`'s lock
  (`requirements-py315.lock.txt`) minus its 17 GPU-only packages (`nvidia-*`, `cuda-toolkit`, `triton`), with torch
  2.15.0 from the CPU index. Same numpy 2.5.5, gymnasium 1.4.0, minigrid 3.3.0, mujoco 4.1.0, vizdoom as `main`.
  Job scripts select it with `if [ -x /workspace/devai/venv_py315/bin/python ]; then ...; else
  PY=/srv/openmc/skybot/venv_py315/bin/python; fi` (`main` keeps its own CUDA venv). The old shared venv
  (`/srv/openmc/skybot/venv`, Python 3.14) stays for old trees.
- **Checks:** imports on `skybot` at build; four SkyBot suites on `node1` queued as job 730 (log
  `/srv/openmc/skybot/runs/venv315_nodes/node1.out`; it runs once `node1` is free).
- **Speed, measured:** the MiniGrid reference (CPU-only, 20,480 steps): `main` 51 s, `skybot` 147 s, `node1` 191 s.
  SkyBot's GPU runs are about 6-9x slower on a CPU node (section 2).
- **What goes where (owner's rule):**
  - CPU nodes (`skybot`, `node1`): CPU-only reference runs (`ppo_ref.py`), quick "does it work / is it the same" checks,
    suites and dry runs, readers, data generation. Pass `--nodelist`/`--exclude=node2` to override a script's
    `--exclude`. Each seed's paired runs stay on one machine.
  - `main`: SkyBot learning runs (GPU) and anything whose result is compared with other GPU runs.
  - Never mix CPU and GPU machines inside one comparison (section 2).

## 14. `main` is larger, and its graphics memory is shared out by count (2026-12-24)

Supersedes `main`'s row in section 1. New processor (32 threads), memory (38,996 MB) and cooler. Slurm: `CPUs=32`, `RealMemory=38000`, `MemSpecLimit=2048`, `Gres=gpu:rtx5050:1,vram:7600`.

- **Every job that uses the card asks for its memory:** `#SBATCH --gres=vram:N`, N in MB, the measured peak plus a margin (GOV-037 5.7.1). Slurm holds back the job that does not fit. It does not stop one that uses more than it asked
  for, and does not see one that did not ask. A script's own wait for free memory stays as the second guard.
- A waiting job is given its share with `scontrol update jobid=J gres=vram:N`.
- **Order:** jobs released together all get the same priority and start by job number. To choose the order: `sudo scontrol update jobid=J priority=P`.
- After an unplanned power-off `main` shows `down` ("unexpectedly rebooted"): `sudo scontrol update nodename=main state=resume`.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md): Cold audit of the default path, and the reference test
- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [GOV-033](../governance/gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
<!-- backlinks:end -->
