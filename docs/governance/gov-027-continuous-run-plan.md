# One long continuous run with evaluation-only checkpoints: plan and record

> **Document control:** [GOV-027](../README.md#governance) · Governance / plan and execution record · **State:** built 2026-11-09; staged on `main` as revision 22 ([ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 32); dry run queued after the MEM-1 live A/B, the 7-day run after the replay A/B; no result yet; no default changed · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-09. **Owner instructions:**
- "So you've been causing lots of errors too no? Is there any skills we can add to the repo to reduce the output of bad changes? Also please pursue option 1, one long continuous run with lots of checkpoints set up (never rewards to literally check things as they are happening. Is there a week + worth of tests we could potentially schedule all during this continuous run. I'm trying to optimize the gpu time and while making our testing more efficient"
- Asked, the owner chose: the **pre-registered promotion rule**; a **daily held-out probe**; **node2** for CPU tests.
- "ssh into main, then ssh into node 1, skybot, or node 2." (the nodes are reached through `main`)

**Why.** The campaign spends one GPU on one A/B at a time, about one decisive live result a day, and no result so far has moved behaviour (0 exits; income about that of a random policy). The fastest route to real progression data is one brain that trains for a week, measured as it goes, with tests run only when the run exposes a specific problem. Related: [GOV-025](gov-025-human-like-long-term-memory-plan.md) (the switches the rule can turn on), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) (checkpoints are evaluation only).

## 1. The run

| Part | What it is |
|---|---|
| Training | One brain, 8 streams, the SOURCE Doom maps (MAP29 to MAP32 held out), `tools/eval_run.sh` phases of the SAME root: `source` on day 1, `cont_dNN` after it (new: a continuation phase) |
| Length | 7 days (`cont_20261109_run`, about 173 h with probes). The length is the experiment's design, not a time limit; a later stage extends it from `snapshots/final` |
| Settings | `configs/universal.yaml` plus ONLY the switches the pre-registered rule turns on from the two live A/B reports (`tools/promote_rule.py`, section 2) |
| Daily snapshot | the weights (replay excluded) in `snapshots/day_NN`, pushed to node2 (target in the untracked `observer/node2_push.txt` on `main`) |
| Daily probe | a COPY of the whole brain (weights and replay) plays the HELD-OUT maps for 30 minutes in its own root, then is deleted. The main brain never sees its data. It measures how fast the brain, at that age, learns a place it has never seen: the end goal ("learns in any environment"). Cost: about 40 min of GPU a day (2.8 %) |
| Report | `tools/continuous_report.py` rewrites `progression.{md,json}` after every day |
| Safety | restart-safe state file; a crashed day is retried once as a continuation, then the run stops and says so; a failed probe is recorded and the run goes on; the campaign's pause stops the trainer cleanly |

## 2. The pre-registered promotion rule (written 2026-11-09, before either report exists)

A switch is ON for the run if its arm makes a claim (for the tail guard: its instrument passes) AND its cost check passes; otherwise OFF. A missing or unreadable report turns its switches OFF, never on.

| Switch | On when |
|---|---|
| MEM-1 + MEM-1b (`new_data_share` 0.5 / 8192 and `cross_episode_windows`) | P-ML-5 claims AND the pair's cost passes |
| MEM-1 alone | otherwise, P-ML-1 claims AND MEM-1's cost passes |
| seam margin 256 | P-SM-1 claims AND P-SM-3 (cost) AND P-SM-4 (safety) pass |
| tail guard | P-TG-2 (Amendment 2) AND P-TG-3 pass; otherwise `false`, which only MEASURES splices |

## 3. The checkpoints: evaluation-only, never rewards

Each is a flag with the first day it was seen (`tools/continuous_report.py`). Nothing here reaches the reward, the policy or the world model.

| Id | Checkpoint |
|---|---|
| C1 | first exit (any stream finishes a map) |
| C2 | lives last longer: the day's median life at least 1.5 x day 1's |
| C3 | the agent hits: player hits per hour at least 2 x day 1's (hits, not kills: RES-015 PF-18) |
| C4 | lives build: the share of late lives reaching a new place at least 2 x day 1's |
| C5 | nearer the exit: the best walking distance to the exit at least 5 cells below day 1's |
| C6 | the model tracks: the world model's error on the newest experience at most 0.5 x day 1's |
| C7 | learns new maps: a probe's held-out error falls at least 2 x within its 30 minutes |
| C8 | learns them faster: a probe's late error at most 0.5 x the first probe's |
| C9 | curiosity speaks: learning progress at least 10 % of income |
| I1 | integrity: no crash; the measured splice share at most 0.1 % |

Every day also records exits, deaths, hits and damage per hour, life length, new places, the exit walk, the world model's fresh error, income shares, the learning-progress gate's pass rate, the splice share and acting time. One run, no seeds, no claim (ASS-007 Amendment 9 needs five): this is the progression record, and a reason to test something specific when it stalls.

## 4. The week of CPU tests beside the run (node2)

node2 (4 cores, 7 GB, no GPU, idle) has a Python 3.14 venv at `~/skybot_cpu/venv` (CPU PyTorch 2.15, NumPy, SciPy, Gymnasium; bootstrapped from PyPI only, no system packages; ready 2026-11-09). `main` pushes each day's weights to `~/skybot_cpu/snapshots/`. Nothing on node2 can touch the GPU run.

| Block | Test | Status |
|---|---|---|
| A | Replicate the MEM-1 and MEM-1b harness waves at new seeds 6 to 15 (40 jobs, about 12 h at 2 at a time), so their claims rest on 15 seeds | needs a `--seeds` option in `tools/portability_wave.py` (small; not built) |
| B | The learning-progress gate: offline sweep of candidate tests ([GOV-024](gov-024-lifelong-learning-gaps-plan.md) section 7.10) against the nulls and the random walk | runs today (`tools/lp_gate_power.py`); the design choice stays the owner's |
| C | Daily snapshot battery: world-model calibration and plasticity of each day's brain on held-out frames | needs a loader that builds the world model from a snapshot (not built; `tools/wm_calibration.py` trains a fresh model) |
| D | Gym transfer probe from each day's world model (how fast a week-old brain learns a new gym game) | needs the same loader plus a harness entry (not built) |

Blocks A and B fill about two days; C and D are the rest of the week and need one new tool. Each is its own change through the `change-preflight` skill, staged on node2 behind its own pre-flight. **Nothing is queued on node2 yet**; the owner decides which blocks to build first.

## 5. Fewer bad changes (the owner's first question)

The defects of 2026-11-08 (ASS-013 sections 26 to 31): foreign lines shipped (a crash), a config hunk that ran on (duplicate keys), an empty script shipped, MEM-1's quota rounding to zero at the live batch shape, a splice counter that over-counted, two checks that read pruned files or a line the trainer never prints, and thresholds stricter than the instrument. Answer:
- **`tools/stage_lint.py`** (suite `tests/campaign/_stage_lint_smoke.py`, each contract a replay of a real defect): lints a ship folder against the parent for empty files, junk, syntax, duplicate YAML keys, foreign markers in added lines, per-file line budgets and `WorldModel` keywords. It passed revision 22's ship folder (10 files, 0 errors).
- **The `change-preflight` skill** (`.claude/skills/change-preflight/`): ship from the parent, lint, test at the LIVE shape (one window per stream, a full ring, a stale cache), every switch an effect counter and every check asks for the effect on a pruned layout, thresholds from the instrument's precision, falsifiers, dry runs ahead of long stages, an independent read of learning changes, the failure recorded before the fix. `stage-campaign-revision` now runs it first.

## 6. Record

- **2026-11-09.** Built: the `cont_*` phase of `tools/eval_run.sh`; `tools/continuous_run.py`, `tools/continuous_report.py`, `tools/promote_rule.py`, `tools/continuous_program.py`; suite `tests/campaign/_continuous_run_smoke.py` (A to F: the daily loop and probe isolation, restart, the crash rule, the checkpoints, the promotion rule's cases, the runner change); `tools/stage_lint.py` and its suite; the skill. All pass locally and in a copy on `main`. Staged and activated as revision 22.
- **Defects of mine on the way, each caught before staging:** a hook refused one of three edits to `eval_run.sh` and the other two applied, which would have left `RUNPHASE` undefined under `set -u` (fixed at once; lesson: one edit at a time to a file a hook may refuse); my first node2 bootstrap saved pip's wheel under a non-standard name and pip refused it (fixed); my crash-rule test keyed failures on the exact phase name (the test's defect, fixed); the lint flagged its own files, which name the markers on purpose (an explicit per-file `--allow` added, with a contract).

## 7. The node2 blocks: built and queued (owner, 2026-11-09: "Build all four node2 blocks and queue them. How's it going otherwise?")

### 7.1 What was built (2026-11-09, before any result)

| Block | Tool | What it does on node2 |
|---|---|---|
| A | `--seeds` in `tools/portability_wave.py` (default unchanged) | the MEM-1 (`newshare`) and MEM-1b (`xep`) harness jobs at seeds 6 to 15, one queue item per job, from copies of the SAME trees that ran seeds 1 to 5 on `main` (`mem_20261107b_code`, `mem_20261108_code`) plus only this hunk; reports on seeds 6 to 15 alone (a replication) and pooled with `main`'s 1 to 5 (`tools/node2_program.py pool`) |
| B | `tools/lp_gate_sweep.py` | candidate significance tests for the learning-progress gate (the live gate, IMP-21's detrend, a recent-half noise test at three levels, a log-slope test, Mann-Kendall) on the same synthetic histories, by history length; stationary nulls up to rho 0.95, random walks flat, drifting down and up, a finished curve, learning at tau 1 to 30. Offline only; the choice stays the owner's (GOV-024 7.10) |
| C | `tools/frame_set.py`, `tools/snapshot_battery.py` | every daily snapshot's world model, loaded strictly from its own architecture record, scored on two FIXED Doom frame sets (training maps and held-out maps, cut once from one live arm's saved replay; the continuous brain never saw them): its loss terms with and without body senses, calibration C1 to C6 and z-info (`tools/wm_calibration.py`) with open-loop error over "nothing changes", plasticity readings, and how far the weights moved since day 1 and since the day before |
| D | `tools/snapshot_transfer.py` | one portability-harness leg on CartPole and on FrozenLake from pixels, at the Doom brain's size and image size (128 px), with every world-model tensor of the day's snapshot copied in (all 111 matched on a live Doom brain), against the same leg from a fresh brain |
| queue | `tools/node_queue.py`, `tools/snapshot_watch.py`, `tools/node2_program.py` | a restart-safe queue run by cron on node2; the watcher scores each day as it arrives, ahead of the next A job |

Suite: `tests/campaign/_node2_blocks_smoke.py` (A to G). node2's venv was aligned with `main`'s versions (torch 2.11.0 CPU, gymnasium 1.3.0, pygame-ce 2.5.8); Python (3.14 against 3.10) and NumPy (2.5 against 2.2) still differ, so node2's numbers are read as a replication on another machine, paired within each seed, and are not development evidence for a promotion on their own.

### 7.2 An independent review before activation, and its findings (recorded before the fixes)

A cold code review of the new tools (a reviewer given the code, not my conclusions) found no defect in the window rule or in the units of the open-loop baseline, and these defects of mine:
- **HIGH, latches and false finals:** (1) the watcher reported "complete" as soon as day 7 existed, so a part failing on the last day, or an earlier part with one attempt left, was never retried; (2) a frame-set job that ran before its replay copy existed failed twice and the battery then skipped block C for every day, silently; (3) a battery whose calibration or plasticity raised still wrote a FINAL file (the error inside), never retried; (4) a re-pushed day kept its old results, and the "settled for 10 minutes" rule read file mtimes that rsync copies from the source, so it protected nothing; (5) the transfer probe accepted a partial tensor match (it refused only at zero), so a resized brain would have been read as "the snapshot" while mostly fresh.
- **MEDIUM:** (6) a launch error in the queue (missing directory) would crash every cron round on the same item; (7) a runner that died while its child lived could start the item a second time; (8) failures were retried at once and never reset, so two OOM kills or two watcher crashes would end that work for the week; (9) a frame set from a float replay would have been cast to black; (10) the sweep kept nothing until its end (a restart cost hours), and two candidates estimate the lag-1 correlation without the small-sample correction the live gate uses.
- **LOW:** weight distances skip tensors that change shape (a growth), unflagged; the fresh reference uses day 1's size; 4 threads on a 2-core node.

### 7.3 The fixes (2026-11-09), each with a falsifier in `tests/campaign/_node2_blocks_smoke.py`

- The watcher completes only when every day up to day 7 is in AND every part of every day is final or has used all its attempts; a frame set not there yet leaves its parts pending and is scored for earlier days when it arrives; the frame-set items wait (`--wait`, rc 3) for their copy instead of failing; a day is read once its three files have kept the same size and time for 10 minutes of the WATCHER's clock, and a re-pushed day's results are set aside and scored again; the fresh gym reference is keyed by the brain's size.
- The battery writes a final result only when every measure ran (otherwise `.error.json` and exit 1, retried); weight distances report the tensors they skipped.
- The transfer probe refuses (exit 2) unless the snapshot's world model loads whole (all parameters by default).
- The queue counts a launch error as an attempt, backs off 30 minutes before a retry (3 attempts for a job; a watch's count resets whenever it reports "not yet"), and never starts an item that is still running under a live pid; recovery runs every round.
- Frame sets rescale a float replay; the sweep is resumable cell by cell and gives every lag-1 estimate the live gate's small-sample correction (the recent-half test also loses degrees of freedom to its autocorrelation, as the slope test did).
- Node2 runs 2 threads (it has 2 cores). The held-out frame set is cut from the newest 6,000 rows of each stream (the copy holds 10,000; a 30-minute phase writes about 9,000).
- **Two more defects of mine, caught by the new contracts before anything ran:** the watcher crashed when a part failed before making its own directory (it could not write the attempt count), and it opened the attempt-count file for writing before reading it, which emptied it, so the count never passed 1 and a failing part would have been retried forever (a 1.5-hour gym leg every round).

### 7.4 Predictions, written 2026-11-09 before any node2 result

Scored as written when the results exist; a miss is recorded, not explained away.
- **P-N2-A1 (MEM-1 on CliffWalking replicates):** at seeds 6 to 15 alone, the 50 % share (`toured_nds50_w256`) against `toured_full` meets the owner's rule (at least 80 % of seeds beyond the calibrated floor, positive mean; `power_plan.kofn_verdict`) as scored by `tools/newshare_report.py`; pooled over 15 seeds, also.
- **P-N2-A2 (MEM-1 does not help FrozenLake):** no claim on FrozenLake at seeds 6 to 15 (the window rule, GOV-025 section 12).
- **P-N2-A3 (MEM-1b on FrozenLake replicates):** `toured_xep` and the pair against `toured_full` claim on FrozenLake at seeds 6 to 15 and pooled (`tools/xep_report.py`).
- **P-N2-A4:** MEM-1b alone makes no claim of IMPROVEMENT on CliffWalking (at seeds 1 to 5 it was about 15 % worse alone).
- **P-N2-B1:** the live gate pays fast learning (tau 1 and 2) at under 1 % at every history length (GOV-024 7.10 replicated at 20,000 histories a cell). **P-N2-B2:** every recent-half candidate pays tau 2 at 80 % or more from 12 visits, and its worst stationary null is ABOVE the live gate's (the trade-off is real at full precision). No prediction about which candidate the owner should choose.
- **P-N2-C1 (descriptive):** the world model's error on the training-map frames falls from day 1 to day 7; on the held-out-map frames it falls less (a smaller ratio of day 7 to day 1). **P-N2-C2:** z-info on both frame sets stays above 1 nat every day (no collapse). No direction is predicted for dormant units or for the weights' daily movement.
- **P-N2-D1:** on day 1 the snapshot's zero-shot error on each gym game is LOWER than a fresh brain's (ASS-029 P6: a toured brain predicts an unseen game better from its first frames). **P-N2-D2:** the snapshot's end error is within 0.8 to 1.25 x the fresh brain's (only weights are carried, no replay; GOV-025 found toured weights without the old replay learn like a fresh brain). One seed a day: descriptive, never a claim.

## 8. Rule v2 replaces section 2 for the 7-day run (owner, 2026-11-09)

After the MEM-1 live A/B made no claim, the owner: "Turn both MEM-1 changes on for the 7 day run". `cont_20261109_promote`, `_run` and `_report` never started and are superseded (blocked) by `cont_20261109b_*` ([GOV-028](gov-028-simple-to-doom-transfer-and-replay-fix.md) section 5): `tools/promote_rule.py --rule v2` turns MEM-1 + MEM-1b on, the replay fix on by its instrument, and a new dry run of that overlay (one 45-minute day, so a ring fills) must show every switch's effect before the run starts. The run now waits for the transfer A/B and the replay A/B (about 41 h later than planned). Section 2's rule v1 stays in the tool, unchanged.
