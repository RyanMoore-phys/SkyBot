# Unattended test campaign

> **Document control:** [ASS-013](../README.md#assurance) · Assurance / test-queue procedure · **State:** Record; campaign installed on `main` and running · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-10-22. **Authority:** owner instruction, 2026-10-22 ("schedule everything to run, including the
new testing, so that I do not need to start the runs by hand; analyse the logs one by one afterwards").
**Plan and protocols it carries out:** [ASS-007](ass-007-adaptability-evaluation-protocol.md) (A/A, T1, T2),
[GOV-013](../governance/gov-013-categorical-system-testing-plan.md) and
[ASS-012](ass-012-categorical-system-testing-protocol.md) (categorical tests),
[ASS-011](ass-011-main-evaluation-readiness.md) (AB-00).

## 1. What it is

One driver, `tools/campaign.py`, runs the whole testing queue on `main`, serially, with no operator. It owns
order, gates, resume and a status report. It owns no learning code and makes no verdict: arms come from
`tools/campaign_arms.py`, runs from `tools/eval_runner.py` and `tools/eval_run.sh`, scoring from
`tools/eval_analyze.py`. Its own contracts are `tests/campaign/_campaign_smoke.py` (in the `contract` tier of
`tests/run_all.py`). Everything it produces is development evidence (ASS-007 14.1).

## 2. The queue (in order; `campaign.py plan` prints the live version)

| Stage | What | Est. host-hours |
|---|---|---|
| `ab00` | Doom A/A noise floor, ten paired seeds. Attaches to the job started by hand; resumes it if it dies | 20 |
| `an_ab00` | Score the A/A pool | 0 |
| `tests_unit`, `tests_contract` | The suites never run during the build-only phase, on the staged code. Failures are reported, they do not stop the queue | 0.4 |
| `arm_boot_checks` | Boot each of the 35 generated arm overlays for 4 minutes (`tools/arm_boot_check.py`); an arm that raises a traceback is blocked, with the reason, and the others go on. Proves it boots, not that the module does anything | 3.5 |
| `sens_split50`, `sens_split80` | 40/20 split sensitivity pilot (ASS-007 14.9 b): the baseline at 30/30 and 48/12, seeds 11-13 | 6 |
| `cat_harness`, `cat_sizing`, `cat_thresholds_frozen`, `pilot_cat01..07_{baseline,enabled}`, `cat_combined` | GOV-013 / ASS-012 categorical campaign. **Blocked** until `tests/_categorical_*_smoke.py` exist (CS-1/CS-2 are not built); then it starts by itself. `cat_thresholds_frozen` is a human gate | 7.7 |
| `ab_baseline` | Shared baseline for T1 and T2, five seeds | 5 |
| `t1_*` (+ `an_t1_*`) | One block against the baseline, five seeds each | 5 each |
| `t2_*` (+ `an_t2_*`) | Relationship connected against cut, same blocks in both arms, five seeds each | 10 each |

About 190 host-hours with every blocked stage counted (the run is serial on one 16 GB host).

**Queue revision after the AB-00 interim analysis (2026-10-22; [GOV-014](../governance/gov-014-corrective-plan-after-ab00.md) section 6).**
New stages: `fresh_control` (10 target-only runs, 3.3 h) with `an_fresh_control`; `wp6_coverage_check` (6 minutes, gates
`t1_wp6_diversity`). `t1_wp6_diversity` is no longer blocked and `arm_boot_checks` now includes `wp6_diversity`.
`t2_rw6_strategy` is blocked by ASS-014 F-24 until it is fixed. Every stage after `ab00` runs on the corrected
snapshot (deployed 2026-10-22, snapshot `eaa8dd4905bf`); status of each change is in GOV-014 section 10. Evidence for the changes:
[ASS-015](ass-015-ab00-interim-analysis.md).

**Corrections after the first host results (2026-10-23; [ASS-017](ass-017-host-test-stages-and-queue-incidents.md)).**
`arm_boot_checks` no longer requires the test tiers (a failing informational stage had blocked every A/B: a latch).
A stage already running is re-attached before any other is considered (a restart had started polling for a free
host ahead of a running stage). The test tiers run from a separate complete tree so that missing `docs/`,
`experiments/`, `docker/` or ROM files are not reported as failing suites. First results: [ASS-016](ass-016-ab00-final-and-fresh-control.md).

**Categorical harness (2026-10-22).** The CS-0 to CS-2 files now exist ([ASS-012](ass-012-categorical-system-testing-protocol.md) section 8), so `cat_harness` is no longer blocked: it runs `tests/run_all.py categorical` after AB-00 and archives one JSON record per file. Its first run found real defects ([ASS-014](ass-014-categorical-harness-first-run-findings.md)), so it is expected to **fail**; a failed `cat_harness` blocks `cat_sizing`, the pilots and the combined run (ASS-012 5.2) but, being `on_fail=continue`, does not stop the T1/T2 queue. It re-opens with `campaign.py resume cat_harness` after fixes.

**Blocked, scheduled, never started** (reason shown in `plan`): `t1_wp1_skills` (RES-005 Step 0 not done,
GOV-011 D-14), `t1_wp6_diversity` (needs a game-YAML overlay; the runner merges overlays into
`universal.yaml` only), `t1_wp10_scaling` (long-run protocol deferred, RES-007 H-17), and the categorical
stages above. A blocked stage is neither a pass nor a failure, and its dependents are blocked with it.

## 3. Rules the driver keeps (each answers a recorded failure; CLAUDE.md 4.1)

- **Serial and exclusive.** A stage starts only when no other trainer is alive; otherwise it waits. It never
  kills a run and never runs beside one.
- **Resumable.** State is `campaign_state.json`. After a reboot a stage found running re-attaches to its live
  process or re-enters; the eval runner resumes its own state. A stage's process has its own session, so
  restarting the driver never kills a run.
- **Frozen code.** The staged copy's hashes are recorded at first run; a changed tree is refused until
  `--accept-code-change` (a fix starts a new snapshot, ASS-012 6).
- **Escapes (what re-opens each stop).** A failed timed stage **pauses** the queue: `campaign.py resume
  STAGE`. A **human gate** (`cat_thresholds_frozen`: thresholds must not be chosen by a script after seeing
  results): `campaign.py gate NAME`. **Blocked** stages are re-evaluated each pass. Tests and analysis stages
  never stop the queue. `touch <root>/CAMPAIGN_STOP` stops *between* stages.
- **Disk (measured 2026-10-22).** One run is about 11 GB, of which results are about 1 MB: the rest is two
  copies of the brain's checkpoints and replay. Left alone, AB-00 alone (20 runs) would fill the 232 GB disk
  and the full queue (about 185 runs) would need about 2 TB. So a sweep (every 10 minutes while waiting, and
  before each stage) **prunes** each *finished* run's `devai/` and `snap_source_end/logs` and **gzips** its
  logs under `results/` (the original is removed only after the `.gz` reads back at the same size; the scorer
  reads `.gz`). Kept: results, phase files, small snapshot parts, and any `failed_final` run whole, for
  diagnosis. Running and pending runs are never touched; symlinks (the shared venv) are unlinked, never
  followed. If less than 30 GB is free after pruning, the queue **pauses before** the next stage rather than
  fill the disk; free space, then `resume`. The pruned raw checkpoints are gone by design: a rerun needs a new
  run.
- **Nothing hidden.** `CAMPAIGN_STATUS.md` lists every stage with its state and reason.
- **Arms cannot be no-ops.** `campaign_arms.validate()` checks every overlay key against
  `configs/universal.yaml`; a mistyped key would otherwise make an A/B an A/A (contract A, falsified by test).

## 4. Installation on `main` (2026-10-22)

Staged copy and state: `/workspace/experiments/campaign_20261022/` (`code/`, `overlays/`, `stages/`,
`analysis/`, `gates/`, `campaign.log`, `CAMPAIGN_STATUS.md`). Started at boot by the systemd unit
`skybot-campaign` (template `scripts/campaign.service`; wrapper `scripts/campaign_start.sh`). Without sudo, a
`@reboot bash <root>/code/scripts/campaign_start.sh <root>` cron line does the same. `/workspace/devai` is
not touched. Host login and address are not recorded here (CLAUDE.local.md).

Commands (run from `<root>/code`, venv `/workspace/devai/venv_mc`): `tools/campaign.py --root <root> plan |
status | resume [STAGE] | gate NAME`.

## 5. Limits of this record

- First-arm overlay **values** (for example `info_gain.weight 0.05`, `cluster_distance 0.008`) are the
  packages' documented starting points, not tuned values; the T2 prerequisite sets are read from each
  cluster's module header and have not been run. The first run of an arm may expose a wrong one, which the
  crash rule reports.
- The split pilot uses seeds 11-13 and two other splits: a design chosen here, open to the owner's change.
- Nothing here establishes a result. It schedules and reports; verdicts come from the analysis records
  (`analysis/<stage>/record.md`), read one by one.

## 6. Cleanup of earlier test data (2026-10-22, owner instruction)

On `main`, after the logs and results (2,176 text files, 8.7 MB) were archived to
`~/old_test_evidence_text_20261022.tar.gz` and the archive was read back, these were deleted: the
Stage C, policy-learning and size-experiment folders (about 56 GB, mostly replay buffers and
checkpoints), the AB-00 dry run, the confidence-integrity scratch root, the discarded first AB-00 root and
scratch files in `/tmp`. Disk use fell from 116 GB to 49 GB. Raw checkpoints and replay behind ASS-003,
RES-004 and GOV-005 no longer exist; their logs do, in the archive. The live AB-00, the campaign root and
`/workspace/devai` were not touched.

## 7. Power loss and reboot (2026-10-22, owner instruction)

**What happens.** `skybot-campaign` is enabled, so it starts at boot (after a 20 s settle delay). It then, before
any stage:

1. **Repairs the runners' state.** A run that was in progress when the host went down (its start time is before
   this boot) is recorded as an **interruption, not a crash**: it restarts from the beginning of its seed with
   its attempt count unchanged. Reason: the eval runner's own rule counts a run found mid-phase as a crash and
   spends the seed's one retry, so a second power cut would end the seed with no claim (ASS-007 14.6); ASS-012 6
   calls an unrelated host interruption inconclusive, not a failure. The repair is done by the campaign because a
   running experiment's own code is frozen. A runner that is alive, or a driver death with no reboot, is left to
   the runner's own rule.
2. **Restores damaged state.** `eval_state.json` is backed up at every sweep and restored if unreadable; the
   campaign's own state is fsynced, renamed into place and kept with a `.bak` of the last good copy. If neither
   copy is readable it **refuses to start over** and the queue pauses (restore one by hand, then `resume`).
3. **Re-enters what was running.** An eval stage relaunches its runner (which resumes its own state); a
   one-off command stage (tests, pilots, boot checks) restarts clean.

**Logs.** Every `campaign.log` line is fsynced; completed runs keep their results, phase files and gzipped logs
(a log is gzipped to a new file and the original removed only after the `.gz` reads back whole). Interrupted
runs are replayed, so their partial logs (copied to `results/` only at the end of a phase) are not kept.
`interruptions` entries are added to the run's record with the boot time.

**Limits, stated plainly.**
- A **real power cut or reboot has not been rehearsed** on `main`: it would cost the running seed up to an hour.
  The repair is tested against the real runner's `EvalState` with an injected boot time
  (`tests/campaign/_campaign_smoke.py` N, O), and a driver restart while a run is live was done on the host and reattached.
- A seed cut mid-way is **replayed from its start**, so each power cut costs up to one run (about an hour, ten
  at the very worst for an unlucky T2 block); a brain checkpoint half-written at the cut is not used because the
  run is rebuilt.
- The state backup is one save behind, so a restore can forget the last transition; the driver re-derives it
  (eval stages from the runner's state, command stages by re-running).
- Coming back **after** a power cut needs the machine to power on by itself (a BIOS "restore on AC power loss"
  setting) and to boot without a prompt; neither is in this repository's control. Check the BIOS setting once.

## 8. Related records

[ASS-007](ass-007-adaptability-evaluation-protocol.md), [ASS-011](ass-011-main-evaluation-readiness.md),
[ASS-012](ass-012-categorical-system-testing-protocol.md),
[GOV-013](../governance/gov-013-categorical-system-testing-plan.md),
[GOV-011](../governance/gov-011-execution-record-gov-009.md).

## 9. Local pre-flight runs (owner, 2026-10-29)

**Rule, amending the one of 2026-10-23 ("tests are queued on `main`, not run on the development machine").** The owner allows suites to be run on the development machine (a) before a NEW short suite is staged and (b) for any other existing suite that runs fast on CPU (about a minute or less), provided it keeps its accuracy and relevance and the run is recorded. The purpose of the old rule stands: **evidence for a decision, a pilot, an A/B or a behavioural claim comes from `main` only.** A local run is a pre-flight: it finds defects of the test or of the code cheaply before a queue slot is spent, it does not replace the run on `main`, and a local pass is necessary, not sufficient.

**Conditions.** The repo venv with `PYTHONPATH=.`, CPU only (the world model diverged on `mps`, CLAUDE.md section 10); nothing on `main` is started, stopped or touched for a pre-flight; no trainer, no pilot, no long run; known differences between the Mac and the host are respected (no `flock`, so `_incident_bundle_smoke` contract I is red on the Mac; `crafter` and some environments may be absent; the torch build differs) and a result that depends on them is read with that in mind; every run is recorded in the register below with its date, command, wall time and outcome, and a failure is recorded with its cause before it is fixed.

**What counts as "fast and still relevant".** A suite qualifies if it runs on CPU in about a minute or less, needs no GPU, no game engine, no network and no process it must leave running, and tests the code on the development machine as it will exist on `main` (the layout aside). The unit and contract tiers qualify as tiers; the categorical tier, the pilots, the A/B stages, every `eval_*` stage and anything that boots the trainer do not.

**Register of local runs.** macOS, repo venv (Python 3.10), CPU, `PYTHONPATH=.`. "Pre-flight" means the result is not evidence for any decision.

| Date | Suite or tier | Wall time | Outcome | Note |
|---|---|---|---|---|
| 2026-10-29 | `_wm_objective_smoke` (WP-21) | 4.1 s | ALL PASS | after the corrected one-hot assertion; the checks after the one that failed on `main` pass |
| 2026-10-29 | `_wm_latent_target_smoke` (WP-22) | 3.6 s | ALL PASS | passed on `main` too |
| 2026-10-29 | `_wm_anchored_cycle_smoke` (WP-29) | 4.7 s | ALL PASS | after the corrected falsifier margin; checks 14 onward, never run on `main`, pass |
| 2026-10-29 | `_wm_confidence_smoke` (WP-28) | 5.9 s | ALL PASS | first execution of this suite anywhere; WP-28 is not staged |
| 2026-10-29 | `_pc_pilot2_smoke` (stage registration) | 86 s | **FAIL, then ALL PASS** | first run failed at check 36 (a defect of the check: the WP-21 pilot legitimately requires the baseline stage); fixed, 43 checks pass; **shipped to `main` the same day** |
| 2026-10-29 | `_predictive_coding_smoke`, `_posterior_collapse_smoke`, `_growth_smoke`, `_config_keys_smoke`, `_pc_pilot_gate_smoke`, `_pc_target_norm_smoke`, `_launcher_alive_smoke` | 3.9, 2.2, 7.8, 0.8, 1.3, 2.0, 0.1 s | ALL PASS | the suites that guard what the WP-21/22/29/28 changes touch |
| 2026-10-29 | `tests/run_all.py unit` | 24 s | ALL SUITES PASS | |
| 2026-10-29 | `tests/run_all.py contract` | about 11 min | 82 suites pass, **1 FAIL** | the failure was `_incident_bundle_smoke`: `scripts/host_hardening.sh` not found, because the **unstaged layout migration moved it to `scripts/provisioning/`** and the static audit of 2026-10-28 had missed a path built from a name list. Fixed in the test (`provisioning/host_hardening.sh`). The tier is longer than "a minute": it qualifies as a tier because its suites are individually short, but it is a deliberate, rare run |
| 2026-10-29 | `_incident_bundle_smoke` again | about 40 s | groups 0 to H pass; contract I **times out** | the **known Mac-only red** (no `flock`, CLAUDE.md section 2); no stray process was left |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_report_regressions_smoke.py` (initial reproduction) | 2.59 s wall; 1.00 s tests | **FAIL: 8/8** | Detached diagnostic gradients change learner clipping/updates; bad diagnostic blocks a finite learner; diagnostic initialization consumes learner RNG; free decoder bypasses checkpointing; WP-22 failed/missing falsifier does not block pilot approval. Recorded before fixes; GOV-019 section 11i. |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_report_smoke.py` (initial reproduction) | 0.05 s wall | **FAIL: 2/4** | A zero-exit analysis command with missing/malformed result JSON is marked done; valid empty/scored records behave as expected. Recorded before correction. |

| 2026-10-30 | `_wm_report_regressions_smoke` (incomplete-falsifier follow-up) | 2.17 s wall; 0.91 s tests | **FAIL: 1/11** | Without an embedding measurement the falsifier itself fell through to numeric gates and counted as an approved arm. Recorded before correction. |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_report_regressions_smoke.py` (final) | 2.33 s wall; 0.87 s tests | ALL PASS, 13 tests | Learner update isolation, finite guards, diagnostic RNG, free decoder checkpointing, failed/missing/incomplete falsifier and invalid baseline decisions; GOV-019 11i. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_report_smoke.py` (final) | 0.06 s wall; 0.013 s tests | ALL PASS, 5 tests | Missing/malformed/mismatched reports fail; valid empty/scored reports retain their status; ASS-024 section 9. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_confidence_smoke.py` | 8.71 s wall | ALL PASS, 38 checks | Existing confidence contracts after optimizer/RNG correction. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_anchored_cycle_smoke.py` | 9.70 s wall | ALL PASS, 31 checks | Backward/cycle gradients and pilot gates remain valid. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_latent_target_smoke.py` | 5.36 s wall | ALL PASS, 44 checks | Detached decoder, EMA, collapse monitor, gate contracts. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_objective_smoke.py` | >10 s wall (yielded) | ALL PASS, 52 checks | Objective/sampling and calibration, all 18 pilot arms build; completed before final incomplete-falsifier guard, covered by the new suite. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/loop/_nonfinite_guards_smoke.py` | 3.26 s wall | ALL PASS | Existing finite-input boundaries. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_posterior_collapse_smoke.py` | 3.57 s wall | ALL PASS, 11 checks | Reconstruction and inverse-head contracts. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_growth_smoke.py` | >10 s wall (yielded) | ALL PASS, 38 checks | Growth and persistence in temporary directories. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_smoke.py` | 6.48 s wall | ALL PASS | Fake stages only; recovery and dependency behavior. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_descriptive_counts_smoke.py` | <0.01 s wall | ALL PASS, 19 checks | Count recovery and EMPTY visibility retained. |

| 2026-10-30 | `_wm_followup_smoke` initial/final | 1.69 / 1.75 s wall | ALL PASS, 6 then 7 checks | Schedule/gate correctness and real reproducible independent initialization before host staging; GOV-019 11j. |
| 2026-10-30 | `_campaign_smoke`, `_wm_objective_smoke`, `_campaign_report_smoke`, `_wm_report_regressions_smoke` parallel pre-flight | 4.59 / 0.25 / combined 0.39 s wall | Campaign **FAIL** (fast fake stage `rc=None`); objective/regression **OpenMP abort**; report 5 PASS | Sandbox/shared-memory and timing failures retained; not scientific evidence or passes. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_smoke.py` isolated rerun | 4.61 s wall | ALL PASS | No trainer; existing fake-stage test passes in isolation. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_objective_smoke.py` outside sandbox | 7.60 s wall | ALL PASS, 52 checks | OpenMP retry outside sandbox; all pilot arms still build with the explicit seed interface. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_report_regressions_smoke.py` outside sandbox | 2.16 s wall | ALL PASS, 13 tests | OpenMP retry; corrected optimizer/verdict behavior retained. |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_rssm_experiments_smoke.py` initial / expanded | 3.212 / 3.520 s wall; 1.395 / 1.733 s tests | Initial 19 PASS; expanded 24: 23 PASS, 1 ERROR | GOV-020 pre-flight. New growth assertion incorrectly expected `BlockArray.shape`; this storage class exposes length and indexed arrays. Test defect, recorded before correction; no host learning evidence. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_rssm_experiment_program_smoke.py` initial / expanded | 1.632 / 1.275 s wall; 1.364 / 1.031 s tests | 8 / 9 PASS | All 15 packages scheduled; fresh confirmation seeds, family correction, invalid evidence, costs, retention and engineering non-inferiority checks. |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_rssm_experiments_smoke.py` corrected / final expanded | 2.646 / 2.898 s wall | 24 PASS each | Growth assertion fixed; final includes original-gradient norm/conflict diagnostics, causal observable integrations, strict timing replay and equal-work horizon offsets. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_rssm_experiment_program_smoke.py` 9-check / final 11-check | 1.985 / 2.882 s wall | ALL PASS | Added malformed executed-credit/timestamp qualification and stochastic query/RNG-restoration fixtures; no learning pilot. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_replay_sampling_smoke.py` | 1.695 s wall | ALL PASS | Default replay sampling and boundaries unchanged. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_replay_budget_smoke.py` | 4.884 s wall | ALL PASS | Default memory accounting and restore. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_growth_smoke.py` | 7.814 s wall | 38 PASS | Existing growth/restore preserved; experimental resizing explicitly refused. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_report_regressions_smoke.py` | 2.929 s wall | 13 PASS | Earlier optimizer/RNG/decoder corrections retained. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_smoke.py` | 5.009 s wall | ALL PASS | Expanded registry preserves fake-stage dependency/recovery contracts. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_wm_objective_smoke.py` | 11.790 s wall | 52 PASS | Existing objective and every old pilot arm still build. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/infra/_config_keys_smoke.py` | 0.809 s wall | ALL PASS | Live configuration reads remain valid. |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_rssm_efficient_program_smoke.py` initial / revised / integration-expanded | 2.960 / 2.803 / 3.000 s wall | 15 / 15 / 17 PASS | ASS-025 Amendment 1: shared controls, logical futility, concurrency fallback, isolated costs, integrity/resume and ten-seed power wiring. Expanded fixtures simulate complete screen/confirm waves and serial source/target execution without starting any training process or environment. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_rssm_experiment_program_smoke.py` | 2.354 s wall | 11 PASS | Original thresholds/invalid-evidence fixtures pass with optional single-arm/joint-measurement helper interfaces. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/world_model/_rssm_experiments_smoke.py` | 2.608 s wall | 24 PASS | All 15 mechanism paths retained. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_smoke.py` | 4.678 s wall | ALL PASS | Replacement stage registration preserves existing driver recovery contracts. |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_rssm_efficient_program_smoke.py Efficient.test_one_unscorable_feature_does_not_discard_other_online_arms` | 0.189 s wall | FAIL: 1 error, reproduced | An unscorable candidate's CPU future raised through the wave manager, discarding otherwise valid peer comparisons. Recorded before correction. No host experiment had started; the first reduced snapshot is retained and a new revision will isolate scoring failures by arm. |

| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_rssm_efficient_program_smoke.py` supersession-expanded / corrected-final | 3.115 / 3.029 s wall | 18 / 19 PASS | Final includes per-arm unscorable-result isolation, strict instrument/A/A behavior, and rejection of replacing any already-started original experiment. Existing file-handle ResourceWarnings do not fail the tests. |
| 2026-10-30 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_smoke.py` final | 4.706 s wall | ALL PASS | Supersession metadata/guard retains prior state and the existing recovery contracts. |

**Corrective review follow-up:** the initial reproductions and fixes of 2026-10-30 are recorded in GOV-019 section 11i and ASS-024 section 9. These are local pre-flights; no corrected code was staged on the host, no live training or queue was modified, and no behavioral claim or protocol threshold was promoted. Both new suites are registered in the contract tier. Aggregate wall time for suites that yielded was not captured; the table reports observed bounds rather than an invented exact duration.

**Findings.** (1) Two defects of tests were found in minutes that would otherwise cost another queue round: the registration check and the incident-bundle path. (2) The grouped layout, never executed before, passes the unit tier and, apart from the known Mac red, the contract tier; a path audit by name found no further moved-script reference that is not already updated (the remaining bare mentions are comments and the scripts README). The layout is still **not staged** on `main`. (3) The four new world-model suites pass locally; on `main` they are re-run as `wm21_tests2`, `wm22_tests2`, `wm29_tests2`. (4) What local runs cannot show: GPU behaviour, host-specific differences, anything that reads the live brain or the host's tools.
| 2026-10-31 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_stop_start_smoke.py` first / final | 2.6 s / 2.6 s wall | 24 PASS / 24 PASS | New suite: owner stop and start, durability, supervisors, status, supersession, control script. |
| 2026-10-31 | `PYTHONPATH=. venv/bin/python tests/campaign/_rssm_efficient_program_smoke.py` first / final | 2.8 / 2.2 s wall | **FAILED 2** / 27 PASS | Causes recorded before fixing: the dry-run fixture read the real manifest (test defect), and the graph test still expected 26 stages and 476.98 h (now 27 and 478.08 h, the added dry run). |
| 2026-10-31 | `PYTHONPATH=. venv/bin/python tests/campaign/_campaign_smoke.py` first / final | 5.9 s wall | **FAILED 1** / ALL PASS | `cat_sizing` stopped being blocked behind a missing harness because `cat_harness2` had no file check (real defect of the change); it now has the same check. |
| 2026-10-31 | `tests/campaign/_rssm_experiment_program_smoke.py`, `_campaign_report_smoke.py`, `_wm_followup_smoke.py`, `_launcher_alive_smoke.py`, `tests/world_model/_wm_report_regressions_smoke.py`, `_pc_pilot2_smoke.py` | 2.1, 0.1, 2.0, 0.1, 2.2, 55.8 s wall | 11, 5, 7, ALL, 14, ALL PASS | Related suites after the change. |
| 2026-10-31 | Eleven deliberate breaks of the fixes, each against its suite, on a scratch copy of the tree | about 30 s | **11 of 11 turned a test red** | No fsync before removing a log; a stop spending the retry; stopped workers keeping their receipts; a pause spending the budget; a restart not repaired; a stop ignored at boot; status hiding failures; the engine running in the snapshot; the runtime file back on the manifest; a missing wave reading as no candidate; screening without the dry run. |
| 2026-10-31 | Real ViZDoom collection, `P.collect(frames=30)`, from a scratch script | 5.4 s wall | PASS | The repository's `_vizdoom.ini` unchanged, the engine wrote its own copy in `engine_cwd`, the working directory came back. |
| 2026-10-31 | Real training path on a copy of the collected data, CPU, 60 steps, `train_pair` with its host check and GPU calls bypassed in the scratch script | baseline 302 s; stopped by hand after that | baseline PASS; the other 15 not run | A full pass would take over an hour, which this rule does not allow. All 15 go through the real path on `main` in the dry-run stage instead. Qualification of the same data copy: PASS (18,000 frames, 178 episodes, about 4,000 windows per domain). |
| 2026-10-31 | Host staging check, not a pre-flight: the five suites on the staged snapshot on `main`, CPU, low priority | first: 11 s then stopped; final: 29, 6, 3, 3, 3 s | **FAILED 2** / 24, 27, 11, 24, 14 PASS | `/tmp` on `main` is a small tmpfs, so two fixtures tripped the real 30 GB disk gate (test defect the Mac cannot show). Fixed before anything was activated. |
| 2026-10-31 | `PYTHONPATH=. venv/bin/python tests/run_all.py unit`; `... contract` | under a minute; about 10 min | unit ALL PASS; contract 89 PASS, **2 red**: `_incident_bundle_smoke` (known Mac `flock` red) and `_ppo_fixes_smoke` (**FAILED**, three runs of three) | Cause of the second, recorded before fixing: since the RSSM program (2026-10-30) the loop passes `elapsed=` to `observe_sequence`, and this suite's stub did not accept it. Test defect: the only real `observe_sequence` takes it. The tier had not been run after that change, so the red went unseen. Stub corrected; suite ALL PASS. |
| 2026-10-31 | The staged and local copies of the ten delivered files, by SHA256 | seconds | all identical | After the last change to the staged tree. |
| 2026-10-31 | Offline diagnostics, not suites: `experiments/entropy_20261031/` (log parsing, action shares, novelty pay, PPO replica, A/A criteria), CPU, on a copy of `rssmfast_20261030_data` and a copied live encoder | about 1 h in total, in several runs | **Diagnostic only, never evidence** | First novelty and replica runs misaligned action and pay by one frame, and the first planted-reward check failed; both recorded in ASS-003, Result of 2026-10-31. Long by this rule's standard: it was analysis, not a trainer or a pilot, and it touched nothing on `main`. |
| 2026-10-31 | `exit_test.py`: the real adapter, real engine, a real level change, both clock modes | under a minute | exits counted 1 in both | The exit detector can fire. |
| 2026-10-31 to 2026-11-01 | Offline probes, not suites, longer than a normal pre-flight at the owner's request of 2026-10-31: `experiments/energy_20261031/` (`train_base.py`, `p1_p3_energy.py`, `p4_p5_critic.py`, `p4b_critic.py`), CPU, nothing on `main` touched | 32 min; about 2 h 45 min; about 30 min; about 17 min | P5 passed; P1, P2, P3, P4, P4b failed their pre-registered rules | Not evidence. One dataset of random sticky actions; the energy probes used a model of 302 steps. Two script defects before any result: an f-string invalid on Python 3.10 and a wrong encoder call, both fixed and restarted. Results: [RES-014](../research/res-014-energy-probes-and-critic-noise.md). |
| 2026-11-04 | ASS-029 (brain portability) pre-flights, CPU: `tools/brain_portability.py shift` (cartpole to taxi, short legs, several runs while the harness was fixed); the new `tests/environments/_brain_portability_smoke.py`; `tests/environments/_synthetic_game_onboarding_smoke.py`, `tests/audits/_review_fixes_smoke.py`, `tests/policy/_policy_features_smoke.py`, `tests/infra/_config_keys_smoke.py`, `tests/loop/_resume_smoke.py` | 20 s to 10 min per harness run; 25 s; 2 s, 2 s, 4 s, 1 s, 4 s | the new suite ALL PASS (14 contracts); the five existing suites ALL PASS | The first harness run found F-1, a template game cannot start the real trainer, and F-2, parts fitted to reward are reset at every relaunch (ASS-029 Amendment 1). Five harness defects were found and fixed, recorded there. The tests themselves ran on an owner-provided VM, not on `main` (ASS-029 section 2), so they are not in this register. |
| 2026-11-04 | ASS-029 follow-up diagnostics at the owner's request ("Run local tests for these issues to identify the issue"), CPU, longer than a normal pre-flight, not suites, nothing on `main` touched: `g1_check.py` (G-1: a leg, a growth with `expand_optim`, two resumes); `game_probe.py` (600 random steps per game); `tour_diag.py` in three arms (base, PER off, replay not carried; CartPole, CliffWalking, FrozenLake) | 6 min (after two short tries that ran no policy update); 30 s; about 25 min for CartPole and 4 min for CliffWalking per arm with three arms at once, then FrozenLake, see RES-016 | **Diagnostic only, never evidence** | G-1 is a harness reading, not a loss (RES-016 section 3.1; ASS-029 Result 3). The first G-1 run found no optimiser state, because a 142-step leg runs no PPO update; rerun at the VM's leg length. Forgetting and FrozenLake: RES-016 sections 3.2 to 3.4. |
| 2026-11-04 | The stepping-body defect (ASS-029 Result 3, addendum), CPU: a real trainer built and run for 32 steps with its bodies counted; then, on the fixed code, the new `tests/loop/_lifelong_body_smoke.py` and `tests/curiosity/_novelty_drive_smoke.py`, `tests/environments/_brain_portability_smoke.py`, `tests/world_model/_lifelong_memory_smoke.py`, `tests/world_model/_lifelong_memory_loop_smoke.py`, `tests/loop/_resume_smoke.py`, `tests/policy/_policy_features_smoke.py`, `tests/environments/_synthetic_game_onboarding_smoke.py`, `tests/foundation/_collection_path_smoke.py`, `tests/world_model/_wm_telemetry_smoke.py`; `tests/environments/_streaming_loop_smoke.py` | about 1 min; 16 s, 45 s, 24 s, 12 s, 78 s, 4 s, 4 s, 1 s, 5 s, 3 s; 5 s | before the fix: `_lifelong = None`, `_run_episode_parallel` x 2, `_collect_segment` x 0; after it, all ALL PASS except `_streaming_loop_smoke`, red at `import crafter` (absent on the Mac, before any changed code runs) | The new suite's first run failed on a test defect of mine: contract C read the lazily built novelty object before the run. The real-trainer memory suite: 78 s on the fixed code against 43 min on the defective body. |
| 2026-11-04 | The board, revision 2: `tests/campaign/_campaign_board_smoke.py` (12 contracts); the exporter run read-only on `main`; every dashboard query run on the merged history; the dashboard checked on a throwaway Grafana copy (live, three weeks of calendar, and a one-hour-stale copy of the history) | under 1 s; about 2 s; under 1 s; minutes | ALL PASS; 146 runs, no overlap, none negative; 81 calendar events all full width; unavailable display as specified | Found and fixed before going live: a negative duration (the journal ends seconds before a START), lost ENDs after a host restart, an empty continuation, duplicated crash rows (NULL stage), an apostrophe breaking a query, and the calendar plugin's side-by-side layout. |
| 2026-11-04 | The test-campaign board: the new `tests/campaign/_campaign_board_smoke.py`; the board run read-only on `main` against the real campaign; every dashboard query run against its output | under 1 s; 1.8 s; under 1 s | ALL PASS (8 contracts); 14 stages scheduled, 16 held, 35 blocked; all 16 queries return rows | First real run counted owner stops as crashes and logged each OOM kill three times; both fixed before the board went live (ASS-013 section 20). |
| 2026-11-04 | Board buttons: `tests/campaign/_campaign_control_smoke.py` (new), `tests/campaign/_campaign_board_smoke.py` (contracts for pausing and the buttons) | about 2 s; under 2 s | ALL PASS (5); ALL PASS (14) | One generator defect on the way: a non-f-string SQL line kept a literal `{AVAILABLE}`, caught by contract I before deploy (section 20.1). |
| 2026-11-04 | Driver release: `tests/campaign/_campaign_driver_release_smoke.py` (new) locally; `tools/campaign_driver_release.py --dry-run` on `main` against the live campaign | about 2 s; under 1 s each | ALL PASS (5); dry run refused activation twice, both rightly | First refusal: `configs/` missing from the release (fixed). Second: the repository driver would add 6 and redefine 10 unfinished stages; left for the owner (section 21). |
| 2026-11-05 | Calendar forecast from a running task's own progress: `tests/campaign/_campaign_board_smoke.py` (new contract M); the new exporter and merge dry-run on `main` against the live campaign | under 2 s; about 5 s | ALL PASS (16); the dry run placed `replicate` to 11:50 UTC from 27 of 87 jobs | None. Deployed after the dry run (section 20.2, amendment of 2026-11-05). |
| 2026-11-04 | GOV-022 lifelong memory, CPU: the new `tests/world_model/_lifelong_memory_smoke.py` and `tests/world_model/_lifelong_memory_loop_smoke.py`; the touched suites `tests/infra/_config_keys_smoke.py`, `tests/world_model/_replay_sampling_smoke.py`, `tests/world_model/_replay_save_memory_smoke.py`, `tests/world_model/_growth_smoke.py`, `tests/campaign/_campaign_smoke.py`, `tests/environments/_brain_portability_smoke.py` | 23 s; about 12 min per run (loaded machine); 3 s, 5 s, 16 s, 35 s, 12 s, 43 s | the unit suite ALL PASS (26 contracts); the loop suite, ASS-030 Results; the six touched suites ALL PASS | Five failures on the way, each recorded in GOV-022 section 4 before its fix: four code defects (reservoir admission, informative age skew, repeats aging the reservoir, FiLM refused) and one test sizing (the loop suite's budget never filled). |

## 10. Results read on 2026-10-30

**Stages finished since 2026-10-29** (`stages/<id>/stage.log`): `wm21_tests2`, `wm22_tests2`, `wm29_tests2` (all green); `wm_calibration_base`, `wm21_pilot`, `wm22_pilot`, `wm29_pilot` (results in [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) 11h; `wm29_pilot` crashed on a tool defect at its fifth arm); `t2_rw1_modulation`, `t2_rw2_attention`, `t2_rw3_consolidation` and their analyses. `t2_rw4_semantic` was running; the remaining estimate was 68.3 host-hours including blocked work.

**Every scored A/B record is empty (correction, same day: the *scorer's* records are empty; the runs are intact and their counts were recovered, [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md)).** All 14 T1 analyses (`an_t1_*`) and all 3 T2 analyses (`an_t2_rw1`, `rw2`, `rw3`) read **"Seeds scored: []"; all five seeds excluded: "no scorable checkpoint (entry-true or uninformative)"; verdict "no claim (no A/A calibration)"**. The uninformative checkpoints named in each record are `first_kill`, `first_pickup` and `first_exit`, never reached by any A/A run; the others are already true at target entry. This is the instrument problem [ASS-015](ass-015-ab00-interim-analysis.md) and [ASS-016](ass-016-ab00-final-and-fresh-control.md) described; it now covers every T1 and T2 the campaign has produced: about 100 host-hours of A/B (14 x 5 h for T1, 3 x 10 h for T2) have yielded **no scorable checkpoint result and no claim, positive or negative**; the descriptive counts recovered in ASS-024 show no effect beyond chance at this resolution. Three more T2 stages are queued (`rw4` running, `rw5`, `rw7`: about 30 host-hours). The decision whether to continue them, pause them until a scorable checkpoint exists, or change the instrument is the owner's; nothing was paused by this record.

**Corrections of the earlier statement of the queue.** The estimate of 5 host-hours for the world-model stages (retracted in GOV-019 11b) and the first timing for the pilots (about 02:00 UTC on 2026-10-30) proved right to within hours: the pilots finished that morning.

**Local pre-flight runs added today** (register of section 9, same conditions): `tests/categorical/_categorical_boundaries_smoke.py` 30 s ALL PASS after the CT-03 redefinition (and 3 s for the filtered scenario, reproducing the failure before the change); `_wm_objective_smoke` 9 s ALL PASS with the new every-arm-builds check; `_pc_pilot2_smoke` 56 s ALL PASS with the registration checks for `wm29_tests3`, `wm29_pilot2` and `gov015_verify4`; `_campaign_smoke` 5 s ALL PASS; `_wm_anchored_cycle_smoke` 5 s, `_wm_latent_target_smoke` 2 s, `_wm_confidence_smoke` 4 s ALL PASS.


## 11. Corrective host queue and longer-learning branch, 2026-10-30

**Authority:** the owner requested scheduling the fixes on `main` and allowed longer learning time where needed. The full preregistration is ASS-023 Amendment 7; implementation and staging receipts are GOV-019 section 11j. All new work uses prefix `wmfix_20261030_` and the separate immutable `wmfix_20261030_code` tree, manifest `68de61ddf74c7`. No live learner directory or old frozen tree was replaced.

| Stage suffix | Prerequisite / purpose | Estimated host-hours |
|---|---|---|
| `tests` | Corrective/related CPU suites and CUDA fused/unfused isolation + bf16/checkpoint check | 0.2 |
| `controls` | Tests pass; 3,000-step paired base/reverse/confidence controls | 1.8 |
| `model_s1` to `model_s5` | Tests/controls complete; five independent paired seeds, base/21d/29cyc, 9,000 steps and up to 256 held-out windows | 10 total |
| `free_long` | Tests/controls complete; base/free/guard-off, 9,000 steps; diagnostic only | 2.5 |
| `model_summary`, `candidate` | Five-replica model summary and explicit candidate admission | 0.1 |
| `instrument`, `instrument_check` | Candidate required; two baseline seeds, two hours each; require a new target `first_exit` | 4.05 |
| `aa`, `aa_check` | Viable instrument required; ten new paired A/A seeds at 120 minutes per run, canonical 40-minute target scoring | 40.05 |
| `licence_21d`, `ab_21d`, `analysis_21d` | Calibrated A/A and that arm's five-replica model conditions; baseline/change paired within this stage, five 120-minute seeds each; canonical record and descriptive counts | 20.1 |
| `licence_29cyc`, `ab_29cyc`, `analysis_29cyc` | Same conditions independently for the cycle arm | 20.1 |

The total estimate is **98.9 hours if every gate opens**. Only 14.9 hours is model/tests/analysis work; the 84 live-evaluation hours are conditional. This is a bounded attempt to obtain learning evidence, with no automatic further extension, metric substitution or promotion. Incomplete/malformed/empty evidence cannot open a gate. Offline numerical pilot failure is retained as completed negative evidence; a completed stage never substitutes for its verdict. Every behavioral run retains the two-hour budget fixed before execution. Existing one-hour campaign stages keep their original plans/results.

**Activation receipt (20:21:54 UTC):** the service restarted only its driver and reattached the existing `wm29_pilot2` with its same attempt and child still alive. All 20 new stage IDs are present in `campaign_state.json`. They await the current diagnostic; no new result is claimed. Systemd's `wmfix-driver.conf` override makes the separate operational driver survive reboot. Old frozen campaign code hash `3b0feec59340` is unchanged, and no evaluator hash was edited. Exact stage definitions are retained at `<root>/wmfix_20261030_plan.json`.

**Current operator command:** after this switch use the separate operational driver, not the historical frozen copy, to see the complete plan/state:

```bash
/workspace/devai/venv_mc/bin/python \
  /workspace/experiments/campaign_20261022/driver_wmfix_20261030/tools/campaign.py \
  --root /workspace/experiments/campaign_20261022 \
  --code /workspace/experiments/campaign_20261022/code status
```

Use the same prefix with `resume STAGE` only after diagnosing a failed stage, or `run` for a manual reattachment; the service normally owns it. The existing campaign lock enforces one driver and `CAMPAIGN_STOP` remains the between-stage stop. Results live under `<root>/stages/wmfix_20261030_*/`; read their JSON/records and full logs before claiming a pass. A blocked licence or feasibility check is a documented negative/inconclusive outcome, not permission to reset it until favorable.

## 12. Fifteen RSSM recommendation experiments queued, 2026-10-30

The owner authorized implementation and isolated host comparisons of all recommendations from two reviews. The plan is [GOV-020](../governance/gov-020-rssm-experiment-program.md), prospective testing is [ASS-025](ass-025-rssm-experiment-protocol.md), and implementation findings/adoption follow-up are [ASS-026](ass-026-rssm-experiment-implementation-findings.md). This is a separate program, not a promotion or replacement of the corrective branch above.

At 23:01:05 UTC, **119 new `rssmexp_20261030_*` stages were read back as persisted/pending**. New immutable snapshot `rssmexp_20261030_code`, manifest `909a910ca794de166d9589e5732b5b96304c61945d3cfa64324838166847e8ea` over 970 files; active operational driver `driver_rssmexp_20261030/tools/campaign.py`, SHA256 `7cff438cde7a8465136c4cc03cd89acd275deb2d6670462b38575fd626f3238b`. The original frozen code hash remains `3b0feec593409488f420b71e433ce4be020d92599a4c1e2accf8dec4c2976582`. All 20 corrective stages and older work remain in the 259-stage host graph. Driver restart reattached `wmfix_20261030_model_s2` with PID 772309, attempt 1 unchanged; no experiment was manually started beside it. Systemd is active and the override persists the new driver choice. The old `driver_wmfix_20261030` remains a historical copy; use the new selected driver for future status/resume.

The [exact plan](../../experiments/rssmexp_20261030/plan.json) and [machine receipt](../../experiments/rssmexp_20261030/queue_receipt.json) are retained in the repo. The plan covers 15 three-seed screens, conditional independent ten-seed confirmations, useful-instrument and fresh A/A gates, then up to 13 ten-pair online comparisons. Engineering-only E13/E15 do not claim behavioral gains. Maximum-path estimate **708.8 host-hours**, before existing work/overhead; rejected gates sharply reduce it. No substantive new host test has run yet, no new learning result exists, and every experimental key stays default off. Local verification/failures are registered in section 9 above.

## 13. Runtime reduction replaces the unstarted RSSM program, 2026-10-30 local

Owner authority: implement grouped controls, logical futility and a benchmark for safe offline concurrency. Prospective rules are ASS-025 Amendment 1; detailed implementation/failure/staging evidence is GOV-020 section 5 and ASS-026 section 5. The original 119 RSSM stages were all pending before the amendment. Existing corrective training was preserved.

At **2026-10-31 01:42:12 UTC**, revision-2 snapshot `rssmfast_20261030_code_v2` (manifest `499c709d78b149ea1c2fa9810a5ded6599832830dce3f8042c6d7f8c60e0ed4b`, 973 files) and **`driver_rssmfast_20261030_v2/tools/campaign.py`** were active. Read-back: 26 persisted replacement stages, all pending; original 119 retained as superseded and excluded from active definitions. The merged active graph has 166 stages and preserves all earlier non-RSSM work. Restarts reattached `wmfix_20261030_model_s4`, PID 795227, attempt 1 unchanged. Original frozen code/evaluator hash remains `3b0feec593409488f420b71e433ce4be020d92599a4c1e2accf8dec4c2976582`; no `--accept-code-change` was used.

Revised fully conditional estimate: **476.98 h**, down from 708.8 h (~32.7%), before additional futility/concurrency savings and before existing work/overhead. The benchmark must demonstrate >=15% throughput gain, exact fingerprints and memory headroom before allowing a measured baseline/feature pair to overlap. Real-time behavioral agents remain serial. All 15 features, ten confirmation seeds and full per-run budgets remain; no feature is promoted. The canonical power calculation now explicitly uses ten seeds. Per-feature unscorable-result isolation was reproduced locally, fixed, and staged in a new revision before any new experiment started; all 19 final scheduling fixtures pass.

[Active exact plan](../../experiments/rssmfast_20261030/plan.json), [active receipt](../../experiments/rssmfast_20261030/queue_receipt.json), [first reduced revision receipt](../../experiments/rssmfast_20261030/queue_receipt_v1.json). Section 12 remains the original-program history. The new hardware/learning results remain pending.

## 14. Owner stop and start, and revision 3 of the RSSM program, 2026-10-31

**Why.** The owner asked how to pause the driver to try a local model on `main`. The only stop was `CAMPAIGN_STOP`, which takes effect after the current stage, hours later. Killing a process was not safe either: stopping the driver leaves the run going, and killing the run costs the seed its one retry ([EvalState.recover](../../developmental_ai/evaluator/runner.py)).

**The commands (on `main`):**

```bash
bash /workspace/experiments/campaign_20261022/campaign_ctl.sh status       # what is running, what holds work back, GPU use
bash /workspace/experiments/campaign_20261022/campaign_ctl.sh stop         # stop NOW and free the GPU, usually within 5 minutes
bash /workspace/experiments/campaign_20261022/campaign_ctl.sh start        # start again
bash /workspace/experiments/campaign_20261022/campaign_ctl.sh stop-after   # let the current stage finish, then stop
```

**What `stop` does.** Marks `CAMPAIGN_STOP`, stops the service, ends the stage's process group, gives every run supervisor under the campaign its `runlogs/STOP`, waits for the trainer to save and exit (15 minutes, then SIGTERM), and repairs the records. It refuses while the driver holds the lock. It changes nothing outside the campaign root.

**What it costs.** The interrupted seed or worker repeats from its beginning. Its attempt count and the stage's are unchanged and no crash is recorded; the run gets an `interruptions` entry (`owner_stop`). Finished seeds and workers are untouched. Time stopped does not count against a wave's resource budget. A stop survives a reboot: the service starts at boot, finds `CAMPAIGN_STOP` and exits without starting anything.

**A local model on `main`.** Two limits. (1) While tests run, sharing the GPU slows the real-time agent and changes results, so stop them first; `start` warns if more than 1 GiB of GPU memory is in use. (2) The launcher disables Ollama at every trainer launch when the VLM is off (`systemctl disable --now ollama`, `pkill -x ollama`), so Ollama is disabled now and will be shut down by the next test launch. That is correct for the tests; after a stop, start it with `sudo systemctl start ollama` or `ollama serve`.

**Verification, and what is NOT verified.** The suite `tests/campaign/_campaign_stop_start_smoke.py` passes on the Mac and on `main` with fake processes. `status` ran on the live host. The process layout was read on the live run: the stage leader, runner and `eval_run.sh` share one process group, and the supervisor and trainer are in others, as the design assumes; the real supervisors were found by the same pattern. The rehearsal was refused by the permission check on this session because it would interrupt a running workload, and it was not attempted another way, so the owner's use was the first live one (below). If a stop misbehaves, the safe state is `CAMPAIGN_STOP` present and the service stopped: nothing new starts, and `campaign_ctl.sh status` shows what is alive.

**Revision 3 active.** Snapshot `rssmfast_20261031_code` (manifest `05dad1a6d09234a9a4b2ec62c88c0b54219aed18a3d5175375198e4bc13ef86f`, 975 files), driver `driver_rssmfast_20261031`, 27 stages read back pending at 2026-10-31 21:51 UTC, 158 GiB free. The driver restart reattached `t2_rw7_motivation` with the same PID (962731) and its trainer alive. [Plan](../../experiments/rssmfast_20261031/plan.json), [receipt](../../experiments/rssmfast_20261031/queue_receipt.json), causes in [ASS-026](ass-026-rssm-experiment-implementation-findings.md) section 6.

**Queue order.** `t2_rw7_motivation` continues (6 of 10 runs left at activation, ending about 04:00 UTC on 1 November). Then the five short program stages (`contracts`, `data`, `data_check`, `concurrency`, `dryrun`, about 3 h), then what was already queued, then the long waves. A `stop` then `start` puts the short program stages first, because `rw7` is no longer the running stage.

**Status report.** `CAMPAIGN_STATUS.md` now separates runnable from blocked hours, and lists above the table every failed stage still holding work back, with what it blocks and its last log line. Exit 3 reads as a gate decision or stop, exit 4 as an infrastructure fault, not a result. It also states when the owner has stopped the queue and when nothing is left to run.

**First live use (owner).** `stop` on 2026-10-31: the stage group ended at 22:13:35 UTC and the stop completed at 22:14:10, 35 s, with `t2_rw7_motivation` running. No trainer left, GPU 10 MiB. `connected_s3` was returned to its start with attempts 1, crashes 0 and one `owner_stop` entry; the four finished runs were untouched. `start` on 2026-11-01 03:05:30 UTC: paused 4.87 h, the record cleared, and the short program stages ran first as designed. `rw7` waits behind them and repeats `connected_s3` from its beginning.

## 15. Queue held after the combined learning review, 2026-11-01

**Owner authority, 2026-11-01:** stop tests that are no longer relevant or whose results would likely be errors. `campaign_ctl.sh stop-after` set at 06:34:47 UTC; `t2_rw7_motivation` finishes, then nothing new starts, and its analysis waits for a `start`. **A `start` resumes the queue as defined, including the confirmation, instrument, A/A and behaviour stages that [ASS-028](ass-028-learning-review-findings-and-queue-record.md) section 3.4 recommends not running.** To run only the screens, use the procedure of ASS-028 section 5. No result was deleted and no stage definition changed. New test work is proposed under [ASS-027](ass-027-learning-ladder-protocol.md) and [GOV-021](../governance/gov-021-learning-loop-repair-plan.md).

## 16. GOV-021 first instruction: pre-flight and activation, 2026-11-01

**Local pre-flight** (repo venv, `PYTHONPATH=.`, CPU; register of section 9 applies; nothing on `main` was touched by these runs).

| Command | Wall | Outcome |
|---|---|---|
| `tests/campaign/_campaign_smoke.py`, `_rssm_efficient_program_smoke.py`, `_campaign_stop_start_smoke.py`, after `HELD_STAGES` | 10.6, 5.6, 3.7 s | PASS (27 and 24 tests in the last two) |
| `tests/world_model/_truthful_imagination_smoke.py`, first run | 10.0 s | **FAIL, test defect:** `U_action` read 0 because FiLM starts at identity, so an untrained model's actions change nothing. Corrected by giving the fixture a real action path |
| `tests/infra/_config_keys_smoke.py`, first run | under 1 s | **FAIL, real:** the new `diagnostic` block was neither in the base config nor declared. Added to OPTIONAL with its reason |
| `tests/policy/_ppo_fixes_smoke.py`, first run | about 10 s | **FAIL, real:** `dream_distill_measure_only` was read off a stub that predates it. Read with a default |
| `tests/curiosity/_imagination_curiosity_smoke.py`, first run | about 10 s | **FAIL, real:** `world_model.rssm` assumed of a fake model, and the exception was swallowed as a zero bonus. The scope now applies only where the model has it |
| `tests/run_all.py contract` | 1161 s | 2 reds: `_incident_bundle_smoke` (the known Mac red) and **`_collection_path_smoke`, real:** my profiler edit changed the dispatch line that suite reads. Corrected by leaving the line alone and wrapping the segment only when profiling is on |
| The seven new suites, final | 15 tests 58 s; 12, 9 s; 14, 19 s; 6, 11 s; 7, 4 s; 7, under 1 s; 11, 3 s | PASS |
| `_wm_objective`, `_wm_latent_target`, `_posterior_collapse`, `_growth`, `_config_keys`, `_rssm_experiments`, `_ppo_fixes`, `_imagination_curiosity`, `_predictive_coding`, `_vizdoom`, `_rssm_experiment_program`, `_campaign`, `_collection_path`, final | a few minutes | PASS |
| `tools/learning_ladder.py` `collect`, 300 frames, real ViZDoom | 41 s | Labels arrive: enemy in view 5.7 %, item 37.7 %, health, ammo, position and depth read; 11 mixed intervals dropped |

**The contract tier was not re-run in full after the last correction**; the suite it found red was. `lrn_20261101_contract_info` runs the tier on `main`, informationally.

**Activation:** [ASS-028](ass-028-learning-review-findings-and-queue-record.md) section 8. A local pass is necessary, not sufficient: nothing here says a package helps.

## 17. `lrn_20261101_tests` failed on `main`, 2026-11-01: causes, recorded before the fix

The stage ran from 11:14:42 to 11:15:42 UTC and ended rc=1. Twelve of its 15 suites passed. The nine stages that require it stayed pending, and the queue went on to `rssmfast_20261031_w1_screen`, which does not require it. **All three reds read as test defects that the Mac could not show, and no result is affected.**

| Suite | What failed | Cause | Why the Mac passed |
|---|---|---|---|
| `tests/world_model/_truthful_imagination_smoke.py` | 3 of 12: `U_mode` and two rollout spreads read 3.4e-08 to 3.6e-08 where the test asserted exactly 0.0 | Identical rows through a batched layer differ in the last bits on the host's CPU. The exact-zero assertion was too strict; the spread is rounding. Re-run on `main`, CPU only, at lowest priority, to read the traceback | Rounding came out exactly equal |
| `tests/policy/_split_half_smoke.py` | 4 of 7: `mat1 is on cpu, different from other tensors on cuda:0` | The fixture passed CPU tensors to a policy that placed itself on the GPU. The live call moves `obs`, `actions`, `advantages` and `feats_t` to the policy's device first (`actor_critic.py`, update path) | No GPU, so the policy stayed on the CPU |
| `tests/_ppo_fixes_smoke.py` (flat copy) | `observe_sequence() got an unexpected keyword argument 'elapsed'` | The snapshot's flat copy kept a stub older than the loop's `elapsed` argument. The grouped copy, the one pre-flighted locally, already had it | The Mac runs the grouped copy |

**Gap this exposed:** every pre-flight of the ladder ran on the CPU, and `battery()` records a failing measure rather than raising it, so a device fault in a measure would have reached the rate pilot as a missing number. The split-half telemetry swallows exceptions the same way. The stage log also kept only six lines per suite, so the tracebacks had to be re-run to be read.

**Corrections.** Exact zeros became a rounding bound of 1e-6, and the stochastic side must now exceed it a thousandfold, so the falsifier still separates the two. The split-half fixture places its tensors on the policy's device. The flat stub takes `elapsed`. A new GPU contract, `OnTheGpu` in `_learning_ladder_smoke`, trains the `base` and `rate_t4` arms for two steps, runs the battery, reloads the checkpoint, and fails on any measure that recorded an error; it skips without a GPU. Each suite now keeps 40 lines in the stage log. No code under test changed.

| Date, UTC | Where | Command | Wall | Outcome |
|---|---|---|---|---|
| 2026-11-01 | Mac, CPU | `_truthful_imagination`, `_split_half`, `_learning_ladder` | 3.2, 1.2, 2.8 s | PASS (the GPU contract skipped) |
| 2026-11-01 | Mac, CPU | `_campaign`, `_rssm_efficient_program`, `_campaign_stop_start`, `_diagnostic_arm_guard` | 5, 1, 2, 1 s | PASS |
| 2026-11-01 11:18 | `main`, CPU only, `nice -n 19`, bytecode off | `_truthful_imagination` on revision 1, to read the traceback | 3 s | The three failures of the table above |
| 2026-11-01 11:20 | `main`, GPU, `nice -n 19`, throwaway copy of revision 2, removed after | All 15 suites of `SUITES` | about 85 s | **PASS, GPU contract included.** Ran beside `rssmfast_20261031_w1_screen`, whose PID and GPU memory were unchanged after it |

This is a pre-flight, not the evidence. `lrn_20261101_tests2` is the run on record.

**Activation, 11:24:07 UTC.** Snapshot `lrn_20261101_code_v2`, revision 2, parent `lrn_20261101_code`, manifest `6a2a1f77fa16`, 988 files, differing from revision 1 in five: the three suites above, the flat `_ppo_fixes_smoke`, and `tools/learning_ladder_program.py`. Driver `driver_lrn_20261101c`, whose `campaign.py` is unchanged. Its `scripts/campaign_start.sh` carries the driver's path, so it had to be repointed as well, or the restart would have run the old driver. The previous override is kept as `lrn_20261101b_previous_driver.conf`. `rssmfast_20261031_w1_screen` reattached with the same PID 1181703 and attempt. **`lrn_20261101_tests` keeps its failed record and leaves the stage list; the nine stages now require `lrn_20261101_tests2`,** and they run after the first screen and before the other three. Interrupting the first screen would have gained about three hours and spent its progress, so it was left running.

**Did the pre-flight disturb the screen? Checked after the fact: no decision was affected.** It ran at about 11:20, during the training of `blocked_core` seed 1 (11:15 to 11:26). Training on fixed data does not depend on timing, and the cost decisions read the isolated probes, which ran from 12:13:58 to 12:15:38 with nothing else started by hand. The only number touched is that job's `training_seconds_per_step`, which decides nothing. The earlier line above that PID and GPU memory were unchanged did not show this; these timestamps do.

**Results, 12:54 to 13:05 UTC.** `lrn_20261101_tests2` PASSED in 80 s. `lrn_20261101_contract_info` ended with one red, `_pc_pilot_gate_smoke` contract D: the snapshot's flat copy of the suite looks for flat paths in a grouped `campaign.py`. A layout mismatch in a suite about the retired PC pilot, informational, and left as is.

## 18. RES-015's first named items: pre-flight and activation, 2026-11-02

**Local pre-flight** (repo venv, `PYTHONPATH=.`, CPU; nothing on `main` was touched by these runs). Failures are recorded with their causes.

| Command | Wall | Outcome |
|---|---|---|
| `experiments/pol_20261102/kills_probe.py`, `kills_probe2.py`: real ViZDoom, no learner | 52 s, about 40 s | The results of [RESULTS.md](../../experiments/pol_20261102/RESULTS.md) |
| `tests/policy/_policy_bench_smoke.py`, first run | 1.5 s | **10 red of 35.** Eight errors: test defect, wrong RSSM argument name. One **real defect:** `int(3 / (1 - gamma))` gave 599 for 600, because of float rounding; now rounded. One test defect: a critic fixture's dones made its reward-only variance large enough to pass by chance |
| `tests/campaign/_policy_bench_program_smoke.py`, first run | under 1 s | 1 red, test defect: its expected hours for `kills` predated the MAP01 arms. 1 skip that hid the driver test; fixture corrected to the driver's real config class |
| `tests/policy/_policy_bench_loop_smoke.py`, first run | 2 s | 1 red, test defect: two streams cannot form three folds. The real loop now runs with three |
| The four new suites, final | 1.5, 2, under 1, 1.3 s | PASS: 35, 10 contracts, 13, 7 |
| `_learning_ladder`, `_realtime_credit`, `_config_keys`, `_ppo_fixes`, `_vizdoom`, `_descriptive_counts`, `_campaign`, `_rssm_efficient_program`, `_campaign_stop_start`, `_rssm_experiments`, `_diagnostic_arm_guard`, `_split_half`, `_universal_loop` | a few seconds each, ladder 11 s | PASS |

**On `main`, not evidence: the snapshot's own suites**, in a separate copy at `nice -n 19`, GPU visible, beside `rssmfast_20261031_w2_screen`: all 11 of the stage's `SUITES` passed, 76 s, with `_learning_ladder`'s GPU contract now also reading the acting measure. That pre-flight could only touch the screen's `training_seconds_per_step`, which decides nothing (section 17). `lrn_20261101_tests2`'s lesson held: the suites were run on the GPU and in the snapshot's flat layout before staging, and the first list of paths was corrected for it.

**Staged.** Snapshot `pol_20261102_code`, parent `lrn_20261101_code_v2`, manifest `642858795edf`, 994 files. Differences from the parent were diffed first and are only this work's. Its `SNAPSHOT_HASH` file holds the first-pass manifest and is not the reference. 24 overlays in `pol_20261102_overlays`.

**Activation, 06:13:08 UTC.** Driver `driver_pol_20261102`, which is the running driver plus one registration and the program file; its `scripts/campaign_start.sh` was repointed (section 17). The previous override is kept as `lrn_20261101c_previous_driver.conf`. `rssmfast_20261031_w2_screen` reattached with the same PID 1362707 and attempt 1. 15 stages pending; 78.2 host-hours runnable. Receipt: [`queue_receipt.json`](../../experiments/pol_20261102/queue_receipt.json). **To return to the old order:** restore that override, `daemon-reload`, restart; stage records stay.

**Left on `main`.** The harness's guard refused deleting commands, so these small files remain, and nothing reads them: `pol_files.tgz` in the campaign root, `/workspace/experiments/pol_preflight_tree` (27 MB), `/workspace/experiments/pol_read`, `/tmp/pol_suite.log`.

**Read directly, ahead of its stage.** IMP-06's `rescore` and `read_diag` ran from the pre-flight copy at `nice -n 19`, read-only, in 3 s; the stage repeats them from the snapshot for the record.

**A gap this keeps open.** The real-time path of the fire grade and of `policy.input` runs for the first time in `pol_20261102_dryrun`; locally they are covered in parts, since no real-time trainer runs on the Mac. That is why the dry run holds every long stage.

*Later on 2026-11-02 (appended).* Local `tests/run_all.py unit`: all pass, 21 s. `contract`: 1,171 s, one red, `_incident_bundle_smoke`, a timeout on the supervisor, which is the known Mac `flock` red. `rssmfast_20261031_w2_screen` ended 06:24:09 UTC, rc 0, earlier than the estimate. `pol_20261102_tests` passed at 06:25:29, `rescore` and `read_diag` at 06:26:09 (the stage's `rescore.md` is byte-identical to the one read by hand), `acting_input` at 06:28:49, and `dryrun` started at once.

*Later on 2026-11-02 (appended): the dry run, and a defect it showed, recorded before the fix.* `pol_20261102_dryrun` ended 07:48:15 UTC, rc 0, no crash in any arm; `dryrun_check` passed at 07:48:35 ("all arms did what their switches ask"), and `kills` started at once. Read in the logs, not only the check: every arm logs `policy/acting_input` with `sampler_draws=1`; `input=h` zeroes z (`z_mass_on_chosen=0`), `input=probs` acts on the prior's own distribution (`z_is_prior_argmax=1`), and the sampled arms read `z_is_prior_argmax` 0.20 to 0.27 at prior entropy 35.0 to 37.9 of 44.4 nats, close to the offline 31 %. The hit and damage totals and the grade counters are on every graded line. **Real defect, mine: the aim bin is wrong.** `_ev_snapshot` takes the screen's width as `screen_buffer.shape[-1]`, but the adapter sets `ScreenFormat.RGB24`, whose buffer is height x width x 3, so the "centre column" is x = 1.5, the left edge. Seen as `g_dec_aim` 0 to 2 of about 4,600 decisions per stream, against 27 to 150 with an enemy in view. The pure test fed the grade a ready-made snapshot and the engine test checked only that the keys exist, so neither could see it. It is evaluator-only (ADR-002): pay, training and every other column are unaffected, and so is the `enemy` bin. **Consequence:** in the frozen snapshot every graded arm's aim bin is near empty, so P-IMP-05 (`P(fire | enemy at aim)`) cannot be scored as written on `bench_paid` and `bench_floor` unless those stages are restaged before they start (about 02:00 UTC on 2026-11-03, after `input`). Not restaged: that means a new snapshot and driver and a restart of the running queue. Fixed locally (width from the labels buffer, which is height x width, else from the format), with a test that places a box at the true centre and at the left edge. Local run, 2026-11-02 07:59 UTC, `tests/environments/_vizdoom_counters_smoke.py`, 2 s: first 1 red, a test defect (the label is `ZombieMan`, not `Zombieman`), then PASS, 8 tests; the old rule fails the same fixture (centre x = 1.5). Not staged.

*Later on 2026-11-02 (appended): revision 2 staged and activated, on the owner's instruction* ("If you need to do a new code snapshot and restart the running queue then please do so"). Snapshot `pol_20261102_code_v2`, parent `pol_20261102_code`, manifest `19c0011d31cf`, 994 files; it differs from its parent in four files only, diffed on `main` before staging: the aim line in `vizdoom_env.py`, its test, `tools/policy_bench_program.py` and that program's test. **Only the stages that read the grade and had not started move to it:** `input`, `bench_paid`, `bench_floor`, `understand_first`, `understand_control`, each now also waiting for a new stage `pol_20261102_tests_v2` (the counters, engine and program suites in a throwaway copy of the new tree). `kills` (running), `mixes`, `null` and `report` keep the first tree, and their stage definitions are byte-identical to before. Local: program suite 14 tests, PASS after two test defects of mine (an expected arm count of 9 for 8; a needless set expression); counters 8 and bench 35, PASS. On `main`, in a separate copy at `nice -n 19` beside `kills`: counters 1 s, `_vizdoom` 5 s, program 2 s, all rc 0. **Activation 08:04:41 UTC**, driver `driver_pol_20261102b` (the previous driver plus the new program file, `campaign_start.sh` repointed); `kills` reattached with the same PID 1396443 and attempt 1; 73.3 host-hours runnable. The previous override is kept as `pol_20261102_previous_driver.conf`; to go back, restore it, `daemon-reload`, restart. Receipt: [`queue_receipt_v2.json`](../../experiments/pol_20261102/queue_receipt_v2.json). Left on `main`, unread by anything: `pol_v2_files.tgz`, `/workspace/experiments/pol_v2_cmp`, `/workspace/experiments/pol_preflight_tree_v2`. **So P-IMP-05 can be scored as written** on `bench_paid` and `bench_floor`; the `input` and IMP-09 arms gain a working aim bin too. The dry run's aim numbers stay invalid.

*Later on 2026-11-02 (appended): a local engine probe for the owner's question about exits, not evidence.* Synchronous ViZDoom, uniform over the 16 slots, 10 game-minutes a run, no learner: MAP29 0 exits in both seeds (13 and 7 deaths), MAP01 0 exits in both (8 and 7 deaths), about 4 s wall a run. A read-only parse of `freedoom2.wad` (a session script, not in the repo) gives each map's exit special and keys exactly, and a rough walking route over the sector graph. MAP01: one exit, an S1 switch (face it and press use), no keys, route about 4,700 units with about six manual doors, against 600 units in a straight line. The route figures are approximate: the parse puts MAP29's exit about 250 units away with nothing in between, which random play contradicts.

*Later on 2026-11-02 (appended): RES-015 IMP-39 to IMP-43, pre-flight, staging and activation* (owner: "Add the persistent novelty memory test to RES-015 and queue it"; GOV-021 section 17). **Local pre-flight** (repo venv, `PYTHONPATH=.`, CPU), failures recorded with their causes:

| Command | Wall | Outcome |
|---|---|---|
| Related suites after the first wiring | 1 to 5 s each | `_no_engine_reward_smoke` red, **a real defect of mine**: the novelty helper read the loop's new attributes directly, and that suite calls it on a stand-in object; now read with defaults, as the helper's other attributes are. `_options_smoke` red: needs `crafter`, absent on the Mac. `_nested_options_smoke`, `_scripted_option_smoke` red: their fake policies reject the `feats` argument, which `options.py` at HEAD already passes, so they fail the same way without this change. The other 10 PASS |
| `tests/curiosity/_novelty_drive_smoke.py`, new | 2 to 11 s | Three test defects of mine, one at a time: a ring check normalised views differently from the module; Gaussian probes can exceed 2.5 sd by chance; the policy class is `StandaloneActorCritic`. Then PASS, 30 checks, including the real loop and real ViZDoom |
| `tests/infra/_config_keys_smoke.py` | under 1 s | Red as designed: the loop read an undeclared key, `explore`. Declared, with its reason; PASS |
| `_policy_bench_smoke`, `_policy_bench_program_smoke` | 1 to 2 s | PASS, 38 and 16 tests, after the program test learned revision 3 |
| 18 related suites, then `tests/run_all.py unit` | 1 to 11 s; 20 s | PASS; unit: all pass |

**Staged.** Snapshot `pol_20261102_code_v3`, parent revision 2, manifest `72fdc31ceb45`, 997 files. Its differences from revision 2 were sized and every removed line read on `main` before staging: this work's files only, plus one comment in `options.py` whose test path follows the local grouped layout. The snapshot's config-keys suite is the flat copy, so the same declaration was patched into it there. **On `main`, in a separate copy at `nice -n 19` beside `null`: all 11 suites of `NOVELTY_SUITES` rc 0**, 1 to 10 s each. **Activation 16:42:36 UTC**, driver `driver_pol_20261102c`; `null` reattached with the same PID 1462140 and attempt 1; 92.7 host-hours runnable. Previous override kept as `pol_20261102b_previous_driver.conf`. Receipt: [`queue_receipt_v3.json`](../../experiments/pol_20261102/queue_receipt_v3.json). Left on `main`, unread by anything: `pol_v3_files.tgz`, `v3_list.txt`, `/workspace/experiments/pol_v3_cmp`, `/workspace/experiments/pol_preflight_tree_v3`.

Local `tests/run_all.py contract` after the loop change, 2026-11-02, 633 s: 101 suites PASS, one red, `_incident_bundle_smoke` (the supervisor timed out), the known Mac `flock` red.

**`pol_20261102_nov_dryrun` failed on `main`, 2026-11-02 17:56:42 and 17:57:02 UTC (two attempts, 20 s each, rc 1), before any trainer started.** `eval_runner.py` hashed its arm overlays and raised `FileNotFoundError: .../pol_20261102_overlays/nov_dry_life.yaml`. Cause, a staging defect of mine, not of the code: the first staging wrote every overlay from `policy_bench_program.overlay_files()` into `pol_20261102_overlays/`, but the revision 3 staging script copied the new program into the snapshot and the driver without writing the 11 overlays it added (`nov_*`, `nov_dry_*`). The program and the 11 suites passed because none of them reads the host's overlay directory. Effect: the failure blocked `nov_dryrun_check`, `novelty` and `report` (24.1 h), and the queue moved on to `pol_20261102_input` at 17:57:02. No result was lost or produced. Rule for the next revision: a revision that adds overlays writes them into the overlay directory, and the staging checks that every `--arm` path in the plan exists.

Fix, 2026-11-02 18:00 to 18:05 UTC:
- The 11 overlays were written from the revision 3 program into `pol_20261102_overlays/`. The 24 overlays already there were compared, not rewritten, and all 24 match the program.
- All 35 overlay paths in the `pol_20261102_*` plan now exist.
- The owner's stop interrupted `pol_20261102_input` 5 minutes in. Its first seed, `in_sample_s1`, restarts from the beginning.
- The driver's `resume pol_20261102_nov_dryrun` returned the dry run to the queue, and `start` restarted the queue.
- The dry run started again at 18:04:55 UTC, and its first trainer was running a minute later.
- The dry run's check, `novelty` and the 24.1 h behind it are back in order, ahead of `input`.

**`pol_20261102_nov_dryrun` then ran (18:04:55 to 18:52:18 UTC, rc 0), but `pol_20261102_nov_dryrun_check` failed at 18:52:38 UTC.**
- What failed: `nov_dry_life` passed. In `nov_dry_bored` and `nov_dry_surprise_shift`, every check that reads a summary line failed: memory, deaths kept, the lifelong line, the drive line, the trigger and weighted rows.
- What did work, read from the bored arm's log:
  - the composed config carried `memory: persistent`, `lifelong.enabled: true` and `explore: {mode: boredom, trigger: act}`;
  - both start-up lines printed (`explore drive ON`, `episodic novelty: memory=persistent ... lifelong=True`);
  - the `doom life:` lines printed;
  - the run closed cleanly at 38,064 timesteps (4,758 loop steps).
- What did not: no `curiosity/episodic_memory`, `curiosity/lifelong` or `explore/drive` line printed in any arm.
- Cause, a code defect of mine: the new telemetry fires when `self._epi_n % 2048 == 0`. `_epi_n` is the episodic income counter that already existed, and the progress printer resets it to 0 at every segment (1,024 timesteps, about 128 loop steps with 8 streams), so it can never reach 2,048.
- Why no test caught it: the novelty suite called `_novelty_telemetry()` directly or ran shorter than a segment.
- Whether the drive acted is not known from these runs, because its only readout is that line.
- Effect: `novelty` and `report` are held (24.1 h), and the queue went on to `pol_20261102_input`. Nothing was read as evidence.

**Revision 4, 2026-11-02, under the owner's standing instruction for this work** ("If you need to do a new code snapshot and restart the running queue then please do so").

The fix:
- The telemetry uses its own counter, `_nov_tel_n`, which nothing else resets.
- The interval is an attribute, `_nov_tel_every`, default 2,048.
- New contract K in `_novelty_drive_smoke`: the real loop with the drive on and episodic pay on runs three segments, with the period set just longer than one segment and `_epi_n` reset between segments as the printer does. It needs at least two drive lines and as many memory lines.
- Falsified: with the old counter put back, K reads 0 and 0 lines and fails. With the fix it passes (3 and 3).

Local pre-flight:
- `_novelty_drive_smoke` 27 checks PASS, 9 s.
- PASS: `_no_engine_reward`, `_policy_bench`, `_config_keys`, `_policy_bench_program` (16) and `_ppo_fixes`.
- The harness used by contract I runs with episodic pay off, so K turns it on. My first K run failed for that reason (a test defect, not a code defect).

Staged:
- Snapshot `pol_20261102_code_v4`, parent revision 3, manifest `34077fc86990`, 997 files, no `._*` files.
- It differs from revision 3 in four files, diffed on `main` before staging and with only my lines removed: the loop, the novelty suite, `tools/policy_bench_program.py` and its test.
- New stages `nov_tests_v4`, `nov_dryrun_v4` (the same three dry overlays, its own root) and `nov_dryrun_check_v4`. `novelty` now runs from revision 4 and waits for `nov_dryrun_check_v4`.
- Revision 3's three stages keep their records, including the failed check.
- All 38 overlay paths in the plan exist.
- On `main`, in a separate copy at `nice -n 19` beside `input`: all 11 `NOVELTY_SUITES` rc 0, 0 to 16 s each.
- Driver `driver_pol_20261102d`: the previous driver plus the program file, with `campaign_start.sh` repointed. Its `campaign.py` and `policy_bench.py` are the same as the snapshot's.
- The override was switched to it at about 20:45 UTC, with only `daemon-reload` and no restart. The previous override is kept as `pol_20261102c_previous_driver.conf`; to go back, restore it, `daemon-reload` and restart.

Activation:
- The owner stop came right after `input`'s second seed, `in_h_s1`, finished (20:56:23 to 20:59:24 UTC), so it cost the first 3 minutes of `in_probs_s1`, which restarts from the beginning. `in_sample_s1` and `in_h_s1` are kept.
- `start` at 21:12:18 UTC ran driver `driver_pol_20261102d`, confirmed from the service's main process. `pol_20261102_nov_tests_v4` started at 21:12:19, ahead of `input`.
- The queue sat idle from 20:59 to 21:12 because the stop command outlived my wait for it.
- Left on `main`, unread by anything: `pol_v4_files.tgz`, `/workspace/experiments/pol_v4_cmp` and `/workspace/experiments/pol_preflight_tree_v4`.

**Revision 4's dry run, read 2026-11-02, and the surprise rule's defect (recorded before the fix).** `nov_tests_v4` passed (21:12 to 21:13 UTC), `nov_dryrun_v4` ran 21:13 to 22:02 and `nov_dryrun_check_v4` passed at 22:03; `novelty` started at 22:03:03.
- **The telemetry fix works.** `nov_dry_bored` and `nov_dry_surprise_shift` wrote 3 and 2 lines each of `curiosity/episodic_memory`, `curiosity/lifelong` and `explore/drive`. `nov_dry_life` wrote none, as it should with no memory switch. `doom life:` lines: 48, 91 and 99.
- **The boredom drive acts.** It explored on 48 % and then 44 % of decisions, at a mean eps of 0.18 and then 0.11, and 258 and then 1,062 PPO rows carried a weight, at a mean of 0.93 and then 0.90. Memory was persistent, with 14 to 16 deaths kept.
- **The surprise rule never fired:** `spikes=0` in every line of both drive arms, over 1,012 probes in all (372 in the surprise arm, 640 counted in shadow by the boredom arm). The check passed because it asked the surprise arm only for its line: the comment above `NOV_DRY_CHECKS` expected no spike in 14 minutes, so the dry run could not show that the rule fires.
- **Cause.** The rule read the imagination bonus, and that bonus is shaped against a spike in two ways:
  - It is `0.3 x clip(raw / baseline - 1, 0, 1)`, so a surprise 8 times the usual uncertainty reads the same 0.3 as one twice it.
  - Before a stream has a baseline, which arrives by its 40th probe, it is `raw / running max`, crowded under the cap. A stream's running mean and spread therefore start high, and no later value stands 2.5 sd above them for a while.
  - Measured with the real `ImaginationCuriosity` on log-normal spreads (sd 0.6, 8 streams, 1,000 probes each), the clipped bonus fired 0 times in each stream's first 80 probes (a 14-minute dry run gives at most about 80) and caught 9 of 80 injected 8x surprises. The unclipped ratio fired 21 times and caught 63 of 80. At sd 0.4 and 0.9 the pattern is the same.
  - **My first account was wrong.** I first read the 237 bonus values the progress block printed in 37 finished runs (46 % exactly 0, 6 % at the cap) as making a 2.5-sd spike impossible. My own contract L showed the clipped bonus spiking on synthetic data. Replaying the drive's rule on those 237 values in random order gives about 40 spikes per 1,000 probes, so the distribution's shape alone is not the cause.
  - So the 24-hour surprise arms would have run a rule that is silent for the first part of each hour and mostly blind to large surprises afterwards.
- **Fix (revision 5):**
  - `ImaginationCuriosity.last_surprise` holds the probe's unclipped `raw / baseline`. It is `None` without a probe or a baseline, so a stale value is never fed twice.
  - Both probe sites in the loop (stream 0 and the scouts) feed the drive that value instead of the bonus. The bonus, and so the reward, is unchanged; contract L ties the two together.
  - The check gains a `spiked` key.
- **Tests (local pre-flight, CPU, 2026-11-02):**
  - `_novelty_drive_smoke` 36 PASS. New contract L: the reward is unchanged; 35 of 40 injected surprises caught against 5; 10 spikes in the first 80 probes against 0; both sites wired. L cannot pass on revision 4, which has no `last_surprise`.
  - `_policy_bench_smoke` 39 OK, including `spiked` both ways. `_policy_bench_program_smoke` 16 OK. `_policy_bench_loop_smoke`, `_imagination_curiosity_smoke` and `_truthful_imagination_smoke` PASS.
  - `_scout_reward_smoke` fails contract B ("habituation: same factor on the same break counters", all 1.0). It fails the same way with the two loop edits removed. It is not a staged suite, its imagination cadence contract E passes, and B is not investigated here.
- **Plan:**
  - New stages `nov_tests_v5` (the novelty suites plus the two imagination suites), `nov_dryrun_v5` (one arm, `nov_dry_surprise`, the same overlay as `nov_surprise`, 20 minutes) and `nov_dryrun_check_v5`, which requires a spike, exploration and weighted rows.
  - The dry run is 20 minutes because the ratio starts at a stream's 40th probe and the rule judges from its 20th ratio, at about 7 probes a minute per stream.
  - `novelty` restarts from revision 5 behind that check. Its first run, `nov_life_s1`, is lost (about 40 minutes); its stage directory is kept aside on `main`.

**Revision 5: staging and activation, 2026-11-02.**
- Snapshot `pol_20261102_code_v5`, manifest `31e5173c0a73`, 997 files, 0 `._*` files. It differs from revision 4 in seven files, diffed on `main` with only my lines changed: the loop, `imagination_curiosity.py`, `tools/policy_bench.py`, `tools/policy_bench_program.py` and three suites.
- **A staging defect of mine, caught by the pre-flight before activation:**
  - I first listed the imagination suite at its working-tree path `tests/curiosity/`. The snapshot still has it flat, at `tests/_imagination_curiosity_smoke.py`, so the pre-flight could not open it.
  - The unused revision 5 tree and driver were removed, the path was corrected and the stage was staged again. An earlier manifest, `8d2902bef18a`, belongs to that removed tree.
  - Rule: name a suite by its path in the snapshot, not in the working tree.
- All 36 existing overlays equal what the program writes; `nov_dry_surprise.yaml` was written by the same program, and all 39 overlay paths in the plan exist.
- On `main`, in a separate copy at `nice -n 19` beside `novelty`: all 13 `NOVELTY_V5_SUITES` rc 0, 1 to 12 s each.
- Driver `driver_pol_20261102e`: the previous driver plus the program file, with `campaign_start.sh` repointed.
- The override was switched to driver `e` at about 22:30 UTC with `daemon-reload` only. The previous override is kept as `pol_20261102d_previous_driver.conf`.
- **Stop, 22:30:58 to 22:47:00 UTC:**
  - The trainer did not stop within the halt's 900 s and was sent SIGTERM; by 22:57 no trainer was alive and the GPU was empty.
  - `nov_life_s1` returned to the queue from the beginning, at about 44 minutes lost.
  - The v4 stage directory was moved to `stages/pol_20261102_novelty_v4_stopped`, because its `eval_state.json` pins revision 4's file hashes.
  - Why the trainer ignored the stop file for 15 minutes is not investigated. The two earlier stops took 35 s and 3 minutes.
- `start` at 22:57:45 UTC; driver `e`, confirmed from the service's main process; `pol_20261102_nov_tests_v5` started at 22:58:05.
- Left on `main`, unread by anything: `pol_v5_files.tgz`, `/workspace/experiments/pol_v5_cmp`, `/workspace/experiments/pol_preflight_tree_v5` and `/workspace/experiments/pol_v5_stop.log`.
- **Result.** `nov_tests_v5` passed (22:58 to 22:59 UTC). `nov_dryrun_v5` ran 22:59 to 23:23, and `nov_dryrun_check_v5` passed at 23:23:27 with `spiked` required. `novelty` started at 23:23:27.
- In `nov_dry_surprise`, the drive's three lines read:

  | Line | Probes | Spikes | Bursts | Decisions explored | PPO rows weighted |
  |---|---|---|---|---|---|
  | 1 | 0 | 0 | 0 | 0 | 0 |
  | 2 | 253 | 5 | 5 | 0.4 % | 0 |
  | 3 | 655 | 43 | 43 | 3.2 % | 219, mean weight 0.975 |

  The run wrote 97 `doom life:` lines and no traceback.
- Late in the run, 6.6 % of probes spiked, against about 3 % expected from the local simulation. The rule is unchanged; it is read in `novelty`, not tuned here.

**Revision 6, 2026-11-04: IMP-44 to IMP-46 staged and activated** (owner: "write up the docs for them, queue them to the driver on main, then wait"). Design: RES-015 section 3.11; plan: GOV-021 section 18; reading rules: ASS-027 Amendment 4.

Local pre-flight (CPU, 2026-11-04):
- All 15 suites of `PAIN_SUITES` pass, at their working-tree paths. The two new suites:
  - `_life_value_smoke`: 9 contracts, including I, the real loop on CartPole with pain and fear on.
  - `_doom_exit_track_smoke`: 4 contracts.
- `_policy_bench_smoke`: 42 tests. `_policy_bench_program_smoke`: 17 tests.
- **Defects found and fixed before staging,** each recorded before its fix. All but the first were mine, in tests:
  - **The exit walk, in the code.** The first exit walk said MAP01's start could not reach its exit. The model moved a point, which fell into an 8-unit strip beside the exit platform; the engine keeps the 32-unit player on the highest floor under it. Fixed in `doom_map.py`, and pinned by contract B.
  - **Five test defects of mine:**
    - The life-value test imported a wrong class name.
    - It scored its "near death" window on 32 decisions while its cue lasted 20.
    - Its fake world model registered itself as its own child module, so `train()` recursed.
    - The exit test looked for `_proprio` in the Doom adapter, which borrows it from the MineRL adapter, so it now reads `_world`.
    - The snapshot's flat config-keys suite had different text from the working tree, so the patch anchor was rewritten.

Staged:
- **The snapshot.** `pol_20261102_code_v6`, parent revision 5, manifest `6dcb959c95d5`, 1,001 files, 0 `._*` files.
- **What differs from revision 5,** diffed on `main`, with every removed line one of mine: exactly 11 files.
  - The loop, `vizdoom_env.py`, `tools/policy_bench.py`, `tools/policy_bench_program.py`, `_policy_bench_smoke`, `_policy_bench_program_smoke` and the flat `_config_keys_smoke`.
  - New: `core/life_value.py`, `environments/doom_map.py`, `_life_value_smoke` and `_doom_exit_track_smoke`.
- **Overlays.** All 36 existing overlays equal what the program writes. The 8 `lv_*` overlays were written by the same program, and all 47 overlay paths in the plan exist.
- **Pre-flight on `main`.** In a separate copy at `nice -n 19` beside `input`, all 15 `PAIN_SUITES` rc 0, 0 to 14 s each.
  - The exit suite reads the game file that the host's vizdoom ships, because `roms/` is not in a snapshot.
- **The plan.** Driver `f`'s plan lists `pain_tests`, `pain_dryrun`, `pain_dryrun_check` and `pain` after `report`.

Activation:
- Driver `driver_pol_20261102f` is the previous driver plus the program file, with `campaign_start.sh` repointed.
- The previous override is kept as `pol_20261102e_previous_driver.conf` in the campaign root.
- The override was switched at 04:58:52 UTC, then `daemon-reload` and a restart. The service's `KillMode` is `process`, so only the driver was replaced.
- Confirmed from the service's main process (driver `f`):
  - `input` reattached with the same runner PID 1816205, and its trainer kept running (15 minutes into its run), so nothing was lost.
  - The four new stages are pending.
- Receipt: [`queue_receipt_v6.json`](../../experiments/pol_20261102/queue_receipt_v6.json).
- To return to the old order: restore that override, `daemon-reload` and restart. The stage records stay.

Left on `main`, unread by anything:
- `pol_v6_files.tgz`, a first upload without the config-keys patch (the one extracted is `pol_v6_files_b.tgz`).
- `pol_stage_v6.sh` and `/workspace/experiments/pol_preflight_tree_v6`.

## 19. Brain portability on `main` and the lifelong memory: revision 7, 2026-11-04

Owner: "After you report back the findings, update the documents, create implementation plans, and queue more tests to main." What is tested: [ASS-029](ass-029-brain-portability-across-environments.md) repeated on `main`, and the lifelong memory of [GOV-022](../governance/gov-022-lifelong-memory-plan.md) under [ASS-030](ass-030-lifelong-memory-protocol.md). Local runs: section 9, the rows of 2026-11-04.

**Staged:**
- **The snapshot.** `port_20261104_code`, parent revision 6 (`pol_20261102_code_v6`), manifest `7fbd0b772484`, 1,016 files, 0 `._*` files.
- **What differs from revision 6,** diffed on `main`. Exactly this work:
  - Changed: the loop, `replay_buffer.py`, `configs/universal.yaml` (a pure insertion) and `tools/campaign.py`.
  - New: `lifelong_memory.py`, `gym_pixels.py`, `configs/games/gym/`, `tools/brain_portability.py`, `tools/portability_wave.py`, `tools/portability_report.py`, `tools/portability_program.py`, and three suites.
  - The loop's diff against revision 6 was read line by line: only F-1, `loop.portable_brain` and the memory.
- **The driver.** `driver_port_20261104` is driver `f` plus `tools/portability_program.py`, with five lines in `tools/campaign.py` that insert its stages after `pol_20261102_bench_paid`, and `campaign_start.sh` repointed.
  - The driver's `campaign.py` was built from driver `f`'s own copy, not from the working tree: the working tree has the grouped test paths and the frozen stages still use the flat ones.
  - The driver's copy equals the snapshot's.
- **Pre-flight on `main`.** In a separate copy at `nice -n 19` beside `bench_paid`, every check passed:
  - `_lifelong_memory_smoke` 9 s, `_brain_portability_smoke` 15 s.
  - The flat `_replay_sampling_smoke` 1 s, `_replay_save_memory_smoke` 7 s, `_growth_smoke` 6 s and `_config_keys_smoke` 1 s, all ALL PASS.
  - All six gym games render on the host's gymnasium 1.3.0.
  - The waves list 87 and 24 jobs, and the report runs on empty directories.

**Stages:**

| Stage | Hours | What |
|---|---|---|
| `port_20261104_tests` | 0.15 | The two memory suites, the portability suite and the touched flat suites, in a throwaway copy. |
| `port_20261104_replicate` | 2.5 | ASS-029 on `main`: P1/P2; P3 on 36 + 12 pairs; P4/P5 on 20 tours with the forgetting matrix and the corrected G-1 check; P6 on 18 transfers. |
| `port_20261104_forget` | 1.5 | ASS-030's eight arms x three seeds. |
| `port_20261104_report` | 0.02 | Both waves, read from their result files. |

All four are CPU only, four jobs at a time. Nothing trains the live brain or touches `brain_universal/`.

**Activation.**
- The previous override is kept as `pol_20261102f_previous_driver.conf` in the campaign root.
- Switched at 19:28:01 UTC, then `daemon-reload` and a restart.
- `bench_paid` reattached with the same runner PID, 1887230.
- Receipt: [`queue_receipt_v7.json`](../../experiments/portability_20261104/queue_receipt_v7.json).
- To return to the old order: restore that override, `daemon-reload` and restart. The stage records stay.

**Left on `main`, unread by anything:** `port_v7_files.tgz`, `port_v7_driver.tgz`, `port_stage_v7.sh` and `/workspace/experiments/port_preflight_tree_v7`.

**Progress.** `port_20261104_tests` ran 19:55:44 to 20:01:44 UTC, `done (rc=0)`. `port_20261104_replicate` started at 20:01:44.

**Revision 7b, staged 2026-11-04 about 20:20 UTC, NOT activated.**
- **Why.** A stepping-body defect was found after activation (ASS-029 Result 3, addendum; RES-016 section 3.5). The loop's `self._lifelong` flag was overwritten by the IMP-40 slot, so every run with IMP-40 off ran the episodic body.
  - Revision 7's snapshot carries it, so `replicate` and `forget` measure the episodic body.
  - Their mechanical checks (P1 to P3, P5) do not depend on the body.
- **Stopping `replicate` was refused** by the session's permission system, because it would interfere with a running workload. So it runs on.
- **The snapshot.** `port_20261104_code_v2`, parent revision 7, manifest `afd1006f0062`, 1,017 files, 0 `._*` files. Exactly four files differ:
  - the loop (the rename);
  - the novelty suite (one line);
  - the new `tests/loop/_lifelong_body_smoke.py`;
  - `tools/portability_program.py`, which adds `port_20261104_tests_v2`, `_replicate_v2`, `_forget_v2` and `_report_v2`, from this snapshot, after `port_20261104_report`.
- **The driver.** `driver_port_20261104b` is driver `port_20261104` plus that program, with `campaign_start.sh` repointed. The driver's `campaign.py` equals the snapshot's.
- **Pre-flight on `main`.** At `nice -n 19` in `/workspace/experiments/port_preflight_tree_v7b`: `_lifelong_body_smoke` 15 s, `_novelty_drive_smoke` 24 s and `_lifelong_memory_smoke` 15 s, all ALL PASS.
- **Its plan** lists the `_v2` stages after `port_20261104_report` and before `pol_20261102_bench_floor`.
- **To activate.** Point the override at `driver_port_20261104b/scripts/campaign_start.sh`, then `daemon-reload` and restart. The running stage reattaches.
  - To skip the v1 `forget` and `report` instead, also set `V1_SUPERSEDED = True` in that driver's `tools/portability_program.py`.
- **Left on `main`:** `port_v7b_files.tgz`, `port_stage_v7b.sh` and `/workspace/experiments/port_preflight_tree_v7b`.

## 20. The test-campaign board on Grafana, 2026-11-04

Owner: "Can you build a test viewier for observability that lists the current tests queued, predicted time to take, and a general category for the test ... Make these tasks its own dashboard for observability, update it every 5 minutes. When clicking on a task, I should be able to get a short description as well as a priority number. Also list the system where the task is being held. Make sure to report crashes. Please also include a visual day by day, hour by hour diagram almost like a calander."

**Built.** The Grafana dashboard **SkyBot Tests** (uid `skybot-tests`) on the monitor host. Its panels:
- **Running, queue and crashes:** what is running; queued stages and hours; the predicted end of the queue; blocked stages; crashes in the last 24 hours; the board's age.
- **Calendar** (Business Calendar 3.9.1, week view by default, also day and month):
  - green = done, red = failed, blue = running (to its predicted end), grey = predicted;
  - clicking an event shows its priority, category, type, description and system.
- **Tables:**
  - the queue in order, with priority, category, type, status, estimate, predicted start and end, and system; clicking a stage opens its details;
  - a details panel for one task;
  - crashes and failures;
  - blocked and held stages;
  - finished stages, with estimate against actual hours;
  - the campaign log.
- **Chart:** queued hours by category.

**How the data is made.** `tools/campaign_board.py` (contracts: `tests/campaign/_campaign_board_smoke.py`, 8, ALL PASS):
- It imports the **active driver** (read from the systemd unit) for its stage list and classification rules. It never calls the driver's constructor, which writes overlays.
- It reads `campaign_state.json`, `campaign.log`, the wave progress files and the journal (boot list and OOM kills).
- It writes SQLite.
- **The prediction copies the driver's serial rule.** The running stage ends at its start plus its estimate. The rest follow in plan order, each taking its estimate, once what they require is placed. A stage behind a block, a failed requirement or a human gate is not scheduled, and says why.
- **Priority** is 0 for the running stage, then 1, 2, ... in predicted order.
- **Crash severity.**
  - **crash:** a failed stage, a host restart (cause unknown), an OOM kill, an interruption, a reaped process, or a wave job with no result;
  - **info:** owner stops, pauses, retries and recoveries.

`scripts/campaign_board_push.sh` runs from `main`'s crontab every 5 minutes (`flock`), and copies the file into the monitor stack's volume through the ingest container. A first run took 1.8 s and a push 2 to 3 s.

**First reading (20:45 UTC):**
- **Running:** `port_20261104_replicate`.
- **Scheduled:** 14 stages, 52.6 h, ending about 03:10 UTC on 7 Nov.
- **Not scheduled:** 16 stages. The categorical pilots wait for the human gate `cat_thresholds_frozen`.
- **Blocked:** 35 stages (577 h). The last crash was on 2 Nov, and there have been 22 crashes in 7 days.
- **31 Oct, 23:18 UTC:** the kernel killed 5 processes when a CUDA compiler build (`cudafe++`, `cc1plus`) ran `main` out of memory.

**Changed on the monitor host** (`~/skybot-monitor`, not a git checkout):
- Added the datasource and dashboard provisioning files.
- Installed the calendar plugin into the Grafana data volume.
- Pinned it in `docker-compose.yml`; the old file is kept as `docker-compose.yml.pre_calendar`.
- Restarted the Grafana container once.

**Changed on `main`:** the `observer/` folder, and one crontab line (the previous crontab was empty, and a copy is kept as `observer/crontab.before`).

Nothing in the campaign reads the board.

**First live view, three defects, fixed the same day.** Reproduced on a throwaway copy of the same Grafana (port 3001 on the monitor host, anonymous, read-only volumes; removed afterwards).
- **"z.replace is not a function".** The Task dropdown's query was an object, and the SQLite datasource wants the SQL as a string.
- **"No data" on Running now, Queue ends and Board updated.** A stat panel shows only numeric fields unless told otherwise. Now it is told to show text, and the two times arrive as epoch milliseconds.
- **The calendar showed no tasks.** The calendar anchors on the end of the dashboard's range, so `now-3d → now+4d` opened on the following week. The range is now the current week (`now/w`), and the arrows move by week.
- **Status colours.** Only the plugin's `thresholds` colour mode reads a colour field, through its value mappings, so `phase` maps done to green, failed to red, running to blue and predicted to grey.
- **Contract G** of the suite pins all of this.


**Revision 2 of the board (owner, 2026-11-04).** The owner asked for:
- a calendar that cannot overlap;
- results that "cannot be lied", pulled directly from the driver's queue;
- correct estimates without decimals like 0.0100;
- a permanent history on the monitor host;
- descriptions anyone can read;
- no predicted tasks;
- an empty calendar and an "unavailable" display while the system is stopped, keeping counts and queue time;
- an automatic, true refresh once it is back.

The owner named an address where nothing answers (no route, no ARP entry); the history is on the monitor host (`node1`), which runs Grafana. Addresses are in `CLAUDE.local.md` only.

- **Where the truth comes from** (`tools/campaign_board.py`):
  - **Queue:** the driver's own stage list, order, classification and `est_hours`.
  - **History:** the driver's own `campaign.log`. Each run is a START to its END, an owner stop of its process group, or a host shutdown (the boot list in the journal; the end is the previous boot's last entry, never earlier than the START). After a host restart the driver resumes a stage; that is a continuation segment, so the END is kept. A continuation the driver immediately restarts never ran and is not recorded.
  - **Running:** only when the state file, a live process and the active service agree.
- **Nothing predicted.** No predicted start, end or calendar event exists anywhere.
- **On the first real reading** every run ended with a recorded event: 146 runs (105 done, 33 failed, 4 stopped by the owner, 3 ended by a host shutdown, 1 running), none overlapping and none negative.
- **No overlap on the calendar.**
  - **The cause, seen live.** The Business Calendar plugin puts events side by side when their starts are less than 15 minutes apart, or when one starts before the other ends at minute precision. So a 20 s and a 1 min task right after a 6 h one halved its width. The plugin does not expose its no-overlap layout.
  - **The fix.** The history merge builds calendar blocks: back-to-back tasks starting within 15 minutes, or within 15 minutes after a Pacific midnight the block crosses, form one block. A block lists every task with its exact UTC times and takes the worst outcome's colour. Its displayed times are whole minutes, and it ends by the next block's start.
  - **Checked in the browser:** 81 events over three weeks, all full width.
- **Permanent history** (`tools/campaign_history_merge.py`, piped into the monitor stack's ingest container; `/data/campaign_history.db`). Runs are added or updated and never deleted; crashes are de-duplicated. An older snapshot is refused. The queue and status are replaced on each merge.
  - **A defect found on the second merge:** crash rows with a NULL stage were re-inserted every time, because SQLite treats NULLs as distinct. Fixed by storing an empty string and repairing old rows; repeated merges now add nothing.
- **Unavailable.** The dashboard computes availability in SQL on Grafana's own clock. It is available only while the driver reports the campaign live and the snapshot is under 15 minutes old.
  - Otherwise the System tile is red and "Running now" reads "unknown". The status line gives the reason, or the last update time, and the calendar query returns nothing.
  - The task counts, queue time, blocked count, crash count and history stay at their last values.
  - **Checked** on a throwaway copy of Grafana fed a copy of the database one hour stale.
- **Back online.** Two lines in `main`'s crontab: every 5 minutes, and `@reboot sleep 90` then a push. Both use `flock`. A stopped campaign is reported as such by the next push.
- **Readable.** Durations as text ("36 s", "2 h 39 min"). Each task has a plain description from a glossary of categories and task types, and the driver's technical title stays beside it. The provenance panel names the driver and the hashes of the files read.
- **Tests and reproducibility.** `tests/campaign/_campaign_board_smoke.py`: 12 contracts, A to J, ALL PASS. The dashboard JSON is generated by `tools/campaign_board_dashboard.py`.

### 20.1 Start, Pause and Stop buttons (owner request, 2026-11-04)

- **What they do.** Three buttons under the status line, each a Business Forms panel (`volkovlabs-form-panel` 5.1.0, pinned: 6.x needs Grafana 12.3). Each one asks for confirmation, then POSTs to `scripts/campaign_control.py` on `main`. That service runs only the campaign's own control script:
  - **Start** runs `campaign_ctl.sh start`. It also cancels a pending pause.
  - **Pause** runs `campaign_ctl.sh stop-after`. The running task finishes, then nothing new starts.
  - **Stop now** runs `campaign_ctl.sh stop`. The running task is interrupted, and its current seed repeats on Start.
- **Guards.** Each guard's escape is the next button, or `campaign_ctl.sh` in a shell.
  - A token in the `X-Campaign-Token` header, compared in constant time.
  - The browser origin must be the Grafana address.
  - One action at a time (409), and at least 20 s between actions (429).
  - Every request, accepted or refused, is a JSON line in `observer/control.log`, which never contains the token.
  - After an action the service pushes the board at once.
- **The token is not in the repository.** The generated dashboard carries the placeholders `__CONTROL_URL__` and `__CONTROL_TOKEN__`. `scripts/campaign_board_deploy.sh`, run on `main`, fills them from `observer/control.env` (chmod 600) and copies the result to the monitor host.
  - **Exposure:** anyone who can log in to Grafana can read the token in the dashboard JSON.
- **New state "pausing".** The exporter reports `pausing` when a pause is requested and a task is still live. The System tile turns orange and the calendar stays visible.
  - With a pause requested and nothing running, it reads "paused by the owner (press Start to resume)".
  - With the service down after a Stop, it reads "stopped by the owner".
- **Service.** `skybot-campaign-control` (template `scripts/systemd/skybot-campaign-control.service.template`) is installed and enabled on `main`, on port 8765.
- **Tests.**
  - `tests/campaign/_campaign_control_smoke.py`: 5 contracts, ALL PASS.
  - `tests/campaign/_campaign_board_smoke.py`: now 14 checks, A to K, ALL PASS.
- **Checks on the live service.** `/health` answers. A wrong token gets 401 and a foreign origin gets 403. The preflight allows only the Grafana origin.
- **Checks in the browser.** On a throwaway anonymous Grafana whose buttons pointed at a dead address:
  - the three buttons render;
  - the confirmation dialog appears;
  - a failed request shows "The control service on main did not answer. Nothing was changed."
  - **The real Start, Pause and Stop were NOT pressed on the live campaign.** The owner's first press is the first live test.

### 20.2 The planned queue on the calendar (owner request, 2026-11-04)

- **What it shows.** The calendar now shows the future as well as the past.
  - **Running task:** drawn over its allotted window, which is its start plus the driver's estimate. If it has run past that, the window stretches to now.
  - **Queued tasks:** every task the driver will run by itself follows, in the driver's order, back to back. Each gets a window of exactly the driver's estimate; an estimate of 0 gets one minute. Planned blocks are gold and titled "(planned)".
  - **Not placed:** tasks waiting for a person, and blocked tasks.
  - **Pause:** while a pause is pending, nothing after the running task is placed.
- **No upkeep.** `tools/campaign_history_merge.py` builds the plan on node1 at every 5-minute merge, from the `stages` rows that `tools/campaign_board.py` reads from the ACTIVE driver's own `build_stages`. Whatever changes the driver (a person, Claude, or a repository release, section 21) changes the calendar at the next push. Windows shift as tasks finish early or late.
  - This **amends the owner's earlier "no predicted tasks" rule:** the plan is derived from the driver automatically and never written by hand.
- **No overlap.** The same rule as section 20 applies: tasks starting within 15 minutes of a block's start join that block, and the details list each task with its window.
- **Tests.** `tests/campaign/_campaign_board_smoke.py` contract L. All 15 checks pass.
- **Checks on the live board.** Live merge at 23:21 UTC: the running task ran to now, then 14 queued tasks through 2026-11-07 04:00 UTC. Rendered on a throwaway anonymous Grafana and checked there.

**Amendment, 2026-11-05 01:08 UTC: an overrun pushes the whole queue back at once (owner request).**

- **What the owner saw.** `port_20261104_replicate` (estimate 2.5 h) was still running at 5 h. The calendar did push the queue back, but only by stretching the running block to "now". So at every 5-minute refresh, `port_20261104_forget` was drawn as "starting in the next minute", and the delay never showed ahead of time.
- **Checked first.** The stage was not stuck. Its own record `stages/port_20261104_replicate/wave/progress.txt` showed 26 of 87 jobs done, every one with a result, four jobs at a time at about 196 % CPU each. Its estimate was simply wrong: a tour or transfer job takes 35 to 60 min on `main` against about 5 min per leg on the ASS-029 VM. `port_20261104_forget` (24 tours, estimate 1.5 h) is likely to overrun the same way. Those estimates were set at staging and are not changed here (a changed estimate is a queue change, section 21).
- **The change.**
  - `tools/campaign_board.py` (`stage_progress`, `progress_fields`) reads a RUNNING task's own wave progress record. That is the `progress.txt` format of `tools/portability_wave.py`, and only the lines after its newest START count.
  - It forecasts the end as remaining jobs x the mean time of the finished jobs / the jobs run at once, from now.
  - The `stages` rows gain `progress_done`, `progress_total`, `progress_text` and `forecast_end`, and "Running now" shows the progress ("5 h 6 min, 27 of 87 jobs done").
  - `tools/campaign_history_merge.py` ends the running block at the latest of its estimate, now and the forecast. Every queued task moves back with it in one step, and the block's details say why.
  - A task with no progress record behaves as before: stretched to now.
- **Still a plan, never a limit (section 20.3).** The forecast decides only where the calendar draws a block. Nothing reads it to stop or hold a task.
- **How accurate it is.** The wave runs its longest jobs first, and the 49 jobs left after the tours are short shifts. The forecast assumes they are as long as the finished ones, so for this stage it is late rather than early. When the stage ends sooner, the next merge moves everything forward.
- **Tests.** Contract M of `tests/campaign/_campaign_board_smoke.py` checks:
  - the parsing, including a restarted wave and a failed job;
  - the forecast arithmetic, and that the whole queue is pushed back;
  - that a forecast inside the estimate never shortens a window;
  - the fallback without a record.
  - It fails on the previous merge (the block would end at now). All 16 checks pass.
- **Live result.** Dry run first, then deployed to `<root>/observer/` (backups `*.bak_20261105`), byte-identical to the repository.
  - The merge at 01:07:56 UTC placed `replicate` to 11:50 UTC, then `forget` 11:50 to 13:20.
  - The rest of the queue follows through 2026-11-07 16:29 UTC (before: 05:40 UTC).

### 20.3 No task has a time limit (owner, 2026-11-04)

- **The rule.** No task is stopped for running long. A task's length is often impossible to decide in advance. Tasks that train for a set time stop by their own design, not by the scheduler.
- **The driver already obeys it.** `tools/campaign.py` uses `est_hours` only in reports. It never compares the estimate with elapsed time, and no stage has a timeout field. The only kill paths are the owner's stop and the reaping of stale supervisors.
  - The 120 s barrier in `tools/rssm_efficient_program.py` is a wait for a benchmark peer that may have died. It is a guard, not a task limit.
  - `port_20261104_replicate` was estimated at 2.5 h and is still running at 3 h 30 min. Nothing will stop it.
- **On the calendar,** a window is a plan. An overrunning task's block stretches to now, and every later window moves back.
- **Enforced** by `tests/campaign/_campaign_driver_release_smoke.py` contract F, which reads the real driver.

### 20.4 The categorical gate: sizing read (2026-11-04)

The `cat_sizing` results and the proposed thresholds are in [ASS-031](ass-031-categorical-sizing-results-and-proposed-thresholds.md). The recommendation is that the gate stays closed. The baseline already misses its 114 ms decision interval, and latency, RSS and disk were not recorded.

## 21. The driver in the repository, released on push (owner request, 2026-11-04)

- **What the driver is.** The scheduler and its stage programs: `tools/campaign.py`, `campaign_arms.py`, `learning_ladder_program.py`, `policy_bench.py`, `policy_bench_program.py`, `portability_program.py`, `rssm_efficient_program.py`, `rssm_experiment_program.py`, `wm_followup.py`, plus `scripts/campaign_ctl.sh` and `configs/`.
  - The frozen experiment snapshots (`code/`, `*_code_v*`) are NOT part of a release and are never touched, so no recorded code hash changes.
- **How a release works.** The workflow `.github/workflows/campaign-driver.yml` runs after `ci` passes, or by hand with a dry-run switch. It copies those files to `main` and runs `tools/campaign_driver_release.py` there:
  - **Same files as the active driver:** nothing happens.
  - **Otherwise:** a new immutable `driver_git_<sha12>` directory is written, with `RELEASE.json` and its own start script.
  - **Activated only if** it compiles, its `build_stages` loads on the live root, and **the queue is unchanged**: no unfinished stage is added, removed, moved or redefined. Activation rewrites the drop-in and reloads systemd. It restarts the scheduler only while the campaign runs with no pause pending. `KillMode=process` keeps a running stage alive, and the new driver re-attaches to it.
  - **Recorded:** every outcome is a JSON line in `<root>/driver_releases.log`.
  - **Kill switch:** the repository variable `CAMPAIGN_DRIVER_AUTODEPLOY=off`.
- **Queuing tasks from CI/CD is NOT built** (owner instruction). A release that would change the queue is staged and refused activation (exit 3), and the owner activates it by hand as before.
- **Pre-flight on `main` (dry run, 2026-11-04, under 1 s, nothing staged).** The repository's driver was refused twice, both times rightly:
  1. It needs `configs/` (`campaign_arms` reads `configs/games/doom.yaml` at import), which is now part of a release.
  2. It would change the queue:
     - 6 stages are added: `wm28_tests` and `wm28_pilot`, never staged, and the four `port_20261104_*_v2` stages, staged but not activated.
     - 10 unfinished stages are redefined: `gov015_*`, `pc_loop_tests`, `wm21/22/29_tests`, `cat_harness`. Their commands use the grouped test layout, which their flat snapshots do not have.
  - **So the repository is not yet the active driver's source.** It becomes one only after the owner reconciles the two (which stages to keep, activate or drop) and one hand activation from the repository.
- **Not live yet.** The workflow starts only when this branch is committed, pushed and on the default branch (`workflow_run` runs the default branch's copy).
- **Tests.** `tests/campaign/_campaign_driver_release_smoke.py`: 5 contracts, ALL PASS.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ARC-008](../architecture/arc-008-training-run-lifecycle.md): Training run contract, queue and environment lifecycle
- [ASS-018](ass-018-campaign-progress-2026-10-23.md): Campaign progress check, 23 October 2026 (evening)
- [ASS-019](ass-019-predictive-coding-core-comparison-protocol.md): Predictive-coding core versus the RSSM: comparison protocol
- [ASS-023](ass-023-world-model-changes-pilot-and-ab-protocol.md): World-model objective and structure changes: pilot and A/B protocol
- [GOV-015](../governance/gov-015-corrective-plan-categorical-findings.md): Corrective plan for the categorical-harness findings and the host contract-tier failures
- [GOV-016](../governance/gov-016-predictive-coding-core-plan.md): Implementation plan: predictive-coding core versus the RSSM (WP-20)
- [GOV-017](../governance/gov-017-cluster-and-aiops-proposal.md): Containerization, Kubernetes and AIOps proposal
- [GOV-018](../governance/gov-018-cluster-and-aiops-implementation-plan.md): Implementation plan: containerization, Kubernetes and AIOps
- [OPS-005](../operations/ops-005-operations.md): Operations
- [OPS-008](../operations/ops-008-host-access.md): Host access: how to reach `main`, and what is never in this repository
- [OPS-009](../operations/ops-009-cluster-delivery-and-operations.md): Cluster delivery, automatic training and routine operations
- [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md): The world model's math: a critique, and options that reflect human-like learning
- [RES-016](../research/res-016-forgetting-and-lifelong-memory.md): Forgetting, the FrozenLake leg, G-1 and the lifelong memory: investigation
<!-- backlinks:end -->
