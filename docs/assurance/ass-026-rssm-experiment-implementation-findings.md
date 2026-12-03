# RSSM experiment implementation: findings and outstanding host evidence

> **Document control:** ASS-026 · Assurance / implementation findings · **State:** Record; revision 3 queued after a false stop (section 6), learning evidence pending · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:** owner 2026-10-30, implement every recommendation in two RSSM reviews and compare with the current design on `main`. Plan: [GOV-020](../governance/gov-020-rssm-experiment-program.md). Frozen prospective procedure: [ASS-025](ass-025-rssm-experiment-protocol.md). Campaign and local test register: [ASS-013](ass-013-unattended-test-campaign.md). This record follows implementation; it does not rewrite a prediction after a result.

## 1. Findings and corrections before new host data

| Finding | Error or limitation | Implementation / evidence | Remaining evidence |
|---|---|---|---|
| RX-01 | Enabling multiple ideas together would confound attribution | Fifteen single-package arms, default null; combinations and experimental resizing explicitly refused. Off/null state, update and RNG equivalence tested. | Host CPU/CUDA contracts and individual comparisons. |
| RX-02 | Elapsed time must describe actual transitions and survive replay operations | Measured monotonic timing from live perception; aligned replay row, growth budgeting, persistence, stream redistribution, newest-window and observation consumers wired. Missing/invalid archive data refused before copying. | Real-time collection qualification, actual CUDA/loop operation and behavioral evidence. Wall time is not engine-time truth. |
| RX-03 | Existing observable diagnostics could silently use old dynamics | Deterministic transition now calls active mechanism; residual posterior and greedy autoregressive prior are honored. Temporal sequence probes require measured durations. | Host contracts and online boot. |
| RX-04 | Prior dependence would be broken by factorized sampling or zero-prefix horizon KL | Joint ancestral groups; detached sampled posterior prefixes in training/horizon KL; greedy diagnostic semantics explicitly distinguished from marginals/MAP. Correlation fixture and uncoupled falsifier pass. | Accuracy, utilization and cost under real learning. |
| RX-05 | Random horizon offsets could reduce treatment work | Cyclic offsets retain exactly the baseline number of queries and stay unique/in bounds; private RNG is checkpointed. | Model and online comparisons. |
| RX-06 | A nominal training-only mask could affect acting when the module stays in training mode | At most two consecutive training masks; no-gradient acting and evaluation never mask. | Host live-loop boot/behavior gate. |
| RX-07 | Counterfactual utility could become deterministic in eval mode or contaminate global RNG | Explicit sampler mode scoped/restored; unequal branch marginals, equal-branch coupling and independent-sampling control tested. | Estimator variance and quality confirmations. Fixed initial-state linear query has narrow scope; no actual alternative environment outcome or policy gain is inferred. |
| RX-08 | Plasticity refresh might perturb normalized predictions or never activate | Refresh only feed-forward units; probe-logit guard rolls back excessive changes; accepted updates clear corresponding Adam moments. Require actual accepted refreshes to admit the package. | Shift/retention results; no observed refresh means no demonstrated mechanism. |
| RX-09 | Teacher future information might leak into acting | Teacher is train-only, fits detached causal targets, and student distillation has an isolated teacher fitting group; earlier causal outputs do not change when future frames change. | Host bf16/float32-teacher contract and online causal boot. |
| RX-10 | Shared baselines, selected seeds, empty instruments and many hypotheses could create misleading wins | Retrain both arms per seed; counterbalance order, fix disjoint windows and budgets; 10 new confirmation seeds; fixed 15-hypothesis correction; exact median/sign inference; instrument and A/A prerequisites. Invalid/mismatched/NaN/zero evidence rejects. | Actual power and all completed results. No contract can guarantee an informative learning result. |
| RX-11 | A new growth test asserted a nonexistent storage API | Expanded suite initially had 23 passes and one `BlockArray.shape` error. Recorded in ASS-013 before fixing assertion to length/indexed shape. Corrected/final 24 pass. | No outstanding code defect from this test failure. |
| RX-12 | Earlier KL interpretation overstated theory as a required repair | Dated correction in [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md) section 9c and GOV-019 section 11k. Adaptive capacity preserves both KL floors. | Empirical ablations remain hypotheses; historical reports retained. |

## 2. Verification performed

All local runs use the repo venv, `PYTHONPATH=.`, CPU only; no trainer, environment, pilot or paid API call. The detailed command/date/wall-time register, including intermediate runs and the failed assertion, is ASS-013 section 9.

| Suite | Final observed result | Wall time |
|---|---|---|
| `tests/world_model/_rssm_experiments_smoke.py` | 24 PASS, including all 15 real optimizer paths, strict restore and mathematical counterexamples | 2.898 s |
| `tests/campaign/_rssm_experiment_program_smoke.py` | 11 PASS, including statistical rejection, dataset credit and stochastic-query/RNG fixtures | 2.882 s |
| Existing replay sampling / memory budget | Both PASS | 1.695 / 4.884 s |
| Existing growth / report regressions / objective | 38 / 13 / 52 PASS | 7.814 / 2.929 / 11.790 s |
| Existing campaign / config-key contracts | Both PASS | 5.009 / 0.809 s |

Host staging checks are source/syntax/graph/manifest checks, not learning tests. At 23:01:05 UTC, all 119 new stage IDs were persisted and pending; the old training process was reattached with the same PID/attempt. Snapshot and driver hashes, parent/current queue status and free disk are in the [machine receipt](../../experiments/rssmexp_20261030/queue_receipt.json); exact commands are in the [119-stage plan](../../experiments/rssmexp_20261030/plan.json). GOV-020 section 3.1 records installation details. The program's substantive host CPU/CUDA contracts have **not run yet**.

Repository completion checks: nine changed Python entry/module files parse; retained JSON plan/receipt agree on 119 unique pending stages. Reciprocal references were regenerated. `python3 tools/check_docs.py` passes with 97 controlled documents / 99 Markdown files; `git diff --check` is clean. These validate the delivered records and source syntax, not learning outcomes.

## 3. Per-package disposition and follow-up

| Package | Implemented / local contract | Host disposition at receipt | Adoption |
|---|---|---|---|
| E01 burn-in | Complete / pass | Pending | Undecided |
| E02 gradient audit / PCGrad | Complete / pass | Pending | Undecided |
| E03 blocked recurrence | Complete / pass | Pending | Undecided |
| E04 dependent prior | Complete / pass | Pending | Undecided |
| E05 slow context | Complete / pass | Pending | Undecided |
| E06 adaptive capacity | Complete / pass | Pending | Undecided |
| E07 plasticity | Complete / pass | Pending | Undecided |
| E08 measured time | Complete / pass | Pending | Undecided |
| E09 residual posterior | Complete / pass | Pending | Undecided |
| E10 action residual | Complete / pass | Pending | Undecided |
| E11 brief observation masks | Complete / pass | Pending | Undecided |
| E12 randomized prediction starts | Complete / pass | Pending | Undecided |
| E13 coupled action queries | Complete / pass | Pending, engineering scope | Undecided |
| E14 hindsight teacher | Complete / pass | Pending | Undecided |
| E15 omit unused prior draw | Complete / pass | Pending, engineering scope | Undecided |

The host automatically proceeds through runnable gates after the existing campaign branch. A queued, passed contract or admitted screen does not mean improved learning. If the three-seed screen fails, preserve its `eNN_admit/decision.json` and blocked confirmation; if confirmation is complete, preserve `eNN_decision/decision.json`. Screens and confirmations have fixed caps; incomplete work stays incomplete. A useful `first_exit` instrument and calibrated contemporaneous ten-pair A/A precede all long behavioral work. No result may be changed by inspecting a different metric after the primary fails.

## 4. Reading results and making the final design decision

On `main`, read `/workspace/experiments/campaign_20261022/CAMPAIGN_STATUS.md` and `campaign.out`. New outputs live under its `stages/rssmexp_20261030_*` directories:

1. `contracts/stage.log` and `contracts/cuda.json`: mechanism/falsifier correctness, actual device and dtype.
2. `data/data.json`, `data_check/qualification.json`: data hash, provenance, timing and credit qualification. The dataset itself is `data/data.npz`.
3. Per `eNN_screen` and `eNN_confirm`: logs, paired seed receipts, architecture and model/optimizer/RNG checkpoints. Use the corresponding admission/decision JSON, including all quality and cost failures.
4. `instrument_check/instrument.json`, `aa_check/record.json`: coverage, calibration, uncertainty floor and minimum detectable effect. A failed instrument prevents a learning verdict even if other telemetry looks favorable.
5. Per `eNN_analysis`: canonical `record.md`/`record.json`, `adoption_evidence.json` and descriptive counts; `eNN_ab` keeps full source/target artifacts.

Append real results here with stage IDs, completion dates, hashes, effects/intervals, power, costs and deviations. Keep improvement, regression, practical equivalence and inconclusive outcomes distinct. Owner review then determines whether a feature belongs in SkyBot's final learning design. Interactions require new comparisons; individual wins do not validate an all-on combination. The conditional full schedule estimate is 708.8 serialized host-hours before prior work and overhead, not a guaranteed completion date. No new learning result or design promotion exists at this record.

## 5. Runtime amendment findings, 2026-10-30

The owner authorized the recommendations to reduce time. [ASS-025](ass-025-rssm-experiment-protocol.md) Amendment 1 supersedes the per-feature baseline requirement prospectively; [GOV-020](../governance/gov-020-rssm-experiment-program.md) section 5 records implementation and the revised estimate. Every original RSSM stage was pending at the pre-amendment host read, so no result was used to select the redesign.

| Finding | Correction / implementation | Evidence / limitation |
|---|---|---|
| RX-13: duplicated controls dominated cost | Fixed waves of at most four features; one fresh baseline per seed/phase/wave; common baseline checkpoint hash referenced by each pair | Simulated model waves use exactly three/ten baseline jobs, retain separate feature states and stop only the failed feature. Sharing creates correlated contrasts; Bonferroni and ten independent seed replicates remain. |
| RX-14: unachievable unanimous acceptance still spent later seeds | Preregistered logical futility after mandatory guard/primary/online uncertainty failure | Tests show every fully positive old-rule confirmation remains eligible; incomplete stops are not negative/equivalence findings. No early positive rule. |
| RX-15: concurrent job time could bias efficiency decisions | Explicit isolated checkpoint cost probes for all arms; preserve raw training timing/VRAM separately | Probe updates are discarded and checkpoint SHA remains the identity. Concurrency benchmark must validate exact fingerprints, >=15% speedup and device/reserved-memory headroom; otherwise serial. Hardware result pending. |
| RX-16: overlapping evaluation sets repeated model queries | One union of windows per checkpoint; reuse results in their original primary/retention/shift sets | CPU fixture verifies one evaluation, correct membership/averages and unchanged RNG. Seeds remain the statistical replicate. |
| RX-17: canonical power calculation silently used five seeds | Replacement calls canonical `analyse(required_seeds=10)` and labels the resulting power statement correctly | Wiring fixture passes. No original RSSM result existed to rescore. The new ten-pair A/A must still pass measured coverage/power. |
| RX-18: reporting occupied serialized GPU schedule gaps | At most two pure-CPU scoring/count workers overlap later online runs; finished disposable copies are pruned after scoring | Fake online executor verifies serial agents, unchanged 80/40 budgets, scoring and resume. `skybot`/`node1`/`node2` SSH aliases unavailable in a read-only check; no remote agent or Kubernetes installation was attempted. |

The revised **476.98-hour fully conditional estimate** includes 26 campaign stages and keeps all 15 scientific comparisons. It saves about 231.82 hours (32.7%) from the original planning estimate without counting any early-stop or concurrency improvement. Unit/fixture verification is not host throughput or learning proof. Detailed pre-flights remain in ASS-013 section 9; staging receipt and active status follow once verified.

**RX-19, final pre-flight reproduction:** a deliberate unscorable candidate caused its CPU scoring future to abort the whole online wave. The filtered test failed (0.189 s wall), recorded before fixing. The first reduced snapshot/driver were activated while every new stage was pending; they will be retained as revision 1 and replaced with a new immutable revision before experiments start. The correction must retain failed-arm diagnostics, stop that feature, and preserve valid peer comparisons. Instrument/A/A stages must remain strict about missing scores.

**RX-19 correction verified:** per-arm scoring/missing-run errors now have explicit `evaluation_status.json` records. Behavioral waves keep valid scored peers and stop only unscorable candidates; instrument and A/A calls remain strict. The corrected suite passes **19 tests** (3.029 s wall), including the deliberate counterexample and no-repeat/full-budget fixtures. New snapshot directory is `rssmfast_20261030_code_v2`; the first reduced snapshot is retained unchanged. No new RSSM experiment had started at this correction.

### 5.1 Active schedule and outstanding evidence

Revision 2 was verified active on **2026-10-31 at 01:42:12 UTC**. The [active receipt](../../experiments/rssmfast_20261030/queue_receipt.json) records 26 persisted/pending replacement stages, original-program supersession, unchanged running corrective PID/attempt, manifest `499c709d78b1`, helper/driver hashes and free disk. Exact commands are the [active plan](../../experiments/rssmfast_20261030/plan.json). GOV-020 section 5.1 gives the full provenance and preserves the earlier reduced revision and its failure. The running learning session continued; no new test was hand-started alongside it.

Read current results under `stages/rssmfast_20261030_*`, using **`driver_rssmfast_20261030_v2/tools/campaign.py`** for operational resume. Original section 4 paths describe the superseded plan. New records are:

1. `contracts` and `concurrency/admission.json`: host correctness and per-pair throughput/fingerprint/memory evidence; failed benchmark means serial fallback. No benchmark speedup is currently established.
2. `wN_screen/decisions.json` and `wN_confirm/decisions.json`: per-feature admission/futility/incomplete decisions. Their `pairs/<feature>/seed_N.json` references the shared baseline and changed checkpoint; `jobs/` preserves worker logs, complete/request receipts and isolated cost probes.
3. `instrument_check` and `aa_check`: strict instrument coverage, **ten-seed** power and calibration. Absence of any learning candidate skips these stages.
4. `wN_boot/admission.json`, `wN_behavior/decisions.json`, per-feature `analysis/` records and each `seed_N/evaluation_status.json`: full online evidence, failed scoring/missing-run reasons and bounded CPU-work overlap. Only completely positive ten-seed records are eligible for review.
5. `report/summary.json`: all wave dispositions, including missing/blocked branches. Early futility preserves completed evidence but cannot establish ten-seed harm or equivalence.

No revised-program host learning or hardware benchmark result exists at this receipt. The estimate fell **708.8 -> 476.98 hours (~32.7%)** by removing duplicate work; possible additional savings remain unmeasured. Ten confirmation seeds, full learning budgets for continuing arms and all adoption gates are preserved. Remote CPU nodes remain unconfigured from this workspace; implemented CPU overlap is on `main`.

**Delivery verification:** active plan/receipt agree on 26 unique stages, revision 2, source directory and the 476.98-hour estimate. The delivered helper's SHA256 matches the active driver-helper receipt. Changed Python entry points parse; documentation validation passes (97 controlled documents / 99 Markdown files), reciprocal references are regenerated and `git diff --check` is clean. These checks establish record/source consistency, not host performance or learning gains.

## 6. Findings from the first host run, and revision 3, 2026-10-31

Read on `main` on 2026-10-31. Revision 2 ran its contracts (19, 24 and 11 PASS on the host) and collected its data, then stopped. **No comparison ran, so this section holds no finding about any feature.**

| Finding | What happened | Evidence | Correction | State |
|---|---|---|---|---|
| RX-20: a false alarm stopped the whole program | The engine rewrites `_vizdoom.ini` in its working directory when it closes. Collection ran inside the snapshot and the file was on the checksum list, so `data_check`, `concurrency`, `candidates` and `report` all exited 3 with `snapshot drift: _vizdoom.ini` and the other 20 stages blocked (about 475 h in all) | 972 of 973 listed files matched. The file differed only in its timestamp and one reordered line. It was rewritten at 06:06:39, the end of collection | Runtime files off the manifest; collection runs the engine outside the snapshot; `tools/rssm_snapshot_manifest.py` now records how a manifest is built (the earlier builder was not in the repository). Test `test_collection_leaves_the_snapshot_verifiable` | Fixed; real ViZDoom collection passed locally. Host proof is the `data` and `data_check` stages |
| RX-21: a power cut can destroy logs that read as saved | `compress_logs` removed the original after reading the `.gz` back, but that read comes from the page cache. At 2026-10-28 03:00:10 it ran, and the host lost power at 03:00:12. `t1_wp12_peers` `changed_s5` has zero-byte source and target logs and a zero-byte `phase_target.json`, which is why `an_t1_wp12_peers` failed | File times, the journal's last entry at 03:00:12, next boot 03:03:03 with `orphan cleanup`. A scan of every stage found this one run affected | `compress_logs` syncs the `.gz` and its directory before removing the original; `prune_runs` syncs before deleting; `eval_run.sh` writes the phase record atomically and syncs (revision 3 only: the frozen `code/` copy cannot change) | Fixed. That seed's logs are not recoverable |
| RX-22: the host restarts abruptly | Five boots ended with no shutdown logged: 21 Oct 03:10, 24 Oct 05:01, 24 Oct 05:03, 26 Oct 17:30, 28 Oct 03:00 UTC. A restart during a wave would have marked its unfinished workers incomplete for good, because the program refuses to retry an interrupted worker | `journalctl --list-boots`, no shutdown records in those boots. No machine-check or GPU `Xid` errors in the current boot. Cause unknown; hand resets look the same | The driver treats a command stage cut by a restart like an owner stop (Amendment 2 item 5) | Repaired for the program. **The cause is the owner's to look at** (power, PSU, hand resets) |
| RX-23: supervisors outlive their runs | Two supervisors, alive since 28 and 29 Oct, looped in deleted directories. A supervisor sees `STOP` on a poll, and a pruned directory means it never can | Process list and `/proc` cwd on `main`. Both reaped at activation (log: `REAPED supervisor`) | The sweep reaps these; pruning stops a run's supervisor first; `eval_run.sh` waits for it (revision 3) | Fixed on the live host |
| RX-24: failures could hide | The false alarm left one row among 170, under an estimate still counting those hours as remaining. Exit 3 meant both a false alarm and a correct stop, and `candidates` would have read as "no candidate" | `CAMPAIGN_STATUS.md` of 2026-10-31 | ASS-013 section 14 status report; exit 4; `candidates` checks that the waves finished | Fixed |
| RX-25: most of the program sits behind a checkpoint that has never fired | About 385 of 478 h (instrument 4, A/A 40, online 341.5) need `first_exit`. Exits were 0 in the 20 A/A runs and in `rw5`. The gates also do not match: the instrument passes on one exit in two runs, while the 40 h A/A then needs all ten pairs scorable | ASS-024 and the plan | **None. This is protocol and the owner's decision (ASS-024 section 7).** The 92 h of model work and dry run does not depend on it | **Open** |
| RX-26: the policy these runs test is close to uniform | Mean action entropy in the A/A pool is 3.889 bits of a possible 4.00 over 16 actions (97 %). A change to the world model reaches behaviour only through this policy, which may be part of why no comparison shows an effect | ASS-024 report; compare ASS-003 | None; a reading, not a defect found in code | **Open**, for the owner's priorities |
| RX-27: the tests never ran the real sequence | All 54 program tests passed on the host and the next real gate failed. They use fixtures, and none touched the engine | The suites; ASS-013 section 9 | The `dryrun` stage (Amendment 2 item 3) | Queued; **not yet run** |

**Also found:** the contract tier was red on `_ppo_fixes_smoke` after the RSSM program's `elapsed=` wiring, and no one had run the tier since. Only the test's stub was stale (ASS-013 section 9). The program's pre-flight ran named suites, not the tier; when loop wiring changes, run the tier.

**Further stages not yet proven on real hardware:** the concurrency benchmark, every real learning worker and cost probe on the GPU, online scoring and pruning from the program. The dry run covers them.

Active revision: snapshot `rssmfast_20261031_code`, manifest `05dad1a6d09234a9a4b2ec62c88c0b54219aed18a3d5175375198e4bc13ef86f`, 975 files. Against revision 2: seven files changed, the runtime file removed, three files added (`scripts/campaign_ctl.sh`, `tools/rssm_snapshot_manifest.py`, `tests/campaign/_campaign_stop_start_smoke.py`). [Plan](../../experiments/rssmfast_20261031/plan.json), [receipt](../../experiments/rssmfast_20261031/queue_receipt.json). Operating it: [ASS-013](ass-013-unattended-test-campaign.md) section 14. Paths in sections 4 and 5.1 now read `stages/rssmfast_20261031_*`.

## 7. Correction to RX-26, and first host run of revision 3, 2026-10-31 and 2026-11-01

**RX-26 corrected.** Its "97 %" is the action histogram, not the policy's entropy, which is about 90 to 91 %. The reading stands in a different form: the policy changes but does not build up or earn more. See [ASS-003](ass-003-policy-learning.md), Result of 2026-10-31. RX-25: [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md) section 11 gives measured replacement criteria; **still the owner's decision**.

**Revision 3 on the host.** Started 2026-11-01 03:05:30 UTC after a 4.87 h owner stop. `contracts` passed in 20 s on the GPU (27, 24, 24, 11 tests). During `data`, the first engine closed at 03:17, its `_vizdoom.ini` was written to `engine_cwd`, none exists in the snapshot, and `verify()` still passes on manifest `05dad1a6d092`: RX-20's cause no longer occurs on the host.

**`data` and `data_check` passed** (2026-11-01 03:42 UTC, the point where revision 2 stopped): 18,000 frames, 173 episodes, dataset SHA256 `c031aeeecd56`, no `_vizdoom.ini` in the snapshot. RX-20 is fixed on the host. `concurrency` started at 03:42:33. Its first pair (`burn_in`) measured a 1.64x speedup but was not admitted because the weights were not bit-exact, so that pair stays serial, as Amendment 1 requires. No learning result yet; `dryrun` is next.

**`concurrency` and `dryrun` finished** (2026-11-01). No concurrency pair read so far was admitted: the five pairs read from `admission.json` measured 1.47x to 1.64x, above the 1.15x minimum, but none was bit-exact, so those stay serial as Amendment 1 requires. `dryrun` ended rc 0 at 04:29:36 UTC after 41 minutes and its record agrees: all 15 features ran the real worker and cost probe, the 60-step `baseline` check ran the worker and cost probe only, the online pass scored `baseline` and `elapsed_time`, and the boot check passed. This proves the path runs and is not learning evidence (`learning_evidence: false`, seed 999). Both online runs scored `attained=[] at_entry=['first_kill', 'first_pickup']`, the empty-record pattern of RX-25, now seen on the revision 3 path. `cat_harness2` then ended `done` (rc 0) in 80 s, its record not yet read, and `cat_sizing` started at 04:30:56.

## 8. Findings from the combined learning review, 2026-11-01

**RX-28: E06 cannot pass if it works.** Target 8 nats; the guard in `tools/rssm_efficient_program.py` refuses information below half the baseline (about 10.5 nats at 3,000 steps, 12.7 at 9,000); its primary is pixel error and its reconstruction guard is 1.10 x. It also leaves the dynamics term's weight unchanged. Correction proposed, not applied: read its raw data and void its admission verdict ([GOV-021](../governance/gov-021-learning-loop-repair-plan.md) WP-34, ASS-025 proposed Amendment 3). **RX-25 stands**, and the owner's stop rule was used: the queue is held at the end of `t2_rw7_motivation`. Records: [ASS-028](ass-028-learning-review-findings-and-queue-record.md). No comparison has run, so this holds no finding about any feature.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md): Learning evidence is read bottom-up, and behaviour hours follow lower evidence
<!-- backlinks:end -->
