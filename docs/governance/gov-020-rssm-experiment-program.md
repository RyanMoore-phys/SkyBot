# RSSM experiment program: all recommendations from the two reviews

> **Document control:** GOV-020 · Governance / implementation plan · **State:** Built and scheduled; no new learning result · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:** owner instruction 2026-10-30: implement every recommendation in both RSSM review lists, compare against the current design using documented A/B testing on `main`, and retain changes only when justified. Controlling evidence procedure: [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md). Earlier plans and immutable runs remain historical: [GOV-019](gov-019-world-model-objective-and-structure-plan.md), [ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md), [ASS-013](../assurance/ass-013-unattended-test-campaign.md).

## 1. Scope and coverage

| ID | Recommendation | Intended isolated experiment |
|---|---|---|
| E01 | Replay burn-in | Preceding context, detached before the same loss-bearing suffix; compare identical suffixes |
| E02 | Gradient conflicts | Read-only per-objective norms/conflicts; conditional PCGrad treatment on shared learner parameters |
| E03 | Blocked recurrent dynamics | Grouped GRU with unchanged external state width |
| E04 | Dependencies between stochastic variables | Autoregressive categorical groups; teacher-forced conditional prior KL and joint ancestral imagination |
| E05 | Slow context | Learned slow-update subspace within the existing hidden-state width |
| E06 | Adaptive information capacity | Bounded representation-KL coefficient controller, with an explicit escape from either bound |
| E07 | Plasticity | Monitor hidden-unit utilization and refresh dormant feed-forward units with zero outgoing contribution; never reset recurrent state coordinates |
| E08 | Elapsed time | Explicit aligned transition durations in replay, inference and imagination; no invented timestamps |
| E09 | Residual posterior | Detached prior logits plus an observation-conditioned correction |
| E10 | Action residual | Passive dynamics plus an action-conditioned residual; null-vector centering is algebra, not a claimed environmental no-op |
| E11 | Brief missing observations | Explicit masked posterior updates for short training-only gaps |
| E12 | Random prediction starts | Random offsets for the existing strided multi-step loss at matched rollout work |
| E13 | Matched randomness | Explicit coupled counterfactual query API, preserving each branch marginal and leaving normal training independent |
| E14 | Hindsight teacher | Train-only backward teacher with detached causal targets; distill into the causal student; evaluate the student only |
| E15 | Unused prior sampling | Optional omission of the teacher-forced prior draw; preserve logits and the imagination sample |

These are 15 packages, not a combined new brain. E02 monitoring and E13/E15 require instrumentation/estimator/efficiency evidence as well as an unchanged or non-inferior learner; they cannot be credited with behavioral gains through an unused interface. Existing confidence readouts remain outputs only. Every feature defaults off, records its constructor settings, refuses unsupported growth and has a falsifier. No live default or current experiment snapshot is altered.

## 2. Implementation order

1. Define the registry, precise mechanics, inputs and admission criteria before collecting results.
2. Add isolated mechanisms with common wiring, preserving the default graph and RNG behavior.
3. Add counterexamples: invalid timing, future-data leakage, missing burn-in context, unused action signal, broken probability factorization, clipping/diagnostic interference and incorrect statistical gates.
4. Run short CPU pre-flights locally and record all outcomes in ASS-013; stage a new immutable snapshot and preserve the current service's other work.
5. Schedule serialized host contracts, data collection/qualification, three-seed screening and conditional independent confirmations. Behavioral stages require a useful checkpoint instrument and contemporaneous A/A calibration.
6. Record improve / regress / practically equivalent / inconclusive decisions. No automatic promotion; the owner decides the final SkyBot design from the full record.

## 3. Execution record

All 15 mechanisms are built, isolated and default off. `experiments.py` owns the registry/mechanisms/private RNG; `rssm.py` supplies observe/imagine/loss/optimizer wiring; `replay_buffer.py`, `developmental_loop.py` and `foundation/runtime/observable.py` carry timing and active dynamics consistently; `growth.py` refuses unsupported experimental resizing. The universal configuration declares null. Both new suites are registered in `tests/run_all.py`. `tools/rssm_experiment_program.py` defines the 119-stage serialized program and evidence gates, registered by `tools/campaign.py`.

Local CPU pre-flights: 24 new mechanism tests and 11 new scheduling/measurement tests pass; existing replay sampling/budget, growth, corrective regression, objective, configuration and campaign suites pass. The new growth assertion initially used a nonexistent `BlockArray.shape`; that test defect was recorded before correction. Commands/timings/failures are in ASS-013 section 9. Detailed findings and outstanding host tasks: [ASS-026](../assurance/ass-026-rssm-experiment-implementation-findings.md). No local trainer, pilot, engine or paid provider was started.

### 3.1 Staging and queue receipt, 2026-10-30

**Prepared 23:00:08 UTC; queue verified 23:01:05 UTC.** New immutable snapshot `/workspace/experiments/campaign_20261022/rssmexp_20261030_code`, SHA256 manifest digest `909a910ca794de166d9589e5732b5b96304c61945d3cfa64324838166847e8ea`, **970 source/support files**. `EXPERIMENT_MANIFEST.json` records every file and the parent snapshot. Selected files were applied to a fresh copy of `wmfix_20261030_code`; the host's flat test tree was retained, with only the two new grouped suites added. `tests/run_all.py` is registered locally; host contracts invoke those suites explicitly, avoiding a global layout migration. Host-compatible campaign definitions are retained in the snapshot. The copied protocol is its pre-result version; this execution receipt is subsequent documentation.

Versioned operational driver `driver_rssmexp_20261030/tools/campaign.py`, SHA256 `7cff438cde7a8465136c4cc03cd89acd275deb2d6670462b38575fd626f3238b`. The existing systemd override `skybot-campaign.service.d/wmfix-driver.conf` now selects this driver's wrapper. All 20 corrective stages and every older host definition remain. Pure graph validation found 259 total unique stages and all new dependencies present; syntax, complete snapshot manifest and overlay-copy integrity were verified without starting an experiment. Free space at staging: 165.27 GiB.

Only the driver was restarted after confirming `KillMode=process`. `wmfix_20261030_model_s2` was reattached at 23:00:59 UTC, still PID 772309, attempt 1, originally started 22:29:42 UTC. `wmfix_20261030_model_s1`, controls and short host checks had already finished; those results belong to their old snapshot. New-stage read-back: **119 persisted, all pending**, service active. Old frozen/evaluator hash remains `3b0feec593409488f420b71e433ce4be020d92599a4c1e2accf8dec4c2976582`; no prior frozen tree was edited or evaluator hash accepted anew.

Exact immutable commands: [host plan](../../experiments/rssmexp_20261030/plan.json). Machine receipt: [queue receipt](../../experiments/rssmexp_20261030/queue_receipt.json). The 708.8-hour maximum-path estimate is conditional, not a completion estimate; hard resource caps and scientific limits are ASS-025 sections 7–8. No feature has passed its host gates, improved learning or entered the live default through this program.

## 4. Remaining work and final design

The unattended campaign must execute the new host contracts, qualify data, screen each package and conditionally confirm it. A rejected screen has its record in `eNN_admit/decision.json` even though its later stages stay blocked. Successful confirmation permits only the next declared gate. E13/E15 are engineering/estimator experiments and do not acquire a behavioral claim through an unused interface. Every behavior-changing candidate additionally requires useful instrument coverage, calibrated A/A and its own ten paired online seeds. Keep all original logs, checkpoints, hashes and failed/incomplete results.

Review the resulting reports against ASS-025 and update ASS-026 with actual outcomes. No final design or combined configuration is selected yet. A longer follow-up or interaction study requires prospective documentation; incomplete power is recorded as inconclusive, not converted into either a gain or proof of no benefit.


## 5. Runtime reduction implementation, 2026-10-30

**Authority:** owner request to implement the runtime recommendations. Prospective procedure: ASS-025 Amendment 1. Before changing the queue, all 119 original RSSM stages were still pending; the unrelated corrective replica `wmfix_20261030_model_s4` was running. The original implementation/staging record above stays historical.

Replacement orchestration is `tools/rssm_efficient_program.py`, registered by `tools/campaign.py`, with a new `rssmfast_20261030` snapshot/stage family. The original `rssm_experiment_program.py` retains its default paired path and adds explicit single-arm and deduplicated evaluation interfaces. No RSSM learning feature or live default is changed by this amendment. All 15 remain separately testable.

| Work | Original estimate (h) | Revised estimate (h) | Basis |
|---|---:|---:|---|
| Model screens + confirmations | 138.0 | 87.4 | Nineteen model arms per seed across four waves rather than thirty |
| Online feature comparisons | 520.0 | 340.0 | Thirteen feature arms plus four wave controls, ten two-hour seeds each |
| Contracts/data/benchmark/cost-probe allowance/calibration/boots/reporting | 50.8 | 49.6 | Same 40-hour A/A and four-hour feasibility budget; shared boot baseline, plus new benchmark/probe allowance |
| **Fully conditional total** | **708.8** | **476.98 (~477)** | About **32.7% lower**, before futility/concurrency savings and before prior work/overhead |

These are estimates, not measured speedups. No concurrency benefit is credited until the queued hardware benchmark passes. Each surviving feature still needs ten new confirmation seeds, its full update/run duration, quality/cost guards and fixed-family inference. Early stops record failure to qualify; they cannot establish equivalence or harm.

The new graph has **26 stages**: contracts/data/qualification/concurrency benchmark; four screen waves; four conditional confirm waves; candidate gate; behavioral feasibility/gate; ten-pair A/A/gate; four conditional boot/behavior waves; final summary. Model waves retain per-feature records and checkpoint references, so fewer stages do not merge model learning interventions. CPU scoring/count extraction can overlap subsequent serialized gameplay. The three CPU-node SSH aliases were checked read-only and unavailable from this workspace; remote CPU deployment is deferred, and the implemented overlap runs on `main` without Kubernetes changes.

New suite `tests/campaign/_rssm_efficient_program_smoke.py` passes 17 CPU fixture tests (3.00 s), including complete simulated screen/confirm waves, control reuse counts, futility isolation, no-repeat resume, full online phase budgets, invalid fingerprint/VRAM/speed admissions, isolated cost receipts, joint query deduplication and explicit ten-seed power wiring. Existing program (11), mechanism (24) and campaign suites pass; ASS-013 section 9 records exact runs. Host contracts rerun these before new learning. Staging and activation receipts will be appended below; no reduced schedule is described as active until read-back confirms it.

### 5.1 Activated replacement and revision receipts

**Final verification: 2026-10-31 01:42:12 UTC (30 October local date).** Selected immutable snapshot is `/workspace/experiments/campaign_20261022/rssmfast_20261030_code_v2`, manifest digest **`499c709d78b149ea1c2fa9810a5ded6599832830dce3f8042c6d7f8c60e0ed4b`**, over **973 source/support files**. Active operational driver is `driver_rssmfast_20261030_v2/tools/campaign.py`, SHA256 `a87d122d83ff264e16eb652ed6539e8ee710a6094bf8a3f10870f3864b37d2fc`; its efficient-program helper SHA256 is `8164be643ef47e7e5bd22d8f205eb63d5f10f63350fd3ade1eb134324868909b`. The systemd override persists the new wrapper. Source syntax, snapshot/overlay integrity and the merged 166-stage graph were verified without starting a host test.

The first reduced snapshot `rssmfast_20261030_code` (manifest `ecbc72484f0dba1499712f8bf853179a21aa5d3511256c786e1de1d4ca9441a7`) remains unchanged. A final deliberate scoring-error fixture exposed a wave-wide abort (ASS-026 RX-19); revision 2 isolates that error by arm while keeping instrument/A/A strict. All replacement stages were still pending when revision 2 was installed. The final suite passes **19 local fixture tests**, and the failed reproduction and correction are both registered in ASS-013 section 9.

Read-back confirms **26 replacement stages persisted, all pending**, service active. Original 119 pending entries are retained under the recorded `superseded_programs` metadata and are absent from active definitions, so both plans cannot execute. Every older non-RSSM definition, including the 20 corrective stages, remains. Driver-only restarts reattached `wmfix_20261030_model_s4` with unchanged PID **795227**, attempt **1**, started 01:13:47 UTC; the final ATTACH was 01:41:47 UTC. The old frozen/evaluator hash stays `3b0feec593409488f420b71e433ce4be020d92599a4c1e2accf8dec4c2976582`. Free space: 165.21 GiB. No live learner or old frozen snapshot was edited.

The [active 26-stage plan](../../experiments/rssmfast_20261030/plan.json) and [revision-2 queue receipt](../../experiments/rssmfast_20261030/queue_receipt.json) are retained in the repo. The [first reduced plan](../../experiments/rssmfast_20261030/plan_v1.json) and [revision-1 receipt](../../experiments/rssmfast_20261030/queue_receipt_v1.json), plus the original 119-stage artifacts, preserve the chronology. **476.98 hours is a conditional planning estimate, not measured throughput.** The hardware concurrency benchmark, new host contracts and learning comparisons are pending; all feature defaults remain off and no adoption decision is made.

## 6. Revision 3 after a false stop, 2026-10-31

**Authority:** owner, 2026-10-31: fix the errors from these results, test locally, deploy on `main`, and provide stop and start commands. Procedure: [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md) Amendment 2. Findings: [ASS-026](../assurance/ass-026-rssm-experiment-implementation-findings.md) section 6.

Revision 2 stopped on a false snapshot-drift alarm before any comparison. Revision 3 corrects it and adds a real-path dry run before any screen. Snapshot `rssmfast_20261031_code`, manifest `05dad1a6d09234a9a4b2ec62c88c0b54219aed18a3d5175375198e4bc13ef86f`; active driver **`driver_rssmfast_20261031/tools/campaign.py`**, selected by the existing systemd override; the override it replaced is kept in `rssmfast_20261031_previous_driver.conf` on `main`. Every earlier record is retained, and `superseded_programs` in the campaign state names the replacement and its reason.

The driver now also carries: owner stop and start ([ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 14), durable log compression, reaping of stranded supervisors, the status report, and the categorical chain moved to the corrected code ([GOV-015](gov-015-corrective-plan-categorical-findings.md) section 9.19). No new learning result and no promotion. Estimate 478.08 h if every gate opens; about 96 h of that (model work, dry run and the instrument run itself) is reachable until the instrument question is decided (ASS-026 RX-25).

## 7. Note, 2026-11-01

The queue is held before the screens, and [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md) section 3.4 gives each stage's recommended disposition; RX-28 of [ASS-026](../assurance/ass-026-rssm-experiment-implementation-findings.md) concerns E06. These packages are read through the battery of [GOV-021](gov-021-learning-loop-repair-plan.md) WP-59, and nothing above is changed.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md): The world model's math: a critique, and options that reflect human-like learning
- [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md): Combined catalogue of what to test, explore and fix in SkyBot's learning
<!-- backlinks:end -->
