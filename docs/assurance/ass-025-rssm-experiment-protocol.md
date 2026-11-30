# RSSM experiment program: preregistered comparison and adoption protocol

> **Document control:** ASS-025 · Assurance / preregistered protocol · **State:** Authorized, before new experiments; no results · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:** owner 2026-10-30. Scope and feature registry: [GOV-020](../governance/gov-020-rssm-experiment-program.md). Standing boundaries: [ASS-007](ass-007-adaptability-evaluation-protocol.md), [ASS-013](ass-013-unattended-test-campaign.md), [ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md). Learning uses only the agent's observations, actions and permitted body/timing metadata. Evaluator labels never enter a loss.

## 1. Design

One package per changed arm. Every comparison includes a new baseline trained in the same stage/snapshot and interleaves arms by seed. No reuse of the old shared baseline. Constructor and sampling seeds, minibatch order, episode-disjoint train/test split, dataset hashes, configuration, timing validity, model state and software versions are recorded. Common upstream random streams are paired where mathematically valid; a feature's extra draws must not accidentally alter its baseline's stream. Repeated overlapping frames are not treated as independent experimental replicates.

## 2. Gates before learning

Default-off equivalence, mathematical fixtures, successful real optimizer steps, all 15 arms building, strict persistence, growth refusal and each package's own falsifier must pass locally and on the host. Time-conditioned runs require measured transition durations; missing timing cannot be zero/constant-filled. A hindsight teacher cannot affect causal acting outputs by seeing future frames. Coupled sampling must preserve branch marginals and must be explicitly requested for a counterfactual batch, never silently couple independent replay streams. E15 removes an unused draw, not the prior logits or imagination sampling.

## 3. Screening and independent confirmation

A cheap three-seed screen uses 3,000 updates per arm. It can reject broken, too expensive or mechanism-negative packages; it cannot authorize adoption. Surviving learning packages get ten NEW paired seeds (201..210) and 9,000 updates per arm, with a fixed held-out evaluation set and common loss-bearing suffix. Primary model measure: sampled decoded future MSE (C2); report deterministic MSE, raw information, posterior/prior entropy, reconstruction, timing, parameters and peak memory. Training and test data cover fresh and shifted distributions; E07 additionally uses sequential shifts and a retention probe. Averages over windows do not replace seed replication.

Positive model evidence requires at least a 5% primary improvement on all ten seeds and no failed integrity/quality/cost gate. The exact estimand is the **median paired seed ratio**, conditional on this frozen dataset and snapshot, not the mean over frames or all possible environments. Family-wise error is controlled across the fixed 15-package family (Bonferroni alpha 0.05/15; the one-sided sign test at ratio 0.95 gives p=1/1024 for ten unanimous improvements). The largest of ten ratios is a distribution-free one-sided upper bound for the population median at confidence 1-1/1024; it must be below 0.95. A 50,000-resample paired-seed bootstrap interval for the mean is descriptive and approximate; it does not replace that exact gate. Correlated seed samples or too few completed seeds invalidate this decision. A model-quality result is not behavioral learning proof.

Engineering/instrument packages use their declared primary instead: E02 monitoring must leave learner gradients, optimizer updates and RNG unchanged; E13 measures variance of a paired action-difference estimator against its independent-sampling control at equal sample count and validates branch marginals; E15 measures time/memory at equivalent predictive quality and retained learning signals. They may be retained for a measured engineering benefit without being described as better learned behavior.

## 4. Behavioral confirmation and final decision

Only model-confirmed behavior-changing packages proceed. Retain the bounded feasibility-first two-hour development-proxy design of ASS-023 Amendment 7, with a new A/A on this snapshot and budget before new comparisons. Both arms have the same 80/40 source/target split, strict evaluation/learning separation and the canonical checkpoint scorer. Use ten paired seeds for this multi-package family: the original five-seed requirement is a minimum, and all ten must be favorable above their uncertainty and A/A floor. Apply the fixed-family error correction. A/A power and instrument coverage must be reported; empty or inadequate evidence blocks adoption and does not silently change the metric.

A new follow-up with more seeds/budget requires a dated amendment before its data are inspected. Do not rerun a failed arm until favorable. Outcomes are improvement, regression, practical equivalence or inconclusive, with costs and limitations. Passing screens/contract tests never promotes a feature. No final design is selected before host reports exist. New package combinations need separate interaction tests after the isolated results.

## 5. Results and deviations

None yet. Exact stage definitions, resource estimates and execution evidence will be appended here or linked from GOV-020. Any missing integration or unsupported input blocks that feature's run explicitly; it is never an accepted implementation or a successful comparison by default.

## 6. Frozen implementation details, before host data

Implementation: `developmental_ai/world_model/experiments.py`, optional wiring in the RSSM, replay, live loop and deterministic observable diagnostics; orchestration and decisions in `tools/rssm_experiment_program.py`. Only `world_model.experimental` selects a package. Its default is null. Unsupported combinations with other research cores/packages and model resizing are refused; there is no untested combined arm.

| ID | Treatment / declared constant | Mechanism counterexample and practical limitation |
|---|---|---|
| E01 | Eight preceding frames, detached before a 32-frame loss suffix; replay requests eight extra rows in the real loop | Prefix gradient must be zero and suffix gradient nonzero; training context costs are counted. Evaluation observes the same 32 frames in both arms. |
| E02 | Deterministic PCGrad on weighted reconstruction, KL and remaining objectives, shared encoder/RSSM parameters only; ordinary head gradients | Known conflicting vectors project correctly; non-conflicting vectors sum normally. A read-only audit leaves `.grad` and RNG unchanged. Require mean observed conflict fraction >0.10 over updates; PCGrad itself is a learning intervention, not an inert observer. |
| E03 | Four independent GRU recurrent blocks, shared input, original external state width | Shape/divisibility and real optimizer fixture; parameters and memory are reported rather than claiming capacity equivalence. |
| E04 | Four autoregressive groups; detached sampled posterior prefixes for conditional KL, ancestral prior groups for imagination | Correlated-categorical fixture fails when coupling is removed. Horizon KL also uses sampled posterior prefixes. Zero-prefix logits are not joint marginals; reported information is a conditional Monte Carlo estimate. Deterministic diagnostics use greedy ancestral modes, not a claimed joint MAP. |
| E05 | Last quarter of hidden state updates at learned rate `0.05*(0.1+0.9*gate)` | Nonzero bounded movement and escape from zero update; no supplied semantic clock or task label. |
| E06 | Target eight nats, log-coefficient controller rate 0.01, per-update log change bounded to +/-0.1, coefficient [0.01,100] | Escape from both bounds; reject nonfinite feedback. Controls posterior KL weight only and preserves the current floors on both KL terms. Target is a hypothesis, not a known optimum. |
| E07 | Feed-forward prior activation EMA, threshold 0.01 times mean, refresh check every 1,000 updates; small incoming perturbation, zero outgoing columns and associated Adam moments | Never reset recurrent coordinates. LayerNorm prevents guaranteed function preservation: compare real probe logits and roll back changes exceeding 0.001. Require accepted refreshes in every seed; a permanently refusing mechanism does not pass. Sequential domain training and retained-domain probes are mandatory. |
| E08 | Positive measured monotonic observation-delivery intervals; replay row t describes interval t to t+1 | Missing/invalid/partial/incorrect-shape archived durations fail. Timed columns survive growth, saves, newest-window probes and stream redistribution. Runtime timestamps are measured at perception updates; these are body wall-clock intervals, not engine-time ground truth. For imagination without a supplied future interval, use the last measured duration or a learned running duration forecast, explicitly as a prediction. |
| E09 | `stop_gradient(prior_logits) + learned_scale * observation_correction`; scale initially 0.1 | Posterior-only loss must not train prior parameters through its shortcut; normal reconstruction/KL paths still train the model. |
| E10 | Passive transition plus action effect centered at the zero vector | Zero-vector effect is exactly zero; another action changes output. This is not a supplied action-success label or an assertion that zero is a physical no-op. |
| E11 | 0.10 probability of masking a training posterior with its prior, at most two consecutive masks | Explicit full-mask fixture; evaluation and no-gradient acting never mask, including when the outer module remains in training mode. No image target or temporal ground truth is invented. |
| E12 | Random cyclic offset of existing strided horizon starts | All offsets become reachable; exact original query count retained, unique/in-bounds starts. Extra sampler RNG is private and checkpointed. |
| E13 | Explicit `compare_actions` common-noise queries from one shared origin | Unequal-logit empirical marginals match categorical probabilities; equal branches agree only under coupling; independent streams remain independent. The interface restores RNG and sampler mode, including in eval mode. It is not connected to the policy in this experiment and cannot establish a behavioral gain. |
| E14 | Backward GRU teacher on detached replay embeddings, detached causal-posterior targets; 0.1-weight teacher fitting and causal student distillation | Future teacher never called during observation/acting; changing future observations leaves the earlier student prefix unchanged. Teacher fitting parameters have their own clipping group. GPU bf16 treatment keeps the teacher GRU in float32. No pretrained teacher. |
| E15 | Skip only unused teacher-forced prior draw | Prior logits survive; posterior still sampled; imagination still samples. Changed RNG consumption is part of the treatment, so prediction/learning quality must be measured. |

## 7. Data, measurement and decision integrity

Collect 18,000 fresh real-time own-experience Doom frames with seed 701, 6,000 per collection domain: MAP01/02, MAP05/06 and held-out MAP29/30. Domain/map/episode tags define evaluation splits only and never enter model inputs or losses. Actions are generic random controller choices, held across intervals. **Use returned executed-action labels, not the newly requested action**; require purity >=0.95, drop mixed intervals and break the sequence rather than splice across them. Measure positive frame-delivery durations with `monotonic`; never reconstruct missing timing from frame numbers. Record dropped rows, seed, dimensions, terminal continuity, contiguous episode IDs and SHA256. A one-hour collection cap prevents an indefinitely stalled collector.

Qualification requires all columns finite and aligned, uint8 3x128x128 pixels, valid actions/durations, >=10 episodes and >=256 available 40-frame windows per domain, with no within-episode domain or terminal crossing. Splits hold out whole episodes (every fifth global episode) and all of domain 2. Train on domain 0 for the first two thirds of updates, then domain 1. Draw the same minibatch starts in each arm. Holdout windows do not overlap within an episode; identical selected starts are recorded and reused across seeds. The fixed dataset limits inference to model learning on that experience; policy generalization requires the separate online A/B.

Each seed retrains both tiny-size models (the composed current baseline configuration) from scratch; common parameter initialization and per-update global seeds are paired, with private treatment RNG serialized. Baseline/change order is counterbalanced by seed. Primary C2 uses the same 32-frame observed query, a 16-frame context and twelve-step futures, averaging eight genuinely sampled decoded rollouts. Explicit measured durations specify query spacing for E08, not visual targets. Deterministic decoded error, reconstruction, raw information, prior/posterior entropy and domain probes are also retained. Evaluation restores RNG, training mode and treatment state. The first 50 updates warm up timing in both arms; all updates still count toward learning budgets. CUDA synchronization brackets timed training steps. Store both model/optimizer checkpoints, architecture, RNG states, package telemetry, software version, data/snapshot/checkpoint hashes and exact query indices. No incomplete seed, changed hash, missing result or mismatched pairing can license adoption.

Every seed must satisfy reconstruction <=1.10 times baseline, retained-domain and shifted-domain C2 <=1.10 times baseline, raw information >=max(1 nat,0.5 times baseline), and step-time, peak-memory and parameter ratios <=1.25. Report boundary failures. E13 needs >=20% lower estimator variance in every new seed, equal sample counts and compatible marginal means; its 512-draw fixed linear latent query is a model estimator test, not a true environmental counterfactual. E15 needs >=2% lower mean warmed-up step time in every new seed. Both engineering packages require predictive C2 <=1.02 times baseline in every seed. These same ten-seed directional rules use alpha 0.05/15. Mechanism, quality and cost checks also apply to screens, whose C2 admission ceiling is a mean ratio of 1.05; screens cannot establish improvement.

For model practical equivalence, all ten seed ratios must lie strictly inside [0.98,1.02], with quality/cost gates passing. Their min/max interval has distribution-free median coverage 1-2/1024, above the simultaneous Bonferroni requirement. Equivalent is distinct from superior and is not an adoption licence. All ten ratios >1.05 with valid numeric gates is regression; mixed signs, guard failures, absent mechanisms, incomplete work or effects in the unresolved gap are inconclusive (and never silently promoted). No optional stopping for positive results, outcome-driven seed exclusion, metric switching or retry for favorable results. A hardware interruption can reuse only complete receipts whose dataset, snapshot, seed, update budget and checkpoint hashes match; incomplete work restarts with the original seed and cap.

## 8. Queue, budgets and reporting

All stages have prefix `rssmexp_20261030_`, with a separate immutable code snapshot. Exact graph/commands are stored on the host as `rssmexp_20261030_plan.json`. Sequence: `contracts` -> `data` -> `data_check`; for E01..E15, `eNN_screen` -> `eNN_admit` -> `eNN_confirm` -> `eNN_decision`; new two-hour `instrument` -> `instrument_check` -> ten-pair `aa` -> `aa_check`; for each of the 13 behavior-changing packages, `eNN_behavior_admit` -> `eNN_boot` -> `eNN_ab` -> `eNN_analysis`. Failed dependencies block their branch; independent packages remain eligible. E13 and E15 have no behavioral stage through their unused utility interface.

There are **119 stages, about 708.8 serialized host-hours if every gate opens** (roughly 29.5 days before existing work and overhead): 15 three-seed screens (~18 h), 15 conditional ten-seed confirmations (~120 h), feasibility (~4 h), new A/A (~40 h), 13 conditional ten-pair behavioral comparisons (~520 h), plus contracts/collection/analysis/boot checks (~6.8 h). These are planning estimates, not promised runtime. Hard comparison caps are four hours per screening package and twenty per confirmation package, counting stage downtime conservatively; a cap reached without complete evidence is an incomplete result, not a failed learning hypothesis. Disk below 30 GiB blocks new work. Only one campaign stage uses the GPU at a time; do not manually start parallel pilots.

The new behavioral instrument must attain `first_exit` after target entry in a feasibility run, and all ten A/A pairs must be scorable/calibrated with a finite relative minimum detectable effect <=1.0. This is only a permissive power bound, not a promise that modest benefits are detectable. Record the measured value. Any package claim additionally needs ten positive canonical adaptation effects with each lower uncertainty bound above zero and the A/A floor; exact unanimity p=1/1024 and fixed-family alpha apply. Doom source/held-out-map adaptation is a development proxy and cannot establish Minecraft success or universal learning from scratch. Canonical records remain primary; target kills/items/deaths and related counts are retained descriptively even when that instrument fails. If a screen, power gate or comparison is inconclusive, a longer or differently powered follow-up needs a dated preregistered amendment before its results are seen.

Owner adoption review requires the per-package model/engineering report, applicable behavioral record, nulls/regressions/inconclusive outcomes, runtime/VRAM costs, scope and deviations. Any combined design needs additional interaction A/Bs. No command here promotes a default.

## Amendment 1. Runtime reduction authorized before results, 2026-10-30

**Authority:** the owner requested implementing grouped fresh controls, futility checks and a concurrency benchmark, while preserving test quality. Before this amendment, host state inspection found every original `rssmexp_20261030_*` stage still pending; the unrelated corrective branch was running `wmfix_20261030_model_s4`. No new-package outcome was inspected to select this amendment. Sections 1 and 8 above describe the original plan and remain historical where superseded below.

**Replacement program:** `tools/rssm_efficient_program.py`, new prefix/snapshot `rssmfast_20261030`. Original stage records/snapshots are retained, with the original pending program superseded rather than executed as duplicate work. The replacement preserves all 15 independent feature arms, null default, three screening seeds, ten NEW confirmation seeds, update budgets, twelve-step sampled C2, quality/cost limits, held-out data boundaries, two-hour online runs, the 80/40 split and fixed-family Bonferroni alpha 0.05/15. There is no early positive promotion.

| Wave | Fixed packages | Shared control rule |
|---|---|---|
| 1 | E01–E04 | One newly trained baseline per seed, per phase, for this wave only |
| 2 | E05–E08 | Fresh execution; no checkpoint reuse from wave 1 |
| 3 | E09–E12 | Fresh execution; no checkpoint reuse from other waves |
| 4 | E13–E15 | Same; online behavior applies to E14 only |

A baseline is shared by at most four features, with exact data/snapshot/seed/update/query matching and checkpoint-hash references in every paired receipt. It counts as one control replicate, never as four. Baselines are not shared across phases, waves, A/A and online A/B. Model and online arm order is deterministically randomized within seed/wave. Correlation between comparisons is expected; fixed-family Bonferroni and paired-seed sign inference remain, without assuming independence across features. Fresh wave controls address the historical time-drift concern; they do not eliminate it. Shared initialization/minibatch seeds can correlate fresh baseline executions across waves too; waves are not additional independent replicates. A shared-control design is an application of [contemporaneous shared-control research](https://arxiv.org/abs/2112.10967), not a claim that clinical-trial guarantees automatically transfer to SkyBot. Cost probes and A/A validate this implementation.

**Futility:** screens can stop when a mandatory per-seed integrity/mechanism/quality/cost guard fails. Confirmations stop a feature after any completed seed makes the existing all-ten acceptance criterion impossible, including failure of its declared primary threshold. Online comparisons stop a feature after a completed seed fails the positive uncertainty/A/A-floor rule or cannot be scored. Other features continue. Retain all completed data, the exact reason and observed/missing seeds. The result is *not eligible under this protocol / incomplete*, never a ten-seed regression/equivalence result or proof of no benefit. Seeds are not replaced or retried for favorable outcomes. Only a fully completed ten-seed confirmation may qualify as positive.

**Joint measurements:** primary/retention/shift windows are deduplicated at each checkpoint, evaluated once in a sorted union, then assigned to their original sets. Shared forward passes produce reconstruction, information, entropy and future errors. Identical query assignment and common rollout seeds apply to every arm; windows remain observations, not independent replicates. The original paired training routine retains its original default path; the new program explicitly selects single-arm execution and joint evaluation.

**Offline concurrency benchmark:** an exclusive queued host stage tests the actual tiny 128-pixel architecture/configuration, batch size and candidate objective on synthetic inputs. For each eligible feature, compare isolated baseline/feature jobs with the same two jobs concurrently, using separate processes/RNG/model/optimizer state. License only the measured baseline+feature pair if parameter/buffer fingerprints are bit-exact, all metrics finite, aggregate throughput improves by >=15%, and observed whole-device free VRAM stays >=1 GiB. A second conservative bound adds both workers’ peak reserved allocations and 1 GiB of context allowance, and must also leave >=1 GiB free. Timings include repeated CPU input preparation/transfers. E15 always runs serially. A failed/uncertain benchmark yields serial fallback. At most two workers are allowed and two arbitrary feature jobs are never licensed. The benchmark is not learning evidence, and the time estimate assumes no concurrency speedup. Real concurrent training failures remain incomplete rather than being silently retried for better results.

Concurrent training time is not a fair intrinsic cost comparison. Every checkpoint therefore receives a separate isolated cost probe after all learning workers for that seed finish: reload its architecture/optimizer into a disposable copy, run eight warm-up and 48 measured real-data updates, measure time/peak allocation, and discard the probe. The learning checkpoint and scientific metrics are unchanged. All packages, including E15 and the baseline, use the same probe definition. Real training timing is retained separately. This avoids licensing an efficiency win through unequal contention.

**Online execution remains serialized.** Pure CPU scoring/count extraction may overlap subsequent gameplay using at most two CPU workers. Working copies are pruned only after completion/scoring, using the campaign's existing retained-results policy. The CPU nodes are optional future execution targets; activating Kubernetes or a remote worker is not a prerequisite or part of this amendment.

**Calibration correction:** the original analyzer's default required-seed count was five, even though ASS-025 required ten. The new program calls canonical analysis with `required_seeds=10`, including the A/A power calculation, and tests that wiring. The checkpoint definitions and learning inputs are unchanged. No result existed for the original program, so none is rescored or rewritten. If no learning candidate survives, skip behavioral feasibility/A/A entirely. Empty or insufficiently powered instruments still block behavior claims.

**Recordkeeping:** save per-worker logs, immutable model/optimizer/RNG checkpoints, dataset/snapshot/query identities, baseline references, isolated cost receipts, concurrency measurements, early-stop reasons and per-wave decisions. The final report includes rejected/incomplete/missing branches. Projected savings come primarily from 19 rather than 30 model arms per seed across the waves, and 17 rather than 26 online arms per seed. The exact revised graph, estimate, tests and activation receipt are appended to GOV-020 / ASS-026 after implementation and validation. Previous 708.8-hour records remain the original estimate.

## Amendment 2. Correction after a false stop, before any comparison, 2026-10-31

**Why.** Revision 2 stopped at `data_check` on 2026-10-31 06:07 UTC with `snapshot drift: _vizdoom.ini`, a file the engine rewrites when it closes (ASS-026 RX-20). No screen, confirmation, instrument, A/A or behavioural stage had started, and the only numbers read from the stopped program were the dataset's shape and qualification. No result selected this amendment.

**Changed, prospectively:**

1. New prefix `rssmfast_20261031` and snapshot revision 3. All revision 2 records stay. Its dataset is not reused: collecting again proves the corrected collection path.
2. Files written by the engine are not part of a snapshot's identity. The collector runs the engine in the stage's directory. Real drift still stops the program.
3. A new stage `dryrun` must pass before any screen. It runs every feature's real learning worker, cost probe and paired record on the real dataset (seed 999, 60 steps), one short real online pass through scoring and pruning, and one real boot check, and lists every failure in one pass. **Its numbers are never evidence:** no decision stage reads them. Estimate 476.98 -> 478.08 h.
4. Exit 4 means the program could not run and is never a result about a feature; exit 3 stays a gate decision or stop. `candidates` exits 4 when a wave has no confirmation record, because an unfinished wave is not a wave that found nothing.
5. **An owner stop or a host restart restarts unfinished workers and seeds from their beginning** and records the interruption. This does not relax the no-outcome-driven-retry rule: an interrupted worker has produced no outcome, and a worker that failed or crashed without a restart still reads as incomplete. Time stopped by the owner does not count against a wave's budget.

**Not changed:** the 15 features, the waves, seeds 201-210, 3,000 and 9,000 steps, the Bonferroni family, every threshold, the first-exit instrument, the A/A requirement, the 80/40 budgets, the cost and quality guards, no automatic promotion.

## Amendment 3, 2026-11-01, in force (owner accepted ADR-010 the same day; no screen had run)

Before any screen ran, [ASS-028](ass-028-learning-review-findings-and-queue-record.md) found that E06's target of 8 nats conflicts with the information guard (section 7, at least half the baseline). E06's admission verdict is void, its raw results and checkpoints are kept as mechanism data, and rate control is tested under [ASS-027](ass-027-learning-ladder-protocol.md) instead. Other packages and all earlier text are unchanged. Primary and guards for E01 to E15 stay as written until a dated amendment says otherwise.

## Result 1 (audit of 2026-11-26) (owner 2026-11-26: "yes, write all five into the docs"): the `rssmfast_20261031` program

Waves 1 to 4, the report, the battery and the Phase 0 pilot (`p0_20261111_pilot`). Audited read-only on 2026-11-26 and reproduced from the raw data. Waves 2 to 4 had never been recorded in the docs before this block.

**Verdict: no feature should go forward.**

- **E02, E03, E04, E09 and E10 fail real guards.**
- **Noise:** the GPU rerun spread reaches 4 % on C2 and 6 % on z-info, larger than the +-1 % CLAUDE.md quotes. Pairing is not exact (D5).
- **E13 and E15 were failed by noise** (D4).
- **E06's mechanism latched;** its verdict is void (as Amendment 3 already said for admission).
- **E07's detector can never fire.**
- **E02's gate reads the wrong statistic.**
- **E05 was stopped at a cost boundary** (1.246 and 1.257 against 1.25), and it had the best seed.
- **The battery:** its event measures are mostly empty or biased, and the action probes sit at chance.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-026](ass-026-rssm-experiment-implementation-findings.md): RSSM experiment implementation: findings and outstanding host evidence
- [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md): Implementation plan: world-model objective repair, latent-prediction target and structured latents (WP-21 to WP-29)
- [GOV-021](../governance/gov-021-learning-loop-repair-plan.md): Implementation plan: repairing SkyBot's learning loop (WP-30 to WP-61)
- [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md): Learning forever: the six gaps, plan and record
- [GOV-033](../governance/gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
- [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md): The world model's math: a critique, and options that reflect human-like learning
- [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md): PPO investigation and the policy-learning improvement register
<!-- backlinks:end -->
