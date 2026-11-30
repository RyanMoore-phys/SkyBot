# World-model objective and structure changes: pilot and A/B protocol

> **Document control:** [ASS-023](../README.md#assurance) · Assurance / pre-registered protocol · **State:** Proposed protocol; thresholds are proposals, frozen when the first stage that uses them runs; **no result yet** · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-10-28. **Plan:** [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md). **Design and hypotheses:** [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md).
**Decision:** [ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md). **Standard:** [ASS-007](ass-007-adaptability-evaluation-protocol.md) (five seeds of one hour, positive on all five, each above its region of uncertainty; development evidence is not program evidence, section 14.1).
Results are appended below the line at the end, never edited into this protocol. A threshold changed after a result exists is a dated amendment that applies to future stages only.

## 1. Question

For each package WP-21 to WP-29, at the same size, data and code snapshot, does the changed world model learn at least as well as the baseline on stability, quality and cost (stage 1), and does it adapt better to unfamiliar maps (stage 2)?

## 2. Stage 1: the pilot (offline, per package)

Shape taken from [ASS-019](ass-019-predictive-coding-core-comparison-protocol.md) and the harness `tools/pc_pilot2.py` / `tools/rssm_size_experiment.py`: fixed Doom data (12,000 frames of the real adapter), tiny size, 3,000 steps per arm, the same batches in the same order, the real `WorldModel` with the Doom run's composed settings, held-out evaluation. The tool `tools/wm_pilot.py` (built 2026-10-29 for WP-21; registration in `tools/campaign.py`, stages `wm21_tests`, `wm_calibration_base`, `wm21_pilot`) selects arms by overlay and `tools/wm_calibration.py` holds the calibration measurements.

**Arms.** `base` (unchanged) plus the package's arms, one difference each:

| Package | Arms |
|---|---|
| WP-21 | `21a` (no dynamics floor); `21a+21b` with F = 1.0; `21a+21b` with F = 3.2; `21c` (unimix 0.01); `21d` (st_probs sampler) |
| WP-22 | `22aux`; `22lead3`, `22lead1` (pixel weight 0.3, 0.1); `22free` (no pixel term in the training signal, detached probe decoder); `22free_nog` (`free` with the anti-collapse guard off: the falsifier, never gated). All run in one pilot against `base`; `lead` and `free` are built into an A/B only if the step before them meets the gates |
| WP-24 | `scalar` (control); `perdim` |
| WP-25 | `stride` (k = 8); `surprise` (target rate 0.1) |
| WP-29 | `29back` (the reverse model alone: a control, not a claim); `29cyc` (the loop, gated); `29cyc_unfrozen` (the falsifier: reverse model not frozen; never gated); `29noinv`, `29cyc_noinv` (the inverse head removed alone and with the loop: diagnostics, never gated). All against `base`, selected with `--arms base,29back,29cyc,29cyc_unfrozen,29noinv,29cyc_noinv` |
| WP-28 | `conf_ens` (K = 4 ensemble heads); `conf_err` (error head); both against `base`; measured by C7, no gate and no stage 2 |
| WP-23, 26, 27 | defined at execution, from the same template |

The baseline calibration measurement (stage 0, section 2.3) runs first, on `base` only.

### 2.1 Common gates (all packages)

An arm passes only if **all** of these hold. Numeric values are proposals, to be frozen with the first stage.

| Gate | Condition |
|---|---|
| W0 | trainable parameters <= 1.05 x base (WP-21); <= 1.25 x base (WP-22 to WP-27; the EMA copy is reported separately) |
| W1 | no divergence; every logged value finite; no tracebacks |
| W2 | no collapse: final z-info >= 1 nat **and** no sustained decline, implemented as final z-info >= 0.5 x the largest z-info seen during training (z-info is the teacher-forced unclamped KL(posterior ‖ prior) on the held-out windows, measured at every evaluation); for WP-22, embedding effective rank >= the floor set by the `base` arm's rank x 0.5 |
| W3 | quality: open-loop error <= 1.10 x base (WP-21; pixel space, the existing metric) or <= 1.25 x base (structural; embedding space where the package defines it) and reconstruction <= 1.10 x base for WP-21; reward-head cross-entropy <= 1.10 x base and inverse-dynamics accuracy >= 0.95 x base **in stage 2 only** (see Amendment 1) |
| W4 | cost: seconds per training step <= 1.25 x base; acting time <= 1.25 x base; peak VRAM <= 1.25 x base |
| W5 | the off-state is byte-identical to `base` (the package's own suite; run before the pilot) |

Decoded-pixel open-loop error and reconstruction are **reported for every arm and gated only for WP-21 and `aux`** (<= 1.10 x base). For `lead` they are reported and not gated, by design: that mode trades pixels for a downstream measure, and the downstream gates W3 and the transfer probe (below) decide it.

### 2.2 Package-specific measures

- **WP-21:** prior open-loop error at 1, 4, 16 steps; the 99th percentile of the per-step KL; the fraction of categoricals below the old 0.1 floor; gradient norm into the prior.
- **WP-22:** embedding standard deviation per dimension; effective rank; `L_pred` and `L_probe` over time; transfer probe (`tools/transfer_probe.py`: freeze the encoder, train a small head on a held-out map) accuracy; whether `P_psi` (backprop) beats the PC core's Hebbian `obs_pred_net` on the same target (P22-4, reported only).
- **WP-24:** precision per dimension on the signal / noise fixture; the ratio; finiteness.
- **WP-25:** 1, 4, 16, 64-step embedding open-loop error; gate firing rate; slow-state change statistics.
- **WP-26 / WP-27 (stage 0 measurements):** AUC of the agency gap against evaluator-side keys; slot assignment consistency; both against a shuffled control.


### 2.3 Calibration and sampling-mode measurements (added 2026-10-28)

**Why.** The existing open-loop number rolls the prior out in eval mode, where the categorical sampler is an argmax: it measures one most-likely future against one realised future ([RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md) M-9, L-1 to L-5). A stochastic model needs measures of its *distribution* over futures. These are **reported for every arm and the baseline in every pilot** and are never silent; whether any is gated is decided by the baseline measurement (below).

**Measurements** (held-out windows, `context = 16` observed steps, `horizon = 12` imagined steps, `N = 8` sampled rollouts per window; decoded pixels through the unchanged decoder; sampling is obtained by switching only the sampler to its training behaviour, `m.rssm.categorical.train()`, with the rest of the model in eval mode):

| ID | Name | Definition | Reading |
|---|---|---|---|
| C1 | mode error | the existing `open_loop_mse` (argmax rollout) | unchanged, kept for continuity with ASS-019 |
| C2 | sampled error | mean over the N samples of MSE(sample rollout, truth), per step | how good a typical imagined future is |
| C3 | best-of-N error | per window, the minimum over N of MSE(sample, truth), averaged | whether the truth is *reachable* by sampling |
| C4 | dispersion ratio | `E[ MSE(sample_i, sample_j) ] / E[ MSE(sample_i, truth) ]`, i ≠ j | 1.0 for a calibrated model (truth looks like another draw); below 1 the model is over-confident (under-dispersed); above 1 it is over-dispersed. Reported per horizon step and as a mean |
| C5 | prior drift | `KL( q_{t+k} ‖ p_{t+k\|t} )` (unclamped, nats per frame) for k = 1, 4, 12, where `q` is the observed posterior and `p_{t+k\|t}` is the prior after k imagined steps with the real actions; and the ratio k=12 : k=1 | how fast the imagined belief drifts from what was observed |
| C6 | reliability error | one-step teacher-forced: bin the prior's confidence `max_k p_k` of each categorical, compare with how often it equals the posterior's argmax; report the expected calibration error and the mean confidence | whether the prior's stated probabilities match its hit rate |
| C7 | confidence quality (WP-28 only; `confidence_quality` in `tools/wm_calibration.py`) | for each confidence score `u` (`ens`, `err`): Spearman rho between `u` at step t and the realised one-step prior error KL(q_t ‖ p_t) (`rho_step_*`), and between `u` at the last observed state and the realised k = 4 step drift (`rho_drift_*`, mode rollout); AUROC for flagging the worst quarter of steps (`auroc_*`); shift sensitivity `mean u(held-out windows) / mean u(128 training windows)` (`shift_*`); the reliability (ECE) of the single prior and of the ensemble-mean prior (`ece_main`, `ece_ens_mean`) | reported; the useful direction is rho well above 0 and a shift ratio above 1. Never gated, and nothing may consume the scores without a new record (ADR-009 9) |

**Stage 0: the baseline measurement (`wm_calibration`).** Before any package arm is judged on C2 to C6, the *unchanged* baseline is measured once on the same data and batches as the pilots (`tools/wm_calibration.py`; the same 3,000 steps). Rules fixed now:

1. The stage is **measurement only**: it has no pass/fail and nothing is gated by it. It exits 0 when it completes, 2 when it cannot.
2. Its numbers set the reference for C2 to C6. A gate on any of them is added only by a **dated amendment below the line, applying to future stages**, written after the numbers are known (the same rule as the thresholds above).
3. Until such an amendment, a package arm that worsens C2, C3 or C5 by more than 25 % against the baseline, or moves C4 away from 1.0 by more than 0.25, is **flagged in the verdict** (`calibration_flags`), reported, and not a failure.
4. Reading rule for H-C (RES-011 section 6): under-dispersed means a mean C4 below 0.8; drifting means C5(k=12) > 4 x C5(k=1).

**What would change the plan.** If the baseline shows C4 well below 0.8 or large drift, the plan gains a reviewed package for stronger predictive structure (an autoregressive prior within a step, an ensemble of priors, or another head); if both are near calibrated, RES-011 L-2 and L-4 are recorded as not the bottleneck at this size and no such package is drafted. **Neither outcome is assumed.**

## 3. Stage 2: the A/B (per package that passes stage 1)

Two arms on one staged snapshot, paired seeds 1 to 5, one hour per seed, tiny size, eight streams, the shape of every other T1 (`t1_wp20_pc_core` in [ASS-019](ass-019-predictive-coding-core-comparison-protocol.md) section 2): `baseline` (the then-current default) and `changed` (one package's overlay). Source phase, target exposure on held-out maps, evaluation-only checkpoints, as the other T1 stages.

- **Primary:** the target-phase adaptability measure computed by `tools/eval_analyze.py`, `changed` minus `baseline`, per seed.
- **Secondary, always reported:** held-out world-model open-loop error, z-info, the package's own measures from section 2.2, steps per second per stream, acting latency, VRAM; deaths, kills, items and exits per stream-hour (reported, not gated).
- **Integrity:** no traceback; no non-finite loss; for WP-22 the collapse monitors.

## 4. Decision rules (fixed now)

| Outcome | Reading | Next |
|---|---|---|
| A pilot gate fails | the package is not worth a five-seed test as built | record which gate; no A/B; any retuned arm is a NEW pre-registered pilot, or the package is retired |
| `aux_noguard` does not collapse (WP-22) | the guard is not what protects the model, or the test does not measure collapse | stop; the protocol is revised by dated amendment before any claim |
| Gates pass, A/B positive on all five seeds, each above the noise floor | development-class evidence that the change adapts better | the owner decides promotion by a record superseding the relevant default (ADR-009 2) |
| Gates pass, A/B positive on some seeds only or inside the noise floor | **no claim**; recorded as inconclusive | the owner decides whether more seeds or a retuned arm is worth a slot |
| A/B negative on any seed by more than the noise floor | recorded as a negative result | the package stays behind its switch; not promoted |
| WP-26 / WP-27 stage 0 at chance (AUC <= 0.55, or consistency within the shuffled control) | negative result; step 1 is not built | closed and recorded in RES-007 terms |

## 5. Contract and unit tests that must exist before a stage runs

For each package, in the tier its content belongs to (`tests/world_model/`), each asserting its own falsifier (it must fail on the pre-change code):

- off-state byte-identical to the baseline (W5);
- the package's equation checked on a fixture with a known answer (GOV-019 sections 3 to 6 list them);
- the registered guard works in both directions (it prevents the failure, and without it the failure appears);
- checkpoint metadata records the options and a mismatch is refused by shape, not partially loaded;
- the growth tool refuses the option by name where no growth rule exists.

## 6. Limits

- Offline pilots on fixed Doom data say nothing about other games; the program's claim rests on stage 2 and the adaptability measure.
- Embedding-space metrics depend on the encoder, which differs between arms for WP-22; the pixel probe and downstream heads are the common ground, which is why W3 uses them.
- Thresholds in section 2.1 are proposals. They were chosen to be strict for the small repairs (1.10 x) and looser for structural changes (1.25 x, as in ASS-019).
- The noise floor for stage 2 is the ten-pair A/A floor already recorded ([ASS-016](ass-016-ab00-final-and-fresh-control.md)).
- **Nothing has been run.** This is a pre-registration of a procedure.

## 7. Related records

[GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md), [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md),
[ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md), [ASS-019](ass-019-predictive-coding-core-comparison-protocol.md),
[GOV-016](../governance/gov-016-predictive-coding-core-plan.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md), [ASS-013](ass-013-unattended-test-campaign.md),
[ASS-016](ass-016-ab00-final-and-fresh-control.md), [RES-004](../research/res-004-rssm-size-experiment.md), [FND-001](../foundation/fnd-001-ab-protocol.md).

## Amendments (dated; future stages only)

**Amendment 1, 2026-10-29, before any stage ran.** The stage-1 data (the first WP-20 pilot's 12,000 Doom frames) has zero rewards and no labelled action head, so the reward-head and inverse-dynamics clauses of W3 cannot be evaluated in the pilot; they apply in stage 2 (the A/B logs both). W2's "no sustained decline" is implemented as final z-info >= 0.5 x its maximum, measured at every evaluation. The calibration measure C5 reports only the horizons k that fit the imagined horizon (1, 4 and 12 at the default horizon of 12), and its ratio is named `C5_drift_ratio_last_to_1` (the longest k to k = 1; 12:1 by default). No threshold value was changed.

**Amendment 2, 2026-10-29, before any stage ran.** Owner decisions recorded in GOV-019 section 9a: WP-22 gains the mode `free` (no pixel term in the training signal; pilot arm after `lead`), and WP-28 is added as an outputs-only package judged by the new measure C7 with no gate and no stage 2. No threshold value was changed.

**Amendment 3, 2026-10-29, before any stage ran (WP-22 built).** (a) The falsifier of the anti-collapse guard is run on `free`, not on `aux` (with pixels present collapse cannot occur and the arm would prove nothing); its arm is `22free_nog`, expected to collapse, never gated, and an arm that does NOT collapse stops the package (decision rules). (b) The pilot measures two things for every arm that need no rewards: the **effective rank** and per-dimension std of the LayerNorm'd encoder embedding on held-out windows, and a **linear inverse-dynamics probe** on the encoder embeddings `[e_t, e_t+1] -> a_t` (fitted on 128 training windows, scored on the held-out ones, reported with the majority-class rate). The probe reads encoder vectors, never the RSSM latent, because the latent at t+1 is built from the action. (c) Gate profiles for WP-22: W0 trainable parameters <= 1.25 x base (the frozen EMA target encoder is reported, not counted); W2 adds effective rank >= 0.5 x base's; W3 for `aux` keeps the pixel clauses (<= 1.10 x) and adds probe accuracy >= 0.95 x base's; for `lead` and `free` the pixel clauses are reported and not gated and probe accuracy >= 0.95 x base's gates; W4 unchanged. (d) The inverse-dynamics clause of W3, reserved for stage 2 in Amendment 1, is therefore also evaluated offline through this probe; the reward-head clause stays in stage 2. No threshold value for WP-21 changed.

**Amendment 4, 2026-10-29, before any stage ran (WP-29 built).** (a) Gate profile `wp29` for `29back` and `29cyc`: W0 trainable parameters <= 1.10 x base (the reverse model is small); W1, W2 (z-info rule), W3 (open-loop error and reconstruction <= 1.10 x base, the pixels being unchanged by this package) and W4 as for WP-21. (b) Reported for every WP-29 arm and never gated: the **benefit report** (open-loop ratio to base, the last-step sampled-error ratio, the drift-ratio ratio of C5, and the monitors `cy_back`, `cy_cycle`, `cy_ratio` read at the end of training). (c) `29noinv`, `29cyc_noinv` (profile `diag`) and `29cyc_unfrozen` (profile `falsifier29`) have their gates computed for information (`passed_gates`) and are never counted as passing (`passed` is `None`). (d) The verdict compares the falsifier with the frozen arm (`open_loop_vs_frozen`, `cycle_loss_vs_frozen`); decision rule: if the unfrozen loop's open-loop error is clearly better than the frozen loop's, the freeze is not what matters and the design is reviewed by dated amendment before any claim. (e) No stage 2 is queued; a pass licenses the five-seed A/B for that mode only. No other threshold changed.

**Amendment 5, 2026-10-29, before any stage ran (WP-28 built).** (a) WP-28 arms are `conf_ens` and `conf_err` against `base` (profile `wp28`): their gates (W0 parameters <= 1.10 x base, W1-W4) are computed for information (`passed_gates`) and never counted (`passed` is `None`); C7 is attached to the verdict. (b) Because every confidence input is detached, every non-confidence metric of a confidence arm (open-loop error, reconstruction, z-info, calibration C1-C6) must equal base's up to run-to-run noise; a systematic difference is a defect of the build and is recorded as such, not as a finding. (c) The reading of C7 against the predictions P28-1 (the error head, Spearman rho > 0.3 on held-out windows) and P28-2 (ensemble shift ratio > 1.1) is a description, not a gate; nothing may consume the scores without a new record (ADR-009 clause 9). (d) No stage 2. No threshold value changed.

**Amendment 6, 2026-10-30, after the first pilots (future stages only).** (a) Run-to-run noise was measured: four unchanged `base` runs on identical data and batches spread by 10 % end to end in open-loop error (about +-5 % about their mean) and by +-1 % in z-info; the no-op control `29back` moved the last-step sampled error by 7.3 %. A difference in a single-run pilot is therefore **read as noise unless it exceeds 10 % in open-loop error, 7 % in the last-step sampled error or 3 % in z-info, or has been reproduced by a replicate run**; a pilot verdict that rests on a smaller difference says so. (b) The pilot's probe (inverse-dynamics accuracy on the encoder embeddings, 0.09 to 0.13 against 0.0625 chance) has too little resolution to gate W3 for WP-22; it stays reported, and a gate on it requires a stronger probe first. (c) The WP-22 collapse falsifier did not collapse in 3000 steps at tiny size; per section 4 the package stops until the protocol is revised, and a revised falsifier (a longer run, or a weaker EMA and KL) must be written before any WP-22 claim. No threshold value was changed by this amendment; the cost limit W4 (1.25 x) is recorded as failed by every WP-22 arm (1.24 to 1.28 x step time; 1.37 x memory for `free`).

## Results

None yet. Results are appended here with the date, stage id and record, below this line.

### Result 1, 2026-10-30: the first three pilots and the baseline measurement

The numbers, tables, predictions scored and readings are recorded in [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) section 11h (kept there so that each figure has one home). In short, under the pre-registered rules: `wm_calibration_base` reads **under-dispersed, not drifting** (C4 0.164; drift ratio 1.26); `wm21_pilot` exit 0, **all five arms pass W0-W4** with no calibration flag (only 21d moves something beyond the measured noise); `wm22_pilot` exit 1, **no gated arm passes (W4 cost for every arm; W3 for `22aux` by 0.005 on a weak probe) and the falsifier did not collapse, which the decision rules treat as a stop**; `wm29_pilot` exit 2, four of six arms ran (`29back`, `29cyc` pass the gates; no effect distinguishable from noise), the fifth crashed on a defect of the tool, fixed and re-queued as `wm29_pilot2`. No stage 2 has been queued for any package.

### Result 2, 2026-10-30: code review and local corrective pre-flight

[GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) section 11i records reproduced optimizer-isolation, diagnostic RNG, decoder checkpointing and verdict defects and their fixes. Eighteen new regression tests across world-model and campaign-report suites pass locally; the existing related suites pass as recorded in [ASS-013](ass-013-unattended-test-campaign.md) section 9. This is pre-flight evidence. Result 1 remains the result of the old host code: its reverse-only control was not isolated through optimization and its `free` decoder could bypass checkpointing. New host control/cost evidence is needed. WP-22's required falsifier stop is now enforced in the machine verdict, including missing or incomplete evidence. The protocol's metrics, thresholds, defaults and behavioral-claim gates are unchanged.

### Amendment 7, 2026-10-30: corrective host verification and bounded longer comparisons

**Authority:** the owner explicitly requested staging/scheduling on `main` for learning evidence and authorized longer learning budgets where needed. Applies only to new `wmfix_20261030_*` stages. Earlier results, thresholds and the default one-hour protocol are retained as history.

1. **Correctness first.** Both corrective regression suites, the schedule/gate suite and existing world-model suites run on the new snapshot, followed by CUDA checks for fused/unfused Adam isolation and a bf16 `free` decoder/checkpoint update. Any failure blocks the new learning work. All stages use the existing exclusive campaign driver; the current diagnostic finishes first.
2. **Controls.** One 3,000-step fixed-data run, seed 1, compares `base`, `29back`, `conf_ens`, `conf_err`. No-feedback controls must stay within 10% of base's sampled MSE and 3% of its z-info for behavioral spending to proceed. These tolerances follow Amendment 6; passing them is an integrity condition, not evidence of an improvement. C7 remains descriptive, with no score consumed by learning.
3. **Model-learning replicas.** Five independent initialization/sampling and batch seeds 1..5, paired within each seed: `base`, `21d`, `29cyc`; 9,000 updates per arm (three times the former budget); 256 held-out windows, or every available window if fewer. The episode split is unchanged. The primary model measure is C2 sampled MSE, lower is favorable. Report all five ratios and a 20,000-resample paired percentile bootstrap interval for the mean ratio, fixed analysis seed 20261030. A behavioral candidate needs C2 below its own paired base on all five seeds, the upper 95% bound below 1, all existing numeric quality/cost gates passed in each replica, and passing no-feedback controls. Two candidates are tested (`21d`, `29cyc`); both and the multiplicity are disclosed, with no selection presented as general program evidence. This is fixed-data model evidence, not proof of adaptation in play.
4. **WP-22 diagnostic only.** Seed 1, `base`, `22free`, `22free_nog`, 9,000 updates and the same held-out evaluation. It checks the corrected decoder cost and whether longer training changes the recorded guard-off outcome. It cannot clear the whole package's earlier stop or license a behavioral run; no `aux`/`lead` prerequisites or probe threshold are waived.
5. **Bounded instrument feasibility.** Only if a model candidate qualifies: two baseline seeds 101/102 of 120 minutes each (80 source, 40 held-out target). Require at least one newly attained `first_exit`, absent from `at_entry`, before scheduling further behavioral work. No new checkpoint or count-based primary is invented. If neither reaches it, stop this branch; do not silently extend time again.
6. **New calibration before new A/B.** Only after feasibility: ten interleaved A/A pairs, seeds 11..20, both arms 120 minutes per run on the SAME new snapshot and 80/40 split. Score all target phases at 40 minutes. Require all ten complete, nonempty calibrated pairs under the canonical ASS-007 scorer, excluding entry-true and uninformative checkpoints. The old 60-minute A/A noise floor is not reused for a different budget/snapshot.
7. **Behavioral proof attempt, conditional for each candidate.** `baseline` and one changed arm in the same stage and snapshot, paired/interleaved seeds 1..5, each 120 minutes with the same 80/40 split. Both primary and A/A use the canonical checkpoint attainment-curve measure; the original five-seed/noise-floor rule decides the record. Counts remain descriptive. Missing, crashed, excluded or empty scored seeds cannot support a claim. The two-hour budget is a prospective exception authorized here, never an extension chosen after inspecting an arm's scores. Promotion still requires an owner decision; no code automatically promotes a default.
8. **Budget and failure semantics.** Model/control/diagnostic work is estimated at about 15 host-hours; feasibility at 4; new A/A at 40; two potential A/Bs at 20 each. Roughly 99 host-hours is the maximum estimate if EVERY gate opens, excluding launch/analysis overhead. Most of that is conditional. Stage completion for an offline pilot means its evidence was written; a numerical gate failure remains a negative result in its verdict and does not imply approval. Incomplete pilots fail their stage. Failed prerequisite/viability/licence stages visibly block downstream work and cannot be bypassed automatically.

Results will be appended under new records. This amendment schedules a way to assess the fixes; it does not predict favorable evidence or cure the underlying measurement limits by declaration.

### Result 3, 2026-10-31: five-replica model evidence

`21d` 1.026 x base sampled error (95 % 1.004 to 1.059); `29cyc` 1.009 x (0.9998 to 1.017); neither eligible, so no behavioural stage opened under Amendment 7. WP-22 `free` failed its quality and cost gates at 9,000 steps and its guard-off falsifier again did not collapse, so the package stays stopped pending a protocol amendment. Full table: [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) section 11l. Development evidence only.

### Amendment 8, 2026-11-01, in force for future stages (owner accepted ADR-010 the same day)

The guard-off arm's failure to collapse stopped WP-22 under section 4, in two runs. An EMA target plus a predictor may avoid collapse without VICReg (BYOL; from memory, other settings), so the falsifier may not be able to fail. The required falsifier is now guard off, **no EMA, and gradient flowing through the target** (`22free_collapse`; the predictor stays because it is a required shape map, and the stop-gradient is what the literature names as the protection), plus a constant-target control (`22free_const`) as a positive control of the rank measure. If the falsifier collapses and the guarded arm does not, the stop is lifted for future stages. Until that is measured, the stop stands. See [ASS-028](ass-028-learning-review-findings-and-queue-record.md), [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) WP-34.

### Result of Amendment 8, 2026-11-01, stage `lrn_20261101_wp22_falsifier`

One seed, 3000 steps, 18,000 labelled frames. The stage ended rc=1 with `WM PILOT: FAIL`; that is the pilot's verdict, not a crash.

| Arm | Rank (of 128) | Embedding std | z-info, nats | Open-loop error | Sampled error C2 | Time per step vs base |
|---|---|---|---|---|---|---|
| `base` | 72.1 | 0.677 | 20.99 | 0.0243 | 0.0179 | 1.00 |
| `22free` (guarded) | 102.7 | 0.593 | 12.38 | 0.0219 | 0.0185 | 1.275 |
| `22free_collapse` (no guard, no EMA, gradient through the target) | 118.3 | **0.0028** | **0.003** | 0.0198 | 0.0197 | 1.270 |
| `22free_const` (constant target) | 102.5 | 0.888 | 0.547 | 0.0195 | 0.0198 | 1.268 |

**1. The collapse flag is wrong, and the rank measure is why.** The tool reports `collapsed: false` for `22free_collapse` because it reads only rank. Effective rank normalises the singular values, so it ignores scale: an embedding that shrank 240-fold still scores 118, and a complete collapse leaves a flat spectrum of noise. By z-info and by spread the arm collapsed and the guarded arm did not. The constant-target control, which this amendment added to test the rank measure, also stayed high (102.5), although there its embedding kept its spread, so it tests the measure less sharply than intended.

**2. The earlier stops were real.** `22free_nog` in `wm22_pilot` and `wmfix_20261030_free_long` kept z-info of 11.6 and 16.6 and a std of 0.93. With the EMA in place, removing the guard did not collapse the model by any measure, so those arms really did not collapse. The EMA, not the guard, appears to be what protects it.

**3. Open-loop error rewards a model that holds no information.** The two arms with the least z-info have the lowest open-loop error, about 0.80 x base against a run-to-run noise of about 10 % end to end, while sampled error ranks them last. So a lower open-loop error is not by itself evidence of a better model, including `22free`'s 0.90 x here. Earlier pilot readings that lean on this number should be read with that in mind (they are argmax rollouts, RES-011 M-9). Separately, C2 with 0.003 nats is only 10 % worse than C2 with 21 nats. One seed, and the battery on the rate pilot tests this properly; it fits the reading that much of the 21 nats does not buy prediction.

**4. Also read.** The inverse probe is at or below the majority class in three of the four arms (0.094 to 0.110 against 0.116; `22free_const` 0.123), so the gate `probe_keep` compares against a base that shows nothing. `22free` also fails the cost gate at 1.275 against 1.25.

**Standing:** the stop stays. Reading the collapse by z-info and spread would lift it, but choosing the measure after seeing the data is the owner's decision, so this is proposed as Amendment 9. It changes nothing now: `22free` fails on cost, and no WP-22 stage is queued.

### Amendment 9, 2026-11-01, PROPOSED, not in force

A falsifier arm counts as collapsed if its final z-info is under `z_info_min` (1 nat) or its embedding `std_mean` is under 0.1 x base. Rank stays reported, and remains a test of dimensional collapse only. `tools/wm_pilot.py` `gate_arm` is unchanged until the owner accepts this. On this result it would read `22free_collapse` collapsed, `22free` not, and `22free_const` collapsed on z-info alone.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-027](ass-027-learning-ladder-protocol.md): Learning ladder: measures, gates, predictions and proposed instrument
- [GOV-020](../governance/gov-020-rssm-experiment-program.md): RSSM experiment program: all recommendations from the two reviews
- [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md): Implementation plan: from today's SkyBot to affective memory and learning
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
