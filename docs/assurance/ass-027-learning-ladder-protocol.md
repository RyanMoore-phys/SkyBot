# Learning ladder: measures, gates, predictions and proposed instrument

> **Document control:** [ASS-027](../README.md#assurance) · Assurance / pre-registered protocol · **State:** Protocol; in force for the stages of 2026-11-01 (ADR-010 accepted), thresholds of section 5 frozen as written for them; **no result yet** · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-01. **Plan:** [GOV-021](../governance/gov-021-learning-loop-repair-plan.md). **Designs:** [RES-013](../research/res-013-learning-loop-component-designs.md). **Catalogue:** [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md). **Decision:** [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md). **Standards it does not replace:** [ASS-007](ass-007-adaptability-evaluation-protocol.md) for behaviour claims, [FND-001](../foundation/fnd-001-ab-protocol.md) for A/B form, [ASS-025](ass-025-rssm-experiment-protocol.md) for E01 to E15.

Results are appended below the line at the end, never edited into this protocol. A threshold changed after a result exists is a dated amendment that applies to future stages only. **Evidence comes from `main`**; a local run is a pre-flight (CLAUDE.md section 0). Evaluator labels grade and never enter a kept brain's input, loss or reward ([ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md)).

## 1. Question

Which link in SkyBot's learning loop is broken, and does a named repair improve that link, at the same data and code snapshot, in a way the next link up can use?

## 2. The ladder

Each rung is cheaper than the one above it, and a failure names what to fix. A rung is passed by a package at a seed count and with a noise floor stated there. A package may be read on any rung; it may not spend behaviour hours until it has passed the rungs its mechanism passes through.

| Rung | Question | Measures | Data | Cost |
|---|---|---|---|---|
| **0 Integrity** | Are transitions, labels and contracts right? | Off-state identity, lag probe, contract tier, boot | Suites, short boot | Minutes |
| **1 Representation** | Does the latent hold what matters, and does surprise mean anything? | M-01, M-02, M-03, M-04 | Fixed labelled data, checkpoints | About 1 h per set |
| **2 Action knowledge** | Does the model know what actions do? | M-05, M-06 | Same, plus matched interventions | About 1 h |
| **3 Imagination** | Are sampled futures honest and useful? | M-09, M-10, M-11, M-12, M-13 | Same | About 1 h |
| **4 Policy signal** | Can the policy accumulate a preference? | M-07, M-08, positive control | Online short runs | 3 to 15 h |
| **5 Experience** | Does behaviour produce better data? | M-15, M-16, M-17 | Online, descriptive | Same runs |
| **6 Capability** | Can it do things it could not? | M-18, M-19, M-20 | Online, with A/A | 10 to 40 h |
| **7 Adaptation** | Does it adapt to the unfamiliar? | ASS-007 checkpoints, first-contact M-21 | Cross-map, later cross-game | Owner-gated |

## 3. Measures

"Probe" = a linear classifier or regressor, fitted on held-out-by-episode splits. Labels are evaluator-only, kept beside frames. Every measure reports seed-level values and the same measure on a shuffled control.

| ID | Measure | Definition | Reads |
|---|---|---|---|
| M-01 | State sufficiency | Probe accuracy from `[h,z]` and from `z` alone for: enemy visible, wall ahead, door or switch in view, health band, ammo band, coarse place, by **object class** so a small target is seen apart from a wall | LAT-01, FIX-06 |
| M-02 | Rate and capacity | z-info, share of capacity across sizes, prior and posterior entropy | LAT-01 |
| M-03 | Event alignment | AUROC of per-frame KL for evaluator events (kill, pickup, door, damage), by event, against shuffled time; KL's share above its baseline | LAT-01, RES-005 |
| M-04 | Gap decomposition | One-step KL and pixel gap by action family, event, boundary, time since action change, stream; gradient share and conflict from E02 where read | LAT-02 |
| M-05 | Action sensitivity | From one real history, KL and embedding distance between prior under each candidate action; compared with real differences in matched contexts (same stored spawn and short replayed action prefix, or synchronous clock) | LAT-03, INS-05 |
| M-06 | Inverse by family | Inverse accuracy per family (turn, move, strafe, fire, use, weapon, no-op), held out, majority baseline per family | FIX-16 |
| M-07 | **Split-half preference agreement** | Correlation over unseen probe states of mean per-state logit change from independent rollouts: odd and even streams each drive a detached one-step update | POL-01 to POL-05, INS-07 |
| M-08 | Accumulation | KL from first policy against the sum of update KLs (0.304 against 0.483 in ASS-003), and action shares over time; held-out EV beside in-sample EV | POL-07, FIX-14 |
| M-09 | Calibration | C1 to C6 of ASS-023 section 2.3, with **dispersion read beside rung 1** | FIX-10 |
| M-10 | Drift above floor | KL_k minus KL_1, pixel error by step, against copy-last by step | FIX-10 |
| M-11 | Sampling truth | In dream code, K rollouts under one action sequence differ; decoded spread | FIX-02, FIX-03 |
| M-12 | Branching index and ranking stability | `B` and `R` of RES-013 section 8, by familiarity quantile | INS-14, IMG-05 |
| M-13 | Dream honesty | Dream-predicted intrinsic against real intrinsic on the following real rows; dream value against real return | IMG-03, IMG-09 |
| M-14 | One-shot prediction | Second-exposure prediction gain over GRU alone, on repeated events | MEM-01 |
| M-15 | Displacement | Net displacement over path length per segment; maps and evaluator cells per stream-hour | POL-10 |
| M-16 | Action structure | Hold-length distribution; wall-hugging share (held move with no view change) | POL-10 |
| M-17 | Income audit | Per-channel share, per-step pay against time, pay against evaluator progress, ledger concentration | FIX-07, POL-06 |
| M-18 | Ladders and survival | Items and kills attainment area (ASS-024 section 11), survival time, deaths, cells; always together | INS-01 |
| M-19 | View reach | Share of goal views reached within budget and time to reach, by difficulty band, with floor from random and from a wandering policy | INS-02 |
| M-20 | Nursery exits | Exit rate on small maps | INS-06 |
| M-21 | First-contact speed | Decisions to a stable signature for each button in an unseen layout; time to first effect | INS-13 |
| M-22 | Cost | Environment interactions, wall time, updates, parameters, peak memory, acting latency for every arm | INS-10 |

## 4. Design rules for every comparison

1. **In-stage, interleaved baseline, paired by seed.** No shared baseline (ASS-024 4.2).
2. **Three seeds to screen, ten new seeds to confirm** at the model level; one package per arm. Replication is by seed, never by windows.
3. **Noise first.** Every rung reports an A/A on the snapshot where it runs, before reading small effects. Known pilot noise: about +-5 % open-loop, +-1 % z-info (ASS-023 Amendment 6).
4. **Falsifier arm where a design has one**, and a required falsifier must be able to fail.
5. **No metric switching.** A package names its primary rung measure when staged. Everything else is reported, not decided on.
6. **Multiple comparisons.** The family is named at staging; fixed-family correction as ASS-025.
7. **Behaviour claims** keep the owner's rule: all seeds positive, above their uncertainty and the A/A floor (ASS-007). Ladder results are development evidence and license the next rung, nothing more.

## 5. Stage-level gates (proposed)

| Gate | Passes when |
|---|---|
| G-R1 | M-01: no object class falls below baseline by more than its A/A band, **and** either M-03 improves beyond noise or M-02 shows z-info no longer tracks capacity |
| G-R2 | M-05 action differences correlate with matched real differences above shuffled, in every seed; M-06 above the family baseline for turning and moving |
| G-R3 | M-11 true in code; M-09 dispersion moves toward 1 with no loss at G-R1; M-13 reported |
| G-R4 | M-07 above A/A band on every seed; M-08 accumulation rises; the positive-control contrast is on record |
| G-R5 | M-15 rises beyond the A/A band, and M-16 shows no wall-hugging explanation |
| G-R6 | ASS-007's unanimous rule, on the amended instrument of section 8, if adopted |

A gate failing is recorded with the measure that failed. A retuned arm is a new pre-registered pilot.

## 6. Cost gates

ASS-023's and ASS-025's 25 % limits were written to protect a saturated acting loop. **Until WP-31 reports,** the proposal is: acting latency at most 1.25 x always, since it changes the agent; training time and memory are reported and limited by what fits under ADR-005 at the headroom WP-31 measures. If WP-31 finds no headroom, the old limits stand.

## 7. Pre-registered predictions

Written before any run. A wrong prediction is recorded as wrong.

### Latent

- **P-35a.** At `rate_v3`, z-info falls by at least half and no longer tracks capacity. If it does not fall, the controller or the weights do not act as computed, and LAT-01's arithmetic is wrong.
- **P-35b.** Reconstruction worsens by 10 to 60 %, and sampled one-step error approaches reconstruction, closing most of the 0.0224 against 0.0177 gap.
- **P-35c.** Dispersion rises from about 0.2 to above 0.4.
- **P-35d.** M-03 event AUROC rises beyond noise. **This is the main test: if P-35a holds and P-35d does not, the KL is smaller but no more meaningful, and the churn reading is wrong as stated.**
- **P-35e.** M-01 holds for large features and falls for some small object at the harshest arm. If nothing falls, an even tighter rate is worth testing.
- **P-35f.** `rate_t8` behaves like E06 where both exist, and E06 fails its information guard. This is expected, and voided by WP-34.

### Imagination

- **P-36a.** With sampling on, M-11 goes from zero to non-zero.
- **P-36b.** With the quantile gate in measure mode, value-gate pass is above 0 and distill loss is reported.
- **P-36c.** Sampling alone does not change behaviour measurably. If it does, FIX-02 mattered more than expected.

### Policy

- **P-33a.** The positive control beats the random floor on kills per stream-hour by more than the A/A band, within one hour. **Wrong if not; then the learner itself is the first problem.** The author's confidence is only moderate.
- **P-37a.** Online M-07 is below 0.2 under `current` and higher under `return_baseline` and `lagged`, as offline suggests.
- **P-37b.** Agreement gains do not by themselves raise any rung 6 measure, because the reward teaches turning (ASS-003).
- **P-38a.** M-15 rises by at least 2 x with `hold`. **P-38b.** `levy` beats `hold` on displacement. **P-38c.** Exits may first appear in a nursery, not on MAP01. **Falsifier:** wall-hugging explains the displacement.
- **P-39a.** Pay per step becomes non-flat under `slow`, rising with evaluator cells. **P-39b.** The farm detector fires more at first under `slow`.

### Later phases

- **P-41a.** Dream-predicted pay correlates with next-row real pay at rho above 0.3 on held-out episodes. If not, dreams should not teach.
- **P-42a.** Abduction passes its enumeration fixture. **P-42b.** The all-action gradient raises M-07 only where M-05 is above its shuffled control.
- **P-44a.** z-info falls and M-03 rises with warp-first decoding, relative to the same rate. **P-44b.** Scene entries are its worst case.
- **P-46a.** Permuting action slots leaves performance unchanged after babbling. **P-46b.** First-contact speed improves in a held-out action layout.
- **P-47a.** The reproduction rate of surprise x agency events exceeds the base rate only where RES-005's step 0 has shown structure.
- **P-50a.** View reach beats the WP-32 floor on small maps first.

### Overall

- **P-All.** No single package moves a rung 6 measure beyond noise before WP-38, WP-39 and WP-41 exist together. If one does, the loop reading of this program was too pessimistic.

## 8. Proposed amendment to the instrument (ADOPTED by the owner 2026-11-07, ASS-007 Amendment 9; kills from HITCOUNT/DAMAGECOUNT)

**Problem:** `first_exit` is the only discriminating checkpoint in the Doom proxy, and has never fired in about 1,350 stream-hours.

**Proposal, for development A/Bs only:**

1. **Primary set:** items and kills ladders (attainment-curve area), reported with survival time, deaths and cells; a change must not win by wandering or by dying faster. Thresholds rescaled for the budget, chosen from A/A runs only, then frozen.
2. **Fresh ten-pair A/A** on the new snapshot and budget, on which a minimum detectable effect is computed.
3. **Graded target maps:** MAP29 to MAP32 stay as the hard band; add easier held-out maps so counts are less dominated by hazards.
4. **Keep `first_exit` as a ceiling,** never as a gate, until it has fired. View reach joins once WP-32 has a floor.
5. **The program metric is unchanged:** adaptability at the owner's checkpoints in Minecraft (ASS-007 15).

Limits, from ASS-024: thresholds come from the runs that give their noise, so figures are optimistic until the fresh A/A; items partly reward wandering; a quieter instrument does not create an effect.

## 9. Proposed stages (not staged)

Prefix `lrn_20261101_`. All through `tools/campaign.py`, in a new immutable snapshot. Hours are conditional estimates.

| Stage | Package | Rung | Hours | Requires |
|---|---|---|---|---|
| `tests_p1` | WP-30 to WP-34 suites | 0 | 0.3 | snapshot |
| `battery_base` | WP-30 on kept baselines | 1 to 3 | 1 | `tests_p1` |
| `profile` | WP-31 | 0 | 0.5 | `tests_p1` |
| `floor`, `poscontrol` | WP-33; owner's ADR-011 ruling | 4 | 3 + 3 | `tests_p1` |
| `battery_screens` | WP-59, if the screens ran | 1 to 3 | 2 | `battery_base` |
| `tests_p2`, `rate_pilot` | WP-35 | 1 to 3 | 0.2 + 8 | `battery_base` |
| `tests_img`, `img_boot` | WP-36 | 3 | 0.2 + 2 | `tests_p1` |
| `tests_adv`, `adv_ab` | WP-37 | 4 | 0.2 + 15 | `profile` |
| `tests_hold`, `hold_ab` | WP-38 | 4, 5 | 0.2 + 6 | `tests_p1` |
| `tests_nov`, `nov_ab` | WP-39 | 5 | 0.2 + 12 | `tests_p1` |
| `aa_ladder` | WP-32 fresh A/A | 6 | 20 | Owner's amendment |

Total to the end of Phase 3, about 74 host-hours. Compare with 478 h queued today, about 385 h of which is unreachable without an exit.

## 10. Limits

Probes can pass on what is not used; labelled data is one game; fixed data is not the policy's own distribution; matched interventions are approximate in a real-time game; three-seed screens reject but do not establish. Nothing here measures adaptability, which only rung 7 does. Thresholds are proposals until frozen.

## 11. Related records

[GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md), [RES-013](../research/res-013-learning-loop-component-designs.md), [ASS-028](ass-028-learning-review-findings-and-queue-record.md), [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md), [ASS-023](ass-023-world-model-changes-pilot-and-ab-protocol.md), [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md), [ASS-025](ass-025-rssm-experiment-protocol.md), [ASS-003](ass-003-policy-learning.md), [FND-001](../foundation/fnd-001-ab-protocol.md), [ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md).

## Amendment 1, 2026-11-01, as built, before any stage ran

Section 8 stays a proposal: ASS-007 is not amended and `aa_ladder` is not staged. Section 9's stage list is superseded by `tools/learning_ladder_program.py` and GOV-021 section 14. Changes: `diag` has three arms and so 9 h, each seed including an in-stage baseline; M-05 scores the prior under the taken action against the 15 others, against what really followed, with a shuffled-label control, and measured interventions wait for the synchronous clock; M-12 reports prior entropy by familiarity quartile, and `R` waits for a value signal (WP-41); M-14 waits for WP-52; M-07 runs in the `diag` baseline and positive-control arms and in `imag_check`; three rate seeds at 3,000 steps give the screening read of P-35, with no confirmation staged. Predictions in section 7 are unchanged.

## Amendment 2, 2026-11-02, RES-015's first named items, before any of their stages ran

Stages: [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 16. All arms are diagnostic and development evidence under ADR-011 clause 3, except `null_real` and `norm_fresh`, which are ordinary reward in discarded evaluation roots. No claim follows from any of them. Predictions, as written before the runs: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 9. **Read by map and within the budget with `tools/policy_bench.py`; kills are no longer a criterion, the player's damage and hits are (PF-18).** Three seeds an arm, or two for `kills` and `mixes`, cannot carry a claim: a gain is a lead for a five-seed run. **Reading rules, fixed now:** IMP-08: a mix "beats uniform" only if both its seeds exceed both of uniform's, and `still` must earn clearly less, or the income does not depend on acting and no conclusion follows. A state-blind mix is only a lower bound on what a policy could earn, so a null here does not prove that no state-dependent policy could climb. IMP-03: entropy and I(S;A) are retired as signs of learning if the shuffled arm moves them at least half as far as the real arm. IMP-09: RES-015 section 3.8's table, at equal policy age, damage per 15 minutes for paid, income for normal; a warmed arm "climbs faster" only if all three seeds exceed the fresh arm's matching seed-mean range. The battery cannot be read on these live models, because a finished run's brain is pruned; `z-info` and fresh loss in the run log are what remains on how mature the model was.

## Amendment 3, 2026-11-02, lives that build on each other, before any of their stages ran

Stages: [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 17; predictions P-IMP-39 to P-IMP-42 as written in [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 9. These arms are ordinary reward in discarded roots, not diagnostic arms; they are development evidence and license a five-seed run at most. **Reading rules, fixed now.** (1) The primary measure is places per stream at 60 minutes from the `doom life:` lines, within the budget; an arm "reaches more" than its comparison only if all three of its seeds exceed all three of the comparison's. (2) "Lives build" is read from the same lines: late lives' new places and the share of late lives that find any. (3) Deaths per hour and income are reported beside every comparison; an arm that reaches more only by dying more is reported as such. (4) A drive is credited only if `act` beats its `shifted` twin by rule 1 or on the share of stuck spells escaped; otherwise extra randomness, not the trigger, is the explanation. (5) The dry run is never evidence. (6) Kills are not read (PF-18).

## Amendment 4, 2026-11-04, the agent's own predicted life, before any of its stages ran

Stages: [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 18. Predictions P-IMP-44a to P-IMP-46, as written in [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 9. These arms are ordinary reward in discarded roots: development evidence, licensing a five-seed run at most.

**Reading rules, fixed now:**
1. **Validity first.** Each arm's last `life/value:` line gives r and AUC on finished lives. Pain or fear is credited in an arm only if that arm's AUC is above 0.6 in all three seeds; otherwise the term paid noise, and that is the finding.
2. **Pain** (`lv_pain`) "makes lives longer" only if all three of its seeds have fewer deaths per hour than all three of `lv_base`'s. The timing is credited only if the same holds against `lv_pain_shift`; otherwise the explanation is extra negative pay.
3. **Fear** (T2) is read the same way: `lv_fear` against `lv_pain`, then against `lv_fear_shift`.
4. **Hiding is reported, not credited.** Places per stream at 60 minutes and damage are reported beside deaths. An arm that dies less while reaching fewer places (all three below all three) is described as hiding.
5. **The exit is descriptive.** Each arm's best walking distance, its median per life, early and late, and the lives on which USE could reach the switch are reported for every arm, `nov_*` reruns included; they are not a criterion.
6. **Cost.** The fear arms' decisions per hour (from the `life/value:` step counts) are reported against `lv_pain`'s.
7. As before: the dry run is never evidence, and kills are not read.

## Amendment 5, 2026-11-21, the actor without a critic (IMP-49), before any of its jobs ran

Package: [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 19 (WP-75). Item: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) IMP-49. Run on the Slurm cluster ([OPS-012](../operations/ops-012-slurm-cluster.md)); scored by `tools/ta_grpo_report.py` exactly as written here.

**Design.** The hazard world with pain (0.5) and fear (0.1) paid, the reward PPO was shown to climb there (GOV-031 fix 6: 8 of 10 seeds died less, [ASS-035](ass-035-lifelong-fixes-protocol.md) Result 2); GOV-031's leg exactly (24 segments of 256 decisions, two streams). Arms: `ppo` (the critic's GAE advantage), `ppo_aa` (the same at seed + 1000: the noise floor), `tagrpo` (`policy.advantage.source: segment_group`), `tagrpo_null` (the same, its advantages shuffled across the whole rollout: the falsifier). Fresh seeds 21-30. Each seed's four jobs run in one Slurm job, on one machine. Measures from the appraisal dump's truth: deaths per 1,000 decisions in the last third of the leg (lower is better) and decisions per death (higher is better). Claim rule: `kofn_verdict`, `floor_rule` "t", A/A SD from `ppo` - `ppo_aa`, family 4 (2 comparisons x 2 measures).

**Predictions.**
- **P-TG-1, mechanism (validity).** Every `tagrpo` and `tagrpo_null` job scores segments on at least half its rows, never falls back to the critic, and the null shuffled at every update that ran (`tagrpo` never); pain is paid in every arm; no seed's arms ran on different machines. A job failing this is INVALID, never scored. Expected: met.
- **P-TG-2, the falsifier.** `tagrpo` dies less than `tagrpo_null`. Expected: **met**. If not, a `tagrpo` gain over `ppo` cannot be credited to its advantages.
- **P-TG-3.** `tagrpo` dies less than `ppo`. Expected: **NOT met** (no claim): in this small world the critic is probably not the limit, and 10 seeds detect only large effects.
- **P-TG-4, descriptive.** The mean of `tagrpo` - `ppo` deaths lies within one A/A SD: no worse without the critic. Expected: met.

**Reading rules.** Decisions per death is read beside deaths, never instead. The machine of each seed is reported; nothing is pooled across a seed's machines. This is development evidence in a toy world, not a behavioural claim for Doom; a pass here licenses a Doom A/B only by the owner's decision.

## Results

Appended here, dated, with stage IDs.

### 2026-11-01, first results (no rung read yet)

- **`lrn_20261101_tests2`:** all 15 suites passed on `main`, the GPU contract included ([ASS-013](ass-013-unattended-test-campaign.md) section 17).
- **`lrn_20261101_data`:** 18,000 frames of real-time random play across 242 episodes, 208 mixed intervals dropped; enemy in view 16.8 % of frames, item 44.3 %. SHA-256 prefix `1cc76f6cbbce`.
- **`lrn_20261101_wp22_falsifier`:** the collapse flag reads rank, which cannot see a complete collapse. Open-loop error is lowest in the two arms with the least information. Table and reading: [ASS-023](ass-023-world-model-changes-pilot-and-ab-protocol.md), Result of Amendment 8. **This affects how this ladder is read: open-loop error alone is not evidence for any arm of WP-35.**
- **`rssmfast_20261031_w1_screen`,** model evidence on fixed data:

| Feature | Isolated cost vs baseline | Outcome | Reading |
|---|---|---|---|
| `blocked_core` | 1.30 | Stopped after seed 1 on the 1.25 cost guard | Not a harm test |
| `dependent_prior` | 1.52 | Stopped after seed 1 on the cost guard | Not a harm test |
| `gradient_balance` | 1.90 | Stopped after seed 1 on the cost guard | Not a harm test |
| `burn_in` | 1.13 | `screen_pass`: all guards cleared | C2 ratio 1.030, 1.006, 1.078 on three seeds, median 1.03. **It passes the guards and improves nothing:** the confirmation threshold is below 0.95, and every seed is worse than baseline |

A screen pass only makes a feature eligible for confirmation, and confirmations are held (ASS-028 section 3.4). Nothing here is promoted.

### 2026-11-02, rate pilot, profile, imagination check, and `diag` in progress (read 00:15 UTC)

**`lrn_20261101_rate_pilot`,** finished 17:56, all 21 arms, no failed measure. Three seeds at 3,000 steps on fixed data, development evidence. Means, with range where it matters:

| Measure | `base` | `rate_lo` | `rate_v3` | `rate_t16` | `rate_t8` | `rate_t4` | `rate_t2` |
|---|---|---|---|---|---|---|---|
| z-info, nats | 18.1 | 16.5 | 15.1 | 15.5 | 13.9 | 12.6 | 11.9 |
| Prior entropy, nats | 34.0 | 31.7 | 29.0 | 29.3 | 27.9 | 26.9 | 26.7 |
| Prior action sensitivity, nats | 0.154 | 0.266 | 0.459 | 0.460 | 0.467 | 0.454 | 0.466 |
| Action top-1 (chance 0.0625) | 0.101 | 0.092 | 0.115 | 0.109 | 0.117 | 0.124 | 0.133 |
| Reconstruction, last three logged | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 |
| Sampled error C2 | 0.014 | 0.013 | 0.013 | 0.013 | 0.013 | 0.013 | 0.014 |
| Dispersion C4 | 0.187 | 0.190 | 0.207 | 0.217 | 0.221 | 0.209 | 0.223 |
| Drift above floor, nats | 5.25 | 6.50 | 8.57 | 8.51 | 9.18 | 9.43 | 10.19 |
| M-03 damage AUROC (shuffled about 0.46) | 0.687 | 0.688 | 0.703 | 0.695 | 0.698 | 0.696 | 0.694 |
| M-03 kill AUROC (**n = 4**) | 0.702 | 0.772 | 0.822 | 0.776 | 0.791 | 0.777 | 0.773 |
| Seconds per step | 0.144 | 0.145 | 0.145 | 0.145 | 0.145 | 0.145 | 0.145 |

**A limit of the design, mine.** The controller can change `rep_scale` by at most 0.1 % per step, so it can only rise from 0.1 to about 2.0 in 3,000 steps. `rate_t2` ended at 1.85 and still climbing with 10 to 14 nats of raw KL; `rate_t16` sat at its floor of 0.01. **So 2, 4 and 8 nats were not tested; the target arms are ramps.** A fair test needs a faster controller or a longer run.

**Predictions as written.**

| Prediction | Outcome |
|---|---|
| P-35a: z-info falls by at least half at `rate_v3` | **Wrong** at this budget: down 16 %. So LAT-01's arithmetic does not carry over as computed |
| P-35b: reconstruction worsens 10 to 60 %, and sampled error approaches it | **Wrong:** reconstruction flat, sampled error flat |
| P-35c: dispersion above 0.4 | **Wrong:** 0.19 to 0.22 |
| P-35d: M-03 AUROC rises beyond noise (the main test) | **Not supported.** Damage moves by at most 0.016. Kill rises in every arm but has only 4 events, and pickup does not beat its shuffled control. Under this protocol's wording, the churn reading is not supported at this budget, and the arms did not reach low rates |
| P-35e: large features hold, a small object falls at the harshest arm | **Half:** nothing fell, within noise. The protocol's own consequence stands: a tighter rate is worth testing, which needs the controller fixed |
| P-35f | Not scored: E06 has not been read |
| P-36a: M-11 goes from zero to non-zero with sampling | **Right:** default 0, stochastic 0.16 to 0.18 |
| P-36b: value gate above 0, loss reported | **Right, barely:** live pass 0 to 0.5 %, loss 0.73 to 1.46, measure mode |
| P-37a, first part: online M-07 below 0.2 under `current` | Holds, on a measure with defects: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) PF-07 |

**What did move.** Sensitivity tripled at no cost, and it follows `dyn_scale` (0.1 gives 0.27; 1.0 gives 0.46 whatever the rate), with action top-1 up slightly. The price is more drift, and it grows as the rate falls. **So the useful part appears to be training the prior harder, not cutting information.** Nothing is promoted; a screening read.

**`lrn_20261101_profile`:** [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 6. Reward assembly dominates; PPO is about 5 %; empowerment costs about three times episodic novelty and pays about nothing.

**`lrn_20261101_imag_check`:** one 15-minute run. Five readings of `split_half_r`: +0.06, +0.02, +0.04, -0.23, -0.44. `ev_before_fit` 0.16 to 0.63. The baseline's distillation weight at the same stage is near 0.0004 (`lrn_20261101_profile`: "INERT"); under the quantile gate it is 0.05 to 0.10, as designed.

**`lrn_20261101_diag`, in progress, partial:** counts, action shares and telemetry are in [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 3. Target-phase kills: baseline 286, 298; paid 404, 516; floor 247. **P-33a is not scored until the stage ends,** and the A/A band it names does not exist for this design, so it will be read against the floor and the baseline, and said so.

**Corrections to measures.** M-07 and `ev_before_fit` have defects, recorded as PF-07 and PF-08 in RES-015, proposed repairs IMP-01 and IMP-02, not made. M-01 and M-05 read the posterior, not the policy's real input (PF-01, IMP-04).

### 2026-11-02, `lrn_20261101_diag` final and `lrn_20261101_reward_audit`

**`lrn_20261101_diag`** ended 04:24 UTC, rc 0, nine runs, no crash. Tables, per-map counts and action shares: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 3. Counts below are within the budgeted minutes, because phases overran.

| Arm | Kills per stream-hour, s1, s2, s3 | Mean | Source score (MAP01) | Target score |
|---|---|---|---|---|
| Paid | 96.2, 118.0, 73.9 | 96.0 | 535, 587, 467 | 369, 512, 241 |
| Baseline | 87.4, 71.8, 82.2 | 80.5 | 561, 406, 454 | 259, 262, 319 |
| Random floor | 75.9, 88.6, 77.9 | 80.7 | 471, 438, 409 | 239, 371, 313 |

| Prediction | Outcome |
|---|---|
| P-33a: the positive control beats the random floor on kills per stream-hour by more than the A/A band, within one hour | **Not met.** Mean difference +15.3 per stream-hour (paired t 1.5 on three seeds), and seed 3 is below its floor. No A/A band exists for this design; the difference does not clear the floor's own spread (75.9 to 88.6). By the prediction's wording, the learner itself is the first problem |
| P-37a, first part, on all three seeds | Holds: source means below 0.2. M-07 still has the defects of PF-07 |

**What qualifies that outcome.** On MAP01 alone, the trained map, paid beats floor in every seed: score +20 %, items +40 %, kills +16 %, with the gap widening across the run. No paired t reaches the 5 % line with three pairs, and this reading was chosen after seeing the data. So the learner shows a slow, small gain on a map it trains on, and nothing measurable on unseen maps.

**New findings.**

1. **The normal agent's income is flat and equals a random policy's** (0.019 to 0.020 per step in both, `int_scale` 1.0). Its action mix does move, toward walking while turning, in all three seeds. So PPO has not raised its own objective. The reward may offer nothing to climb, or the learner may be unable to climb it (PF-16; proposed test IMP-08).
2. **Pooled target kills are mostly one map:** 90 to 98 % come from MAP32, streams 3 and 7, where the random policy alone spans 228 to 401. Half of deaths come from MAP31, with lives of about 9 s and nothing to collect (PF-15). Older runs read the same.
3. **Corrections to earlier readings of mine.** The partial note above implied the paid arm was clearly ahead, and RES-015 and CLAUDE.md said the reward was the first gap. Both are withdrawn. The third paid seed gave the lowest kills in the stage. My partial source table also credited runs that overran; floor and paid s3 ran one segment longer (PF-17).

**`lrn_20261101_reward_audit`** (M-17, 58 logs), rc 0. Shares of positive pay on `diag` baseline, source to target: `icm_base` 76 to 72 %, `damp_boring_view` 11 %, `imagination` 10 %, `shaping` 2 to 3 %, `novelty` 1 to 4 %, `empowerment` about -0.00003 a step. The floor reads the same. `t2_rw5` matches; `t2_rw7` has higher `icm_base`, 0.018 against 0.011 a step, in both of its arms. **Limit:** it has no episodic channel, so it cannot separate episodic from the rest of `icm_base` (PF-17).

### 2026-11-02, first reading of RES-015's items, before their stages ran

**IMP-07, local probe, not evidence.** A uniform policy with firing removed scored more kills on MAP32 than one that could fire (144 to 186 against 102 to 147, three seeds, 20 game-minutes), about half as many on MAP01 (9 to 11 against 20 to 24), and about the same on MAP29. HITCOUNT and DAMAGECOUNT read 0 in all six no-fire runs. [Tables](../../experiments/pol_20261102/RESULTS.md). P-IMP-07 is expected to fail. `pol_20261102_kills` is the record on `main`.

**IMP-06, on `main`, kept logs.** Every kept T1 and T2, per map, against the same map's A/A noise: [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md) section 15. Nothing beyond chance and the known shared-baseline offset.

**What P-33a tested.** Its verdict stands as scored, but the paid arm was partly paid for kills it did not cause, so it tested a noisier signal than intended. That makes its small gain harder to read in both directions. The queued paid arms pay for the player's own damage.

**What teaches the normal agent.** Episodic novelty 85 % of the drive, imagination 13 %, learning progress 1 %, with the floor reading the same: RES-015 section 3.7.

### 2026-11-02, `pol_20261102_acting_input` (IMP-04)

Three 3,000-step `base` checkpoints from the rate pilot, 2,944 frames each, labels of frame t + 1, on `main`. Balanced accuracy, mean of three models; seeds spread by up to about 0.1, so differences below about 0.03 read as noise.

| Input | Enemy in view | Item in view | Wall near | Health low | Ammo low |
|---|---|---|---|---|---|
| Posterior of t (what the probes read so far) | 0.694 | 0.721 | 0.692 | 0.752 | 0.825 |
| `sample` (what the policy reads today) | 0.716 | 0.731 | 0.695 | 0.762 | 0.818 |
| `mode` | 0.723 | 0.726 | 0.720 | 0.790 | 0.804 |
| `probs` | 0.718 | 0.696 | 0.717 | 0.770 | 0.812 |
| `h` only | 0.692 | 0.702 | 0.670 | 0.775 | 0.833 |
| Posterior of t + 1 (oracle) | 0.736 | 0.731 | 0.707 | 0.777 | 0.834 |

Prior entropy 33.5 to 34.3 of 44.4 nats, and a sampled class is the prior's most likely only 31 % of the time, so **the noise RES-015 PF-01 described is real**. But **a probe finds no information lost to it**: `sample` is not below the posterior.

**P-IMP-04: half right.** z entropy above 25 nats: met. Enemy accuracy lower on the acting latent by at least 0.03: **wrong**, it is 0.022 higher. By RES-015 section 8's rule, "IMP-04 shows the input is fine: drop IMP-10", PF-01 now reads as smaller than that register claimed.

**Limits, and why IMP-10 stays queued.** These are models of 3,000 steps on random data, and the sampler was forced on in eval mode, so the live input is not yet read; the dry run's `policy/acting_input` lines will say whether it really draws. A probe, fitted on many rows to one label, can learn to ignore noisy dimensions. That does not show a policy trained on noisy advantages can too. So this lowers the expectation for IMP-10 without answering it, and its 9 hours buy the direct answer. `h` alone reads lowest on enemy and wall, so that arm may lose information.

### Result: `pol_20261102_dryrun`, 2026-11-02 (14 minutes an arm, one seed, never evidence)

Every switch did what it asks in the real-time trainer (record: ASS-013 section 18). **The live input does draw:** `sampler_draws=1` in every arm, and a sampled class is the prior's most likely 20 to 27 % of the time at prior entropy 35.0 to 37.9 of 44.4 nats, a little noisier than the offline 31 % on a fresh brain. Early PF-08 readings, too short to mean anything yet but in the direction RES-014 found: `critic_mc_ev` on fresh returns -0.10 to 0.24 where the self-referential `ev_before_fit` reads 0.13 to 0.54. **The aim bin is broken in the frozen code** (it reads the screen's left edge), so `P(fire | enemy at aim)` is unusable on every queued run; `P(fire | enemy in view)` is read instead, from 27 to 150 graded decisions a stream per 14 minutes. *(Later the same day, appended: restaged on the owner's instruction; every stage that reads the grade now runs from revision 2 with the aim bin fixed, so P-IMP-05 is scored as written, and the in-view bin is reported beside it. ASS-013 section 18.)*

### Result: `pol_20261102_kills`, `_mixes` and `_null`, read 2026-11-02 21:15 UTC (diagnostic, never program evidence)

Read with `tools/policy_bench.py read`, from revision 4's copy of the reader, per map and within budget. Tables are on `main` in `/workspace/experiments/pol_read/{kills,mixes,null}.md`. I(S;A) and entropy were taken from each run's `PPO trust region` lines, first third against last third. Two seeds for kills and mixes and three for null, so these are descriptions, not claims (CLAUDE.md: five seeds of one hour).

**IMP-07, are the kills the agent's? No, the count is not.** Means over two seeds, 15 minutes, uniform policy:

| Map | Kills, can fire | Kills, firing removed | Hits, can fire | Hits, firing removed | Damage, can fire | Damage, firing removed |
|---|---|---|---|---|---|---|
| MAP32 | 768 | 928 | 320 | 0 | 3,248 | 0 |
| MAP01 | 148 | 70 | 57 | 0 | 668 | 0 |

- **P-IMP-07** (MAP32 kills fall by at least half with firing masked): **not met**, as the local probe expected. Kills rose by 21 %.
- On MAP01, kills fell to 47 %, so more than half of MAP01's kill count is the agent's or its fire's doing.
- HITCOUNT and DAMAGECOUNT read exactly 0 without firing on both maps, so RES-015 PF-18 holds on `main`: pay and read damage or hits, never KILLCOUNT.

**IMP-08, can the normal reward be climbed by a state-blind preference? Barely: it is close to flat in the action mix.** Episodic-led income per step, last third, two seeds, MAP01, 20 minutes:

| Mix | Income per step, last third (two seeds) |
|---|---|
| uniform | 0.0196 to 0.0201 |
| turn and walk | 0.0199, 0.0199 |
| fire | 0.0191 to 0.0198 |
| walk | 0.0186 to 0.0187 |
| still (no-op weighted, about 44 % of actions) | 0.0183 to 0.0192 |

- **P-IMP-08** (at least one fixed mix out-earns uniform by more than the seed range): **not met.** Turn-and-walk ties uniform, and every other mix earns less.
- The `still` control earns 93 to 96 % of uniform. The income hardly depends on what the agent does.
- By the prediction's own rule ("if wrong, the flat income is the reward's doing"), this points at the reward, not the learner, as the first reason the normal agent's income is flat (ASS-027 Results of `diag`; RES-015 section 3.7).
- Behaviour does differ by mix: walk gives the most kills and deaths, fire the most damage, turn-and-walk the most items. The pay does not follow.

**IMP-03, what does an update do with no signal in it? The same as with the signal.** Three seeds, 40 minutes, MAP01, normal reward:

| Arm | I(S;A), first third to last third | Conditional entropy, first to last | KL from first policy, last | Kills | Items | Damage |
|---|---|---|---|---|---|---|
| real advantages | 0.043–0.068 to 0.146–0.177 | 0.970–0.980 to 0.927–0.937 | 0.233–0.256 | 325–343 | 380–420 | 1,454–1,768 |
| shuffled advantages | 0.042–0.051 to 0.154–0.185 | 0.970–0.980 to 0.930 | 0.219–0.263 | 358–409 | 425–595 | 1,557–1,897 |

- **P-IMP-03** (under shuffled advantages, entropy falls and I(S;A) rises at least half as much as in the real arms): **met, and more than met.** The shuffled arms move as far as the real ones, on every seed.
- So the fall in entropy and the rise in I(S;A) seen in every arm since ASS-003 are what PPO does to this policy with no information in the advantages. RES-015 already said they "are not signs of learning", and now there is a direct control on `main`.
- The real arms do no better than the shuffled ones on kills, items, damage or income (0.0206 to 0.0209 last third, against 0.0199 to 0.0211). Over 40 minutes, the learner extracts nothing from the real advantages that it does not get from shuffled ones.
- The falling "damage per 15 minutes of policy age" in both arms (652, 641, 177 against 663, 567, 269) is a partial-bin artifact. The third bin holds about 7 minutes, not 15.

**Reading together.** `mixes` says the normal reward hardly separates behaviours, and `null` says PPO, given the advantages it computes from that reward, does no better than with shuffled ones. That fits the reward being the first gap, but it does not exclude the learner. The paid stages (`input`, `bench_paid`, IMP-09), whose reward does separate behaviours, are the test of the learner, so the question the `diag` reading left open (RES-015 section 3.7) stays open until they report.

### Result: `pol_20261102_nov_dryrun_v4`, read 2026-11-02 22:10 UTC (14 minutes an arm, one seed, never evidence)

- The switches reach the trainer:
  - persistent memory kept 14 to 16 deaths;
  - the lifelong multiplier averaged 0.90;
  - every arm wrote `doom life:` lines (48, 91, 99);
  - the novelty summary lines printed in both memory arms (the revision 4 fix).
- **The boredom drive acts as designed.** It explored on 48 % and then 44 % of decisions, and 258 and then 1,062 PPO rows carried a weight averaging 0.93 and then 0.90. So the "stuck, then curious, then trying things" path runs end to end in the real trainer. Whether it helps is for `novelty` to say.
- **The surprise rule never fired** in about 1,000 probes. That was a defect in its input, fixed in revision 5 before the long stage reached the surprise arms ([ASS-013](ass-013-unattended-test-campaign.md) section 18). The rule, its 2.5 sd and 12-decision burst, the arms and P-IMP-42 are unchanged. Only the signal it reads changed, from the clipped bonus to the unclipped uncertainty ratio.
- Nothing here is read as behaviour, per reading rule 5.

### Result: `pol_20261102_nov_dryrun_v5`, read 2026-11-02 23:30 UTC (20 minutes, one seed, never evidence)

- With the rule reading the unclipped ratio, it fired 48 times in 908 probes, and each spike started a burst.
- In the last window, 3.2 % of decisions were explored and 219 PPO rows were weighted (mean 0.975).
- The surprise path now runs end to end in the real trainer. `novelty` started at 23:23 UTC with all eight arms on revision 5.

### Result: `pol_20261102_novelty`, read 2026-11-04 00:45 UTC (revision 5, three seeds of one hour an arm, development evidence)

Read with revision 5's `tools/policy_bench.py read` on `main`; tables at `/workspace/experiments/pol_read/novelty.md`. All 24 runs lasted their full hour (60 to 77 minutes with shutdown), with no crash and no traceback. **Every life of every stream was on MAP01**, so "places" means places on one map, and no run reached an exit. Its ceiling seems to be about 70 to 74 cells a stream: every arm with the lifetime multiplier, and `nov_life` seed 3, flatten there. Novelty pay is the mean of the `Episodic novelty:` lines, stream 0.

| Arm | Places at 60 min | Deaths | Hits | Damage | Stuck spells escaped | Novelty pay /step |
|---|---|---|---|---|---|---|
| `nov_life` | 53, 60, 69 | 142, 164, 220 | 59, 83, 104 | 654, 982, 1133 | 0.86, 0.87, 0.80 | 0.0179, 0.0188, 0.0182 |
| `nov_persist` | 57, 47, 49 | 185, 130, 104 | 77, 53, 56 | 819, 522, 607 | 0.85, 0.79, 0.89 | 0.0189, 0.0188, 0.0187 |
| `nov_lifelong_only` | 73, 74, 73 | 310, 368, 355 | 193, 169, 210 | 1988, 1753, 2798 | 0.80, 0.83, 0.79 | 0.0198, 0.0235, 0.0197 |
| `nov_lifelong` | 69, 66, 68 | 351, 332, 310 | 249, 156, 204 | 2618, 1538, 2503 | 0.81, 0.76, 0.90 | 0.0208, 0.0208, 0.0188 |
| `nov_bored` | 66, 67, 68 | 355, 332, 367 | 186, 199, 161 | 2250, 2066, 1663 | 0.75, 0.87, 0.75 | |
| `nov_bored_shift` | 64, 67, 72 | 338, 327, 369 | 174, 219, 217 | 1919, 2274, 2301 | 0.88, 0.88, 0.80 | |
| `nov_surprise` | 67, 68, 71 | 320, 305, 377 | 147, 175, 233 | 1627, 1826, 3048 | 0.83, 0.83, 0.84 | |
| `nov_surprise_shift` | 70, 69, 64 | 292, 296, 302 | 155, 143, 149 | 1705, 2105, 1694 | 0.78, 0.81, 0.85 | |

Predictions as written in RES-015 section 9, scored:

- **P-IMP-39, not met on either part.** Persistent memory did not lower novelty pay: 0.0187 to 0.0189 against 0.0179 to 0.0188, equal or a little higher in every seed. It did not reach more places either (57, 47, 49 against 53, 60, 69). It died less and dealt less damage, with longer lives (61 to 147 s against 49 to 130 s). One explanation, not checked: the episodic bonus is normalised by its own running distance scale, which already cancels sustained pay (CLAUDE.md, 2026-11-01), so a remembered start area may stop looking familiar to the bonus once the scale adapts.
- **P-IMP-40, not met: the lifetime multiplier separates in both comparisons.** By rule 1, `nov_lifelong_only` beats `nov_life` (73, 74, 73 against at most 69), and `nov_lifelong` beats `nov_persist` (66 to 69 against at most 57). Rule 3 applies: these arms also **died about twice as often** (310 to 371 against 104 to 220) and had shorter lives (45 to 56 s). The gain is speed more than reach. They are at 56 to 66 cells by 15 minutes, against 33 to 47, and then flatten at the map's ceiling. Hits and damage are two to three times the comparison's, all three seeds above all three. Damage per 15 minutes falls after the first quarter (814, 454, 493 for `nov_lifelong_only`; `nov_life` is flat at 208, 171, 246; the last bin is partial, as in `null`). The multiplier averages about 1.0 (1.02 to 1.05), but 16 to 26 % of its readings sit at the 0.2 floor. So it acts by cutting pay on familiar views, not by raising the average. Its RND error prints as 0.0000 at four decimals. Whether that error tells places apart, or the z-score is mostly noise, is not checked.
- **P-IMP-41, not met.** `nov_bored` escaped fewer stuck spells than its shifted twin (0.75, 0.87, 0.75 against 0.88, 0.88, 0.80) and reached no more places (66, 67, 68 against 64, 67, 72). Its deaths are inside the twin's range. **The boredom drive is not credited** (rule 4): with the trigger moved in time, it does as well.
- **P-IMP-42, met.** `nov_surprise` died more than `nov_surprise_shift` in all three seeds (320, 305, 377 against 292, 296, 302) and did not reach more places (67, 68, 71 against 70, 69, 64). **The surprise drive is not credited** (rule 4). It explores on only 0.5 to 1.2 % of decisions, and its spikes look more like danger than like useful places.
- **Lives do not build (rule 2).** Late lives find almost nothing new in any arm: 0.05 to 0.96 new places a life, and 2 to 31 % of late lives find any. The lowest figures are in the lifelong arms, which by then have seen the map. Persistent memory does not raise either figure.

**Reading together.** Of the four changes, only the lifetime multiplier moves behaviour, and it moves deaths, damage and the speed of covering MAP01 together. Three seeds can license a five-seed run, no more. Whether it reaches more because it dies more, or dies more because it pushes into fights, cannot be told from these lines. Neither explore drive beats its time-shifted control, so what they add is randomness, not a trigger that works. No arm reached an exit, so the floor question (why no run clears MAP01) is unchanged. These are descriptions under Amendment 3, not claims.

*Appended 2026-11-04, after the reading above; read from the same runs, and not a criterion of Amendment 3.*
- **Deaths per quarter-hour fall in every lifelong seed.** First quarter against last: 104 to 62, 105 to 75, 84 to 84 (`nov_lifelong_only`); 107 to 72, 94 to 48, 97 to 63 (`nov_lifelong`). `nov_life`: 53 to 20, 62 to 51, 51 to 30, with no steady trend between (98 in one second quarter). Damage falls as much, so this cannot tell learned avoidance from less fighting.
- **Nothing makes harm cost anything.** No reward term reads damage or death. Under memory per life, a death refreshes the start area's novelty, so a death pays; the arm without that refresh (`nov_persist`) died least. This is not tested.
- **What clearing MAP01 takes**, read from the game file (RES-015 section 3.10): one exit switch, no key, 10 doors, 7 lifts, 7 teleporters and 18 monsters. The shortest walk from the start is about 38 cells, against 4.5 in a straight line. About 81 % of the floor can walk to the exit; the runs reached 70 to 74 of about 240 cells. These led to IMP-44 to IMP-46 (Amendment 4).

**`input` read 2026-11-04 (RES-015 IMP-10; three seeds per arm, 60 minutes each, all on MAP01, no exit; `tools/policy_bench.py read`, report kept in `experiments/pol_20261102/input_read/`).**

| arm | state r (null) by seed | damage by seed | hits by seed | items by seed | deaths by seed |
|---|---|---|---|---|---|
| `in_h` (h alone) | 0.06 (-0.03), 0.07 (0.00), 0.06 (-0.00) | 3863, 3984, 3715 | 376, 371, 299 | 1151, 1213, 1145 | 492, 464, 407 |
| `in_probs` (prior probabilities) | 0.04 (0.00), 0.02 (-0.02), 0.05 (-0.01) | 3533, 3823, 4465 | 327, 340, 373 | 946, 991, 938 | 409, 436, 422 |
| `in_sample` (today's sampled input) | -0.00 (-0.04), 0.06 (0.01), 0.02 (-0.00) | 3510, 3356, 3518 | 342, 307, 288 | 1280, 1209, 820 | 474, 433, 380 |

**P-IMP-10, read descriptively against its wording ("raises repaired state-specific agreement and paid score against `lookahead_sample`").**

- **`in_h`:**
  - It is above `in_sample` on state r in 3 of 3 seeds, and on damage in 3 of 3 (mean +11 %).
  - Every state r is 0.07 or less, a few hundredths above its null.
  - Items are not higher.
- **`in_probs`:** it is above on damage in 3 of 3 (mean +14 %) and on state r in 2 of 3.
- **Over time:** damage per quarter-hour of policy age rises in every arm. For `in_h` it goes 641, 824, 1107, 1203; for `in_sample` 658, 884, 1003, 844.
- **Verdict:** three seeds can license a five-seed run, no more, and no default is changed. The effect is small and in the predicted direction for both alternative inputs.

### Note of 2026-11-04: the `novelty` reading is confounded by a stepping-body defect (ASS-029 Result 3; RES-016 section 3.5)

**The defect.**
- From snapshot revision 3 onward (`pol_20261102_code_v3` to `_v6`), the loop reused the name `self._lifelong` for the IMP-40 lifetime-novelty object.
- That name is already the lifelong-mode flag, which `run()` reads to choose the stepping body.
- With IMP-40 off, the name became `None`. So `run()` took the **episodic** body (`_run_episode_parallel`), with an extra world-model block per episode on the acting thread.
- With IMP-40 on, the object happened to be truthy, so those arms ran the **lifelong** body (`_collect_segment`).
- Confirmed locally on a real trainer, and fixed: the object is now `self._lifelong_novelty` (`tests/loop/_lifelong_body_smoke.py`).

**What it does to the `novelty` result.**
- `nov_life` and `nov_persist` ran the episodic body. The six arms with IMP-40 on ran the lifelong body.
- **So P-IMP-40's two comparisons** (`nov_lifelong_only` against `nov_life`, and `nov_lifelong` against `nov_persist`) compare different bodies as well as the multiplier. The faster coverage, the two to three times the damage and the doubled deaths cannot be credited to the multiplier.
- **P-IMP-39** (`nov_persist` against `nov_life`) and **P-IMP-41/42** (each drive against its time-shifted control) compare arms on the same body, and stand as read.

**What it does not touch.**
- The graded stages run from revision 2 (`input`, `bench_paid`, `bench_floor`, `understand_*`), and `kills`, `mixes` and `null` from revision 1. Neither has the defect.
- The queued `pain` arms are all IMP-40 on, so they all run the lifelong body.

This note adds to the reading above and does not edit it. A re-run of P-IMP-40 on a fixed snapshot is the owner's decision.

### Result: IMP-44 to IMP-46, `pol_20261102_pain` (read 2026-11-08; development evidence, 3 seeds, ordinary reward)

**Owner instruction (2026-11-08):** "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6. Do all of them, document, create tests and wait" (item 5: read the pain results). Read with the stage's own reader (`pol_20261102_code_v6/tools/policy_bench.py read`; output `/workspace/experiments/pain_read_20261108/report.md` on `main`). All 15 runs completed (the last seed of `lv_fear_shift` was re-run after the owner's pause, ASS-013 section 26). Lifelong body in every arm.

| arm | deaths / h (s1, s2, s3) | damage (s1, s2, s3) | places at 60 min | life-value r | AUC |
|---|---|---|---|---|---|
| `lv_base` | 320, 281, 382 | 2057, 2166, 1750 | 63, 67, 73 | 0.39, 0.47, 0.27 | 0.81, 0.82, 0.72 |
| `lv_pain` | 295, 299, 350 | 1963, 1825, 1930 | 61, 62, 70 | 0.42, -0.00, 0.40 | 0.81, 0.56, 0.79 |
| `lv_pain_shift` | 397, 398, 289 | 2511, 2584, 2153 | 69, 70, 70 | 0.03, 0.40, 0.20 | 0.60, 0.82, 0.68 |
| `lv_fear` | 257, 380, 262 | 1813, 1897, 1726 | 62, 74, 71 | 0.38, 0.27, 0.43 | 0.79, 0.76, 0.84 |
| `lv_fear_shift` | 313, 351, 311 | 1579, 2899, 1568 | 70, 72, 62 | 0.48, 0.46, 0.38 | 0.84, 0.87, 0.82 |

**Predictions (RES-015 section 9), scored as written:**
- **P-IMP-44a, NOT met.** In `lv_base` the life-value head's AUC is above 0.7 in all three seeds (0.72 to 0.82), but its r is 0.27 in seed 3, below 0.3. The agent's own latent does carry danger: a lower predicted life marks a death's last 32 decisions at AUC 0.72 to 0.87 in most runs.
- **P-IMP-44b, NOT met.** `lv_pain` dies less than `lv_base` in two seeds, not three (299 against 281 in seed 2). It dies less than `lv_pain_shift` in two of three, which meets that half.
- **P-IMP-44c, met.** Pain does not reduce coverage below the base in every seed (61, 62, 70 against 63, 67, 73), so no hiding was shown.
- **P-IMP-45, met.** Fear does not separate from pain on deaths (2 seeds lower, 1 higher).
- **P-IMP-46, met.** No life came within USE range of the exit switch, and the best walk stayed 17 to 23 cells (start 38.5) in every run. Still 0 exits.

**Seen, not registered:**
- **Damage per 15 minutes of policy age falls in every arm** (`lv_base` 835, 482, 380, 121): the agent deals less damage as it ages. The time-shifted pain arm keeps the most (613 to 359).
- **Total paid.** Pain paid -586 to -857 per run and fear -719 to -862. Their share of income is not read here.

**Development evidence only:** three seeds; a claim needs five (ASS-007 Amendment 9).

### Result: `pol_20261102_input`, `_bench_paid`, `_bench_floor`, `_understand_first`, `_understand_control`, read 2026-11-11 (GOV-030 step 0.1 = GOV-029 PG-1; diagnostic and development evidence, 3 seeds, never program evidence)

These stages ended between 2026-11-04 and 2026-11-07 and their report (`stages/pol_20261102_report/report.md` on `main`) had not been read into this record. Read per the reading rules above, within budget; damage and hits credit only the player (PF-18).

- **The learner CAN climb a reward that separates behaviours.** `bench_paid` (ADR-011 diagnostic pay, 240 min): income per step rose from 0.024 in the first third to 0.032 in the last in all 3 seeds (+33 %); damage per 15 minutes of policy age rose from 584 to 5,643 (about 10 x) across 16 blocks. `bench_floor` (the same budget, ordinary reward): income 0.020 to 0.020, damage flat (566, 412 ... 505). `understand_first`: the paid arm's damage per 15 min rose (914 to 2,249) while the normal arm's fell (735 to 143).
- **With the ordinary reward the policy does not climb,** as `mixes` (IMP-08, P-IMP-08 not met) and `null` (shuffled advantages do as well) already showed.
- **PG-1 answered (descriptive): the reward is the first gap, not the learner.** RES-015's step order applies: reward work ahead of learner work.
- **PG-2 answered from the same runs' split-half telemetry (WP-32 instrument; no new build needed).** Critic explained variance on FRESH Monte Carlo returns (`critic_mc_ev`) is 0.0 to 0.36 (median about 0.12) while the self-referential `ev_before_fit` reads 0.16 to 0.88; the advantage's reproducible state signal (`sh_state_r`) is 0.0 to 0.1 in ordinary-reward arms against a shuffled null near 0. The critic is weak, but `bench_paid` learned with a fresh EV of 0.11 to 0.14, so **critic quality is not what blocks learning now**; the critic repair (GOV-030 step 0.4) is deferred behind the reward.
- Limits: three seeds; one map family; the paid reward reads the evaluator (diagnostic only, ADR-011 clause 3).

### Result: IMP-49 `tagrpo` wave, read 2026-11-23 (Amendment 5; 10 seeds, hazard world on the Slurm cluster; development evidence, never a Doom behaviour claim)
- **Provenance (audited cold by the results auditor).** Tree `tagrpo_20261121_code_v2`; 40 of 40 jobs (`ppo`, `ppo_aa` at seed + 1000, `tagrpo`, `tagrpo_null`, seeds 21-30); each seed's four arms in one Slurm job on one machine (main: 22, 24, 25; node1: 21, 27, 28, 30; skybot: 23, 26, 29). Seed 22's node2 attempt (rc 1) was overwritten in full by its rerun on main; seed 28 was cancelled on node2, OOM-killed once on skybot (job 58, no request in its header) and completed on node1 (job 59). Identical budgets in every job (12,288 decisions, 24 segments, 782,336 world-model frames); every leg trained. Report: `tools/ta_grpo_report.py` on the share, `runs/tagrpo_20261121/report/tagrpo.json`.
- **Measure:** deaths per 1,000 decisions over the last third of each stream. Means: `ppo` 0.49, `ppo_aa` 0.81, `tagrpo` 1.07, `tagrpo_null` 8.1. A/A SD 0.681 (10 pairs), floor rule t, alpha 0.0125 a comparison.
- **P-TG-1 MET** (scored rows 0.87-0.89, no critic fallback, the null shuffled at 24 of 24 updates, pain paid in all 40 jobs, no mixed hosts). **P-TG-2 MET** (10 of 10 seeds beyond the floor). **P-TG-3 NOT MET, as predicted** (1 of 10; mean 0.586 the wrong way). **P-TG-4 MET by its letter** (0.586 <= 0.681).
- **Reading.** Advantages scored against segments of the same life age, with no critic in the actor's update, carry a usable signal: `tagrpo`'s own deaths fall about 4 x over the leg (thirds summed over seeds: 180, 54, 44) while the null's do not (321, 336, 331). **The P-TG-2 margin overstates the gain:** the shuffled null gets WORSE over the leg (s24: 14, 38, 59), so it is not a not-learning reference; no frozen-policy arm exists here.
- **`tagrpo` is not shown equal to `ppo`.** Same-seed `tagrpo` - `ppo` deaths: worse in 8, better in 1, tied in 1 (paired t about 4.4, 9 df, post hoc). The A/A yardstick is lenient for same-seed pairs (different-seed A/A SD 0.681 against same-seed SD 0.418), and `ppo` sat on the good side of its own twin (20 against 33 last-third deaths). Probably slightly worse, by about 1 to 2.4 deaths per 4,096 decisions. **No claim; IMP-49 is not promoted; the critic stays.**
- **Would settle it (not queued):** an A/A twin at the SAME seed with a separate noise source, and a frozen-policy reference arm.
- **Defect (documentation):** the report's docstring said the null shuffles "within each stream"; the wave sets `shuffle_scope: all` (whole rollout), as the protocol requires. Docstring corrected locally.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-034](ass-034-affective-learning-evaluation-protocol.md): Evaluation protocol for affective memory and learning
- [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md): Implementation plan: from today's SkyBot to affective memory and learning
- [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md): The world model's math: a critique, and options that reflect human-like learning
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
