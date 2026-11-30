# Implementation plan: repairing SkyBot's learning loop (WP-30 to WP-61)

> **Document control:** [GOV-021](../README.md#governance) · Governance / implementation plan · **State:** In progress; the first instruction (section 11) is built and running on `main`, first results in ASS-027; every later package waits for the owner's instruction naming it · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-01. **Authority:** the owner, 2026-11-01: combine both reviews and draft the documents. **Catalogue:** [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md). **Designs:** [RES-013](../research/res-013-learning-loop-component-designs.md). **Protocol and predictions:** [ASS-027](../assurance/ass-027-learning-ladder-protocol.md). **Findings and queue:** [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md). **Decisions:** [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md). **Structure:** [ARC-010](../architecture/arc-010-target-learning-loop.md).

## 1. Scope

The stall is treated as a broken loop rather than one defective block. This plan first makes each link measurable, then repairs links in dependency order, and spends behaviour hours only after lower links pass. It numbers after [GOV-019](gov-019-world-model-objective-and-structure-plan.md). Existing packages stay as they are; where one overlaps, the plan reuses it.

**Not in scope.** Pretraining, demonstrations, language, per-game forks, engine reads in learning, replacing the RSSM family, removing the pixel decoder from the tree (ADR-009 4), or changing a default without a superseding record.

## 2. Rules that bind every package

1. **Learned, not declared** ([GOV-008](gov-008-human-like-learning-motivation.md)). A built-in capacity is allowed only as ADR-011 states, once accepted.
2. **One universal brain, no engine reads** in a kept brain's input or reward ([ADR-001](../decisions/adr-001-shared-universal-brain.md), [ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md)). Evaluator labels may grade.
3. **Default off; off is bit-identical**, with a suite that fails otherwise (ADR-009 1).
4. **One package per stage**, except the bundle of WP-60 if the owner allows it (ADR-010).
5. **Local pre-flight, then `main`.** New short suites run locally on CPU first and are recorded in [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 9; evidence comes from `main` only; new stages only through `tools/campaign.py`, with immutable snapshots and `COPYFILE_DISABLE=1`.
6. **When loop wiring changes, run the contract tier** (ASS-026). **Both bodies:** an edit to stepping logic lands in `_run_episode_parallel` and `_collect_segment`, one helper, count checked (CLAUDE.md 4.2).
7. **Every guard names its escape** (CLAUDE.md 4.1). **Before any reward term:** which channel, is it gated, does it survive occlusion, what does it pay while the agent does nothing (CLAUDE.md 4.4), and potentials are plain differences for costs (CLAUDE.md 4.3).
8. **Record nulls.** A package that does not help stays behind its switch, with the result written down.

## 3. Order and dependencies

```
Phase 0  Queue held, findings recorded                                             done (ASS-028)
Phase 1  Measure every link, change nothing       WP-30 31 32 33 34
Phase 2  Make signals truthful                    WP-35 36
Phase 3  Fix what the policy feels and can do     WP-37 38 39
Phase 4  Let imagination teach                    WP-40 41 42 43
Phase 5  Causality and motor knowledge            WP-44 45 46 47 48 49
Phase 6  Capability and retention                 WP-50 51 52 53 54 55 56 57 58 59
Phase 7  Combine, then the real test              WP-60; AB-15 under ASS-007
Bets     Run only if a lead appears               WP-61
```

**Why this order.** Each phase reads what the phase before made readable. WP-1, WP-5, WP-25 and WP-26 all read the KL, so WP-35 precedes them. A dream actor needs truthful sampling and a target, so WP-36 and WP-41 precede WP-42 and WP-43. Review B's order (instrument, policy signal, action-conditioned model, objective, bounded imagination, then memory and hierarchy) fits with one change: WP-35 runs beside WP-37 because neither depends on the other.

**Branch rule from WP-33.** If the unmodified agent cannot improve even when paid the real score, WP-37, WP-38 and WP-41 move ahead of all motivation work. If it does improve, motivation (WP-39, WP-48, WP-50) moves up.

**Effort** is the author's estimate of building and pre-flight. **Host** is the conditional estimate on `main`, no concurrency credit. Both are unverified.

## 4. Phase 1: measure every link

### WP-30. The measurement battery

**Items:** INS-03, INS-04, INS-05, INS-07, INS-10, INS-11, INS-14, LAT-02, LAT-03, POL-06, FIX-06, FIX-09, FIX-14, FIX-16. **Effort:** medium. **Host:** about 1 h per reading of a set of checkpoints; no retraining.

| Change | Where |
|---|---|
| New offline tool reading any world-model checkpoint and fixed data: measures M-01 to M-06, M-14 | `tools/learning_ladder.py` (new), reusing `tools/wm_calibration.py` |
| Fixed evaluator-labelled data: real play with evaluator labels kept beside frames, evaluation only | `tools/rssm_efficient_program.py collect` adds an `eval_labels` file, never a model input |
| One-step gap decomposition by action, action family, event, boundary and time since action change | same tool |
| Per-channel reward audit from kept logs and replay: scale, persistence, action dependence, gradient share | `tools/reward_channel_audit.py` (new), from `learning.jsonl` |
| Online split-half agreement and held-out EV, as telemetry | `policy/actor_critic.py`, behind `policy.telemetry.split_half`; off is identical |
| Flow audit: mask fraction, loss by seed and step | battery reads existing metrics |

**Suite:** `tests/world_model/_learning_ladder_smoke.py`. **Falsifiers:** a planted informative latent passes M-01 and a shuffled one fails; planted events align and shuffled ones do not; a constant model reads zero action sensitivity. **Learned-not-declared:** evaluator labels grade only; a leakage test asserts no label path reaches a loss.

**First use, cheap:** read the kept baselines, and the screens' checkpoints if the owner runs them.

### WP-31. Step profile and compute headroom

**Items:** CMP-01, CMP-03, FIX-08, FIX-15, INS-12. **Effort:** small. **Host:** 0.5 h.

Add a whole-run sampled record of GPU use, CPU use, memory and phase timing to `infra/`, plus a finer breakdown inside the `curiosity`, `store_ppo` and `vlm` phases. **Output:** a table saying what can go, and whether ADR-005's pressure applies. **Suite:** `tests/infra/_step_profile_smoke.py`. **Decision it feeds:** the cost gates of ASS-027 section 6, and whether WP-40's process split has room.

### WP-32. A reachable instrument

**Items:** INS-01, INS-02, MET-03, MET-04, ENV-04, FIX-12, FIX-13. **Effort:** medium. **Host:** 20 h for a fresh ten-pair A/A at one hour per seed, after the amendment is accepted.

| Change | Where |
|---|---|
| Attainment ladders and the view-reach test, evaluator side | `developmental_ai/evaluator/`; `tools/eval_analyze.py` |
| View-reach: at intervals a frozen copy of the agent plays from a stored spawn with a stored view; evaluator grades by engine position and view similarity, never fed back | evaluator plus `tools/view_reach.py` (new). **Before WP-50 exists**, this reads as "does a wandering policy happen to return", which gives the floor |
| In-stage baselines only | `tools/campaign.py` |
| Graded target maps | game overlay |
| ASS-007 amendment text | proposed in ASS-027 section 8; adoption is the owner's |

**Suite:** `tests/campaign/_instrument_ladder_smoke.py`, with falsifiers for phase window, restarts and pairing, as `tests/campaign/_descriptive_counts_smoke.py`.

### WP-33. Positive control and floor

**Items:** INS-08, INS-09, CMP-04. **Effort:** small. **Host:** 6 h: three seeds of 40-minute source plus 20-minute target for each of random floor and positive control.

Evaluator score is fed as `prim_extrinsic` in a **diagnostic overlay only**. The brain is discarded at the end and the stage's name marks it. `tests/ops/_diagnostic_arm_guard_smoke.py` fails if a diagnostic overlay can resume or reach a kept brain root. Random floor: the policy's action distribution uniform, learning on or off as a sub-arm. Optionally the synchronous clock, to rule out real-time limits. **Requires ADR-011 clause 3**, since this is a deliberate exception to ADR-002 for one discarded arm.

### WP-34. Protocol corrections and queue housekeeping

**Items:** FIX-04, FIX-05, FIX-06, MET-06. **Effort:** small. **Host:** none in itself.

1. **E06:** void its admission verdict; retain raw results; state this in a dated ASS-025 amendment.
2. **WP-22:** amend the falsifier (ASS-023, proposed Amendment 8): guard off **and** no EMA and no predictor, plus a constant-target control. The `aux` arm's z-info rise and 1.28 x cost then read on their merits.
3. **Pixel primary:** in new stages a representation change is scored on the ladder; pixels are reported, guarded loosely.
4. **Driver:** a new versioned driver dropping or human-gating the confirm, instrument, A/A and behaviour stages of `rssmfast_20261031`, so `start` is safe again. Stage records stay. As `driver_rssmfast_20261031`, selected by the systemd override.
5. **Status:** blocked stages closed by a gate do not read as remaining work.

**Suite:** extend `tests/campaign/_rssm_efficient_program_smoke.py`.

## 5. Phase 2: make signals truthful

### WP-35. Rate control

**Items:** LAT-01, LAT-04. **Design:** RES-013 section 1. **Effort:** small. **Host:** 8 h: six arms by three seeds at 3,000 steps, in-stage baseline.

| Change | Where |
|---|---|
| `world_model.rate` block; `RSSM.configure_objective` extension; per-frame sum form; controller | `world_model/rssm.py`; `configs/universal.yaml`, null |
| Growth refuses it until supported; recorded in `init_kwargs` | `world_model/growth.py` |
| Pilot arms `rate_v3`, `rate_lo`, `rate_t2`, `rate_t4`, `rate_t8`, `rate_t16` | `tools/wm_pilot.py` |

**Suite:** `tests/world_model/_rate_control_smoke.py`: off bit-identical; the per-nat price is what the docstring says; the controller escapes both bounds; a falsifier where rep pressure is removed shows z-info back near capacity. **Gate:** ASS-027 rung 1, not pixels alone. **Escape:** RES-013 section 1.

### WP-36. Truthful imagination

**Items:** FIX-01, FIX-02, FIX-03, IMG-01, IMG-07. **Design:** RES-013 section 2. **Effort:** small to medium. **Host:** 2 h boot and live-loop checks.

| Change | Where |
|---|---|
| `rssm.sampling()` scoped context, restoring on exit, off = today | `world_model/rssm.py` |
| `world_model.imagination.sampling`, used by dream, curiosity and prospection | `core/developmental_loop.py` (9646, 10895), `curiosity/imagination_curiosity.py` |
| `U_action`, `U_outcome`, `U_model` reported; bonus source selectable | `curiosity/imagination_curiosity.py` |
| Trust threshold as a running quantile, measure mode first | `core/developmental_loop.py` 11007-11012; `dream_training.trust_mode: fixed | quantile` |

**Suite:** `tests/world_model/_truthful_imagination_smoke.py`: sampling mode gives K different rollouts under one action sequence; argmax gives zero; RNG and mode restored after exceptions; quantile gate fires at its target rate on a rising KL (the latch falsifier); fixed gate at 6 nats stays closed on a 20-nat stream, reproducing FIX-01.

## 6. Phase 3: what the policy feels and can do

### WP-37. Advantage estimators

**Items:** POL-01 to POL-04, POL-07. **Design:** RES-013 section 3. **Effort:** medium. **Host:** 15 h: five modes by three seeds at one hour, in-stage baseline.

`policy.advantage.mode` in `policy/actor_critic.py` `train_step`; helpers beside `_compute_gae`; a Q head only in `centred`. Rollouts already carry stream indices (`rollout_stream`), which makes folds cheap. **Suite:** `tests/policy/_advantage_modes_smoke.py`: `current` bit-identical; a planted-reward fixture recovered better by `return_baseline` than by a critic fit on the same rows, reproducing ASS-003; `centred` unbiased on a small fixture; KL budget and stop logic unaffected. **Measure:** M-07, then M-08. **Review B's caution stands:** update counts change only after signal quality does.

### WP-38. Action persistence

**Items:** POL-10. **Design:** RES-013 section 4. **Effort:** small to medium. **Host:** 6 h.

`policy.persistence: {mode: off | hold | levy, ...}` in `ActorNetwork`/`select_action`; the mixture's log probability; stored previous action in rollouts. Applies through the one action-selection path to every stream. Mask-aware: the held action must still be valid (CLAUDE.md 4.5 applies; a hold can never lock a one-way state, since `c` is capped). **Suite:** `tests/policy/_action_persistence_smoke.py`: off identical; log probabilities sum to 1 with masks; the cap gives a bounded exit; a held invalid action falls back. **Falsifier measure:** wall-hugging share (still with a held move).

### WP-39. Novelty repair

**Items:** MOT-01, MOT-02, MOT-09, MOT-11, POL-06, FIX-07, FIX-08. **Design:** RES-013 section 5. **Effort:** medium. **Host:** 12 h across arms.

`curiosity.episodic.scale_mode`, `lifelong`, `reobservation` in `curiosity/episodic_novelty.py`, through the one helper in both bodies. **Suite:** extend `_no_engine_reward_smoke`: identical across games; the formula test that a sustained doubling of distance keeps paying under `slow` and is cancelled under `fast` (the regression witness, by the convention of CLAUDE.md 5); a rotating-camera fixture pays less under `reobservation`; the farm detector still flags the strafe loop.

## 7. Phase 4: let imagination teach

### WP-40. Sleep process

**Items:** IMG-02, CMP-02. **Structure:** ARC-010. **Effort:** large. **Host:** 3 h soak.

A separate process with the inference copy, shared memory for replay reads and a published dream-actor result. **Suite:** `tests/infra/_sleep_process_smoke.py`: acting latency within limit under load; crash of the sleeper leaves acting alive (escape: restart bounded, like `_maybe_heal_stream`); no optimiser state crosses. **Decision input:** WP-31.

### WP-41. Drive head and dream actor

**Items:** IMG-03, IMG-04, IMG-09, POL-09. **Design:** RES-013 section 6. **Effort:** medium. **Host:** 12 h.

New `world_model/drive_head.py`, detached latent, real labels only; horizon controller; reopen the distillation with the WP-36 gate. **Suite:** `tests/world_model/_drive_head_smoke.py`: no gradient reaches the model; an imagined bonus cannot become a label (the provenance contract); dream-predicted against real pay reported; horizon falls back under a bad model. Keep `_imagination_curiosity_smoke` green.

### WP-42. Counterfactuals and the all-action gradient

**Items:** CAU-01, POL-05. **Design:** RES-013 section 7. **Effort:** medium. **Host:** 8 h. **Needs:** rung 3 from WP-35 or WP-44.

`world_model/counterfactual.py` (new): abduction by truncated Gumbel, tested by enumeration on a discrete fixture; `compare_actions` gains an abduction mode. `policy.advantage.mode: all_action`. **Suite:** `tests/world_model/_counterfactual_smoke.py`: the abduced marginal equals the posterior; an unchanged action reproduces the observed class exactly; a known fixture answer; RNG isolated.

### WP-43. Search and distillation

**Items:** IMG-05, IMG-06, IMG-07, IMG-08, IMG-10, IMG-11. **Design:** RES-013 section 8. **Effort:** large. **Host:** 12 h.

Replace CEM in `core/planning.py` with Gumbel top-k and sequential halving for discrete actions, behind `planning.planner.kind`; `planning.distill.validated_only`. Learning phase only. **Suite:** extend the WP-4 planning suites: `kind: cem` identical; a planted action found with few simulations; distillation skipped for decisions later refuted. Does not touch `acting.enabled` (GOV-011 D-30) or the ADR-009 clause.

## 8. Phase 5: causality and motor knowledge

| WP | Items | Change | Suite and key falsifier | Effort, host |
|---|---|---|---|---|
| **WP-44** Warp-first decoding, motion front-end | LAT-05, LAT-09 | `WarpDecoder` around `CNNDecoder` and `FlowHead`; `world_model.decoder_mode`; frame-difference channel. **Needs FIX-09 cleared** | `_warp_decoder_smoke`: a static scene costs near zero bits; a first-seen scene still decodes; open-loop on scene entries reported | Large, 8 h |
| **WP-45** Self and world | LAT-06, E10, WP-26 | Split the transition into action-explained and residual, using warp residual as a signal; first as a measurement | `_self_world_smoke`: on a fixture with a controllable and an uncontrollable object, the split separates them; shuffling actions removes it | Large, 8 h |
| **WP-46** Effect-embedded actions, babbling, buttons | CAU-07, ENV-02, POL-13, INS-13 | `e_a` signature store; FiLM and policy head read `e_a`; `action.representation: slot | effect`; button-level factorisation via ARC-005's interface. Changes policy width, so a fresh policy unless carried | `_effect_actions_smoke`: permuted action slots give the same behaviour after babbling (the invariance falsifier); chord correction; no per-game code | Large, 10 h |
| **WP-47** Circular reactions | CAU-08 | RES-005 step 0 first, then the trigger sets short goals; probation as RES-005. **No reward** | `_circular_reaction_smoke`: pays exactly 0; a reproducible toy effect is kept, a chance one retired; backoff escape | Medium, 8 h |
| **WP-48** Control-seeking motivation | MOT-03, MOT-05, MOT-06, MOT-08 | Influence and retention-aware progress terms, one helper, each with its own weight | `_control_reward_smoke`: a noisy TV pays 0; a response-free state pays less than a contingent one; a mastered effect decays; answers the four questions of CLAUDE.md 4.4 | Medium, 12 h |
| **WP-49** Causal memory | CAU-02 to CAU-05, MEM-05, MOT-04 | Ledger, contrasts, mechanism library with validity and counterexamples, a "none of the above" signal; outputs first, later choosing experiments | `_causal_memory_smoke`: known effect recovered from contrasts; a confounded fixture is flagged; absent-truth fixture raises mismatch; bounded memory | Large, 8 h |

## 9. Phase 6: capability and retention

| WP | Items | Change | Suite and key falsifier | Effort, host |
|---|---|---|---|---|
| **WP-50** Goal play | MOT-07, MOT-12 | Reachability head, goal sampler, achiever in imagination, return to frontier; turns INS-02 into a real capability test | `_goal_play_smoke`: reach above the WP-32 floor on a small fixture; unreachable goals decay; no named goals | Large, 15 h |
| **WP-51** Nursery and frontier | ENV-01, ENV-03, MOT-13, INS-06 | Small map set, via the existing skill and map curriculum (`game.curriculum_skills`); competence-frontier selection | `_nursery_smoke`: maps load through the game interface; no learning code changes; entropy floor holds | Medium, 12 h |
| **WP-52** Retrieval in prediction | MEM-01 | Prior reads memory through a gate near closed; re-embedding at refresh; reuses WP-18's store | `_retrieval_prior_smoke`: one-shot fixture; closed gate identical; drift re-embedding keeps a key's meaning | Large, 10 h |
| **WP-53** Replay policy | MEM-02, MEM-03, POL-12 | Contrast categories plus a representative share; priority by measured held-out improvement, capped | `_replay_value_smoke`: noise row loses priority; frequencies stay correctable; existing replay suites green | Medium, 8 h |
| **WP-54** Coherent branching | LAT-07, E04 | Small shared cause; best-of-K term. Read E04's screen first | `_branching_smoke`: correlated fixture sampled jointly; the uncoupled falsifier fails; cost at equal compute | Medium, 8 h |
| **WP-55** Time levels, gist, events | LAT-08, LAT-10, LAT-11, WP-25, E05 | Gist heads; surprise-gated level; event head. **After WP-35** | `_time_levels_smoke`: quantile gate rate bound; off identical | Medium to large, 10 h |
| **WP-56** Off-policy critic | POL-08 | Replay critic with slow target beside PPO, a separate architecture arm | `_offpolicy_critic_smoke`: target stability; stale intrinsic labels recomputed or excluded | Medium, 10 h |
| **WP-57** Self-preservation | MOT-10 | Life-value change as a term. **Needs the ADR-011 ruling** | `_life_value_smoke`: holding still pays 0; a telescoping loop nets 0; hiding is watched at rung 6 | Small, 6 h |
| **WP-58** Replay ratio and plasticity | CMP-05, POL-11, MEM-04, E07, WP-9 | Sweep; monitors; selective resets of heads | `_plasticity_monitor_smoke`: reset leaves the encoder; fresh-data speed reported | Medium, 12 h |
| **WP-59** Read E01 to E15 through the ladder | LAT-16 | No code beyond WP-30; the owner decides which screens matter | Their own suites; E06 void (WP-34) | None, 12.4 h for the screens |

## 10. Phase 7 and bets

**WP-60. The bundle.** If the owner accepts ADR-010 clause 4: the WP-35, WP-36, WP-38, WP-39, WP-41 set against baseline. If it moves rung 5 or 6, remove parts one at a time; if not, single packages probably will not either, at this budget. LAT-13 is one arm here. **Then AB-15**: the real test in GOV-008, Doom to Minecraft, under ASS-007, once the owner's checkpoints are set.

**WP-61. Bets.** LAT-12, LAT-14, LAT-15, CAU-09, CAU-10, MOT-14. Each opens only with a lead from a lower rung, a one-page design in RES-013's form, and its own package number. Deferred: IMG-12 (needs reversal of the ADR-009 clause).

## 11. First instruction, if the owner agrees

Smallest useful step, in order: WP-34 items 1, 2, 4; WP-30; WP-31; WP-33 (needs ADR-011); read the battery on kept checkpoints; WP-35 and WP-36. About 2 days of building and under 30 host-hours of tests. No new behaviour claim is expected from any of it.

## 12. Risks

- **Scale.** 32 packages is a menu with an order, not a commitment. Later phases are expected to change as evidence arrives.
- **Wrong first reading.** The latent reading could be wrong; WP-30 and WP-35 are built to find that cheaply. If rung 1 shows the current latent already sufficient, WP-35 closes as null and WP-37 leads.
- **Reopening a closed path** (WP-36, WP-41) can restore a harmful pull that a gate had hidden; measure mode first.
- **Goal drift.** Each reward change is a chance of a new farm; the ledger, the farm detector and rung 6's paired counters stay on.
- **Host.** Five abrupt restarts in ten days, cause unknown (RX-22). Long stages repeat interrupted seeds; a cause is worth finding.
- **Instrument optimism.** Ladder noise was chosen from the same runs that measure it (ASS-024 11); hence a fresh A/A.

## 13. Open owner decisions

Closed on 2026-11-01 (ADR-010 and ADR-011 accepted; section 11 is the first instruction; the screens run; the positive control and the random floor run). Still open: whether to investigate the restarts (RX-22).

## 14. Execution record

**Owner instruction, 2026-11-01:** "Accept ADR-010 and ADR-011, start with GOV-021 section 11. Follow your recommended." So: the decisions are Accepted with the recommended rulings, section 11 is built, and the screens run. Decisions 2 to 4 of section 13 are closed by this; decision 5 stays open.

| Package | Built | Where | Default |
|---|---|---|---|
| WP-34 item 1 | ASS-025 Amendment 3 in force: E06's verdict void, its data kept | docs | n/a |
| WP-34 item 2 | ASS-023 Amendment 8 in force; arms `22free_collapse`, `22free_const`; `target_grad`, `constant_target` | `world_model/latent_target.py`, `tools/wm_pilot.py` | off |
| WP-34 item 4 | `HELD_STAGES` blocks the confirmations, candidates, instrument, A/A, boots and behaviour waves, so `start` is safe | `tools/campaign.py`, driver `driver_lrn_20261101b` | live |
| WP-30 | Battery M-01 to M-06, M-09 to M-12; labelled collection; reward audit; split-half telemetry | `tools/learning_ladder.py`, `tools/reward_channel_audit.py`, `policy/actor_critic.py`, `environments/vizdoom_env.py` | off |
| WP-31 | Host sampler and cProfile on named segments, into the run log | `infra/step_profile.py`, loop | off |
| WP-33 | Guard, evaluator reward, uniform policy, three overlays | `core/diagnostic.py`, `environments/vizdoom_env.py`, `policy/actor_critic.py`, `tools/learning_ladder_program.py` | off |
| WP-35 | `world_model.rate`, six arms | `world_model/rate_control.py`, `rssm.py`, `growth.py`, `tools/wm_pilot.py` | off |
| WP-36 | `rssm.sampling()`, `imagination.sampling`, `U_action`/`U_outcome`/`U_mode`, `trust_mode: quantile`, `distill_measure_only` | `rssm.py`, `curiosity/imagination_curiosity.py`, loop | off |

**Differences from this plan as first drafted.** (1) WP-33 is 9 h, not 6: its in-stage baseline is a third arm, as ASS-027 section 4 requires. (2) M-05 scores the prior under the taken action against the other actions and what really followed; real matched interventions wait for the synchronous clock (recorded in the tool). M-14 waits for WP-52; M-12's ranking stability `R` waits for a value signal (WP-41). (3) The WP-22 falsifier keeps the predictor, which is a required shape map, and removes the stop-gradient instead (ASS-023 Amendment 8). (4) `tests/ops/_diagnostic_arm_guard_smoke.py` also covers the reward itself. (5) WP-31 logs to the run log, because a pruned run keeps its logs and not `devai/`.

**What the pre-flight found** is in ASS-013 section 9: one test defect and four real integration breaks of this build, all fixed before staging. Receipt: [`experiments/lrn_20261101/queue_receipt.json`](../../experiments/lrn_20261101/queue_receipt.json).

**Queue on `main`.** `t2_rw7_motivation`, its analyses, then `lrn_20261101_tests`, `contract_info`, `data`, `wp22_falsifier`, `rate_pilot`, `profile`, `imag_check`, `diag`, `reward_audit`, then the four screens, then `battery_screens`, then the queue stops by itself. About 49.5 host-hours. **No result yet, and no default changed.**

*Revision 2 (2026-11-01, appended).* The first test stage failed on three test defects, none in the code under test ([ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 17). The queue is now: first screen, `lrn_20261101_tests2`, the rest of the ladder, the other three screens, `battery_screens`. Driver `driver_lrn_20261101c`, snapshot `lrn_20261101_code_v2`. `t2_rw7_motivation` finished with nothing beyond chance ([ASS-024](../assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md) section 13). About 39.5 host-hours remained at 11:24 UTC by the campaign's own estimate.

*First results (2026-11-01, appended).* WP-34 item 2 ran: the collapse flag cannot see a complete collapse, and the stop on WP-22 stays pending the owner's reading of proposed Amendment 9 ([ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md)). The first screen stopped three features on cost and passed `burn_in`, which improved nothing ([ASS-027](../assurance/ass-027-learning-ladder-protocol.md), Results). `lrn_20261101_wp22_falsifier` shows `failed` in status; that is its verdict, nothing requires it, and it is not re-run.

*Note on WP-37 (2026-11-01, appended; no package changed).* Local probes and a code reading in [RES-014](../research/res-014-energy-probes-and-critic-noise.md) section 4 bear on WP-37: the `lagged` arm is very close to `current`; held-out EV should be read first; `return_baseline` may raise average agreement while lowering state-specific agreement. Not evidence; the owner decides.

*Results and PPO review (2026-11-02, appended; no package changed).* The rate pilot, profile and imagination check finished, and `diag` is in progress; results and scored predictions are in [ASS-027](../assurance/ass-027-learning-ladder-protocol.md) Results. The owner asked for a PPO investigation with no change or test yet: **[RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) is now the central list of policy-learning improvements.** Items there get a package number here only when the owner names them. Points that bear on this plan: the branch rule of section 3 waits for `diag`, and so far favours motivation moving up; M-07 needs repair before it judges WP-37; WP-35's useful part looks like the prior's training weight, not the rate, and its low-rate arms were not reached; WP-37's `lagged` arm should go.

*Branch rule read, final `diag` (2026-11-02, appended; supersedes "so far favours motivation moving up" above).* The rule of section 3 does not fire cleanly. The paid arm did not clearly beat the floor (P-33a not met, [ASS-027](../assurance/ass-027-learning-ladder-protocol.md) Results), but it did gain on its trained map, and the instrument is weak ([RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) PF-15). **This author's reading is the first branch: WP-37, WP-38 and WP-41 go ahead of motivation work (WP-39, WP-48, WP-50), unless the proposed IMP-08 shows the normal reward has nothing to climb.** The normal agent's income equals a random policy's (PF-16). Any behaviour criterion in this plan that uses pooled target kills needs the per-map reading of proposed IMP-06 first. No package changes without the owner's instruction.

## 15. Related records

[RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md), [RES-013](../research/res-013-learning-loop-component-designs.md), [ASS-027](../assurance/ass-027-learning-ladder-protocol.md), [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md), [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md), [ARC-010](../architecture/arc-010-target-learning-loop.md), [GOV-008](gov-008-human-like-learning-motivation.md), [GOV-019](gov-019-world-model-objective-and-structure-plan.md), [GOV-020](gov-020-rssm-experiment-program.md), [ASS-013](../assurance/ass-013-unattended-test-campaign.md), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md), [ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md), [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md), [ASS-026](../assurance/ass-026-rssm-experiment-implementation-findings.md), [ADR-001](../decisions/adr-001-shared-universal-brain.md), [ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md), [ADR-005](../decisions/adr-005-compute-pressure-order.md), [ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md), [RES-005](../research/res-005-skill-discovery.md).

## 16. RES-015's first named items (WP-62 to WP-66), 2026-11-02

**Owner instruction, 2026-11-02:** "Can you write up the docs for these and queue more tests to main to investigate the issue, or run tests locally if small and concise." "These" are the steps recommended that day: IMP-06, IMP-07, IMP-08, IMP-10, and the other Tier 0 measures. IMP-09 is added to test the hypothesis the owner put in the same message ([RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 3.8). No default changes and nothing is promoted (ADR-010). Designs: [RES-013](../research/res-013-learning-loop-component-designs.md) section 15.

| Package | Items | Built | Where | Default |
|---|---|---|---|---|
| WP-62 | IMP-01, 02, 04, 06 | Repaired M-07 with a null, an honest critic measure, acting-input measure and log line, per-map in-budget reader, mechanism columns limited to the phase, ledger channel in the audit | `policy/actor_critic.py`, `core/realtime_credit.py`, `tools/learning_ladder.py` `acting`, `tools/policy_bench.py`, `tools/descriptive_counts.py`, `tools/reward_channel_audit.py` | Off with `policy.telemetry.split_half`; tools read only |
| WP-63 | IMP-03, 07, 08 | Fixed action mixes, shuffled advantages, player-only evaluator counters | `diagnostic.action_weights`, `diagnostic.shuffle_advantages`, `vizdoom_env.py` `hits_total`, `damage_total` | Off; counters are on the evaluator line only |
| WP-64 | IMP-05 | Paid bench on the player's own damage, fire choice graded by what is in view | `diagnostic_reward.damage`, `.hits`, `game.evaluator_action_grade` | Off |
| WP-65 | IMP-10 | `policy.input`: `sample`, `h`, `probs`, `mode`; the width is unchanged, so the network is too | `core/realtime_credit.py` `lookahead_latent` | `sample`, bit-identical |
| WP-66 | IMP-09 | `diagnostic.warmup_updates` | `policy/actor_critic.py` | 0 |

**Stages, in order, after `rssmfast_20261031_w2_screen` and before `w3`:**

| Stage `pol_20261102_*` | Reads | Arms and seeds | Host hours |
|---|---|---|---|
| `tests` | Suites on the snapshot | | 0.1 |
| `rescore`, `read_diag` | IMP-06, kept logs | | 0.1 |
| `acting_input` | IMP-04, rate pilot's base checkpoints | 3 checkpoints | 0.3 |
| `dryrun`, `dryrun_check` | Every switch in the real trainer, then a check that each arm logged what it should. **A failure holds every stage below** | 5 arms, 14 min | 1.2 |
| `kills` | IMP-07: uniform with and without firing, MAP32 and MAP01 | 4 arms x 2 seeds, 15 min | 2 |
| `mixes` | IMP-08: uniform, walk, turn-walk, fire, still | 5 x 2, 20 min | 3.3 |
| `null` | IMP-03: real against shuffled advantages | 2 x 3, 40 min | 4 |
| `input` | IMP-10, paid: sample, h, probs | 3 x 3, 60 min | 9 |
| `bench_paid`, `bench_floor` | IMP-05 | 1 x 3, 4 h; 1 x 3, 2 h | 18 |
| `understand_first`, `understand_control` | IMP-09: warmed paid and normal, fresh normal | 2 x 3, 3 h; 1 x 3, 1 h | 21 |
| `report` | All of the above, per map | | 0.05 |

About 59 hours, then the remaining screens, their report and battery; 78 hours were runnable at activation. **The order change is a decision of this author:** the policy questions decide what to build next, while the screens compare world-model packages on measures already found weak (ASS-023 Result of Amendment 8). The running screen was not interrupted.

**Differences from the register as written.** (1) Pay is the player's own damage, not kills, because of PF-18: 0.05 a point, about one kill's pay for a 20-point enemy, plus the same items and exits. So these arms are not directly comparable with `diag`'s paid arm. (2) IMP-07 also runs on MAP01, 2 h not 1, because the local probe showed the question is not only MAP32's. (3) IMP-03 has an in-stage real arm, 4 h not 3. (4) Every arm plays one map on all eight streams, as a fresh control with that map as its held-out list; this gets the runner's crash rule and resume with one phase. (5) IMP-10 skips `mode`, to stay at 9 h; the switch exists.

**Decision to read after `input`:** RES-015 section 8 said a clean IMP-04 would drop IMP-10. The driver cannot branch on that, and 9 hours buys the direct answer, so it stays queued.

**Execution.** Pre-flight and activation: [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 18. The frozen program's docstring cites this section as 15 and the designs as RES-013 section 12; the numbers here and in the working tree are the right ones.

## 17. Lives that build on each other (WP-67 to WP-71), 2026-11-02

**Owner instruction, 2026-11-02:** "Add the persistent novelty memory test to RES-015 and queue it. Make sure to properly address the comparison between this life's novelty and a lifetime measure that slowly turns the bonus down ... I want each life to build onto each other properly, but in a universal way ... If imagination spikes, make sure that this corresponds to an increase in curiosity and almost random actions to invoke more novelty." And: "Make sure that this explore drive is coded to be universal." Items: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 3.9, IMP-39 to IMP-43. Designs: [RES-013](../research/res-013-learning-loop-component-designs.md) section 16.

| Package | Items | Built | Switch | Default |
|---|---|---|---|---|
| WP-67 | IMP-39 | Persistent episodic memory, ring storage | `curiosity.episodic.memory` | `life` |
| WP-68 | IMP-40 | Lifetime familiarity multiplier (RND) | `curiosity.lifelong.enabled` | false |
| WP-69 | IMP-41 | Boredom drive, held random actions, importance-weighted PPO rows | `explore.mode: boredom` | `"off"` |
| WP-70 | IMP-42 | Surprise drive on imagination spikes | `explore.mode: surprise` | `"off"` |
| WP-71 | IMP-43 | Per-life evaluator line, lives reader and checks | `game.evaluator_life_summary` | false |

**Stages, after `null` and before `input`, from snapshot revision 3 (`pol_20261102_code_v3`):**

| Stage `pol_20261102_*` | Reads | Arms and seeds | Host hours |
|---|---|---|---|
| `nov_tests` | Revision 3's suites in a throwaway copy | | 0.1 |
| `nov_dryrun`, `nov_dryrun_check` | Each switch in the real trainer, then a check. **A failure holds `novelty`** | 3 arms, 14 min | 0.7 |
| `novelty` | IMP-39 to IMP-42 on MAP01, ordinary reward, fresh discarded roots | 8 arms x 3 seeds, 60 min | 24 |

Arms: `nov_life` (today's rule), `nov_persist`, `nov_lifelong_only`, `nov_lifelong` (persistent and lifelong), `nov_bored` and `nov_bored_shift`, `nov_surprise` and `nov_surprise_shift`, each drive on top of `nov_lifelong`. The report waits for `novelty` too. **The placement is a decision of this author:** after `null`, because IMP-08 and IMP-03 tell how to read a change of reward, and before the 9-hour `input`, because the owner asked for this now; it delays `input` and the stages after it by about 25 hours.

**Execution.** Pre-flight, staging and activation: [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 18 (16:42 UTC, driver `driver_pol_20261102c`). The first dry run's check failed on a telemetry defect of mine: the summary lines never printed. The long stage now runs from revision 4 (`pol_20261102_code_v4`, driver `driver_pol_20261102d`) behind its own dry run and check (same section). The design and the arms are unchanged. **Revision 5 (22:58 UTC):** revision 4's dry run showed the surprise rule firing on 0 of about 1,000 probes. It read the clipped imagination bonus; it now reads the probe's unclipped uncertainty ratio, and the reward is unchanged. `novelty` restarts from `pol_20261102_code_v5` (driver `driver_pol_20261102e`) behind a 20-minute surprise dry run that must spike (same section). The arms, the rule's 2.5 sd and 12-decision burst, and P-IMP-42 are unchanged.

## 18. The agent's own predicted life: pain, fear and the exit (WP-72 to WP-74), 2026-11-04

**Owner instruction, 2026-11-04:** "Follow through with the first option, the pain signal NOT hard-wired red-flash pain. Perhaps something like the agent predicting its own life should be quite valuable, make sure this is universal across any game or experience. Do not add the suprise-times-agency or any changes that are non-universal ... Maybe follow through with the fear link of both learned life value and predicting harm (as well as potential state, if not already happening) ... write up the docs for them, queue them to the driver on main, then wait." Earlier the same day: "please track the location of the agent relative to the exit button (don't feed it to the agent), track this for analysis." Items: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 3.11, IMP-44 to IMP-46. Designs: [RES-013](../research/res-013-learning-loop-component-designs.md) section 17.

| Package | Items | Built | Switch | Default |
|---|---|---|---|---|
| WP-72 | IMP-44 | Life value on the detached latent (true labels at a death, TD otherwise), its validity report, and pain as the plain difference of its log; the shifted control | `life_value.enabled`, `pain_weight`, `shift` | absent (off) |
| WP-73 | IMP-45 | Imagined harm: a foreseen drop of the life value beyond the stream's usual bias, felt now; the shifted control | `life_value.fear_weight`, `fear_shift` | 0 |
| WP-74 | IMP-46 | Exit distance on the per-life evaluator line, from the game file (`environments/doom_map.py`); reader and checks | `game.evaluator_exit_distance` | on with `evaluator_life_summary` |

**Not built, by the owner's ruling:** a hard-wired hurt-flash pain (not universal), and surprise times agency as a drive (withdrawn). WP-11's risk input (`core/risk.py`) stays as it was, off, so that each arm here changes one thing.

**Stages, after `report`, from snapshot revision 6 (`pol_20261102_code_v6`):**

| Stage `pol_20261102_*` | Reads | Arms and seeds | Host hours |
|---|---|---|---|
| `pain_tests` | Revision 6's suites, the two new ones included, in a throwaway copy | | 0.1 |
| `pain_dryrun`, `pain_dryrun_check` | The head trained and was scored, pain and fear paid (or not, in the measurement arm), both delays as asked, exit fields present. **A failure holds `pain`** | 3 arms, 20 min | 1.0 |
| `pain` | IMP-44 to IMP-46 on MAP01, ordinary reward, fresh discarded roots | 5 arms x 3 seeds, 60 min | 15 |

Arms: `lv_base` (`nov_lifelong` with the life value as a measurement), `lv_pain` and `lv_pain_shift`, `lv_fear` (fear on pain) and `lv_fear_shift`. **Placement, a decision of this author:** after `report`, because the learner tests queued before it (`input`, `bench_*`, `understand_*`) say whether a reward this agent is given can be learned at all, which decides how any change of reward is read. It adds about 16 host hours after them, before the two RSSM screens and the battery.

**Execution.** Pre-flight, staging and activation: [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 18.

## 19. The actor without a critic: segment-group advantages (WP-75), 2026-11-21

**Owner instructions, 2026-11-21 (verbatim):** "add TA-GRPO to RES-015 as a proposal. If you need to reconstruct some dependent parts then please do so as long as your schedule the right tests, perform the right changes, and document everything"; then "I want you to use slurm for dividing these 40 jobs and any future jobs between main and this slurm cluster for increased speed. I want you to use all three machine." Owner choices: fix the independent review's findings before running; add `main` to Slurm (owner's steps, [OPS-012](../operations/ops-012-slurm-cluster.md) section 5); CPU harness waves go to Slurm from now on.

| Package | Item | Built | Switch | Default |
|---|---|---|---|---|
| WP-75 | IMP-49 | `StandaloneActorCritic._ta_segment_advantages`, a life-age column (`rollout_age`) written by `store_transition`, the actor's advantage replaced (the critic still trains on the GAE returns), effect counters `ta_stats` (`updates`, `rows`, `rows_valid`, `segments`, `segments_scored`, `segments_flat`, `group_n_sum`, `shuffled`, `fallback`, `skipped`) recorded per leg by the harness (`ta_grpo`) | `policy.advantage` {`source`, `segment` 8, `horizon` 32, `min_group` 4, `bins` 16, `history` 64} | `source: gae` |
| WP-75 (null) | PF-20 | `diagnostic.shuffle_scope`: `all` shuffles the advantages across the whole rollout (among scored rows) | `diagnostic.shuffle_scope` | `stream` (IMP-03 as recorded) |

**Dependent parts kept, not rebuilt.** The appraisal's V channel reads the critic's TD error ([ARC-011](../architecture/arc-011-affective-learning-architecture.md)), so the critic keeps training in every arm; contract D shows the actor's update no longer depends on what the critic says and the critic still fits its own targets. Nothing else reads the actor's advantage.

**Independent review (2026-11-21, before any run).** No critical defect; the default path bit-identical. Fixed: (1) a segment near the end of a rollout was scored only when it died, biasing scores toward dying (the measure): now only a segment whose whole horizon fits in the rollout is scored; (2) a group with no spread counted as working: no longer valid; (3) a silent fallback to the critic on a ragged column: now counted (`fallback`) and an arm with any is invalid; (4) a skipped non-finite update counted against the null's shuffles: now `skipped`. Not changed: the age column is not saved across a relaunch (one-run waves only), and the history pool holds earlier policies' scores (a baseline only).

**Defects of mine found while building (recorded before fixing):** a test expectation (contract B's group size with history); the shuffled null leaking reward through stream means (PF-20); a mirror-image leak test that doubled the noise; a first Slurm submission without a time request, which the partition's 1-hour default would have killed mid-run (cancelled before any group started; `slurm_wave.py --time`, default the partition maximum).

**Tests.** Wave `tagrpo` (`tools/portability_wave.py`): GOV-031 fix 6's hazard leg and sizing (24 x 256 decisions, pain 0.5 and fear 0.1 paid), arms `ppo`, `ppo_aa` (seed + 1000), `tagrpo`, `tagrpo_null` (whole-rollout shuffle, a diagnostic arm), seeds 21-30: 40 jobs. On the Slurm cluster, one Slurm job per seed (OPS-012), behind a pre-flight on each of the three nodes (the suites, then both TA arms for 3 segments with their effect counters read by the report's rule). Report `tools/ta_grpo_report.py` (P-TG-1 to P-TG-4, [ASS-027](../assurance/ass-027-learning-ladder-protocol.md) Amendment 5). Code tree `/srv/openmc/skybot/code/tagrpo_20261121_code_v2` (manifest `364b119bb192`) = `main`'s `ft_20261120_code_v2` plus `lf_20261119_code`'s counter fix (`pain_total`; the v1 tree lacked it, found by the pre-flight) plus this package's files; execution record [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 40.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-003](../assurance/ass-003-policy-learning.md): Why the policy stayed random, the fixes, and how learning is verified (2026-10-18)
- [GOV-023](gov-023-compute-throughput-plan.md): Compute throughput: implementation plan and record
- [GOV-030](gov-030-affective-learning-implementation-plan.md): Implementation plan: from today's SkyBot to affective memory and learning
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
