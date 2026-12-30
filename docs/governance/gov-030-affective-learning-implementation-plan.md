# Implementation plan: from today's SkyBot to affective memory and learning

> **Document control:** [GOV-030](../README.md#governance) · Governance / plan · **State:** Proposed 2026-11-11; Phase 0 started on the owner's instruction (section 9); nothing staged on `main` for it yet · **Custodian:** Repository maintainer · Revision history: Git.

**Goal** (owner-agreed, [ADR-012](../decisions/adr-012-affective-memory-principles.md)): *SkyBot should remember the moments where its expectations broke and its future changed, weighted backwards onto what led there, kept until they stop teaching, and carried across lives*, inside a curriculum that starts from the simplest worlds, with helplessness answered by thinking, backtracking and, early in life, a teacher who only suggests ([ADR-013](../decisions/adr-013-teacher-help-path.md)). Theory: [RES-018](../research/res-018-affective-memory-and-learning.md). Target parts and interfaces: [ARC-011](../architecture/arc-011-affective-learning-architecture.md). Measurement: [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md).

## 1. Rules for every package

1. **One difference per change**, behind a default-off switch, or measurement only. With every switch off the brain is byte-identical to today.
2. **Contracts with a falsifier** in a standalone suite (`tests/<group>/_<name>_smoke.py`): the check must fail on the old behaviour or a broken variant. Every counter has an exactness contract against ground truth.
3. **Test at the live shape** (one window per stream per call, a full ring, a stale cache, 8 streams, the background sampler) and in **both stepping bodies** through one helper (grep count 2).
4. **Local pre-flight** on CPU (recorded in [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 9), then the `change-preflight` and `stage-campaign-revision` skills; a dry run whose check asks for the switch's **effect**; evidence from `main` (or node2 for CPU-only worlds, recorded as such).
5. **Measure before use.** Every signal is logged and validated against known truth (Phase 2) before anything learns from it.
6. **Behaviour first** (owner D-4). A package that improves an instrument but not behaviour is not promoted on that alone.
7. **Results are appended**, never edited in; a failure's cause is recorded before its fix.
8. **No paid API** (owner, 2026-11-11). No teacher backend calls a paid service.

## 2. Gates and re-planning

Each phase ends at a gate (G0 to G9). A gate that fails stops the phases above it; the plan is re-written for what failed, with the owner, rather than building on an unproven foundation. A gate is judged by its written criterion in ASS-034, on `main` (or node2 for CPU worlds).

## 3. The phases

### Phase 0. Foundations (behaviour and trust first)

Most of this phase already exists as planned packages. Nothing above it can be trusted until it passes.

| Step | Package | What | Where | Contract / falsifier | Gate input |
|---|---|---|---|---|---|
| 0.1 | PG-1 ([GOV-029](gov-029-implementation-plan-from-ass-033.md); RES-015 IMP-08) | Is the reward or the learner the first gap? | as RES-015 | as RES-015 | which repair comes first |
| 0.2 | PG-2 | Critic on fresh returns; the advantage's signal-to-noise per pay term | diagnostic stage | a synthetic critic with known noise is recovered | the critic's real quality |
| 0.3 | PG-3 | Each pay term's dependence on the action | new analysis tool | a term built to ignore the action reads 0 | which pay terms carry an action signal |
| 0.4 | AF-00a Critic repair | The repair PG-2 points to (for example value normalisation, a lagged or ensembled critic, a different advantage estimator) | `policy/actor_critic.py` | explained variance on FRESH returns rises beyond the A/A floor; the self-reported EV is not used | V channel usable |
| 0.5 | IP-3 (GOV-029) | Fixed probe bank per environment, never in replay, scored each segment (no grad, own RNG) | `tools/probe_bank.py` | bank never enters replay; scoring leaves training RNG and optimiser state unchanged | every later measure |
| 0.6 | AF-00b Calibration | Learned precision (GOV-019 WP-24) or the variant the pilot supports | `rssm.py` | dispersion moves from 0.164 toward 1 on the probe bank; a deliberately over-confident variant reads low (falsifier) | S channel usable |
| 0.7 | OC-2 + PR-5 | Slots seeded from the mover residual; episode-start masks for slot and object losses so MEM-1b and objects share a brain (GOV-029 section 7) | `rssm.py`, `object_dynamics.py`, `slots/attention.py` | a crossing pair is masked; the unmasked variant leaks; no episode start = losses bit-identical | objects in learning |
| 0.8 | AF-00c Dreams | The dream sampler draws stochastically; the trust gate can open (GOV-021 findings) | dream actor, gate | the gate opens on a model that predicts well and stays shut on one that does not (falsifier) | rumination possible |

**Gate G0** (ASS-034 section 5): critic EV on fresh returns positive beyond the A/A floor; dispersion within the stated band; slots track object identity on a world with known objects; the dream gate opens and closes on cue. Behaviour from PG-1 to PG-3 is recorded, whatever it shows.

### Phase 1. The ground floor of the curriculum

The simplest worlds come before any affective part, so that every later signal can be checked where the truth is known.

| Step | Package | What | Where | Contract / falsifier |
|---|---|---|---|---|
| 1.1 | AF-01 L0 worlds | Procedural pixel worlds through the files-only game interface (WP-16): the same 64 x 64 RGB frame as every game; 2 to 4 actions; 1 to 3 objects. L0a a dot the agent moves; L0b a dot and walls; L0c a block it can push; L0d a thing that sends it back to the start ("death" defined by the world, not the brain). Deterministic per seed; an evaluator record of every object's position and every event. | `environments/minimal_worlds.py`, `configs/games/minimal/*.yaml` | the learning code is unchanged (composer contract: the same learning block as every game); a world's evaluator truth matches its frames (render and re-detect) |
| 1.2 | AF-02 L1 causal worlds | Few objects with causal relations: a switch that opens a door; a thing that chases; a gift that appears when something is done; a room where actions do nothing for a while (the helplessness truth); a patch of random static (the noisy-TV truth). Each with its cause-effect truth. | same | each truth event is reproduced by its scripted cause and never without it |
| 1.3 | AF-03 Graduation instrument | Causal prediction score on the probe bank: does the world model predict the effect of each of its actions on the objects, and the non-agent events, on held-out seeds; plus an information floor (z-info) so a collapsed model cannot pass (RES-018 I-6). Measure only. | `tools/graduation.py` | a trained model passes; the same model with its latent zeroed fails (falsifier); a static-only world cannot be passed by predicting static exactly |
| 1.4 | AF-04 Action-space growth | Add actions to a trained policy without changing its behaviour at the moment of growth | `policy/actor_critic.py`, `world_model/growth.py` | the old action distribution is unchanged within tolerance after growth; a naive init changes it (falsifier) |
| 1.5 | AF-05 Curriculum runner | Runs a brain up the ladder L0 -> L1 -> gym pixel games -> ViZDoom scenarios -> Doom maps; advances on the graduation instrument, never on reward; carries the brain whole (`loop.portable_brain`); MEM-1 on within the runner (ASS-030); records time to graduate and a re-test of every earlier world | `tools/curriculum.py` over `tools/brain_portability.py`; node2 for CPU worlds | an advance happens only on a pass; a forced fail holds the stage; a re-test is recorded for every earlier world |

**Gate G1:** a fresh brain graduates L0 in a bounded time on 5 seeds; the graduation instrument passes its falsifiers; the re-tests show what is forgotten (a baseline, not a target).

### Phase 2. Appraisal, measured only

Nothing learns from these signals yet. They are logged per step, summarised per segment, and checked against the L1 truth.

| Step | Package | What | Where | Contract / falsifier |
|---|---|---|---|---|
| 2.1 | AF-06 Appraisal channels | S (precision-weighted surprise), V (critic TD error), C (change of predicted future), K (action effect: how much the agent's choice changes its predicted next state and what it then sees), N (object-level familiarity), B (repetition without learning progress); arousal and valence; ONE helper in both bodies; printed as `affect/appraisal:` | `affect/appraisal.py` | pay is bit-identical with it on; a channel fed a synthetic signal reads it exactly; grep count 2 |
| 2.2 | AF-07 Validation on truth | Do S, C and K spike at the true events of L1 (AUROC against the evaluator's events)? Does S **habituate** to the static patch as the model learns it (the noisy-TV falsifier: an uncalibrated S does not)? Does K read low in the do-nothing room and high elsewhere? | `tools/appraisal_validate.py` | each test has a planted negative case that must read at chance |
| 2.3 | AF-08 Event segmentation | Boundaries from S spikes and object change, no done flag; compared with true event times | `affect/events.py` | boundary recall and precision against truth; a shuffled-time control reads at chance |
| 2.4 | AF-09 Helplessness detector | Over a time window: K low, C not improving, no learning progress, no novelty. Measure only; validated on the do-nothing room and on Doom wall-stuck stretches read by the evaluator. It is a detector, never pay (the owner's ruling against a surprise-times-agency drive stands). | `affect/appraisal.py` | precision and recall against truth; a source-scan contract shows it reads no engine field |

**Gate G2:** each channel separates its truth events from planted negatives by the margins written in ASS-034 before the run; S habituates to static; the helplessness detector's precision and recall are recorded and above the stated floor.

### Phase 3. Event memory, built and checked offline first

| Step | Package | What | Where | Contract / falsifier |
|---|---|---|---|---|
| 3.1 | AF-10 Tagging and records | A fading tag on each recent moment; a spike captures the tagged moments before it (backward weighting); an event record holds context (slot set and latent summary), cause (own action or another slot's change), effect (slot and latent change, consequence), feeling (appraisal then). No frames. | `affect/events.py`, `memory/event_store.py` | a record never holds a pixel array; a spike at t captures moments t-k..t in proportion to their tags; with tags off only the spike moment is kept (falsifier) |
| 3.2 | AF-11 Consolidation | After the fact the world model judges each candidate: the drop in causal prediction error from a few training steps on it, against the same steps on a random candidate. Keep and strengthen what teaches; fold unresolvable randomness into a "kind" (a summary of its statistics) and drop the instances; merge near-duplicates and count confirmations; demote a memory whose predictions are repeatedly contradicted; fade what no longer teaches. Between segments or in the sleep phase (ARC-010). | `memory/consolidate.py` | on L1, causal events are kept over static instances; a planted wrong memory is demoted after contradictions; a memory that stops teaching fades while its learned effect on the model stays (the hot-stove contract) |
| 3.3 | AF-12 Recall by objects | Query by the current slot set and situation; partial matches allowed; ranked by object similarity, salience and recency of teaching | `memory/event_store.py` | on L1, recall returns the same-cause event in a new layout (object-similar, pixel-different) above a pixel-kNN baseline (falsifier: the pixel baseline must lose this test) |
| 3.4 | AF-13 Persistence | The deep store is saved with the brain and carried across lives and games (a new resume component, shape-checked) | resume code, `tools/brain_portability.py` | a carried store is bit-identical; a changed slot width refuses cleanly |

**Gate G3:** records are formed at a rate and content that match the L1 truth; consolidation keeps causal events over static; recall beats the pixel baseline on object-similar, pixel-different tests; persistence is lossless.

### Phase 4. Using memory

Each step is its own A/B (ASS-034), first on L1 (node2) and then live.

| Step | Package | What | Contract / falsifier | Primary behaviour measure |
|---|---|---|---|---|
| 4.1 | AF-14 Policy memory read | An attention read over recalled events added to the policy input (U1) | with recall empty, the policy output is unchanged; recall of a planted event changes the action distribution in its context | lives build: in a later life, deaths from a cause met in an earlier life fall |
| 4.2 | AF-15 Opinionated rehearsal | A share of world-model batches drawn from event contexts (latent rehearsal), so the model leans on long-kept memory while the broad stream keeps training | share 0 = today; the draw counter equals the configured share at the live shape | retention of earlier worlds without loss of plasticity on the new one |
| 4.3 | AF-16 Anticipation (R) | The change a recalled event predicts here becomes channel R (fear and hope before the event) | R reads 0 with recall off; R rises before a planted recurring cause | time between the cue and the agent's change of course |

**Gate G4:** lives build (ASS-034 L-1) beyond the A/A floor on L1, then on Doom maps, with no loss of retention.

### Phase 5. Boundaries as experiences

| Step | Package | What | Contract / falsifier | Measure |
|---|---|---|---|---|
| 5.1 | AF-17 Working memory across death | No reset of `h`, `z` at a death in acting AND training (B1); MEM-1b's masks follow the same rule | training and acting agree (a contract fails if one resets and the other does not); with the switch off, today's reset | first-seconds behaviour of a new life: does it differ according to how the last life ended? |
| 5.2 | AF-18 Continuing value | The value does not stop at a death; the done flag leaves learning and stays with the evaluator (B2) | with the switch on, no learning code reads the flag (source-scan contract) | behaviour and stability against the episodic control |
| 5.3 | AF-19 Sensed boundaries | MEM-1b's episode starts come from AF-08's sensed boundaries instead of the flag | boundary sets compared with the flag's on truth worlds | world-model error around boundaries |

**Gate G5:** carrying memory across death does not harm stability and shows a measurable dependence of the new life on the old (ASS-034 B-1); owner decision Q-6 before 5.2 is promoted.

### Phase 6. Rumination

| Step | Package | What | Contract / falsifier | Measure |
|---|---|---|---|---|
| 6.1 | AF-20 Dreams from important failures | Dream starts drawn from the deep store, weighted by salience x relevance to now (object similarity); counterfactual action sequences tried in imagination; the dream actor learns from them | weights 0 = today's dream starts; the seed counter matches the weights | deaths from a cause met once fall faster than with ordinary dreams |

**Gate G6:** learning from a single failure is faster with rumination than without, beyond the A/A floor.

### Phase 7. Emotion changes learning in the moment

| Step | Package | What | Contract / falsifier | Measure |
|---|---|---|---|---|
| 7.1 | AF-21 Arousal-weighted learning | Per-sample learning weight for the world model and PPO from arousal, bounded (for example 0.5 x to 3 x) and decaying to 1 | weights never leave the bounds; a sustained spike decays; a modulator stuck at the floor is impossible (latch contract) | learning speed on a new world |
| 7.2 | AF-22 Exploration and attention | Entropy coefficient and slot or fovea attention moved by arousal and valence, bounded and decaying | the same bounds and decay contracts | coverage and time to first causal discovery |

**Gate G7:** at least one modulation improves learning speed beyond the A/A floor without harming retention; any that does not stays off.

### Phase 8. Helplessness: thinking and backtracking

| Step | Package | What | Contract / falsifier | Measure |
|---|---|---|---|---|
| 8.1 | AF-23 Stop and think | On helplessness, stop acting for a short time, imagine several action sequences with the world model, pick one whose imagined outcome shows change (K high), act it out | planner off = today; a planner on a model that predicts nothing changes nothing (falsifier) | time in helplessness; self-rescue rate |
| 8.2 | AF-24 Backtrack | On helplessness, head back toward the most recent remembered context where K was high (recent action history reversed, guided by recall) | backtrack off = today; a truth room with a known way out behind | the same |

**Gate G8:** self-rescue rate rises and time in helplessness falls, beyond the A/A floor, on L1 and on Doom wall-stuck stretches.

### Phase 9. The teacher (ADR-013)

| Step | Package | What | Contract / falsifier |
|---|---|---|---|
| 9.1 | AF-25 Help channel | A call starts a **time-based** waiting period during which SkyBot does not act; then a suggestion (a short action sequence) is executed through SkyBot's own action interface, and a pointing map is shown on a separate input channel (never on the frame). The world model trains on these transitions as on any; PPO uses them only with clipped importance weights; no imitation loss; no pay. Backends `null` and `placebo` | pay is identical with the channel on and off for the same transitions; the pointing channel never alters the frame tensor; the wait is measured in seconds, not steps; `placebo` follows the same schedule as a real backend |
| 9.2 | AF-26 Engine teacher | A per-world teacher outside the brain that reads the evaluator (L0/L1 truth; Doom's walking distance to the exit, `environments/doom_map.py`) and suggests a few actions toward a useful change, or points at the object that matters | the brain receives only actions and a map; a source-scan contract shows no engine field reaches the brain |
| 9.3 | AF-27 Reflex calling and taper | Helplessness triggers a call automatically. The waiting period grows and the allowance per hour shrinks with the self-rescue rate (and the causal prediction score); repeated helplessness in the same context lengthens that context's wait | the taper is monotone in competence; the allowance reaches zero; help never arrives inside the wait |
| 9.4 | AF-28 Learned asking | A universal call action is added by function-preserving growth (AF-04); choosing it requests help; its value is learned from what follows; the reflex threshold rises with competence until only chosen calls remain; a call while not helpless gets a longer wait | the call action leaves behaviour unchanged at growth; a call outside helplessness costs more than one inside; the reflex reaches zero |
| 9.5 | AF-29 Local teacher (optional) | A local vision model on owned hardware (no paid API), only during waits | runs only while the agent waits; never on the acting thread |

**Anti-conditioning (ADR-013 clause 7), measured in every teacher run:** helplessness episodes per hour must fall over the run, not rise; calls per hour fall as competence rises; behaviour with help OFF in the taught arm is at least the untaught arm's; the taught arm beats the `placebo` arm (the content matters, not the pause).

**Gate G9:** with help off, the taught brain learns new worlds faster than the untaught and the placebo brains, beyond the A/A floor, and the anti-conditioning measures hold.

### Phase 10. Integration

| Step | Package | What |
|---|---|---|
| 10.1 | AF-30 Long curriculum run | One brain up the whole ladder (L0 to Doom maps) with every promoted part and a tapering teacher; evaluation-only checkpoints at each world: time to graduate, retention of every earlier world, plasticity with age, lives that build, where surprise lives by age, behaviour (ASS-034 section 4) |

## 4. Order and dependencies

```text
Phase 0 (PG-1..3 -> critic, probe bank, calibration, objects + PR-5, dreams)
   -> Phase 1 (L0, L1, graduation, growth, runner)
      -> Phase 2 (appraisal, validation, segmentation, helplessness detector)
         -> Phase 3 (records, consolidation, recall, persistence)
            -> Phase 4 (policy read, rehearsal, anticipation)
            -> Phase 5 (carry across death, continuing value, sensed boundaries)
            -> Phase 6 (rumination; needs 0.8)
         -> Phase 7 (modulation; needs Phase 2 only)
         -> Phase 8 (think, backtrack; needs Phases 2 and 3)
            -> Phase 9 (teacher; reflex before learned asking)
               -> Phase 10 (long curriculum run)
```

Phases 4 to 7 may interleave on the queue, but each stage still changes one thing. Phases 1 to 3 run mostly on CPU (node2) because L0 and L1 are tiny worlds; live Doom stages come from Phase 4 on.

## 5. Owner decisions needed later (none blocks Phase 0)

| ID | Question | Recommendation |
|---|---|---|
| Q-1 | During a help wait in a real-time world the game goes on. Keep that (a true cost, with danger), or pause the world where the world allows it? | Synchronous curriculum worlds pause; real-time worlds do not. |
| Q-2 | The local teacher's hardware: node2's CPU, or `main`'s GPU during waits? | node2 first; calls are rare. |
| Q-3 | Should arousal or valence ever become pay, or only change learning, memory and attention? | **Answered 2026-11-11: yes, SkyBot's own emotion becomes the reward** (ADR-012 clause 16). |
| Q-4 | Retire episodic-novelty pay once the appraisal channels are in use? | Decide by A/B after Phase 4. |
| Q-5 | Approve the L0 and L1 world list (steps 1.1, 1.2) before they are built. | Approve, with additions welcome. |
| Q-6 | Take the done flag out of learning (step 5.2)? It is a principle-level change to the value function. | Yes after the A/B, if behaviour holds. |

## 6. Cost (rough, before gates)

Phase 0: as GOV-029 (about 2 h of host time plus PG-1). Phases 1 to 3: mostly node2 CPU; tens of CPU hours, little host time. Phases 4 to 9: each A/B about 5 seeds x 3 or 4 arms x 1 h, so 15 to 22 host hours per stage, about 12 stages if all are reached. Phase 10: days, set by the owner.

## 7. Not in scope

Language (later, by the owner's ruling), paid API teachers, Minecraft's return (after Doom, ADR-004), and any change to the claim rule beyond ASS-007 Amendment 10.

## 8. Related records

[RES-018](../research/res-018-affective-memory-and-learning.md), [ADR-012](../decisions/adr-012-affective-memory-principles.md), [ADR-013](../decisions/adr-013-teacher-help-path.md), [ARC-011](../architecture/arc-011-affective-learning-architecture.md), [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md), [GOV-029](gov-029-implementation-plan-from-ass-033.md), [GOV-026](gov-026-object-centric-latent-dynamics-plan.md), [GOV-025](gov-025-human-like-long-term-memory-plan.md), [GOV-021](gov-021-learning-loop-repair-plan.md).

## 9. Phase 0 record (owner, 2026-11-11: "Please follow through with phase 0. If you can focus on local tests that would be best if not please cue correct ones if required. make the on-scope changes.")

| Step | State | Evidence |
|---|---|---|
| 0.1 PG-1 | **Answered from runs already on `main`:** the learner climbs a separating (diagnostic) reward, about 10 x damage and +33 % income in 3 of 3 seeds; the ordinary reward stays flat. The reward is the first gap. | [ASS-027](../assurance/ass-027-learning-ladder-protocol.md), Result of 2026-11-11 |
| 0.2 PG-2 | **Answered from existing telemetry:** fresh-return EV 0.0 to 0.36 against a self-reported 0.16 to 0.88; the critic is weak but did not stop the paid arm learning. | same |
| 0.3 PG-3 | Not built: PG-1 and IMP-08 already show the ordinary pay hardly depends on the action; a per-term breakdown is useful only once a new pay term is proposed. | |
| 0.4 critic repair | Deferred behind the reward (0.2). | |
| 0.7 PR-5 | **Built and passing locally (2026-11-11).** `set_cross_episode` accepts slots and object dynamics; a row that starts an episode restarts its slots; the slot flow loss and every object-dynamics pair that straddles a start are masked; the normalising variance reads only unmasked rows (a defect of mine found by contract E's first run). With no episode start, losses are identical. Suite `tests/world_model/_cross_episode_objects_smoke.py` A to E, each with a falsifier. | ASS-013 section 9 |
| 0.8 dreams | WP-36 built earlier; `lrn_20261101_imag_check` showed the quantile gate open live (distillation weight 0.05 to 0.10 against 0.0004); the closing case is a contract of `_truthful_imagination_smoke`. | ASS-027 |
| 0.5 IP-3 | **Built and passing locally.** `developmental_ai/world_model/probe_bank.py`, `tools/probe_bank.py record` (windows from ANOTHER run's kept replay, so never in this run's replay); `world_model.probe_bank: null` (a path turns it on); the loop prints `infra/probe_bank: roll= reset= z_roll= z_reset=` each segment, scored with `fresh_both_ways`. Suite `tests/world_model/_probe_bank_smoke.py` A to D (scoring leaves RNG, parameters and optimiser state unchanged; the reading falls 0.216 to 0.024 after 60 training steps on other data). | ASS-013 section 9 |
| 0.6 calibration | **WP-24 built and passing locally.** `world_model.precision` (default off): a second decoder predicts each pixel's log-variance in [vmin, vmax]; training uses the beta-NLL with the same residual weighting; `losses["reconstruction"]` stays the MSE. Suite `tests/world_model/_precision_smoke.py` A to E: on a fixture with a predictable half and a noise half, the predictable half is rated 17.6 x more precise after 300 CPU steps (untrained 0.99, the falsifier). **Correction:** the 0.164 dispersion of RES-018 I-4 is the LATENT prior's calibration ([ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md)); WP-24 calibrates PIXEL predictions, which is what a precision-weighted surprise S needs. The latent's dispersion stays a separate item (GOV-019 WP-21 options). | ASS-013 section 9 |
| 0.7 OC-2 | **Built and passing locally.** `slots.seed: mover` (default none): slot 0 starts at the peak of the mover residual at a window's first frame and at each episode start; where nothing moved, free slots as before; effect counter `slot_seed_stats`. Suite `tests/world_model/_slot_seed_smoke.py` A to D (the hint lands on the moving square within one residual cell; static frames seed nothing). | ASS-013 section 9 |

**Regression check after all Phase 0 builds (2026-11-11):** `run_all.py unit` ALL PASS; `contract` only the known Mac `flock` red; the slot, MEM-1b and object-dynamics suites pass.

**What G0 still needs from `main` (nothing staged yet):** (1) a probe bank recorded from a kept Doom replay; (2) a WP-24 pilot on Doom (does it keep reconstruction and z-info within the noise, ASS-023, and does it rate known-noisy regions less precise?); (3) an OC-2 binding read (does a mover-seeded slot follow the mover, GOV-026 M-1, M-2); (4) the latent dispersion item. These are host stages; where they go in the queue relative to the running replay A/B and the 3-day run is the owner's call.

**What this changes in the plan.** The reward, not the learner or the critic, is the first gap to behaviour. In this program's terms the reward is what SkyBot cares about, which RES-018 and ADR-012 say must come from its own appraisal and from the environment, never be declared. That raises owner question **Q-3** (may appraisal-derived signals become pay) from "after Phase 7" to now. Phase 0's world-model items continue meanwhile; none depends on Q-3.


### 9.0 Phase 0 host results (`main`, 2026-11-11 16:35 to 17:35 UTC; revision 25c; one seed, diagnostics, never program evidence)

- **`p0_20261111_tests`:** all six suites ALL PASS on the host (exit 0). **`p0_20261111_probe_bank`:** 64 windows x 32 rows from the WP-30 recording's held-out episodes (exit 0).
- **`p0_20261111_pilot`** (3000 steps an arm on recorded Doom play; run-to-run noise about +-5 % in error and +-1 % in z-info, ASS-013 section 10):

| Arm | recon | z-info | open-loop argmax (x copy-last) | sampled | dispersion | s/step | VRAM |
|---|---|---|---|---|---|---|---|
| base | 0.0152 | 21.51 | 0.0198 (0.754) | 0.0177 | 0.120 | 0.150 | 1.06 GB |
| 24prec | 0.0160 | 21.89 | 0.0232 (0.882) | 0.0182 | 0.133 | 0.182 | 1.75 GB |
| slots | 0.0155 | 20.91 | 0.0188 (0.717) | 0.0177 | 0.107 | 0.352 | 1.95 GB |
| slots_mover | 0.0152 | 21.25 | 0.0195 (0.742) | 0.0178 | 0.131 | 0.354 | 1.94 GB |

- **WP-24 works as an instrument:** the predicted log-variance correlates with the real log squared error on held-out Doom frames at r = 0.51 (mean -5.25, sd 0.99). Reconstruction and the sampled rollout are within noise of base; the argmax rollout is 17 % worse (a measure that has misled before, RES-011 M-9). Cost +21 % time, +65 % VRAM. **Open:** the mean sits near the floor vmin = -6, so well-predicted pixels are probably pinned; tune vmin in Phase 2's static-patch validation (AF-07), where truth is known.
- **OC-2 fires** (20,877 of 24,832 windows seeded, 84 %) and changes no aggregate world-model measure beyond noise; whether a seeded slot follows its mover is unmeasured and moves to Phase 1's known-object worlds. Slots cost 2.35 x a plain step; the seed adds nothing to that.
- **Latent prior still under-dispersed** (0.107 to 0.133 in every arm); it matters for dreams and latent surprise (Phases 2 and 6), not for Phase 1.
- **Gate G0, as read:** critic weak but not blocking (ASS-027); pixel precision usable; slots run, binding unproven; dream gate opens (WP-36). **No Phase 0 tweak is needed before Phase 1**; the three open items each move to the phase whose truth worlds can test them.

### 9.1 Owner decisions of 2026-11-11, and what they change

- **Q-3 answered:** "Have SkyBot's own emotion signal become the reward." So Phase 2's channels are built to become pay, not only to tag memory. The order holds: a channel pays only after it passes its validation on known truth (G2), and replacing today's pay (episodic novelty about 85 %) is an A/B (this absorbs Q-4). A new step **2.5 AF-06r "appraisal pay"** follows G2: pay = a bounded combination of the validated channels, read per term by the PG-3 measure (now needed, since a new pay term exists), against today's pay and an A/A twin, behaviour first.
- **Host checks scheduled before the 3-day run** as revision 25b ([ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 36): `p0_20261111_tests`, `_probe_bank`, `_pilot`, after the replay A/B's report.
- **The 3-day run is PAUSED** (owner, 2026-11-11: "Pause the 3-day run. We shall await the results of phase 0 once main is done"): revision 25c blocks the five `cont_20261109b_*` stages ([ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 36). Next: read Phase 0's host results with the owner.


## 10. Phase 1 record (owner, 2026-11-11: "If there is nothing to improve upon, move onto Phase 1")

| Step | State | Evidence |
|---|---|---|
| 1.1 AF-01, 1.2 AF-02 | **Built.** `developmental_ai/environments/minimal_worlds.py` (template adapter, files only) and `configs/games/minimal/*.yaml`: L0 dot, walls, push, hazard; L1 door, chaser, gift; truth worlds stuck, static. Non-terminal happenings are on the evaluator only (the template ends a life on any event). Suite `tests/environments/_minimal_worlds_smoke.py` A to E. | ASS-013 section 9 |
| 1.3 AF-03 | **Built.** `tools/graduation.py`: action_effect (true against shuffled actions), open_loop_rel (against copy-last), z_info floor, on held-out lives. Suite A to E; the falsifiers hold (shuffled-action training refused at -0.002; a low-error empty-latent reading refused). | ASS-034 Amendment 1 |
| 1.4 AF-04 | **Not built, re-planned.** The universal brain already moves between worlds with different buttons through the masked 48-slot action space (ASS-029 P1, P2); function-preserving growth is an optimisation whose need L-3 (retention) will show. | |
| 1.5 AF-05 | **Built (world-model form).** `tools/curriculum.py`: rungs in chunks, a pass moves on, a budget HOLDS with a record, earlier rungs re-scored after every pass, transfer counted; `report` mode. Suite `tests/campaign/_curriculum_smoke.py` A to F (stub functions; decisions only). Carrying the whole brain through the real trainer is AF-05b, after this has run. | |

**First local reading (one seed, descriptive):** dot passed after 300 steps, walls after 150 (transfer); dot no longer passed after walls (forgetting from the first rung, RES-018 I-16). **Host run queued** as revision 26 (ASS-013 section 37), predictions in ASS-034 Amendment 1. **The 3-day run stays paused.**


**Phase 1, first host run read (2026-11-11; ASS-034 Result 1):** G1 met (L0 passed in 5 of 5 seeds), transfer met (4 of 5), forgetting met strongly (5 of 5); three seeds held at the chaser because of an instrument defect of mine (lives shorter than the 32-frame window: NaN on an empty set). **Fixed and rerun** (owner: "Yes please apply the proposed fixes and rerun the ladder to satisfy phase 1 appropriately"): windows that fit inside one life with at least 32 of them, unmeasurable readings refused and held at once, the report reading retention after the last passed rung (ASS-034 Amendment 2). Revision 26b active 2026-11-12 01:36 UTC (ASS-013 section 37).

**Phase 1 complete (2026-11-12; ASS-034 Result 2):** all five seeds climbed the whole ladder; G1, transfer and completion met; forgetting measured in every seed (walls, push, door always lost). Not built in Phase 1: AF-04 (re-planned, section 10) and AF-05b, the whole brain through the real trainer in these worlds, which Phase 2 needs first because the appraisal channels live in the acting loop.

## 11. Phase 2 record (owner, 2026-11-15: "Please proceed with phase 2, or whatever the next steps might be")

**Step 1 (AF-05b), the whole brain in the simplest worlds.** The appraisal channels are computed in the acting loop, so the real trainer must play these worlds before any channel is built.
- **Built:** `PORT_GAMES_DIR` in `tools/brain_portability.py` (default unchanged: the six gym games) runs the portability harness, and so the real trainer, on any files-only game family. New suite `tests/environments/_minimal_worlds_trainer_smoke.py`: the nine worlds compose to the same 906 learning keys as CartPole (one learning process), with a falsifier. It found a defect of mine before staging: the configs named the games `minimal_<world>`, the composer requires the file's name; renamed.
- **Host stage** `p2_20261115_tour` (revision 27): one brain up the ladder through the real trainer with the forgetting matrix, seed 1; predictions in ASS-034 Amendment 3.
**Step 2 (AF-06), the appraisal channels, MEASURED ONLY — built locally 2026-11-15** (owner: "Start building step 2 now in parallel"), while `p2_20261115_tour` runs:
- `developmental_ai/affect/appraisal.py`: S = KL(posterior || prior) of the step's latent (unclamped); K = KL(prior after the action taken || prior after another action this stream has used), from the state before the step, on a forked random stream; C = the change of log v from the life-value head when that module runs; N = the step's episodic novelty bonus before any weight. The game's truth (`evaluator.event_now`, deaths) is kept beside them: per-segment lift of each channel at each event, and optionally every step to a JSON-lines file.
- Loop: `_appraisal_step` right after the life-value step in BOTH stepping bodies (count 2), pays nothing, draws no random number from the acting stream; the novelty channel is captured once in `_episodic_novelty`. Config `affect.appraisal: false` (default), `dump`, `report_every`.
- Suite `tests/affect/_appraisal_smoke.py` A to F (KL against hand computation; control exactly 0 for the same action and the RNG untouched; lift > 1 at a true event and about 1 with events shuffled, the falsifier; consequence resets; records; wiring). **Finding while testing:** on a newborn model control reads exactly 0, because the action pathway (FiLM) starts as the identity; K only appears as the model learns that its actions matter. That is the intended reading, now written into contract B.
- **Not in this pass:** V (the critic's TD error is not in scope at this hook) and B (needs the learning-progress signal); S is the latent surprise, not yet weighted by WP-24's pixel precision. Each is a later, separate change.
- **Next, step 3 (AF-07):** a host stage running the real trainer in the truth worlds (stuck, static, hazard, chaser, door, gift) with `affect.appraisal` on and the dump written, then `tools/appraisal_validate.py` scoring each channel's AUROC against truth, with ASS-034 section 3's thresholds set before it runs.

- **Step 1 read (2026-11-16; ASS-034 Result 3).** The tour ran clean: 7 of 7 legs trained, about 45 min each. Forgetting was NOT seen: 5 of 6 earlier worlds ended better than when learned, chaser 1.26 x worse. One seed. Step 3 (`p2_20261115b_truth`) started 03:22 UTC.
- **Step 3 read (2026-11-16; ASS-034 Result 4, Amendment 6).** S marks deaths (0.97) and being stuck (0.91): P-AF07-1 and -2 MET. P-AF07-3 unmeasurable (4 pickups). P-AF07-4 NOT MET (the boundary defect); after the fix P-AF07-4b MET (1.00, by construction). The single-shuffle instrument check was too tight (it fails 4 of 20 noise-only dumps); replaced from now on by a circular-shift null (Amendment 6, post hoc, no verdict changed), under which the instrument shows no bias. K is LOW where control is lost (deaths, stuck) and HIGH at a door SkyBot opens (0.76). In hazard, predicted life falls in the 10 steps before a death (0.71, beyond chance; one seed); chaser shows none. Nothing staged; the next step (more gift and door events for P-AF07-3, the second channels, the reward A/B, the 3-day run) is the owner's.

## 12. Phase 3 record (owner, 2026-11-16: "Please start working on the next phase, and queueing up tasks behind this current one")

- **Phase 2 completion queued first (revision 27e/28b; ASS-034 Amendment 7):** P-AF07-3 with a 36-segment gift run and a door run (seed 3); AF-08 segmentation and AF-09 helplessness built as causal offline tools over the appraisal dump (`tools/appraisal_events.py`); Gate G2 report.
- **Phase 2 read (2026-11-17; ASS-034 Result 5).** Segmentation by surprise MET (3 of 4 event worlds); false alarms low (MET); surprise at SkyBot's own caused happenings is LOWER than usual (P-AF07-3 not met: its model predicts what it causes); the helplessness detector in its first form does NOT work (17.5 % of stuck spells flagged; G2's detector floor not met). Phase 2 is complete as measured; a second detector form is the open item.
- **Step 3.1, AF-10 event records, BUILT (default off) and QUEUED (revision 28b; ASS-034 Amendment 8):** `affect.events`; `developmental_ai/affect/events.py` (fading tags, decay 0.8 over 16 moments; a record at each S spike: context, own-action cause, effect, feeling; never frames) and `developmental_ai/memory/event_store.py` (refuses image-like payloads; a refusal is counted, never idles the appraisal). Another object's change as a cause needs slots in the loop's hook: None in this form. Stage `p3_20261116_records` then `_score` (live records against truth and against the offline rule).
- **Step 3.2, AF-11 consolidation, BUILT and QUEUED (revision 28c, owner 2026-11-16: "start building AF-11 consolidation and queue it"; ASS-034 Amendment 9).** First form judged by experience: a memory is kept while its predicted effect is confirmed when its context recurs, folded into a kind (summary only, instances dropped) when its outcomes scatter, demoted when contradicted consistently, faded when not met. Run offline over the AF-10 records (`p3_20261116b_consolidate`), no new trainer run. The world-model judge (drop in prediction error from training on a candidate) and the hot-stove contract wait for a later form, inside the loop.
- **Step 3.3, AF-12 recall, first form BUILT and QUEUED (revision 28d; ASS-034 Amendment 10).** Recall by the latent situation, salience and recency, offline over the AF-10 records, scored as "same kind of event recalled" against chance and against the most recent memory. The plan's test (recall by slot set, object-similar and pixel-different layouts, against a pixel kNN) needs slots in the event hook, a measured slot binding and frames for the baseline: open.
- **Next build:** AF-13 persistence with the brain. Gate G3 is read when all four exist.- **Step 3.4, AF-13 persistence, BUILT (default off) and QUEUED (revision 31b, owner 2026-11-17: "start building the next phase and queue it"; ASS-034 Amendment 11).** `affect.events_store`: the event store is loaded when built and saved at every report, at close and at the end of a harness leg, atomically; the file names the latent width its summaries came from, and another width is refused cleanly (empty store, file moved aside). Stored records pass the no-frames check again at load. Contracts `tests/memory/_event_persistence_smoke.py` A to I; the real carry run (`p3_20261117_carry`, hazard, door, hazard) is scored by `tools/event_carry_check.py`. Pre-flight on `main`: both carries exact, 58 records carried into the last leg.
- **After G3:** Phase 4. AF-14 is the fast learner (GOV-032 FL-1, queued); AF-15 becomes FL-3 (consolidation, fast into slow); AF-16 (anticipation) feeds FL-4.
- **AF-16 (2026-11-18): built and queued as revision 34** (`affect.anticipation`, default off, measured only): channel R, the weighted consequence of the stored event records whose context resembles the current situation, never the stream's own records from its current life. Stages `af16_20261118_*` after the FL-3b report; predictions ASS-034 Amendment 12. With FL-1, FL-3a, FL-3b and AF-16 queued, every Phase 4 item is built; FL-4 (R and other validated channels joining the fast learner's values) waits for AF-16's result.
- **AF-17 (2026-11-18): built and queued as revision 36** (`world_model.carry_across_death`, default off): Phase 5 step 1, working memory across death, one switch for acting (h, z kept at a death, the respawn frame re-observed) and training (windows across deaths, trained through without reset or mask). Stages `af17_20261118_*` after AF-16's report; predictions ASS-034 Amendment 13. AF-18 (the done flag leaves learning) waits for Gate G5 and the owner's decision Q-6.
- **AF-20 (2026-11-18): built and queued as revision 37** (`dream_training.failure_dreams`, default off): Phase 6, rumination. A share of each dream batch starts a few decisions before a moment SkyBot's own appraisal recorded (FL-3b's anchors), drawn by the record's surprise x latent similarity to now (object similarity waits for slots in the event hook); the dream actor tries its own actions from there. Stages `af20_20261118_*` after AF-17's report; predictions ASS-034 Amendment 14 (Gate G6). Every arm runs the WP-36 quantile dream gate (Phase 6 needs 0.8).

### Audit note on section 9.0 (2026-11-26) (owner 2026-11-26: "yes, write all five into the docs")

An audit on 2026-11-26 (ASS-025 Result 1) found the numbers in section 9.0 correct. Section 9.0 omits that the `24prec` arm has 1.73 x the parameters of `base`, and it overstates "within noise".

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-038](../assurance/ass-038-reward-repair-quick-ab-protocol.md): Reward repair: quick A/B protocol
- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ADR-014](../decisions/adr-014-two-learning-systems.md): Two learning systems: a fast learner that acts directly, in front of the slow one
- [ADR-018](../decisions/adr-018-care-of-the-permanent-brain.md): The care of SkyBot's permanent brain
- [GOV-019](gov-019-world-model-objective-and-structure-plan.md): Implementation plan: world-model objective repair, latent-prediction target and structured latents (WP-21 to WP-29)
- [GOV-031](gov-031-lifelong-learning-fixes.md): Lifelong-learning fixes 1 to 6: balance, mix, anchor, savings, context, and emotion as reward
- [GOV-032](gov-032-fast-learner-plan.md): The fast learner: an episodic controller that acts directly, in front of the slow learner
- [GOV-041](gov-041-consciousness-indicator-baselines.md): The largest goal: consciousness, and the baselines SkyBot would have to reach
<!-- backlinks:end -->
