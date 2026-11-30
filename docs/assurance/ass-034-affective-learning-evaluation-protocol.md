# Evaluation protocol for affective memory and learning

> **Document control:** [ASS-034](../README.md#assurance) · Assurance / test protocol · **State:** Written 2026-11-11 before anything is built; gate thresholds marked TBD are set and appended before the stage that uses them runs · **Custodian:** Repository maintainer · Revision history: Git.

How every package of [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md) is judged. The claim rule is [ASS-007](ass-007-adaptability-evaluation-protocol.md) Amendments 9 and 10; this protocol adds what the program needs and adapts the A/B rules for teacher arms, as the owner allowed ("If you need to adapt the A/B rules that is fine", 2026-11-11).

## 1. What counts as evidence

- **Program evidence** comes from `main`, or from node2 for CPU-only curriculum worlds (L0, L1), recorded as such. Local runs are pre-flight only ([ASS-013](ass-013-unattended-test-campaign.md) section 9).
- **Behaviour comes first** (owner D-4). An instrument gain without a behaviour gain is reported and not promoted on its own.
- **Help-off evaluation.** Any claim about learning or adaptability from a run with a teacher is measured with help OFF ([ADR-013](../decisions/adr-013-teacher-help-path.md) clause 9).
- **Results are appended** to section 9 with date, stage, provenance and the predictions scored as written.

## 2. The claim rule, as used here

- Five seeds; at least 4 of 5 favourable beyond the calibrated floor with a positive mean (ASS-007 Amendment 9); the floor t-adjusted with a pooled A/A SD where designs share a measure (Amendment 10; `power_plan.kofn_verdict(floor_rule="t", aa_df=...)`), alpha split over the stage's registered comparisons.
- **A seed** on a live Doom stage is one hour (CLAUDE.md section 0). On an L0 or L1 curriculum stage, a seed is one complete stage run under a fixed budget written in the stage's prediction.
- Every A/B has an **A/A twin**; the twin scored as an arm is reported beside every comparison (the check that showed MEM-1's live result to be noise, ASS-030 Result 8).
- The **minimum detectable effect** is stated in percent before each stage (`power_plan.mde_pct`); a stage that cannot detect the predicted effect is redesigned, not run.

## 3. Instrument validation (Phases 1 to 3)

A signal is used only after it passes its test on worlds where the truth is known.

| Instrument | Test | Planted negative (falsifier) | Pass (set before the run) |
|---|---|---|---|
| Graduation (AF-03) | trained models pass, untrained fail, on held-out seeds | the same model with its latent zeroed; a static-only world | TBD |
| S sensory surprise | AUROC of S at true L1 events | shuffled event times; S on the static patch after training must fall (habituation) | AUROC TBD; habituation ratio TBD |
| C consequence | C at true send-to-start and gift events | shuffled times | TBD |
| K control | K low in the do-nothing room, high elsewhere | a K computed from a policy whose actions the world ignores | TBD |
| Event segmentation | boundary precision and recall against truth | shuffled times | TBD |
| Helplessness detector | precision and recall on the do-nothing room; on Doom wall-stuck stretches read by the evaluator | random windows | TBD |
| Recall | the same-cause event in a new layout ranked first | pixel-kNN baseline must lose | TBD |
| Consolidation | causal events kept over static instances; a planted wrong memory demoted | a consolidation that keeps by surprise alone | TBD |

## 4. Behaviour and lifelong measures

| ID | Measure | Read from |
|---|---|---|
| L-1 | **Lives build:** within one map, deaths from a cause met in an earlier life, per life, against life index (slope) | evaluator per-life lines (`doom life:`), L1 truth |
| L-2 | **Learning speed on a new world:** time to graduate (curriculum) and the early held-out readings | curriculum runner, probe bank |
| L-3 | **Retention:** re-test of every earlier world after each graduation | curriculum runner |
| L-4 | **Plasticity with age:** learning speed on the n-th new world against n | curriculum runner |
| L-5 | **Where surprise lives:** the share of S at pixel, event and situation level, against age | appraisal logs |
| B-1 | **The new life depends on the old:** the first seconds of a life, conditioned on how the last one ended | acting logs |
| D-1 | **Learning from one failure:** deaths from a cause after its first occurrence | evaluator, L1 truth |
| H-1 | **Time in helplessness** per hour; **self-rescue rate** | helplessness detector, evaluator stuck stretches |
| Doom | HITCOUNT, DAMAGECOUNT, deaths, exits, walking distance to the exit, per map (KILLCOUNT does not measure the agent, RES-015 PF-18) | evaluator |

## 5. Gate criteria (GOV-030 section 3)

- **G0:** critic explained variance on FRESH returns positive beyond its A/A floor; world-model dispersion within a band set before the run (TBD; today 0.164); slots track object identity on a known-object world; the dream gate opens and shuts on cue.
- **G1:** a fresh brain graduates L0 within the stage budget on 5 seeds; the graduation instrument passes its falsifiers.
- **G2:** every channel passes section 3.
- **G3:** recall beats pixel-kNN; consolidation passes; persistence is bit-identical.
- **G4 to G8:** the stage's primary measure (L-1, L-3, D-1, L-2, H-1) passes the claim rule against its control, with no loss in L-3 beyond the A/A floor.
- **G9:** section 6.

## 6. Teacher arms (ADR-013): the adapted A/B

Each teacher stage has four arms with the same seeds:

| Arm | Help |
|---|---|
| `untaught` | none |
| `taught` | the backend under test, with the taper |
| `placebo` | the same schedule of waits and suggestions, random content |
| `untaught_aa` | none (the A/A twin) |

- **Primary measure:** L-2 on the next world with help OFF in every arm.
- **Content matters:** `taught` must beat `placebo`, not only `untaught` (a pause alone can help).
- **Anti-conditioning predictions, registered for every teacher stage:**
  - T-1 helplessness episodes per hour fall across the run in `taught` (a rise means being stuck became the way to relief).
  - T-2 calls per hour fall as the self-rescue rate rises.
  - T-3 help-off behaviour in `taught` is at least `untaught`'s (no dependence).
  - T-4 with the pointer withheld, behaviour in pointed situations is at least half of its pointed level (the cue is not followed blindly).
  - T-5 calls made while not helpless fall over the run (calling is not a ritual).
- A teacher stage that fails T-1 or T-3 is stopped for review even if its primary measure claims.

## 7. Falsifiers required in every suite

Each GOV-030 package's suite names the old or broken behaviour its main check must fail on (GOV-030 tables, column "Contract / falsifier"). A suite without one is not staged.

## 8. Pre-registration

Before each stage: the predictions, the primary measure, the MDE in percent, the gate threshold for any TBD above, and what would make the stage stop. Appended here as amendments, dated, before the stage starts.

## Amendment 1 (2026-11-11, before `p1_20261111_ladder` ran): Phase 1 thresholds and predictions

**Graduation instrument** (`tools/graduation.py`, AF-03), fixed for this stage: held-out = the last 15 % of a recording's lives; 32 windows of 32 frames at 32 x 32 pixels; context 16, horizon 12; pass = action_effect >= 0.10 AND open_loop_rel <= 0.90 AND z_info >= 1.0 nats. Calibrated locally on `dot` (2026-11-11): untrained 0.000 / 4.71 / 3.3; 300 steps 0.255 / 0.659 / 19.4; shuffled-action training -0.002 (refused); at 150 steps a low-error, empty-latent reading (0.60 x copy-last, 0.07 nats) is refused by the information floor.

**Ladder run** (`tools/curriculum.py`): one tiny world model per seed, rungs dot, walls, push, hazard, door, chaser, gift; recordings of 3000 random-play steps per rung (seed-specific); chunks of 150 steps, budget 1500 per rung; seeds 0 to 4; CUDA.

**Gate G1 (as written):** the four L0 rungs pass within budget in at least 4 of 5 seeds, and the instrument's falsifiers pass on the host (`p1_20261111_tests`).

**Predictions** (local evidence: one CPU run of dot then walls; dot 300 steps, walls 150, dot no longer passing after walls):
- **P-P1-1:** G1 met.
- **P-P1-2 (transfer):** walls passes in fewer steps than dot in at least 4 of 5 seeds.
- **P-P1-3 (forgetting, expected):** after the last pass, at least one earlier rung no longer passes, in at least 4 of 5 seeds.
- **P-P1-4 (descriptive, no direction):** how far up L1 the runs get, and where they hold.

Nothing here is program evidence of behaviour; it measures the world model's learning across worlds.

## Amendment 2 (2026-11-11, after Result 1 and before the rerun `p1_20261111b_*`): the window rule

Result 1 found the chaser held because random play's lives there are short (median 14 steps; measured 2026-11-11 on the five ladder recordings: 2 to 10 held-out 32-frame windows, 96 to 130 at 16) and the instrument scored NaN on an empty set. From the rerun on:

- **Window length per world:** the longest of 32, 24, 16, 12, 8 frames that leaves at least **32 windows inside single lives** in both the training and the held-out lives (`graduation.pick_seq`); training and scoring use the same length; context half the window, horizon up to 12. A floor of 8 was tried first and rejected before any run: it let the chaser be read on its few long lives only.
- **Unmeasurable readings:** fewer than 32 windows, or any non-finite number, give `unmeasurable` with the reason, never a pass; the runner holds such a rung at once, untrained.
- **Report:** retention is read after the last PASSED rung.
- **Thresholds, budget, seeds and predictions P-P1-1 to P-P1-4 unchanged,** scored again as written. **Added P-P1-5 (expectation):** with the chaser measurable, at least 4 of 5 seeds complete the ladder.

## Amendment 3 (2026-11-15, before `p2_20261115_tour` ran): Phase 2 step 1, the whole brain in the simplest worlds

**What runs:** one brain, seed 1, toured dot, walls, push, hazard, door, chaser, gift by the REAL trainer (`tools/brain_portability.py tour --matrix`, `PORT_GAMES_DIR=configs/games/minimal`, the portable brain, synchronous world-model training every 32 steps, 6 segments of 256 decisions a leg, 2 streams). Locally: the nine worlds compose to the same 906 learning keys as CartPole (`_minimal_worlds_trainer_smoke`, falsifier included). A defect found by that contract and fixed before staging: the configs named the games `minimal_<world>` while the composer requires the file's name.

**Predictions (descriptive, one seed; this is a capability check, not a claim):**
- **P-P2-1a:** every leg completes with a finite brain and its world model's held-out error CHANGES during the leg (`trained`), so the real loop learns in these worlds (ASS-029 Result 5: a leg that changes nothing is a broken instrument).
- **P-P2-1b (expected, from Phase 1):** the forgetting matrix shows earlier worlds' error rising after later legs.
- **P-P2-1c (descriptive):** cost per leg, so the size of the Phase 2 measure-only runs can be set.

## Amendment 4 (2026-11-15, before `p2_20261115b_truth` ran): Phase 2 step 3, the appraisal channels against truth

**What runs:** a fresh brain (seed 2) toured hazard, chaser, door, gift, stuck, static by the real trainer, with `affect.appraisal` on (S surprise, K control, C consequence, N novelty; developmental_ai/affect/appraisal.py) dumped every step beside the world's truth label, and the life-value head running at weight 0 so C can be read (pays nothing). Scored by `tools/appraisal_validate.py`: per world, event and channel, AUROC at the event step (lag 0) and one step after (lag 1) against quiet steps (no event within 2 steps), with a shuffled-label control.

**A correction made in design, before any run:** RES-018 expected control to DROP while stuck. K measures how much SkyBot EXPECTS its action to matter; nothing on screen shows a stuck spell, so the model cannot know and K should not move. What should move is S: the model keeps predicting the movement that does not happen. P-AF07-2 is written that way.

**Predictions:**
- **P-AF07-1:** S rises at a death: AUROC of S one step after `died` (the new life's first frame) >= 0.75 in hazard AND chaser.
- **P-AF07-2:** S rises while stuck: AUROC of S at `stuck` steps >= 0.65 in the stuck world.
- **P-AF07-3:** S rises at the caused happenings: AUROC of S at lag 0 >= 0.65 for each of door_open, gift_appears and pickup with at least 10 events.
- **P-AF07-4:** C falls at a death: AUROC of -C at `died` >= 0.70 in hazard AND chaser (unmeasurable if the life-value head has not read).
- **Instrument validity:** every shuffled AUROC with at least 10 events within [0.4, 0.6]; otherwise no prediction is read.
- **Descriptive:** K by world and over time (it starts at 0 in a newborn model and should rise as actions come to matter); S in the static world, first third against last third (the noisy-TV question proper needs S weighted by WP-24's precision, a later change).

A prediction not met is recorded as such; a channel that fails is not used as pay (ADR-012 clause 16).

**Addendum, still before the run (2026-11-15):** the pre-flight on `main` (one segment, hazard, CPU) wrote 512 rows with all four channels and the world tag, but only 1 death. To give the scoring enough events, each leg runs **12 segments, not 6** (`PORT_SEGS=12`). A prediction whose events stay below its minimum is recorded as unmeasurable, never as met. Nothing else changes.

## Amendment 5 (2026-11-16, while `p2_20261115b_truth` ran and before `p2_20261116c_lifefix` ran): the consequence channel at a death

- **Defect, recorded before the fix.** A read-only scoring of the partial `p2_20261115b_truth` dump (hazard 33 deaths, chaser 261) gave -C AUROC at `died` of 0.37 / 0.51 (lag 0) and 0.08 / 0.22 (lag 1): C ROSE at deaths. Cause, from the code: `Appraisal.consequence` treated a death as an ordinary step. The latent of a death step is the respawn frame, so C was the new life's log v minus the dying frame's, a jump up across the life boundary. The life-value module itself pays a death as log v_min minus the last reading of that life and starts the respawn with no reading (`core/life_value.py` `observe`). The appraisal now does the same (`consequence(..., died, floor)`; contract G of `tests/affect/_appraisal_smoke.py`, whose falsifier reproduces the old rise of +0.9).
- **Amendment 4 is unchanged.** `p2_20261115b_validate` scores P-AF07-4 as written on the defective channel, and its result is recorded with this cause. S, K and N do not depend on the defect.
- **Rerun (revision 27d):** `p2_20261116c_lifefix`, the same tour in hazard and chaser only (seed 2, 12 segments a leg, life value at weight 0), then `_validate`.
- **P-AF07-4b:** AUROC of -C at `died` (lag 0) >= 0.70 in hazard AND chaser. This is a check that the fix works, not evidence that SkyBot feels anything: the floor is the lowest value log v can take, so a death scores low almost by construction.
- **Descriptive, not scored:** whether C already falls in the steps BEFORE a death (anticipation), read from the dump. That is the learned part.

## Amendment 6 (2026-11-16, AFTER both validations were read; post hoc, so it changes no verdict): the instrument check

- **Defect of the check, recorded before the fix.** Both `p2_20261115b_validate` and `p2_20261116c_validate` read the instrument INVALID: single shuffled AUROCs of 0.643 (door_close S, 41 events), 0.604 and 0.618 (hazard N, 33 events) fell outside (0.4, 0.6). Cause: the check draws ONE shuffle per reading and asks every one of about 40 readings to land within 0.1 of 0.5. With 33 events the shuffle's own spread is about 0.05, so 0.1 is two standard deviations and an instrument with no fault fails the whole check much of the time. Shown on synthetic dumps with no signal: the old check failed 4 of 20 (contract E of `tests/affect/_appraisal_validate_smoke.py`).
- **The fix (`tools/appraisal_validate.py`).** Each reading gets 200 CIRCULAR SHIFTS of each stream's truth labels against its channel. A shift keeps how events cluster in time and how a channel drifts, so it is the chance level of that reading. The instrument is valid when the MEAN of the shifts sits in (0.45, 0.55) for every reading with at least 10 events (a bias test); the 2.5 to 97.5 % band of the shifts says whether a reading is beyond chance. Contracts: E (no signal: valid on 20 of 20 seeds; a real signal reads beyond chance) and F (falsifier: a +0.1-biased AUROC reads invalid). The first form's column and verdict are kept beside it.
- **What this does and does not change.** Amendment 4's verdicts stand as scored, instrument line included: this check was written after the results were seen, so a re-scoring under it is a re-reading, never a pass. It applies as written to every later validation.
- **Anticipation tool (`tools/appraisal_anticipation.py`), the descriptive read of Amendment 5.** For each death, the sum of C over the 10 steps before it (the dying step excluded, no earlier death inside) against 10-step windows that end at least 20 steps from any death, as an AUROC of the fall, with 200 circular shifts of the death labels as its chance band, and the per-step means of C, S, K and N before a death. Checked on synthetic dumps: a planted fall reads 1.00 (beyond chance), none reads 0.55 (inside the band).
- **P-AF07-3 needs more events.** Pickups (4) were under its 10-event minimum, and door_open (0.62) and gift_appears (0.65) were at or just under its line. A rerun with more gift and door steps is the owner's decision; the minimum is not lowered.

## Amendment 7 (2026-11-16, before any of these stages ran and before either tool read a host dump): the rest of Phase 2 (revision 27e)

Owner, 2026-11-16: "queue the longer gift and door run ... Please start working on the next phase, and queueing up tasks behind this current one."

- **P-AF07-3 rerun.** `p2_20261116e_gift` (gift alone, 36 segments, seed 3; the truth run's 12 segments gave 4 pickups) and `_door` (12 segments, seed 3), then `_validate` on both dumps together, under Amendment 4's P-AF07-3 as written and Amendment 6's instrument check. If pickups are still under 10 it is unmeasurable again; a POOLED reading with the seed-2 truth dump is then reported as secondary, never as the verdict.
- **AF-08, event segmentation (`tools/appraisal_events.py segment`; contracts `tests/affect/_appraisal_events_smoke.py` A, C, E).** A boundary at t when S is >= 3 SD above its mean over the 256 steps before t (causal); scored against every discrete truth label (not the ongoing `stuck`) at +-1 step; chance from 200 circular shifts. Read on the seed-2 truth dump and the seed-3 dumps. **P-AF08-1:** recall AND precision beyond their chance bands in at least 3 of the 4 event worlds of the truth dump (hazard, chaser, door, gift). The S-only form; object change waits for slots in the dump.
- **AF-09, helplessness detector (`tools/appraisal_events.py helpless`; contracts B, C, D).** Flag at t when, over the last 16 steps, K is >= 1 SD below its 256-step baseline, N is not above its baseline and the sum of C is <= 0. Learning progress is not in the dump and is left out of this form. **P-AF09-1:** in the stuck world (truth dump), precision beyond its chance band AND at least half the stuck spells flagged. **P-AF09-2:** the flag rate in each of the other five truth worlds is below the stuck world's flag rate. Gate G2's floor for the detector is P-AF09-1.
- **S habituation to static (GOV-030 2.2), descriptive:** S in the static world fell from 23.0 to 12.5 nats from the first to the last third of the leg (`p2_20261115b_validate` describe block, one seed). This was read before this amendment, so it is recorded, not predicted.
- **The thresholds above are fixed in the tool before any host read** and are never tuned on the scored data. Stages: `p2_20261116e_tests`, `_gift`, `_door`, `_validate`, `_segment`, `_helpless`, `_report` (Gate G2 summary), after `p2_20261116c_validate`.

## Amendment 8 (2026-11-16, before the stage was built on `main`): Phase 3 step 1, event records (AF-10), revision 28

Owner, 2026-11-16: "Please start working on the next phase, and queueing up tasks behind this current one."

- **Built (default off):** `affect.events` (`developmental_ai/affect/events.py`, `developmental_ai/memory/event_store.py`; hook inside `_appraisal_step`, so both stepping bodies). At an S spike (the AF-08 rule, live) one record: context = tag-weighted latent summary of the 16 moments before (tags fade by 0.8 a step), cause = SkyBot's own actions in them, effect = latent change and C, feeling = S, K, C, N. No frames: the store refuses any 2-D or long payload, and a refusal is counted, never idles the appraisal. `affect/events:` per segment. Contracts `tests/affect/_event_records_smoke.py` A to E (falsifier B: tags off keeps only the spike moment) and `_appraisal_events_smoke.py` G (the live tagger agrees with the offline rule; random records do not).
- **Stage `p3_20261116_records`:** the real trainer in hazard, chaser, door, gift (12 segments a leg, seed 4) with the appraisal and the records on, then `_score` (`tools/appraisal_events.py records`).
- **P-AF10-1 (instrument):** live records agree with the offline AF-08 rule on the same dump at >= 0.90 in every world, and no record is refused.
- **P-AF10-2:** record precision beyond its circular-shift chance band in at least 3 of the 4 worlds.
- **No P-AF10-3.** A first draft predicted that records at a death carry a lower C; withdrawn before staging because it cannot be measured: S spikes one step AFTER a death (Result 4, lag 1), on the respawn frame, where C is empty by design (Amendment 5). The records' consequence at and after deaths is reported descriptively.

## Amendment 9 (2026-11-16, before the stage was built on `main` and before any host record existed): Phase 3 step 2, consolidation (AF-11), revision 28c

Owner, 2026-11-16: "start building AF-11 consolidation and queue it."

- **This form judges a memory by experience, not by the world model.** GOV-030 3.2 asks for the world model's drop in prediction error after training on a candidate; that needs a model copy per candidate inside the loop and is a later form. Here a memory's value is whether the effect it predicts is CONFIRMED when its context comes again (`developmental_ai/memory/consolidate.py`; measurement only, it imports no torch, model, optimiser or reward).
- **The rule, fixed before any host read:** a record joins the memory whose standardised context has cosine >= 0.9 with its own, else starts one; a later effect with cosine >= 0.5 to the memory's prediction confirms it (+1 strength), <= 0 contradicts it (-1). The prediction moves only with confirmations. Demoted: at least 3 contradictions, more than confirmations, and the contradicting effects agree with each other (resultant >= 0.7). Kind: after 5 matches, confirmations under 30 % of the later matches; the instances are dropped and a summary (mean, spread, count) stays. Faded: untouched for a pass, strength x 0.9; under 0.2 it fades. One pass every 64 records. Memories are stored raw and standardised at each comparison with the running statistics.
- **Contracts** `tests/affect/_consolidation_smoke.py` A to F: causal kept and random folded into a kind with no instances (A), a planted wrong memory demoted while a confirmed one stays (B, the falsifier), fading (C), near-duplicates merge and count (D), the offline tool's score and determinism (E), no model or pay (F). Three of them first FAILED on design defects of mine, fixed before staging: memories stored in a drifting standardised scale stopped matching their own copies; the prediction averaged in its contradictions, so a wrong memory turned into the new one instead of being demoted; random memories were demoted rather than folded, because scattered contradictions were counted like consistent ones.
- **Stage `p3_20261116b_consolidate`** (`tools/consolidate_records.py`) runs over `p3_20261116_records`' event records in the order written, OFFLINE (no new trainer run). A record is AT AN EVENT when a discrete truth label lies within 1 step of its spike.
- **P-AF11-1:** the share of records at a true event is higher among records of memories that end `active` than among records of memories that end `kind`, `demoted` or `faded`, beyond the 97.5 % point of 200 random reassignments of the final statuses across memories (pooled over the four worlds). Unmeasurable if no memory ends active, or none ends otherwise.
- **P-AF11-2 (instrument):** two runs over the same records end in the same memories, and no `kind`, `demoted` or `faded` memory keeps an instance.
- **Descriptive:** memories by status, per world; the hot-stove part of the contract (the model keeps what a faded memory taught) waits for the world-model judge, since here the model is never touched.

## Amendment 10 (2026-11-16, before the stage was built on `main` and before any host record existed): Phase 3 step 3, recall (AF-12), revision 28d

Owner, 2026-11-16: "start building AF-12 recall and queue it."

- **What this form is NOT.** GOV-030 3.3 recalls by the current SLOT SET (objects) and must beat a pixel-kNN baseline on object-similar, pixel-different layouts. Neither is possible yet: the event hook carries no slots (and whether a slot binds one object was never measured, GOV-030 9.0), and no run keeps frames for a pixel baseline. That test stays open; `slot_sim` is in place for it.
- **What it is (`developmental_ai/memory/recall.py`, `tools/recall_records.py`):** recall by the latent context, score = cosine of the standardised contexts + 0.1 x salience (spike z / (z + 3)) + 0.1 x recency (exp(-age / 2048)). Offline over `p3_20261116_records`' event records: every record within 1 step of a discrete truth event is a query, its candidates the EARLIER records of the same world; a hit is a top recall with the same event label. Compared with the most recent earlier record (recency) and with 200 label-blind draws (chance). Contracts `tests/affect/_recall_smoke.py` A to E (falsifier A: uninformative situations recall at chance).
- **P-AF12-1:** pooled over worlds, recall's hit rate is beyond its chance band AND above the recency rate. Unmeasurable if fewer than 30 queries.
- **Descriptive:** per-world hit, recency and chance rates.
- **Not in this step:** consolidation (AF-11), recall by objects (AF-12) and persistence (AF-13) are the next builds; Gate G3 is read when all four exist.

## Amendment 11 (2026-11-17, before the stages were built on `main` and before any host run): Phase 3 step 4, persistence (AF-13), revision 31

Owner, 2026-11-17: "start building the next phase and queue it". AF-13 is the last package of Phase 3 (GOV-030 section 12); Phase 4's first package, AF-14, is the fast learner (GOV-032, revision 30b, queued).

**What is built (default off):** `affect.events_store` (a path; null = not kept, as before). The event store is loaded when it is built and saved at every report, at close, and by the harness at the end of a leg; the save is atomic. The file names the latent width its summaries came from; another width is refused cleanly (empty store, one refusal counted, the file moved aside, never overwritten). Records loaded from disk pass the same no-frames check as new ones. Contracts: `tests/memory/_event_persistence_smoke.py` A to I (falsifiers: a float32 copy is caught by the digest; a wrong digest or an untrained leg fails the carry check).

**Stages:** `p3_20261117_tests`, then `p3_20261117_carry`: the real trainer in hazard, door and hazard again (seed 1, 4 segments of 128 a leg), the store carried between legs, scored by `tools/event_carry_check.py`.

**Predictions (scored as written):**
- **P-AF13-1 (lossless):** in every later leg, the records loaded equal the records the previous leg saved, by count and by digest; nothing is refused.
- **P-AF13-2 (clean refusal):** the final store, opened by a brain with another latent width, loads nothing, counts one refusal, raises nothing, and is kept aside.
- **P-AF13-3 (records exist):** at least one later leg loads a non-empty store, so the carry is not only of empty stores. (Changed before any host run: the first form asked the FIRST leg for a record, but the local pre-flight's hazard leg wrote none in 512 decisions while door wrote 23; a leg without spikes is not a persistence failure.)

**Gate G3** is then read from four parts: AF-10 records against truth (`p3_20261116_score`), AF-11 consolidation, AF-12 recall, and AF-13 above. The plan's object-based recall test stays open (Amendment 10); G3 is read for the latent-situation form only.

## Amendment 12 (2026-11-18, before the stages were built on `main` and before any host run): Phase 4 step 3, anticipation (AF-16), revision 34

Owner, 2026-11-18: "start building the next phase and queue it". GOV-030 4.3: "the change a recalled event predicts here becomes channel R (fear and hope before the event)". AF-14 became GOV-032 FL-1 and AF-15 became FL-3 (both queued); AF-16 is the last item of Phase 4, and it is the input FL-4 needs (GOV-032 section 4).

**What is built (default off, measurement only):** `affect.anticipation` (`enabled`, `k` 8, `floor` 0.3, `min_records` 16; `developmental_ai/affect/anticipation.py`). At each decision the current latent summary (the 64-number summary event records keep as context) is matched against the event records stored BEFORE this step; R is the similarity-weighted mean consequence C of the top-k records whose standardised-context cosine is at least the floor, 0 with fewer than `min_records` usable records or no match. R is a new appraisal channel (dump rows and summaries carry it only when on). It pays nothing, gates nothing and is not stored in records (ADR-012 clause 16). Instrument: `tools/appraisal_anticipation.py` now gives R the test C already had (AUROC of a FALL of R summed over the 10 steps before a death against quiet windows, circular-shift null, 200 shifts) and the share of steps where R is not 0; `tools/anticipation_report.py` reads the wave. Contracts: `tests/affect/_anticipation_smoke.py` A to J (zero cases; planted kinds; a shuffled-consequence falsifier; causal and refreshed by growth; off unchanged; the instrument and its noise falsifier; wiring; the wave report).

**Cold review before staging (2026-11-18; approved, no causality leak), and what changed because of it:** (1) **the instrument could have scored the last few seconds, not memory**: a surprise spike a few steps before a death writes a record whose context matches the next moments, so R would fall before the death through the same short-term autocorrelation C already shows, and a circular-shift null cannot remove that. Fixed in the design: a query never recalls its own stream's records from its CURRENT life (the record of the death that ended a life belongs to that life, so the next life recalls it; other streams' records are memory). Contract I, with its falsifier (without life starts the same query reads -1). (2) Cost: a full sort over up to 50,000 records per query took about 99 ms a decision for 8 streams; now one matrix product for all streams and a partial selection, about 20 ms at 50,000 records on the Mac (contract J), and the cache follows the store incrementally instead of rebuilding from lists. (3) A record with a non-finite context, or of another width, voided every R; now ignored (contract J; my first fix took the LARGEST width and voided the rest, caught by J before staging). (4) Counters: cold queries and width mismatches are counted apart; a warning when anticipation is on and event records are off. Noted, not changed: a record's context is a tag-weighted mean of earlier moments and the query one moment (same summary, cosine is scale-free).

**The stage (`anticip` wave):** hazard and chaser (the truth worlds where deaths recur), seeds 1-3, one leg of 24 x 256 decisions each, 16 world-model iterations per block (every wave's rate), appraisal, event records and the life value on. No arms: it measures one channel. A job is invalid when its leg did not train, its dump is missing or carries no R.

**Predictions (scored as written by `tools/anticipation_report.py`):**
- **P-AF16-1:** in hazard, R falls before deaths beyond its null with AUROC above 0.5, in at least 2 of 3 seeds.
- **P-AF16-2:** the same in chaser.
- **P-AF16-3 (mechanism):** R is not 0 on at least 10 % of the steps of every valid job.

**My expectation, written now:** P-AF16-1 is likely met. A death is a surprise spike, its record's consequence is the large negative death score, and its context is the situation just before it, so a recurring cause of death should be recalled before it recurs; Result 4 found C itself falling before deaths in hazard (AUROC 0.71). P-AF16-2 is less likely: Result 4 saw no such fall in chaser, where a death depends on a moving chaser that a 64-number summary may not separate. P-AF16-3 depends on the floor; if the records' contexts (tag-weighted means of the moments BEFORE a spike) sit far from single moments, R may rarely match, and that will show as a miss of P-AF16-3 rather than as a claim. Not measured: GOV-030's "time between the cue and the agent's change of course", because R drives nothing yet (FL-4).

**Pre-flight of Amendment 12 on `main` (revision 34, 2026-11-18; not evidence):** the dry-run stage's own command (one hazard leg, 4 x 256, 16 iterations) passed in 730 s: the leg trained; 2,046 of 2,048 dump rows carry R; R is not 0 on 1,324 (65 %); 15 deaths. Descriptively, over 13 usable deaths R's AUROC of a fall before a death is 0.42 (null 0.33 to 0.70) and C's 0.57: one short leg, too few deaths to read.

## Amendment 13 (2026-11-18, before the stages were built on `main` and before any host run): Phase 5 step 1, working memory across death (AF-17), revision 36

Owner, 2026-11-18: "start building the next phase and queue it". GOV-030 5.1: "No reset of `h`, `z` at a death in acting AND training (B1); MEM-1b's masks follow the same rule".

**What is built (default off):** `world_model.carry_across_death`, ONE switch for both sides. Acting: at a death the stream's h and z are kept (`LifelongState.death_reset(row, keep_state=True)`; an engine crash still resets; everything else the reset clears is still cleared). Training: the two world-model sampling paths admit windows that cross a death, and the model trains THROUGH them with no reset and no mask, so the death and the respawn are a transition like any other (MEM-1b's rule is the opposite, reset and mask at every episode start; the two are refused together). Counters `world/carry_across_death:` (deaths kept, crash resets, windows, windows crossing a death). Measurement aid `affect.log_actions` (default off): the action taken on each appraisal dump row. Contracts: `tests/world_model/_carry_across_death_smoke.py` A to F (acting keep; training without reset and its counter, MEM-1b's reset for contrast; the refusal; one switch drives acting, the model and BOTH sampling paths, with a falsifier on a source where one path is missing; the carried state differs from a reset; off), `tests/environments/_carry_report_smoke.py` A to E. Not changed: the continue head still learns the death flag (that is AF-18), and the episodic stepping body still starts each episode afresh (the universal brain and these tours run the lifelong body).

**The wave (`carry`):** hazard (deaths recur), arms `control` (today's reset), `control_aa` (its A/A twin, at seed + 1000: a CPU tour is deterministic, ASS-013 section 38), `carry`; seeds 1-5; one leg of 24 x 256 decisions at 16 world-model iterations per block; the appraisal with its action column on in every arm.

**Measures and predictions (scored as written by `tools/carry_report.py`; claim rule ASS-007 Amendments 9 and 10, family of 3):**
- **B-1 dependence:** for each death followed by a new life, the similarity of the action mix of the old life's last 10 decisions and the new life's first 10, minus the same for shuffled pairings within the stream.
- **P-AF17-1:** dependence is higher with `carry` than with `control`, beyond the A/A floor.
- **P-AF17-2 (Gate G5, stability):** deaths per 1,000 decisions in the last third are NOT worse with `carry` (no harm claim when scored in the reverse direction).
- **P-AF17-3 (Gate G5):** the leg's end world-model error is not worse (no harm claim).
- **P-AF17-4 (mechanism):** every valid `carry` seed lived through deaths in acting and trained windows across them.

**My expectation, written now:** P-AF17-4 met. P-AF17-1 uncertain: a policy that reads h may carry the last moments into the next life, but in hazard the respawn view differs sharply from the dying view, and the posterior re-anchors on the first frames within a step or two. P-AF17-3 may show a small cost: the model must now predict the respawn jump, which it never had to. P-AF17-2 likely met.

**Cold review of Amendment 13 before staging (2026-11-18; approved with changes), and what changed:** (1) **acting and training built the carried state from different frames at a death**: the replay stores the RESPAWN frame as the row after a death and never the terminal frame, so the trainer folds the respawn frame into the state, while acting folded the terminal frame and never encoded the respawn one. Fixed: at a death acting re-observes that stream's step from its pre-step state with the respawn frame (counter `reobserved`; the dry run requires it). (2) The refusal of AF-17 with MEM-1b fired only in one order and the loop uses the other; now both. (3) A loop-level restart (step timeout, stream heal) kept the state like a death; now it resets like a crash. (4) The episodic body starts every episode afresh; the switch is now refused there. (5) The training-window counter also counted the no-grad held-out scoring; now training only. Each has a falsifier in `tests/world_model/_carry_across_death_smoke.py`. Kept as the plan's choice: the cross-step heads (flow warp, inverse dynamics, horizons) train across the respawn jump, one large but finite residual per crossing window.

**Pre-flight of Amendment 13 on `main` (revision 36; not evidence):** the dry-run stage's own command (one hazard leg, 4 x 256, 16 iterations, carry on) passed in 731 s: 20 deaths lived through, 20 re-observed at the respawn, 701 training windows across a death, an action on all 2,048 dump rows, no traceback.

## Amendment 14 (2026-11-18, before the stages were run on `main`): Phase 6, dreams from important failures (AF-20), revision 37

Owner, 2026-11-18: "start building the next phase and queue it". GOV-030 6.1: "Dream starts drawn from the deep store, weighted by salience x relevance to now (object similarity); counterfactual action sequences tried in imagination; the dream actor learns from them". Phase 6 needs Phase 0 step 0.8 (dreams that can reach the policy: the WP-36 quantile gate).

**What is built (default off):** `dream_training.failure_dreams` (`enabled`, `fraction` 0.5, `lead` 8, `candidates` 4, `context` 16). When SkyBot writes an event record (AF-10: its own surprise spiked) the replay row is anchored (FL-3b's anchors, kept with fraction 0 when event rehearsal is off, so the world model's sampling is unchanged) with the record's own surprise z as its salience. In each dream batch about `fraction` of the starts (stochastic rounding) are replaced: `candidates` per slot are `context`-row windows that END `lead` decisions before an anchor, in the same life (no episode end or restart between); each is observed by the CURRENT world model (no stored latent drifts) and drawn without replacement with weight salience x relevance, relevance = max(0, cosine of the window's last h with the nearest stream's acting h). The dream actor then imagines its own actions from there (the counterfactual) and learns as from any dream; dreams reach the real policy only through the existing distillation. "Object similarity" is replaced by latent similarity: slots are not in the event hook and their binding is unproven (as for AF-12). Counters `dream/failure_starts:` (batches, asked, drawn, candidates, no_pool, mean relevance and salience); the harness keeps them per leg (`dreams`: batches in every arm, the failure counters, the distillation gate's mean open fraction). Refused without `affect.events` and `affect.appraisal` or without the multi-stream replay. Contracts: `tests/world_model/_failure_dreams_smoke.py` A to G, `tests/environments/_rumination_report_smoke.py` A to D (with B2).

**The wave (`rumin`):** hazard, arms `control` (ordinary dream starts), `control_aa` (its A/A twin at seed + 1000), `rumin`; seeds 1-5; one leg of 24 x 256 decisions at 16 world-model iterations per block. Every arm has the appraisal and its event records on and `dream_training.trust_mode: quantile` (declared shared wiring: Phase 6 needs dreams that can reach the policy), so the arms differ only in where dreams start.

**Measures and predictions (scored as written by `tools/rumination_report.py`; claim rule ASS-007 Amendments 9 and 10, family of 2):**
- **deaths:** deaths per 1,000 decisions in the last third (lower better). **fall:** log((1 + deaths per 1,000 in the first third) / (1 + in the last third)) (higher = the death rate fell faster).
- **P-AF20-1 (Gate G6):** `fall` is higher with `rumin`, beyond the A/A floor.
- **P-AF20-2:** `deaths` in the last third is lower with `rumin`, beyond the A/A floor.
- **P-AF20-3 (mechanism):** every `rumin` seed that ran drew failure starts.
- **P-AF20-4 (instrument):** in every seed that ran, dreams trained and the dream distillation opened (otherwise dreams cannot change behaviour and no verdict on G6 is possible).
- A seed is invalid when its leg did not train, its dump is missing, no dream batch was trained, the distillation never opened, or (`rumin`) no failure start was drawn; invalid counts per arm are reported beside the verdicts (validity can follow the treatment).

**My expectation, written now:** P-AF20-3 and P-AF20-4 met. P-AF20-1 and P-AF20-2 not met: in the Mac pre-flight the distillation gate was open for only 1.8 % of states, so whatever the dream actor learns from failure dreams reaches the policy weakly, and the treated and control seeds share their first two segments bit for bit (a CPU tour is deterministic and dreams begin at the third), so the A/A floor (seed + 1000) is wider than the treated pair's noise: conservative, less power.

**Cold review before staging (2026-11-18; read cold by an independent reviewer), and what changed:** (1) P-AF20-3/4 were read over valid seeds only, which validity already enforced, so they could not fail; now over every seed that ran (contract B2 falsifies the old reading). (2) Seeds are dropped per arm on a post-treatment outcome; the per-arm counts (ran, valid, invalid) are now reported. (3) The dry run's `set -e` let the tour's own exit (its learning check) hold the wave before the check ran; the check now decides, and the dry run runs 6 segments (dreams begin at the third). (4) The switch now also requires `affect.appraisal` (the anchor hook runs inside it). (5) On a full ring a window whose first row (plus the start cache's 64 writes of staleness) has been overwritten is refused (contract A'). Recorded, not changed: the A/A floor is wider than the treated pair's noise (above); with no usable window at all the replay's "every start" fallback could admit windows that cross an episode end inside them (lives under 16 steps only); the extra short-window scans can move the tail guard's measurement counters when both run together.

**Pre-flight (local, Mac, not evidence):** one hazard leg, 4 x 256, 16 iterations, the `rumin` overlay: trained; 12 dream batches; 96 failure starts asked, 96 drawn from 384 candidates, none without a pool; mean relevance 0.95, mean salience 4.5; distillation gate mean open fraction 0.018 over 3 distillations; 1,188 s.

**Pre-flight of Amendment 14 on `main` (revision 37; not evidence):** the dry-run stage's own command (one hazard leg, 6 x 256, 16 iterations, the `rumin` overlay) passed in 1,904 s: the leg trained; 20 dream batches; 160 failure starts asked, 160 drawn, none without a pool; distillation gate mean open fraction 0.052. The six suites pass in the snapshot; the wave builds 15 jobs; the report exits 1 on a missing wave.

## 9. Results

### Result 1 (2026-11-11, `main`, revision 26, `p1_20261111_*`, read the same evening): Phase 1 ladder, scored as written in Amendment 1

All three stages exit 0; the three suites ALL PASS on the host. Steps to pass (chunks of 150; 150 is the finest reading, "passed after the first chunk"):

| seed | dot | walls | push | hazard | door | chaser | gift |
|---|---|---|---|---|---|---|---|
| 0 | 300 | 150 | 750 | 150 | 150 | 150 | 150 |
| 1 | 300 | 150 | 600 | 150 | 150 | held | - |
| 2 | 300 | 150 | 450 | 150 | 150 | held | - |
| 3 | 300 | 150 | 1200 | 150 | 150 | 150 | 150 |
| 4 | 300 | 300 | 450 | 150 | 150 | held | - |

- **P-P1-1 (G1): MET.** The four L0 rungs passed within budget in 5 of 5 seeds, and the instrument's falsifiers passed on the host.
- **P-P1-2 (transfer): MET.** walls took fewer steps than dot in 4 of 5 seeds (seed 4 equal). After push, every later rung that could be measured passed after its first chunk.
- **P-P1-3 (forgetting): MET, strongly.** After the last pass, earlier rungs no longer passed in 5 of 5 seeds: seeds 1, 2, 4 kept none of the four L0 rungs after door; seed 0 kept only dot of six; seed 3 kept dot, hazard and chaser of six.
- **P-P1-4 (descriptive):** 2 of 5 seeds completed the ladder; 3 held at chaser.
- **The chaser holds are an INSTRUMENT DEFECT of mine, not the model failing (recorded before any fix).** The chaser ends random play's lives within a few steps, so the held-out lives held no (seeds 2, 4) or almost no (seed 1) 32-frame window inside one life. The graduation tool then scored NaN on an empty set (seeds 2, 4, from step 0, before any training on the rung) and noise on a few windows (seed 1), and the runner trained to the budget against a reading that could not pass. Two defects: (1) `tools/graduation.py` returned NaN instead of refusing a reading with too few windows; (2) the 32-frame window rule cannot see worlds whose lives are shorter than the window (the same rule that hid FrozenLake, GOV-025). Also: `tools/curriculum.py report` read retention from the held rung, so held seeds showed "kept [], lost []"; the numbers above come from the last PASSED rung.
- **What it means.** The world model learns these worlds and learns later ones faster, but forgets the earlier ones almost completely within a few hundred steps. That is RES-018 I-16 at the smallest scale, and the problem the memory phases (3 and 4) exist to solve.


### Result 2 (2026-11-12, `main`, revision 26b, `p1_20261111b_*`): the Phase 1 rerun under Amendment 2, scored as written

All three stages exit 0; the three suites ALL PASS on the host. Windows chosen: 32 frames for dot, walls, push, hazard, door, gift; 16 for the chaser in four seeds, 24 in one.

| seed | dot | walls | push | hazard | door | chaser | gift | still passing after gift | lost |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 300 | 150 | 750 | 150 | 150 | 150 | 150 | dot, chaser | walls, push, hazard, door |
| 1 | 300 | 150 | 600 | 150 | 150 | 150 | 150 | dot, chaser | walls, push, hazard, door |
| 2 | 300 | 150 | 450 | 150 | 150 | 150 | 150 | dot, hazard, chaser | walls, push, door |
| 3 | 300 | 150 | 1200 | 150 | 150 | 150 | 150 | dot, hazard, chaser | walls, push, door |
| 4 | 300 | 300 | 450 | 150 | 150 | 150 | 150 | chaser | dot, walls, push, hazard, door |

- **P-P1-1 (G1): MET** (L0 in 5 of 5). **P-P1-2 (transfer): MET** (4 of 5; seed 4 equal). **P-P1-3 (forgetting): MET** (5 of 5; walls, push and door lost in every seed). **P-P1-4:** every seed completed the ladder. **P-P1-5: MET** (5 of 5 complete).
- **Gate G1 met.** The instrument works across worlds with short and long lives; after push, every rung passed within its first chunk of 150 steps (the finest reading), so later worlds are learned much faster than the first ones.
- **The open problem is forgetting:** 3 to 5 of the 6 earlier worlds no longer pass at the end of every run. It is the measured target of the memory phases (GOV-030 Phases 3 and 4), now readable in about 5 minutes a seed.

### Result 3 (2026-11-16, `main`, revision 27/27c, `p2_20261115_tour`, seed 1): Phase 2 step 1, scored as written in Amendment 3

Ended 03:22 UTC, rc 0, 5.35 h (19,260 s), CPU, 2 streams, tiny, 6 segments a leg, portable brain, no lifelong store, no MEM-1/MEM-1b, the old worlds' replay kept in the ring.

| Leg | held-out error start -> learned | minutes |
|---|---|---|
| dot | 0.1555 -> 0.0022 | 43.5 |
| walls | 0.0134 -> 0.0025 | 45.5 |
| push | 0.0084 -> 0.0048 | 50.2 |
| hazard | 0.0060 -> 0.0021 | 45.3 |
| door | 0.0243 -> 0.0079 | 45.5 |
| chaser | 0.0039 -> 0.0025 | 45.6 |
| gift | 0.0096 -> 0.0013 | 45.3 |

- **P-P2-1a: MET.** All 7 legs finite, every leg `trained` and learning (P4 pass, 0 untrained legs).
- **P-P2-1b: NOT MET as written.** After the last leg, 5 of 6 earlier worlds end BELOW what they had learned (end / learned: dot 0.14, walls 0.24, push 0.65, hazard 0.05, door 0.30); only chaser rises (1.26 x). The latent-dynamics error agrees (end / learned 0.36 to 0.92 where measurable). Unlike Phase 1's ladder, the whole brain here kept improving on the old worlds while learning new ones. Likely reading, untested: these worlds share most of their pixels and the old worlds' frames stay in the replay ring (ring not reset, about 6 legs x 3,072 steps fits), so later legs rehearse them. One seed; descriptive.
- **P-P2-1c (descriptive):** about 45 min a leg (43.5 to 50.2) for 3,072 steps, about 4.6 M world-model frames trained a leg, on CPU.

### Result 4 (2026-11-16, `main`, revisions 27c and 27d, `p2_20261115b_truth` and `p2_20261116c_lifefix`, seed 2): Phase 2 step 3, scored as written in Amendments 4 and 5

One seed, six truth worlds at 12 segments a leg (`_truth`, 9.1 h) and hazard plus chaser again with the fixed C (`_lifefix`, 3.0 h). Every stage rc 0. The two runs' S, K and N readings are identical (same seed), so the fix changed nothing else.

| Prediction | As written | Reading |
|---|---|---|
| P-AF07-1, S one step after a death >= 0.75 | **MET** | hazard 0.971, chaser 0.968 |
| P-AF07-2, S while stuck >= 0.65 | **MET** | 0.908 (1,690 stuck steps) |
| P-AF07-3, S at caused happenings >= 0.65, each with >= 10 events | **unmeasurable (None)** | pickup 4 events; door_open 0.621, gift_appears 0.647 (both under the line anyway) |
| P-AF07-4, -C at a death >= 0.70 | **NOT MET** | hazard 0.366, chaser 0.508: the boundary defect of Amendment 5 |
| P-AF07-4b, the same after the fix | **MET** | 1.000 in both (by construction, Amendment 5) |
| Instrument, Amendment 4 form | **INVALID** in `_truth` (shuffled 0.408 to 0.643), valid in `_lifefix` (0.451 to 0.588) as staged | |

**Re-read under Amendment 6 (post hoc, changes no verdict above; `~/p2_reread_20261116` on `main`, analysis only).** The circular-shift null's mean sits in 0.485 to 0.517 (`_truth`) and 0.492 to 0.521 (`_lifefix`): the instrument shows no bias. Readings beyond their own chance band:

- **S (surprise):** deaths (lag 1), stuck, stuck_on, stuck_off, door_close, gift_appears; NOT door_open at lag 0 (0.621 inside 0.37 to 0.65).
- **K (control): it falls where SkyBot's choice stops mattering.** Below chance at deaths (hazard 0.28, chaser lag 1 0.36), while stuck (0.26) and at the stuck toggles; ABOVE chance at door_open (0.758, band 0.40 to 0.60), the one happening SkyBot's own action causes with 10 or more events. The earlier summary "K does not pick out what SkyBot causes" was wrong for door_open.
- **N (novelty):** up at deaths and at gift_appears (0.85), down while stuck (0.21): a stuck view stops being new.
- **C before the fix:** 0.08 at hazard lag 1, the jump up of Amendment 5.

**Anticipation (Amendment 5, descriptive; `tools/appraisal_anticipation.py` on the `_lifefix` dump).**

| World | Deaths | Quiet windows | Fall of C over the 10 steps before a death (AUROC) | Chance band (200 shifts) |
|---|---|---|---|---|
| hazard | 33 | 434 (gap 20) | **0.709, beyond chance** | 0.42 to 0.63 |
| hazard | 33 | 515 / 528 (gap 5 / 3) | 0.690 / 0.687, beyond chance | 0.40 to 0.64 |
| chaser | 264 | 0 at gap 20; 18 / 40 at gap 5 / 3 | 0.450 / 0.473, inside | 0.38 to 0.64 |

- **Hazard: predicted life starts to fall before a death.** Mean C over the 10 steps before is about -0.02 a step against +0.00007 on quiet steps; S is 6 to 12 nats against 4.1 quiet, and K 62 to 73 against 96. One seed, 33 deaths: a descriptive sign that the life-value head learned to see the hazard coming, not a claim.
- **Chaser: no anticipation seen,** but chaser lives are so short (264 deaths) that almost no window is 20 steps from a death; at gaps of 5 and 3 (chosen after the gap-20 read, so descriptive only) the fall is inside the band.
- The gap of 20 was the tool's default before any read; the gaps of 5 and 3 were chosen after seeing chaser's empty quiet set.

**What it means.** On one seed, S marks deaths, getting stuck and the world's own changes. K reads loss of control (deaths, stuck) as low and an opened door as high. C now scores deaths correctly and, in hazard, falls before them. None of this is behaviour: the channels are measured, not paid. P-AF07-3 needs a rerun with more gift and door events (owner's decision).


### Result 5 (2026-11-17, `main`, revisions 27e and 28b, `p2_20261116e_*`): the rest of Phase 2, scored as written in Amendment 7

Every stage rc 0 (gift 36 segments and door 12, seed 3; then validate, segment, helpless, report). Instrument valid in both forms (single shuffle 0.453 to 0.555; circular-shift mean 0.494 to 0.506).

| Prediction | As written | Reading |
|---|---|---|
| P-AF07-3, S at the caused happenings >= 0.65, each with >= 10 events | **NOT MET** | door_open 0.367 (103 events; BELOW chance, band 0.45 to 0.55), gift_appears 0.548 (114; inside), pickup 0.428 (86; below) |
| P-AF08-1, segmentation beyond chance in >= 3 of 4 event worlds (seed-2 truth dump) | **MET** | hazard (recall 0.76, precision 0.27), chaser (0.42, 0.72), door (0.16, 0.22); gift not (0.05, 0.02, 20 events) |
| P-AF09-1, helplessness: precision beyond chance and >= half the stuck spells flagged | **NOT MET** | precision 0.509 against a band of 0.12 to 0.51 (at its edge, not beyond), recall 0.037, 17.5 % of 80 spells flagged |
| P-AF09-2, flag rate elsewhere below the stuck world's (0.020) | **MET** | 0.0007 (door) to 0.0177 (chaser) |
| Gate G2 detector floor | **NOT MET** | P-AF09-1 |

- **The surprise at self-caused happenings is LOWER than usual, not higher.** SkyBot's model predicts the results of its own actions, so what it causes surprises it less, as a person cannot tickle themselves. The prediction assumed the opposite; it is recorded as failed, and the reading is a finding about the model, not a defect.
- **The helplessness detector, in this form, does not work:** it fires on few stuck steps. Its rule (control K at least 1 SD below a 256-step baseline over 16 steps) is too strict for spells of 20 steps; changing it is a new, pre-registered form, not a re-reading.
- One seed for the truth worlds; descriptive beyond the predictions.
## 10. Related records

[GOV-030](../governance/gov-030-affective-learning-implementation-plan.md), [RES-018](../research/res-018-affective-memory-and-learning.md), [ADR-012](../decisions/adr-012-affective-memory-principles.md), [ADR-013](../decisions/adr-013-teacher-help-path.md), [ARC-011](../architecture/arc-011-affective-learning-architecture.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md), [ASS-027](ass-027-learning-ladder-protocol.md), [ASS-030](ass-030-lifelong-memory-protocol.md).

### Result 6 (audit of 2026-11-26) (owner 2026-11-26: "yes, write all five into the docs"): Phase 3, AF-10 to AF-13, the `p3_*` stages, one seed

Audited read-only on 2026-11-26 and reproduced from the raw data. One seed.

| Prediction | Reading |
|---|---|
| P-AF10-1 | **met**; its "none refused" part is inferred, not read from a log |
| P-AF10-2 | **met** |
| P-AF11-1 | not met |
| P-AF11-2 | **met** |
| P-AF12-1 | **met as written** (but see the defect below) |
| P-AF13-1, -2, -3 | **met** |
| Gate G3 | not met |

- **Defect:** in `developmental_ai/affect/events.py`, `observe(boundary=died)` clears the moment buffer before the death record is written. So death records have no past: 156 of 157 in chaser.
- **Recall's success is carried by that defect.** A 1-bit "no past" flag scores 0.802, against recall's 0.797.
- Consolidation was mostly inert.
- The short-episode window rule (GOV-025) starved world-model training in the gift and chaser worlds.
- Nothing is fixed yet.

**Note (2026-11-29): the death-label defect** ([ASS-038](ass-038-reward-repair-quick-ab-protocol.md) section 4.3: gym and reference games reported a success that ends the episode as a death) does not affect this protocol's results. Every stage here ran in the minimal worlds, whose deaths come from the world itself.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-035](ass-035-lifelong-fixes-protocol.md): Protocol and predictions for the lifelong-learning fixes
- [ASS-036](ass-036-fast-learner-protocol.md): Protocol and predictions for the fast learner
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [GOV-033](../governance/gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
- [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md): PPO investigation and the policy-learning improvement register
<!-- backlinks:end -->
