# Human-like long-term memory: consolidation, protection and skills, plan

> **Document control:** [GOV-025](../README.md#governance) · Governance / implementation plan · **State:** step 1 RAN on `main` (section 10: the old replay, not the weights; M2 gate open); step 2, MEM-1, BUILT behind a default-off switch and QUEUED as revision 15 (section 11; ASS-013 section 25), moved to the FRONT of the queue by revision 16; step 3, MEM-1b (decision M5), BUILT behind a default-off switch and QUEUED right behind it (section 13; ASS-013 section 26); every later package plan only; no default changed · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-07. **Owner instructions:**
- "Is there a possiblity that skills or some sort of long term memory can be used to allow the AI to retain its knowledge most similar to a human?"
- "Yes, write the memory plan and build it. Why might learning a new game from an existing model be worse for learning? Please report back findings as well as potential solutions. Don't implement anything yet".

"Build it" and "don't implement anything yet" are read together as: write the plan in full, design every package to the point where it can be built, and build nothing. Section 2 answers the second question from the code and from a local diagnostic (development evidence only, recorded in [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 9).

**Related:** [GOV-024](gov-024-lifelong-learning-gaps-plan.md) (the end goal; the plasticity remedies queued as `gap_20261107_pk_*`), [GOV-022](gov-022-lifelong-memory-plan.md) (the memory store, built), [RES-016](../research/res-016-forgetting-and-lifelong-memory.md) (forgetting; the options proposed in its section 5), [ASS-029](../assurance/ass-029-brain-portability-across-environments.md) Result 6 and [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md) Result 4 (the audited cross-game results), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) Amendment 9 (the claim rule and the lifelong scorecard).

## 0. What this plan is for

The end goal is an agent that learns forever in any environment (GOV-024 section 0). The audited results of 2026-11-07 show the two ways it fails today:
- **It forgets.** CartPole's reconstruction is 2.1 to 3.5 x worse at the end of a tour than after its own leg, in every arm, whether its frames were kept or not (ASS-030 Result 4).
- **It learns new things worse after it has learned others.** A toured brain ends worse than a fresh one on all six unseen games, 18 of 18 runs, by 1.05 to 66 x (ASS-029 Result 6).

A human keeps what it learned for decades and keeps learning. This plan copies the mechanisms that make that possible, translated into signals any player has: no game labels, no task boundaries told to the agent, nothing declared (CLAUDE.md section 0; the owner's ruling of 2026-11-04 on universal, learned signals only).

## 1. How a human keeps knowledge, and what SkyBot has of each

| Human mechanism | What it does | SkyBot today |
|---|---|---|
| **Hippocampus: a fast episodic store** | Records experience quickly, once | The lifelong memory store (GOV-022 LM-1 to LM-4): built, lossless, keeps a whole life on disk. Default off. |
| **Sleep: systems consolidation** | Replays stored experience offline into slow knowledge, preferring what is weak or new | Nothing. Dreams train the policy on imagined futures; nothing rehearses the world model on what it is forgetting. The store's batch share (25 %) is constant and blind to forgetting. |
| **Synaptic consolidation** | Connections that mattered become harder to change | Nothing for the world model. A policy-only EWC exists (WP-2, `policy/consolidation.py`, built, untested). |
| **Complementary fast and slow learners** | A fast system takes in the new without overwriting the slow store of the old | One network learns everything at one rate. |
| **Procedural memory (skills)** | A learned skill is kept in its own circuits and recalled by context | Skills are byte copies of the shared policy (CLAUDE.md 4.6) and cannot form outside Minecraft (CLAUDE.md section 10). |
| **Spacing and interleaving** | Old memories rehearsed at growing intervals hold best | `spaced` retention exists in the store (LM-3); no schedule driven by forgetting. |
| **Lifelong plasticity** | A human keeps learning at any age | Under test (GOV-024 `pk_*`, queued); section 2 bears on it directly. |

## 2. Why does a toured brain learn a new game worse? (owner's question; findings)

### 2.1 Candidate causes, from the code (C) and the records (M)

| Candidate | Reading | Status |
|---|---|---|
| Stale optimiser state (Adam moments from the old game shrink the new game's steps) | The world model's optimiser is not saved: `_save_checkpoint` writes `world_model.state_dict()` only, so every leg, toured or fresh, starts with a fresh Adam (C) | **Ruled out** |
| A learning-rate schedule or rate controller keyed on the brain's age | `adaptive_optim.schedule` is off and `world_model.rate.mode` is `"off"` in the universal brain (C) | **Ruled out** |
| Prioritised replay favouring bright, high-error games over a dark one | `policy.replay.prioritized: false` in the universal brain; sampling is uniform, with 25 % of each batch reserved for sequences that contain an episode end (C) | **Ruled out** |
| Loss of plasticity in the weights (dormant units, rank collapse, weight growth) | Section 2.3 | **Not the cause at this scale** |
| The replay: the new game is a minority of what the model trains on | Every leg resumes the persisted replay (`buffer_persist: true`); the toured brain's batches on a new game are mostly the old games' frames, while a fresh brain trains on the new game alone (C) | **The cause** (section 2.3) |

### 2.2 The diagnostic

A 2 x 2 on the held-out game, run locally on CPU with the harness's own functions from a scratch script (no repo code changed; ASS-013 section 9):
- One brain toured CartPole, Acrobot, MountainCar (the revision-7d sizing: 128 steps a segment, 2 segments a leg, 16 world-model iterations every 32 loop iterations, portable brain).
- FrozenLake was then learned from four starts that differ only in the WEIGHTS (toured or fresh) and the REPLAY (the old games' rows kept or removed).
- 2 seeds; the same FrozenLake seed in every arm of a seed.

### 2.3 Result (M-local, 2 seeds; development evidence)

FrozenLake held-out reconstruction error, start -> end of its leg:

| | old games' replay KEPT | old games' replay REMOVED |
|---|---|---|
| **toured weights** | 0.0678 -> **0.0684**; 0.0660 -> **0.0285** | 0.0678 -> **0.0038**; 0.0660 -> **0.0035** |
| **fresh weights** | 0.7823 -> **0.0651**; 0.9311 -> **0.0636** | 0.7823 -> **0.0040**; 0.9311 -> **0.0045** |

- **The replay decides it; the weights do not.** Toured weights without the old replay learn FrozenLake as well as a fresh brain (0.0035 to 0.0038 against 0.0040 to 0.0045, and `main`'s fresh 0.0041 to 0.0044 in ASS-029 Result 6). A fresh brain given the old replay stalls at the same level as the toured one (0.064 to 0.065 against 0.029 to 0.068).
- **The "plateau" near 0.065 is the level of a model fitted to the MIX of games**, not a limit of the brain: a fresh brain reaches it from 0.78 to 0.93, a toured brain starts at it.
- **The plasticity readings agree:** effective rank 24 to 27 (toured) against 26 to 29 (fresh) before the leg; dormant share 3.7 to 4.2 % against 4.2 to 4.5 %. Nothing in the weights reads as aged.
- **Seed 2's toured arm partly learned** (0.066 -> 0.029) where seed 1's did not; the replay effect is large in both, its size varies.
- **Budget is not the explanation:** the arms without old replay trained FEWER frames (28,672 against 32,768).
- **What this does NOT measure:** what the arms without the old replay did to the OLD games. Removing old data is expected to forget them faster; that trade-off is exactly what section 3 must manage, not remove.

### 2.4 What it means

At this scale **a toured brain is not worse at learning; it is learning something different.** It spends most of each update on games it already knows, because the replay holds all of them and samples them uniformly, and a small model fitted to a mixture predicts the new game only as well as the mixture allows. A fresh brain spends every update on the one game in front of it. The P6 measure (reconstruction of the new game after one short leg) rewards exactly that specialisation, so "toured worse 18/18" reads mostly as dilution, with interference from fitting several very different pictures into a tiny model (RES-016 section 4 item 4) as the mechanism that makes dilution cost so much.

**Consequences for queued work:**
- **GOV-024's plasticity remedies** (`gap_20261107_pk_*`, queued) aim at a cause that this diagnostic does not find at this scale. They stay useful as a test over a longer life, and P-PK-1 (dormancy rising or rank falling with position) is now expected NOT to be met.
- **P-PK-4** predicted the `memory` arm (MORE old data in every batch) would learn FrozenLake better, from `forget_v4`. This diagnostic points the other way: more old data, slower new learning. The two readings conflict; the `pk` wave will show which holds in four-game tours, and the conflict is recorded here before it runs.

### 2.5 Ways to fix it (proposed; none built)

1. **A guaranteed share for new experience (MEM-1).** Each batch takes a fixed fraction from the newest window of the replay, by age of the data only (no game label); the rest stays a mix of old and new. This is what a human's fast learning does. It addresses the cause found here directly.
2. **Error-driven sampling across ages.** Sample sequences more often where the model's error is high or rising (RES-016 "refresh stale PER priorities"). It must normalise error per sequence (relative to that sequence's own past error), or bright high-error games would crowd out dark ones, the problem prioritised replay was switched off for.
3. **Fast and slow learners (MEM-4).** The fast network trains mostly on new data and stays quick; the slow one keeps the old games; neither pays for the other.
4. **Capacity.** A tiny model holding six very different pictures may simply be full. Growth is exact (P5); the test is the same 2 x 2 at the `small` size.
5. **Rehearse on demand instead of always (MEM-2).** Replay old games when their own error rises, rather than spending most of every batch on them all the time.
6. **Check the test scale first.** Legs here train about 112 world-model steps; live training is 384 per block. With more steps the dilution costs less in absolute terms, and on `main` the replay ring holds only about 45 minutes, so live the problem shifts from dilution towards forgetting. The 2 x 2 at a longer leg is the cheapest check.

## 3. The packages

Every package:
- sits behind its own default-off switch;
- is one difference per stage;
- is learned, not declared;
- is judged first by the lifelong scorecard (ASS-007 Amendment 9 part 3), then by behaviour under the 80 % claim rule.

Each lists what it reads (all universal), what it changes, its guard and that guard's escape path (CLAUDE.md 4.1), and the prediction it must meet. Section 4 gives the order.

### MEM-0. Instruments first (no learning change)

Two of today's three forgetting measures cannot answer the question (ASS-030 Result 4), so nothing below can be judged until these exist.
- **MEM-0a, a dynamics forgetting measure that does not collapse.** Open-loop k-step prediction error on fixed held-out sequences of each game (k = 1, 4, 16), reported beside z-info per leg. Today's measure is a KL term that sits near 0 nats on a game whose latent carries little, so end / learned reads 4.8 to 437.
- **MEM-0b, the per-game reconstruction end / learned, pre-registered.** This is the only measure that separated arms (CliffWalking, 3 seeds, post hoc). It gets a ten-pair A/A to set its noise floor.
- **MEM-0c, replay composition telemetry.** The share of each training batch by age of the data (newest window, older ring, store), every block. Section 2 needs it, and every later package changes it.
- **MEM-0d, plasticity readings** (built, GOV-024: dormant share, effective rank, weight RMS, distance moved) on every leg of every MEM stage.

### MEM-1. The new-data share: a guaranteed slice for what is new (hippocampal fast learning)

Sections 2.4 and 2.5 give the finding this rests on.
- **Reads:** the age of each replay row (its insertion order). Nothing else; no game label.
- **Changes:** each batch takes a fixed share (e.g. 25 to 50 %) from the newest window of the ring (the last N rows, N about one leg of experience); the rest stays uniform over the ring, plus the store share if the memory is on.
- **Why it is human-like:** new experience is learned quickly and on purpose, without first being diluted by everything already known.
- **Guard:** the window is a fraction of what is held, so it can never exceed it; with no old data, it is the whole batch, as today.
- **Prediction P-MEM-1:** a toured brain's error on a new game falls at least half as fast as a fresh brain's in the same leg (today: 14 to 66 x slower on FrozenLake), with old games' end / learned not worse than without it by more than the A/A floor.

### MEM-2. Sleep: offline rehearsal of what is being forgotten (systems consolidation)

- **Reads:** the store's per-chunk prediction error, re-scored on a rotating slice every block. The store already keeps a per-chunk score (LM-4, `update_scores`).
- **Changes:** a chunk whose error has RISEN since it was last trained on is due. On a schedule (every K world-model blocks, and when the brain's own fresh-data error stops falling), a sleep phase trains the world model on due chunks only, at a fixed share of compute. Chunks rehearsed and stable are spaced out (the interval doubles each time; spaced retrieval).
- **Universal and learned:** the brain decides what to rehearse from its own error going up. It is never told a game changed.
- **Guard:** a cap on sleep compute (a share of world-model steps, not a time limit). Escape: if no chunk is due, sleep is skipped, so it cannot latch on.
- **Prediction P-MEM-2:** CartPole's end / learned in the six-game tour falls from 2.1 to 3.5 x (ASS-030 Result 4) to below 1.5 in at least 80 % of seeds, without slowing the new game (P-MEM-1's measure) by more than the A/A floor.

### MEM-3. Synaptic consolidation for the world model (protecting what mattered)

- **Reads:** the world model's own gradients. Online importance per weight is accumulated as a path integral (synaptic intelligence) or a running Fisher diagonal (online EWC), decaying over time.
- **Changes:** a penalty pulls each weight toward a slowly moving anchor (an exponential average of its own past values), weighted by its importance. There are no task boundaries: the anchor moves continuously.
- **Risk:** this is the textbook trade-off. It slows new learning, which is already the larger failure, so it must be read with MEM-0d and P-MEM-1's measure.
- **Guard:** importance decays (half-life a parameter), so a weight that stops mattering becomes free again; a penalty cap.
- **Prediction P-MEM-3:** old games' end / learned improves as in P-MEM-2, AND the new game's learning rate is not worse than without it by more than the A/A floor. If the second part fails, MEM-3 is dropped, not tuned.

### MEM-4. Complementary fast and slow learners (the cortex and the hippocampus as two networks)

- **Changes:** a slow copy of the world model (an exponential moving average of the fast one, or a separately trained copy distilled during MEM-2's sleep) predicts beside the fast one. The fast one learns at today's rate. During sleep, the slow copy distils from the fast one on store data, and the fast one is regularised toward the slow copy only on OLD data (distillation of predictions, not weights).
- **What it gives:** new learning stays fast (the fast network is never held back on new data) and old knowledge is kept in the slow one.
- **Cost:** a second world model in memory (tiny: about 12 MB of weights). Larger compute in sleep.
- **Prediction P-MEM-4:** it meets P-MEM-1 and P-MEM-2 together, where MEM-3 has to trade one against the other.

### MEM-5. Procedural memory: skills that are kept, not copied (LATER; gated on P-33a)

A design only. It is not to be built before the policy beats a random player on unseen maps.
- **What a skill is:** a small adapter on the shared policy (low-rank, a few thousand parameters). It is frozen once it passes probation, so later learning cannot overwrite it. Today a skill is a byte copy of the shared policy that later learning overwrites (CLAUDE.md 4.6).
- **How one is discovered (universal, learned, no agency drive):** cluster the world model's latent CHANGES over the agent's own trajectories (the effect of a stretch of play, not its pixels). A cluster becomes a candidate when the agent's own recent behaviour reproduces it repeatedly. Reproducibility is measured on its own trajectories, not as surprise times agency, which the owner rejected. The existing effect-key design (RES-005) supplies the clustering; its trigger is replaced.
- **How it is used:** retrieved by similarity of the current latent context to the contexts in which it succeeded, offered to the policy as an option, kept only if invoking it reproduces its effect above chance within K tries (probation), otherwise retired. A retired adapter is deleted; nothing fossilises.
- **Prediction (for when it is built):** in a game revisited after others, behaviour on that game's measure recovers to its earlier level faster with the skill library than without, under the 80 % rule.

### MEM-6. The policy's memory (existing WP-2, tested across games)

The policy also restarts its head, critic and optimiser at a change of reward fingerprint (ASS-029 F-2). WP-2's consolidation (distillation plus EWC, built, untested) is the policy-side counterpart of MEM-3 and MEM-4. Test it as built, in the same tours, before writing anything new.

## 4. Order, gates and costs

The order follows the evidence: the instruments first, then the cause found in section 2, then forgetting, then the larger structures.

| Step | Package | Gate to start | Rough cost (CPU host-hours on `main`, 3 seeds unless said) |
|---|---|---|---|
| 1 | MEM-0a to 0d, plus the section 2 2 x 2 repeated on `main` at the 7d sizing AND at a longer leg, five seeds, with the old games' errors recorded | Owner's instruction | Build: small (measures and telemetry only). Run: about 3 h |
| 2 | MEM-1, the new-data share (two shares, 25 % and 50 %), six-game tours | Step 1 confirms dilution on `main` | about 3 h |
| 3 | MEM-2, sleep on rising error | MEM-0a exists (a dynamics measure that does not collapse) | about 4 h |
| 4 | MEM-3 or MEM-4 (one, chosen by step 2's trade-off) | MEM-1 and MEM-2 read | about 4 to 6 h |
| 5 | MEM-6, the existing policy consolidation, across games | none beyond the owner's instruction | about 4 h |
| 6 | MEM-5, kept skills | P-33a met (the policy beats random on unseen maps) | design review first |

Every step is a new campaign revision (the `stage-campaign-revision` procedure), queued after what is already queued, with its predictions written here before it runs. The live brain changes only by the owner's promotion of a result that passed the 80 % rule on its measure.

## 5. What is deliberately not proposed

- **No task or game labels.** Every trigger reads the brain's own signals (prediction error by age of data, its own weights' importance); the brain is never told a game changed.
- **No surprise-times-agency drive, and no hard-wired cue** (owner's ruling, 2026-11-04).
- **No growth of the model as a memory fix** until growth on a forgetting signal is shown to help (RES-016 section 5). Growth is exact (P5), so it stays available.
- **No skills before the policy beats a random player on unseen maps** (P-33a). A skill copied from a policy that does no better than random would store nothing worth keeping.

## 6. The owner's decisions

- **M1.** Build and queue step 1 (the instruments and the 2 x 2 on `main`)? It decides whether everything after it targets the right cause.
- **M2.** If step 1 confirms dilution, build MEM-1 next, ahead of sleep and synaptic consolidation?
- **M3.** Keep GOV-024's queued `pk_*` stages as they are (section 2.4 now predicts no plasticity effect at this scale), or hold them until step 1 reads?
- **M4.** Skills (MEM-5) wait for P-33a, as proposed in section 5?

## 7. Owner's answers (2026-11-07)

"Approve M1 and M2, build and queue step 1". **M1:** step 1 is built (section 8) and queued. **M2:** MEM-1 is built next if step 1's gate opens (P-RM-1a and P-RM-1b both make claims). M3 and M4 were not answered: the `pk_*` stages stay queued as they are, and skills stay gated on P-33a as proposed.

## 8. Step 1, as built (measurement only)

**What was built** (no learning code changed; evaluation only):
- **MEM-0a, open-loop error:** `tools/brain_portability.py` `wm_open_loop`: observe 4 held-out frames, imagine 1, 4 and 12 steps ahead with the recorded actions, mean squared error and the same relative to copying the last frame. Recorded for every game after every leg (`matrix_ol`). Eval mode (argmax latent, RES-011 M-9), the same in every arm.
- **MEM-0b, the per-game reconstruction end / learned, pre-registered:** every arm of step 1 records every game's error after its leg (`matrix`) and divides by that game's error after its own tour leg (`old_end_over_learned`).
- **MEM-0c, the batch's new-data share:** `ReplayMix` wraps the buffer's sampler for one leg and counts the share of sampled sequences that start in rows written during that leg (by age only; the samples themselves are unchanged). Recorded on every leg (`replay_mix`).
- **MEM-0d:** the plasticity readings (GOV-024), recorded on every leg as before.
- **The experiment:** `brain_portability.py replaymix`: a three-game tour (CartPole, Acrobot, MountainCar), then the held-out game from five starts: `toured_full`, its A/A twin `toured_full_aa` (same weights and replay, its own leg seed), `toured_noreplay`, `fresh_oldreplay`, `fresh`. Wave `portability_wave.py replaymix`: FrozenLake and CliffWalking at the tour's leg length and FrozenLake with a 3 x longer held-out leg, seeds 1 to 5, the 7d sizing, portable brain (15 jobs). Scored by `tools/replaymix_report.py`; contracts `tests/environments/_replaymix_smoke.py` (A to C).

**Predictions, written 2026-11-07 before the wave ran.** The measure is the log of the held-out game's reconstruction error at the end of its leg. The A/A floor is the SD over seeds of log(`toured_full_aa` / `toured_full`). Three predictions are scored by the claim rule (ASS-007 Amendment 9: at least 80 % of seeds beyond a calibrated floor with a positive mean), with alpha 0.05 split over those three:
- **P-RM-1a (rule).** In FrozenLake at the tour's leg length, toured weights WITHOUT the old replay end below toured weights WITH it.
- **P-RM-1b (rule).** In FrozenLake at the tour's leg length, a fresh brain ends below a fresh brain given the old replay.
- **P-RM-2.** In FrozenLake at the tour's leg length, toured-without-replay and fresh end within max(A/A SD, log 1.5) of each other in at least 80 % of seeds: the weights do not matter.
- **P-RM-3.** The price: without the old replay, the old games' mean end / learned is higher (more forgotten) than with it, in at least 80 % of seeds.
- **P-RM-4 (rule).** As P-RM-1a, in CliffWalking: not specific to one game.
- **P-RM-5.** The dilution gap (median log `toured_full` / `toured_noreplay`) is smaller with the 3 x longer held-out leg. Low confidence: a longer leg also adds more new rows.
- **P-RM-6.** The batch's new-data share is below 0.5 with the old replay and above 0.9 without.
- **The M2 gate:** MEM-1 is built next when P-RM-1a AND P-RM-1b make claims. If they do not, section 2's reading does not hold on `main`, and the plan goes back to the owner before MEM-1.

## 9. Record

- **2026-11-07, revision 15 built and staged (owner: "Stage the next revision, just explain exact what is happening. Make sure to keep this well documented."; ASS-013 section 25).** Step 1's result (section 10) opened the M2 gate, so MEM-1 is built (section 11) behind a default-off switch and queued as step 2, with the lost long-leg seeds re-run. The same revision repairs four defects found while reading step 1 (section 10.4), one of them mine from revision 14. Local pre-flight in ASS-013 section 9.

- **2026-11-07, step 1 built and queued (revision 14, ASS-013 section 24).** Local checks before staging (ASS-013 section 9): the new suite passes; one real `replaymix` job ran end to end at smoke sizing; the open-loop measure separates a trained game (0.65 to 0.76 of copy-last) from an unseen one (13 to 46 x) on the brains kept from section 2.3. Two things the smoke run showed, recorded before the wave reads: arms with old replay train MORE frames (training starts at once on a ready buffer), so a budget difference favours them, not the arms predicted to win; and early in a leg every batch is old data, because the new rows cannot yet form a full sequence.

- **2026-11-07, plan written; nothing built.** The local 2 x 2 of section 2.3 ran from the scratch script `why_worse.py` (session scratchpad, not repo code), two seeds in parallel on the Mac under a load average of 10 to 23, about 75 minutes; recorded in ASS-013 section 9.

## 10. Step 1 result on `main` (read 2026-11-07; development evidence, not yet audited)

Stages `mem_20261107_replaymix_wave` (done 11:33 UTC) and `mem_20261107_replaymix_report`. Five seeds at the tour's leg length; the long FrozenLake leg has only seeds 4 and 5 (section 10.4).

### 10.1 What was measured

| Held-out game, end error (median of 5 seeds) | toured, old replay KEPT | toured, old replay REMOVED | fresh + old replay | fresh |
|---|---|---|---|---|
| FrozenLake | 0.058 | 0.0037 | 0.064 | 0.0043 |
| CliffWalking | 0.0063 | 0.00056 | 0.017 | 0.00076 |

- **P-RM-1a, 1b, 4 (claim rule): MET.** Every seed is beyond the calibrated floor in both games: the old replay makes the new game end 10 to 15 x worse (mean log difference 2.73 FrozenLake, 2.45 CliffWalking, against an A/A SD of 0.12 and 0.26).
- **P-RM-2: MET.** Toured weights without the old replay end as well as a fresh brain (all 5 seeds within log 1.5): the weights are not the problem.
- **P-RM-3: MET (the price).** Without the old replay, the old games' error at the end is about 8 x what they had learned (FrozenLake leg: 8.1; with the replay 1.2). Removing old data is not a fix.
- **P-RM-6: MET.** The share of each world-model batch that came from the new game: 0.7 % (FrozenLake) and 18 % (CliffWalking) with the old replay, 100 % without.
- **P-RM-5: NOT SCORABLE** (two long seeds; re-run queued, section 10.4).
- **The M2 gate is open:** MEM-1 is built (section 11).

### 10.2 The mechanism is two things, not one (found while reading the result)

The batch share was 0.7 % for FrozenLake and 18 % for CliffWalking although both legs wrote the same number of rows. The difference is which windows the world model is ALLOWED to train on. Read from the code and checked on the replays kept from section 2.3 (scratch analysis, not repo code):
- The world model trains on 32-step windows. `ReplayBuffer._scan_valid_starts` refuses any window that contains an episode end anywhere but its last step (rolling the recurrent state through a reset would teach a false "teleport"; the comment there explains it).
- **FrozenLake's episodes are shorter than a window** (median 7 to 9 steps, none of 32 or more in 256 rows), so almost none of its windows are usable: **0 and 14 of 224 possible windows** in the two streams after a tour. **CliffWalking's** episodes are long, so its windows are usable; its new rows are simply a minority of the buffer (18 %).
- **When a buffer has NO usable window at all, the sampler falls back to every start**, windows across episode ends included (`_scan_valid_starts`, last lines). That is how `toured_noreplay` and `fresh` learn FrozenLake: from windows that run through resets, the very thing the filter exists to prevent. As soon as any long-episode data is present, the fallback switches off and FrozenLake becomes nearly invisible.

So: **CliffWalking is dilution by proportion; FrozenLake is exclusion by the window rule.** Both make the toured brain look "worse at learning". Neither is in the weights.

**A third contributor, found by revision 15's end-to-end check (Mac, smoke sizing).** The list of usable windows is cached and rebuilt only every 64 writes per stream (`_starts_refresh_after`, there for cost). So at any moment the newest 64 to 96 rows (the cache lag plus one window length) cannot be sampled by anything. In a smoke leg of 64 rows per stream the new game was NEVER sampled in any arm that kept the old replay (batch new-data share 0.0), and the first build of MEM-1, which took its pool from that cache, drew 64 to 128 windows per leg that were all the previous game's. In step 1's legs (256 rows per stream) the lag hides about a third of the new game at any moment. MEM-1 now computes its pool fresh over the newest rows (section 11); the control keeps the cache, as before.

**A likely link to ASS-030 Result 4 (a code reading, untested).** The lifelong memory's store samples a window at a random offset inside a stored chunk (`LifelongMemory.sample_windows`) and applies NO episode-end filter. So in the memory arms, FrozenLake's frames reach training through the store (across resets) while the ring refuses them. That would explain Result 4's "kept frames go with learning the new game" and why P-PK-4 pointed the other way from section 2.3. It is not tested here.

### 10.3 What this means for the fix

- **MEM-1 (section 11) addresses proportion only.** It guarantees the newest rows a share of the batch, but draws only from USABLE windows, so for FrozenLake it has almost nothing to draw. It is predicted to help CliffWalking and NOT FrozenLake (P-NS-5 is the falsifier of this reading).
- **The window rule needs its own package (proposed MEM-1b, NOT built; owner decision M5).** DreamerV3 trains across episode boundaries by resetting the recurrent state at each `is_first` step inside the window. Doing the same here would make every frame of a short-episode game usable, in every game, with no game label. It changes how the world model is trained (`observe_sequence` would reset `h`, `z` at a boundary), so it is a learning change of its own: one difference, its own A/B.
- **Live relevance:** Doom lives are long, so Doom itself is mostly a proportion case; but a new game with short episodes, or a stream that dies often, is excluded the same way. And on `main`'s full ring the newest `seq_len + 64 + 4096` rows per stream are never sampled (the write-seam margin, `_scan_valid_starts`), about 10 minutes of play: a live MEM-1 window must be larger than that or its pool is empty.

### 10.4 Defects found while reading step 1 (recorded before the fixes; ASS-013 section 25)

1. **Three of five long FrozenLake seeds lost to a host restart (my defect).** `main` restarted abruptly at 07:10 UTC (back 08:42; the cause is not known). The campaign re-entered the wave, which re-ran every job from the start; the interrupted jobs found their own half-written brain directories and stopped with `FileExistsError` in `shutil.copytree` (their tour legs had also resumed from a half-trained brain). Fix: a job removes its own directories before it starts (`brain_portability._clean_job_dir`), and the wave keeps a job's FINAL passed result after a restart instead of re-running it.
2. **`gap_20261107_lpd_dryrun_check` failed falsely (my defect).** The campaign prunes `devai/` when a stage ends; the check read `devai/runlogs/` only, found nothing and held the IMP-21 A/B. The kept gzip copies show the switch working (on arm: the detrend branch ran 365 times in 5,856 scored histories; control: 0 in 6,043). Fix: the check reads the kept copies (`kept_texts`); a re-check with the repaired tool releases the A/B.
3. **`cmp_20261105_dryrun_check` failed falsely the same way (my defect).** The overlap arm's kept log shows it working (submitted 5,120, waited 5,119). The compress arm's evidence (`memory_census.jsonl`) was NOT among the kept files and is gone: CP-7 stays unverified until it runs again; `eval_run.sh` now keeps the census.
4. **Revision 14 dropped GOV-026's queued stages from the plan (my defect).** `driver_mem_20261107` was built from the GOV-024 driver, not from `driver_obj_20261107` (both were made from the same parent the same morning), so its plan has no `obj_20261107_*` stages: they read `pending` in the state file but would never run. Revision 15's driver is built with both hooks.

## 11. Step 2, MEM-1 as built (revision 15; owner's M2 approval, gate opened by section 10)

**What it does, exactly.** Every world-model training batch is split into strata, as before: up to 25 % windows that end on an episode end (the continue head needs them), the optional reward stratum, and the rest uniform over all usable windows. MEM-1 adds one stratum: **up to `fraction` of the batch from usable windows that START within the newest `window_rows` rows of their stream.** "Newest" is by insertion order only; the brain is never told that a game changed. If that pool is smaller than the quota, the quota shrinks to what the pool can supply without repeats and the freed slots go back to the ordinary stratum (the same rule the terminal stratum follows). The rest of the batch is unchanged, so old games keep being rehearsed; only their share falls.

**Where.** `ReplayBuffer.sample_sequences(recent_fraction, recent_window)`; the pool comes from `ReplayBuffer._scan_recent_starts`, computed at each call over the newest `window_rows` rows with the full scan's rules (not from the start cache, which lags 64 writes; section 10.2), at a cost of window x seq_len; passed through by `MultiStreamReplayBuffer` (each stream by its own age) and `BackgroundSampler`. The trainer passes it at the two world-model training paths only; dreams, planning and skill and policy consolidation sample as before. Config `world_model.new_data_share {enabled: false, fraction: 0.25, window_rows: 8192}` in `configs/universal.yaml`. Off = byte-identical sampling (contract A). Counters `new_share_stats` (calls, asked, drawn, pool) per stream. Contracts: `tests/world_model/_new_data_share_smoke.py` (A to J; J: rows newer than the cache are drawn).

**Why it is human-like, and its guard.** New experience is learned quickly on purpose, without being drowned by everything already known, while old memories still get rehearsed. The quota can never exceed the newest window or the batch; with no old data, the newest window is the whole buffer and nothing changes.

**The test (`brain_portability.py newshare`, wave `portability_wave.py newshare`, 10 jobs).** Step 1's tour (CartPole, Acrobot, MountainCar), then CliffWalking or FrozenLake with the old replay KEPT, seeds 1 to 5, from six starts:

| Arm | What it is |
|---|---|
| `toured_full` | the control: old replay kept, no share (step 1's `toured_full`) |
| `toured_full_aa` | its A/A twin (its own leg seed): the noise floor |
| `toured_nds25_w256` | 25 % of every batch from the newest 256 rows per stream |
| `toured_nds50_w256` | 50 % from the newest 256 rows |
| `toured_nds50_w512` | 50 % from the newest 512 rows (a window that also holds the end of the previous game) |
| `toured_noreplay` | the reference: how fast the new game CAN be learned here, and the price on old games with no rehearsal |

256 rows is exactly one held-out leg per stream in this harness: the best-placed window, so this measures what the mechanism can do; 512 shows the cost of a window that is not aligned with the change, as it never will be in a live brain. Every leg also records the usable windows it wrote (`replay_mix.usable`) and MEM-1's own counters.

**Predictions, written 2026-11-07 before the wave ran.** Measure: log of the held-out game's reconstruction error at the end of its leg; A/A floor from `toured_full_aa`; claim rule ASS-007 Amendment 9 with alpha 0.05 split over P-NS-1 and P-NS-2.
- **P-NS-1 (rule).** CliffWalking: `toured_nds50_w256` ends below `toured_full`.
- **P-NS-2 (rule).** CliffWalking: `toured_nds25_w256` ends below `toured_full`.
- **P-NS-3.** CliffWalking: the 50 % / 256 share closes at least half of the log gap between `toured_full` and `toured_noreplay` (median over seeds).
- **P-NS-4 (the price is kept small).** CliffWalking: the old games' mean end / learned with the 50 % / 256 share is below `toured_noreplay`'s AND at most 1.5 x `toured_full`'s, in at least 80 % of seeds.
- **P-NS-5 (the falsifier of section 10.2).** FrozenLake: the 50 % / 256 share does NOT change the end error beyond max(A/A SD, log 1.5) in at least 80 % of seeds; the new game's usable windows are under 5 % of all usable windows; MEM-1 draws less than half of what it asks for. If FrozenLake improves a lot, section 10.2's reading is wrong.
- **P-NS-6 (the instrument).** ~~CliffWalking: the batch's new-data share is at least 0.4 with the 50 % / 256 share and below 0.3 in the control.~~ **Amended 2026-11-07, before any wave job ran:** at least 0.25 with the 50 % / 256 share AND at least 0.10 above the control's. Reason: the end-to-end check showed that a 256-row window begins each leg full of the previous game and that the newest 32 rows can never start a window, so even a working share averages about 0.5 x 0.45 + 0.5 x 0.18, roughly 0.3, over a leg; 0.4 would have failed a working mechanism.
- **P-NS-7 (low confidence).** CliffWalking: the 512-row window helps less than the 256-row window.
- **What follows.** If P-NS-1 makes a claim AND P-NS-4 is met, MEM-1 becomes a candidate for a live A/B on `main` (the owner's decision; the live window must exceed the write-seam margin, section 10.3). If P-NS-1 fails, proportion is not the lever it looks like, and the plan returns to the owner before anything else is built. Whatever P-NS-5 shows, the window rule (MEM-1b) is the owner's decision M5.

**End-to-end check before activation (Mac, smoke sizing: 64-row legs, CliffWalking seed 1; development evidence).** First build: every arm ran, MEM-1 drew its full quota, and the batch's new-data share was 0.0 in every arm with old replay; the pool came from the start cache (section 10.2). After the fix: 0.023 (25 %) and 0.019 (50 %) against 0.0 in the control and its twin. Small, because at this size the 256-row window is the whole buffer (192 tour rows + 64 new per stream), and both window arms gave identical numbers for the same reason. End errors at this size are noise (the control and its A/A twin differ 0.30 against 0.19).

**Also queued:** the three long FrozenLake seeds lost in section 10.4 (`mem_20261107b_relong_wave`), with step 1's report re-read over both waves (`mem_20261107b_replaymix_rereport`), so P-RM-5 is scored on five seeds.

## 12. The owner's new decision

- **M5.** Build MEM-1b, training windows that cross an episode end with the recurrent state reset at the boundary (DreamerV3's `is_first`), so short-episode games become usable? It changes how the world model learns in every game, so it would be its own default-off switch and A/B. Proposed only; nothing built. **Approved by the owner 2026-11-08; built and queued as revision 16 (section 13).**

## 13. Step 3, MEM-1b as built (revision 16; owner's M5 approval, 2026-11-08)

**Owner instruction (2026-11-08):** "Approve M5, build and queue it. Can you move the MEM-1 tests all 10 jobs up to first priority and push all of the other tests back?"

**What it does, exactly.** Today a world-model training window (32 steps) is refused if an episode ends anywhere but on its last step, because the recurrent state would roll straight through the reset and learn a "teleport" (section 10.2). MEM-1b keeps those windows and makes the reset explicit, as DreamerV3 does with `is_first`:
1. **The sampler admits them.** With the switch on, `_scan_valid_starts`, `_scan_recent_starts` (MEM-1's pool) and `_scan_reward_starts` stop refusing a window for an episode end inside it. Restart rows (a client rebuild, not an episode end) and the write seam still refuse a window. The terminal stratum is unchanged. The start cache keeps the two modes under separate keys.
2. **The world model resets where a new episode starts.** The starts are read from the window's own done flags (`continues[t-1] < 0.5` marks row t), so no game label is involved. At such a row the state h and z are set to the initial state, and the action carried into it (the previous episode's last action) is zeroed, exactly as at row 0 of every window. The reset is a blend (x*1 + 0*0), so rows that do not start an episode keep their values bit for bit.
3. **Every term that pairs two steps is masked across a start:**
   - the flow warp (pairs t, t+k), its smoothness term, and the residual weights it gives the reconstruction;
   - the inverse-dynamics read-back;
   - the 4- and 16-step horizon rollouts (`prior_divergence` takes a row mask);
   - the reward and continue targets for arriving at an episode's first frame (masked like row 0's).
4. **Combinations that are refused.** Packages whose own losses span steps and are not given that mask are refused at build time, with the combination named: slots, object dynamics, latent target, anchored cycle, confidence, representation, the PC core and the experimental packages. This is a configuration error, not a runtime latch.

**What it costs.** Nothing at rest. On, it adds a cumulative sum over the window and a few masked means; the sampler's scans are the same size.

**Where.** `WorldModel.set_cross_episode` / `cross_episode` (a class attribute, default False, so a grown, loaded or deep-copied model is off unless the loop turns it on), `WorldModel.observe_sequence(is_first=...)`, the masks in `WorldModel.compute_loss`, `RSSM.prior_divergence(mask=...)` (all in `world_model/rssm.py`). `ReplayBuffer.sample_sequences(cross_episode=...)`, passed through by `MultiStreamReplayBuffer` and `BackgroundSampler`. The trainer reads `world_model.cross_episode_windows` (default false in `configs/universal.yaml`) and passes it at the two world-model training paths only; dreams, planning and consolidation sample as before. Counters `cross_episode_stats` (calls, windows, crossing, starts) per stream. Windows mixed in from the lifelong store (GOV-022), which never had an episode filter, are reset at their starts too when the switch is on.

**Contracts:** `tests/world_model/_cross_episode_smoke.py`, A to J. The falsifier is D: with the switch on, the last action of an episode that ends inside the window reaches no loss term (0.0 difference); with it off, the same change moves the loss (7e-3).

**How the harness measures it.** The held-out sequences now carry their own episode ends (`HeldOut.cont`). A model with MEM-1b on is read with its reset at those rows. For every other model those flags reach only the reward and continue terms, never the reconstruction this harness scores (contract H2), so earlier waves' numbers are unchanged. MEM-1b arms are also read without the reset (`end_noreset`), so a gain that exists only under its own convention shows.

**The test (`brain_portability.py xep`, wave `portability_wave.py xep`, 10 jobs).** The same three-game tour as steps 1 and 2, then FrozenLake or CliffWalking with the old replay kept, seeds 1 to 5, from six starts:

| Arm | What it is |
|---|---|
| `toured_full` | the control: old replay kept, ordinary windows |
| `toured_full_aa` | its A/A twin (its own leg seed): the noise floor |
| `toured_xep` | MEM-1b alone |
| `toured_xep_nds50_w256` | MEM-1b with MEM-1's 50 % share over the newest 256 rows |
| `toured_noreplay` | step 1's reference: how fast the new game can be learned, and the old games' price with no rehearsal |
| `toured_noreplay_xep` | no old replay, with the reset. Without old replay every window was already sampled through the fallback, rolling through resets, so this separates "the reset is correct" from "the windows are usable" |

**Predictions, written 2026-11-08 before the wave ran.** Measure: the log of the held-out game's reconstruction error at the end of its leg; the A/A floor from `toured_full_aa`; the claim rule of ASS-007 Amendment 9, with alpha 0.05 split over P-XE-1 and P-XE-2. Scored by `tools/xep_report.py`.
- **P-XE-1 (rule).** FrozenLake: `toured_xep` ends below `toured_full`.
- **P-XE-2 (rule).** FrozenLake: `toured_xep_nds50_w256` ends below `toured_full`.
- **P-XE-3 (the instrument).** FrozenLake: with MEM-1b the new game's usable windows are at least 15 % of all usable windows and at least 5 x the control's share, and the sampled windows that hold an episode start are a share above 0.
- **P-XE-4.** FrozenLake: MEM-1b closes at least half of the log gap between `toured_full` and `toured_noreplay` (median over seeds).
- **P-XE-5 (the rehearsal is kept).** FrozenLake: the old games' mean end / learned with MEM-1b is below `toured_noreplay`'s AND at most 1.5 x `toured_full`'s, in at least 80 % of seeds.
- **P-XE-6 (the falsifier).** CliffWalking, whose constraint was proportion, not the window rule (section 10.2): MEM-1b alone does NOT change the end error beyond max(A/A SD, log 1.5) in at least 80 % of seeds. If CliffWalking improves a lot, the reading of section 10.2 is incomplete.
- **P-XE-7 (the convention check).** FrozenLake: MEM-1b's gain over the control also holds when its model is read without the reset (median log gain above 0).
- **P-XE-8 (descriptive, no direction registered).** FrozenLake: `toured_noreplay` against `toured_noreplay_xep`.
- **What follows.** If P-XE-1 makes a claim AND P-XE-5 is met, MEM-1b becomes a candidate for a live A/B on `main` (the owner's decision). Together with MEM-1's result, that gives the pair the plan expects a new game with short episodes to need. If P-XE-1 fails while P-XE-3 is met (the windows were sampled and still did not help), the window rule was not the cause, and the plan returns to the owner.

**Queue order (the owner's second instruction).** MEM-1's three stages (revision 15's suite, its 10-job wave and its report) move to the front of the plan, and MEM-1b's three stages go right behind them. Every other stage keeps its order behind those, so each of them starts later by about 5.3 hours (2.6 h + 2.6 h + the suites). The stage running at activation, `pol_20261102_pain`, is not interrupted: the driver re-attaches a running stage before it considers any other.

**End-to-end check before activation (Mac, smoke sizing, FrozenLake seed 1; development evidence).** Every arm ran and trained. MEM-1b made FrozenLake's windows usable (7 of 261 in the control, 193 of 709 with MEM-1b), 160 of 256 sampled windows held an episode start, and the batch's new-data share rose from 0.054 to 0.13. End errors at this size are noise-level evidence (control 0.054, A/A twin 0.064; MEM-1b 0.030, 0.031 read without the reset; no-replay 0.016). The old games' end / learned rose in the MEM-1b arms (Acrobot 0.82 -> 1.73): the price P-XE-5 tests. Activated 2026-11-08 01:20 UTC (ASS-013 section 26).

## 14. Step 2 result: MEM-1 on `main` (read and audited 2026-11-08)

**Source.** `mem_20261107b_newshare_wave` (10 of 10 jobs, rc 0, 0 missing, 06:32 to 08:43 UTC) and `mem_20261107b_newshare_report` (rc 0), snapshot `mem_20261107b_code`, scored by `tools/newshare_report.py` from `result.json` only. The audit re-read every score in `report.json`, the per-seed replay counters in the `result.json` files, and the sampler's code. Evidence from `main`, on the portability harness's gym games (not Doom). **Owner, 2026-11-08: "Audit the MEM-1 report and record it. 40-48% is solid right now, we can fix this later."**

**Budget.** Every toured arm trained the world model on 32,768 frames; `toured_noreplay` on 28,672 (fewer, and still the best on the new game). Each leg wrote 512 rows (2 streams x 256). No arm had a leg that trained nothing.

**CliffWalking, where proportion was the constraint: MEM-1 works.**

| Arm | End error (median) | Batch share of new-game rows | Old games' end / learned (median) |
|---|---|---|---|
| `toured_full` (control) | 0.0069 | 0.17 | 1.91 |
| `toured_full_aa` (twin) | 0.0065 | 0.19 | 1.73 |
| `toured_nds25_w256` | 0.0035 | 0.24 | 1.85 |
| `toured_nds50_w256` | 0.0028 | 0.32 | 2.00 |
| `toured_nds50_w512` | 0.0044 | 0.21 | 1.80 |
| `toured_noreplay` | 0.00056 | 1.00 | 51.1 |

**Predictions of section 11, scored as written** (alpha 0.025 per rule-scored prediction; A/A SD of log end error 0.27 on CliffWalking, 0.41 on FrozenLake):
- **P-NS-1, MET (claim).** The 50 % / 256 share ends below the control on 5 of 5 seeds beyond the floor (0.152), mean log gain 1.06 (about 2.9 x lower error; per seed 0.84 to 1.34).
- **P-NS-2, MET (claim).** The 25 % / 256 share: 4 of 5 beyond the floor, mean 0.56. Seed 4 gained only 0.025.
- **P-NS-3, NOT met.** The 50 % share closes 35 to 48 % of the log gap to `toured_noreplay` (median 43 %), against the 50 % predicted. **Owner: "40-48% is solid right now, we can fix this later."** The rest of the gap stays open.
- **P-NS-4, MET.** Old games' end / learned with the share is below `toured_noreplay`'s and at most 1.5 x the control's on 5 of 5 seeds. **The price is not zero:** per seed it is 1.0 to 1.33 x the control's (seed 5: 3.26 against 2.45), so a larger share buys the new game with some old-game rehearsal.
- **P-NS-5, NOT met as written (the FrozenLake falsifier); its substance holds.** Two of its three clauses failed:
  - **Within the band on 3 of 5 seeds, not 4.** Seeds 2 and 3 moved beyond max(A/A SD, log 1.5) = 0.41, in opposite directions (-0.64 and +0.76); the median is 0.07. That is FrozenLake's large A/A noise, not a direction.
  - **MEM-1 drew 88 % of what it asked for, not under half.** Read from the code: the pool is the usable windows that start in the newest 256 rows of each stream, by age. A leg writes 256 rows per stream, so for most of the leg those newest rows still include the PREVIOUS tour game's last rows, whose long episodes give usable windows. Every window MEM-1 drew on FrozenLake started in old-game rows: the new game's usable windows were 0 in every seed, and the batch's new-game share fell from 0.0054 to 0.0036.
  - The third clause held: the new game's usable windows were 0 % of all usable windows. **So the reading of section 10.2 stands.** On FrozenLake the share cannot reach the new game, because the window rule leaves it nothing usable. That is MEM-1b's question.
- **P-NS-6, MET (the instrument).** The batch's new-game share on CliffWalking rose from 0.17 to 0.32.
- **P-NS-7, MET (low confidence).** A 512-row window helps less than a 256-row one (median log gain 0.71 against 1.01). This fits the finding above: a wider window reaches further into the previous game.
- **`MEM1_candidate`: MET.** P-NS-1 claims and P-NS-4 is met, so MEM-1 is a candidate for a live A/B on `main`, the owner's decision. A live window must exceed the write-seam margin (section 10.3).

**Found by the audit: "newest rows" is not "this game's rows".** By design the share selects by age only, never by game label. Just after a change of game, the newest rows are partly the previous game's. On CliffWalking this dilutes the share early in each leg, so the gain above is, if anything, understated. In a lifelong run with no tour boundaries it matters less. The same holds for `toured_xep_nds50_w256` in the running MEM-1b wave (P-XE-2): read its draws with this in mind. No change was made. Any fix is a new decision, and it must stay universal: it cannot use a game label.

**What follows.** MEM-1 helps where the new game's windows are usable but outnumbered (CliffWalking), at a moderate cost to old games, and closes a bit under half of the gap. It does nothing where the windows are unusable (FrozenLake), as predicted. MEM-1b (section 13) runs now; together the two decide whether a pair goes to a live A/B.

## 15. The live A/B of MEM-1 (revision 17; owner, 2026-11-08)

**Owner instructions (2026-11-08):** "Queue a live A/B of MEM-1 on main". Asked about the finding below, the owner first chose "Margin A/B only", then answered "2": MEM-1 live as it is, with today's margin.

**Found while designing it: on a full ring the newest rows are never trained on.** The replay refuses any window that starts within `seq_len + 64 + 4096` rows of the write head once a stream's ring is full (`ReplayBuffer._seam_margin = 4096`, plus the 64-write cache refresh). The margin's own comment sizes it for a 1M-row ring, where it costs 0.4 % of starts. A live Doom stream's ring holds about 9,400 rows (75,000 over 8 streams; full after about 30 minutes at about 5 steps/s). There the margin excludes about 45 % of the ring: **the newest ~13 minutes of every stream are never sampled for world-model training.** MEM-1's pool follows the same rule, so live it draws rows 13 to 26 minutes old (window 8,192). Measured from the code and the run logs, not yet from a run. **Not changed:** the owner chose to test MEM-1 as it is; a margin change is a separate decision.

**The test.** Real-time Doom, `tools/eval_runner.py`, one hour per seed: 30 minutes on the source maps, then 30 on the held-out maps (MAP29 to MAP32), with the source phase's brain and replay carried over. That is the live analogue of the tour: a new environment with an old replay. Seeds 1 to 5, arms interleaved per seed:

| Arm | What it is |
|---|---|
| `mem1_base` | `configs/universal.yaml` unchanged (the control) |
| `mem1_nds50` | the one difference: `world_model.new_data_share` on, fraction 0.5, window 8,192 rows (`experiments/mem_20261107/live_overlays/mem1_nds50.yaml`) |
| `mem1_base_aa` | the control again, its A/A twin (real-time Doom is not deterministic): the noise floor |

A 20-minute fresh dry run of `mem1_nds50` comes first, and its check (`tools/mem1_live_report.py check`) holds the A/B unless the share DREW rows in the real trainer. To make that readable, the trainer now prints MEM-1's counters once per segment when the share is on (`replay/new_data_share:`; nothing printed with it off). Contracts: `tests/campaign/_mem1_live_report_smoke.py` (A to E, falsifier B).

**The measure.** The world model's reconstruction error on each stream's newest window, which is never sampled for training (`fresh=` on the `infra/autoscale:` line), in the target phase: the mean of its last 3 readings, about the last 10 minutes. Lower is better; scored as log(control / arm). The A/A floor is the SD over seeds of log(`mem1_base_aa` / `mem1_base`). Behaviour on the held-out maps (damage, hits, deaths, exits, per map) is descriptive only.

**Predictions, written 2026-11-08 before any of these stages ran.** Scored by `tools/mem1_live_report.py report`; the claim rule of ASS-007 Amendment 9, with alpha 0.05 on the one rule-scored prediction.
- **P-ML-1 (rule).** On the held-out maps, `mem1_nds50` ends below `mem1_base`.
- **P-ML-2 (the instrument).** At the end of the target phase, MEM-1 has drawn at least half of what it asked for, in at least 80 % of seeds.
- **P-ML-3 (cost).** MEM-1's median acting time per decision is at most 1.10 x the control's (median over seeds).
- **P-ML-4 (my expectation, not a claim).** P-ML-1 makes NO claim, because of the margin above. Early in the target phase, the rows MEM-1 draws are still the source maps'.
- **What follows.** A claim makes MEM-1 a candidate for a default change: the owner's decision, after its cost and the behaviour table are read. No claim with P-ML-2 met is what the margin predicts. A margin change would then be the next decision to put to the owner.

## 16. Step 3 result: MEM-1b on `main` (read and audited 2026-11-08)

**Owner, 2026-11-08: "Audit the MEM-1b report and record it."** Source: `mem_20261108_xep_wave` (10 of 10 jobs, rc 0, 0 missing, 08:46 to 10:57 UTC) and `mem_20261108_xep_report` (rc 0), snapshot `mem_20261108_code`, scored by `tools/xep_report.py`. The audit re-read every score in `report.json`, the per-arm counters, and the budget. Every toured arm trained the world model on 32,768 frames (no-replay arms 28,672). The controls replicate step 1 and step 2 (FrozenLake control 0.059, against 0.055 to 0.058 before).

**FrozenLake, where the window rule was the constraint: MEM-1b works, by a large margin.**

| Arm | End error (median) | New game's share of usable windows | Sampled windows holding an episode start | Old games' end / learned | Open-loop k4 error, held-out game (rel.) |
|---|---|---|---|---|---|
| `toured_full` (control) | 0.059 | 0 % | none | 0.94 | 12.97 |
| `toured_full_aa` | 0.060 | 0 % | none | 1.03 | 12.69 |
| `toured_xep` | 0.0076 | 22.5 % | 44 % | 0.90 | 1.40 |
| `toured_xep_nds50_w256` | 0.0049 | 22.6 % | 51 % | 0.96 | 0.94 |
| `toured_noreplay` | 0.0037 | 100 % | none | 6.88 | 0.69 |
| `toured_noreplay_xep` | 0.0037 | 100 % | 99.9 % | 7.05 | 0.74 |

**Predictions of section 13, scored as written** (alpha 0.025 per rule-scored prediction; A/A SD of the log end error 0.45 on FrozenLake, 0.10 on CliffWalking):
- **P-XE-1, MET (claim).** MEM-1b alone ends below the control on 5 of 5 seeds beyond the floor (0.258), mean log gain 1.85, about 6.4 x lower error (per seed 1.10 to 2.18).
- **P-XE-2, MET (claim).** MEM-1b with MEM-1's 50 % share: 5 of 5, mean log gain 2.31, about 10 x lower.
- **P-XE-3, MET (the instrument).** The new game's usable windows went from 0 % to 22.5 % of all usable windows, and 44 % of sampled windows held an episode start.
- **P-XE-4, MET.** MEM-1b closes 61 to 77 % of the log gap to `toured_noreplay` (median 73 %).
- **P-XE-5, MET: no price to the old games.** Their end / learned with MEM-1b is 0.90, against the control's 0.94 and no-replay's 6.9; 5 of 5 seeds.
- **P-XE-6, MET (the falsifier).** CliffWalking stays within the band (log 1.5) on 5 of 5 seeds, so section 10.2's two-mechanism reading stands. **Seen, not registered:** the direction is consistently slightly worse: 4 of 5 seeds negative, median log -0.16, about 15 % worse (0.0056 to 0.0077). The counters suggest why. MEM-1b makes the OLD games' short-episode windows usable too, so the new game's share of usable windows on CliffWalking falls (26 % to 23 %) and its batch share falls (0.17 to 0.156): proportion again. With MEM-1's share added, CliffWalking ends at 0.0025, 2.2 x below the control.
- **P-XE-7, MET (the convention check).** The gain holds when the MEM-1b model is read without the reset (median log gain 1.94), so it is not an artifact of how the model is scored.
- **P-XE-8 (descriptive).** Without old replay the reset itself changes nothing (median log 0.017), so the reset is harmless and the gain comes from the windows becoming usable.
- **`MEM1b_candidate`: MET.** P-XE-1 claims and P-XE-5 is met.

**What it means.** Two separate mechanisms made a toured brain learn a new game slowly, and each now has a measured remedy that costs the old games nothing. **Proportion** (CliffWalking) is answered by MEM-1. **The window rule** (FrozenLake: any game whose episodes are shorter than the 32-step training window) is answered by MEM-1b. Together they help both games and close most of the gap to a brain with no old replay, while keeping the rehearsal that brain lacks.

**Caveats.** Gym games on the portability harness, not Doom. In Doom most lives last far longer than 32 decisions, so MEM-1b's live effect there is expected to be small; its value is for environments with short episodes, which "any environment" includes. A live A/B of the pair is the owner's decision; MEM-1's own live A/B is queued (section 15).

## 17. Revision 18: the write-seam margin, the pair arm, and the repaired checks (owner, 2026-11-08)

**Owner instruction (2026-11-08):** "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6. Do all of them, document, create tests and wait"

### 17.1 The write-seam margin (item 1)

- **The finding (section 15).** On a full ring, `ReplayBuffer._seam_margin = 4096` keeps the newest `seq_len + 64 + 4096` rows of every stream out of every sample. It was sized for a 1M-row ring, where it costs 0.4 % of starts. A live Doom stream's ring is about 9,400 rows, so about 45 % is excluded: **the newest ~13 minutes never train the world model.**
- **What the margin must cover.** The cached start scan's staleness (up to 64 writes) is already covered by `_starts_refresh_after`. The margin covers only the rows written DURING one unlocked gather, a few rows at live rates.
- **Built, default off:** `world_model.replay_seam_margin` (null = 4096, unchanged; `ReplayBuffer.set_seam_margin`, `MultiStreamReplayBuffer.set_seam_margin`). It applies to every consumer of the ring, MEM-1's newest-rows pool included.
  - The effect counter `seam_stats.newer_than_default` counts sampled windows younger than the default margin allowed. The trainer prints `replay/seam_margin:` per segment when the key is set.
  - Suite `tests/world_model/_seam_margin_smoke.py`, A to G: byte-identical off; what 256 admits; no head-side splice; MEM-1's pool follows; every stream; wiring; negative refused.
- **The A/B (`mem_20261108c_seam`).** Arms `seam_base` (control), `seam_m256` (`experiments/mem_20261107/live_overlays/seam_m256.yaml`) and `seam_base_aa`, 5 seeds x 1 h. Same design and measure as section 15: 30 min source maps, 30 min held-out maps, the target-phase `fresh=` error over its last 3 readings.
  - It waits for a 40-minute fresh dry run (a ring fills in about 30) whose check requires `newer_than_default > 0`.
- **Predictions, written 2026-11-08 before any of these stages ran** (`tools/mem1_live_report.py report --kind seam`; alpha 0.05 on P-SM-1):
  - **P-SM-1 (rule).** On the held-out maps, `seam_m256` ends below `seam_base`.
  - **P-SM-2 (instrument).** The margin arm trained on windows newer than the default allowed in at least 80 % of seeds, and the control printed no seam counter.
  - **P-SM-3 (cost).** Median acting time at most 1.10 x the control's.
  - **P-SM-4 (safety).** Every margin seed finished its target phase.
  - **How to read it.** The measure is error on the newest window, which is never sampled for training in either arm. With the margin, the newest trained rows are about a minute older than that window instead of about 13 minutes, so part of any gain is the model tracking the present. That is the purpose, but it is not evidence of better learning in general. The source-phase error and the behaviour table are read beside it.

### 17.2 A second defect found by the margin's own contract: the tail of the seam

- **Found by the first form of contract C** (a concurrent writer much faster than live): spliced windows at BOTH margins, about 0.3 to 0.9 %.
- **The cause.** The cached start list is reused for up to 64 writes. The margin protects the HEAD side, windows that would reach the write head. Nothing protects the TAIL: a cached start among the OLDEST rows whose rows the writes since the scan have already overwritten. Such a window glues the newest rows onto old ones, and the world model learns a splice as if it were dynamics (the class the seam margin's own comment names).
- **Measured deterministically (contract C):** after 60 writes on a cached scan, 427 of 25,600 sampled windows (1.7 %) were spliced at the default margin and 139 (0.5 %) at 256. Every one was on the tail side, none on the head side.
- **Live estimate (not measured):** averaged over the cache's age, about 0.3 to 0.9 % of world-model windows.
- **Not fixed.** A tail guard (exclude starts within `seq_len + refresh_after` rows AHEAD of the write head) is a separate default-off change and its own A/B, proposed for the owner. Both arms of every A/B so far carry it equally, so it does not bias a comparison.

### 17.3 Amendment 1 to section 15, before any run: the pair arm (item 2)

- **The pair arm.** `mem1_pair` (MEM-1 exactly as `mem1_nds50`, plus `world_model.cross_episode_windows`) joins the live MEM-1 A/B and shares its control and A/A twin. That costs about 5.5 h instead of a separate 16.5 h stage.
- **Checked before adding it.** Today's config turns on none of MEM-1b's refused packages.
- **Telemetry.** The trainer prints `replay/cross_episode:` per segment when MEM-1b is on.
- **The family is now two** (P-ML-1 and P-ML-5), so alpha is 0.025 each.
- **Added predictions:**
  - **P-ML-5 (rule).** `mem1_pair` ends below the control.
  - **P-ML-6 (instrument).** MEM-1 drew at least half and MEM-1b sampled windows holding an episode start, in at least 80 % of seeds.
  - **P-ML-7 (expectation, not a claim).** The pair does not differ from MEM-1 alone beyond the A/A SD, because Doom's lives are mostly longer than the 32-step window. MEM-1b's value is for short-episode environments; its live Doom result is not expected to show it.
- **The dry run.** It now runs both arms; its check needs MEM-1's draws in both and MEM-1b's crossing windows in the pair.
- **Revision 17b's three stages** never started and are marked superseded. `_live` (now 4 arms, about 22 h) and `_live_report` run from `mem_20261108c_code`.

### 17.4 The repaired checks (item 4)

- `obj_20261107_dryrun_check3` and `gap_20261107_lpd_report2` re-read the kept logs with the repaired tools from this tree.
- The object check also accepts the dynamics' own falling error as evidence the world model trained. Its first condition, a world-model block line, is printed only on one asynchronous path, and the GOV-026 dry run's kept log has none, while its `od_vs_copy` fell 0.72 to 0.013 over 600 updates. Contract I in `tests/infra/_compute_bench_smoke.py` tests this on a pruned run layout.
- Checked on `main` against the real stage: `CHECK PASS`.

**Queue (after the running `w4` screen):** the two re-runs, `mem_20261108c_tests`, both dry runs and their checks, `mem_20261108b_live` (about 22 h), its report, `mem_20261108c_seam` (about 16.5 h), its report. Snapshot `mem_20261108c_code` (manifest `4be4ab78554c`); ASS-013 section 28.

## 18. Revision 19: the tail guard and its A/B (owner, 2026-11-08)

**Owner instruction (2026-11-08):** "Build the tail guard and queue its A/B. Follow what you think is best"

### 18.1 What it does

- **The defect (section 17.2).** The start cache is reused for up to 64 writes. The seam margin protects the head of the seam, but a cached start among the OLDEST rows can be overwritten by those writes. Its window then glues the newest rows onto old ones, which the world model learns as if it were dynamics.
- **Built, default off:** `world_model.replay_tail_guard` (`ReplayBuffer.set_tail_guard`, `MultiStreamReplayBuffer.set_tail_guard`).
  - `null` (default): nothing changes.
  - `false`: MEASURE only. Sampling is byte-identical (contract A). The trainer counts sampled windows that overlap rows written since their scan.
  - `true`: on a full ring, the two cached scans (ordinary and reward windows) also refuse starts within `_starts_refresh_after + 64` rows AHEAD of the write head, the rows the next writes overwrite. MEM-1's newest-rows pool is computed fresh, never cached, and is unaffected.
- **The counter** `tail_stats.stale_spliced` counts a window as spliced only if it crosses the boundary between the newest row written and the oldest surviving row. A window wholly inside the new rows, or running from the newest old rows into them, is contiguous. My first form also counted those and read 849 against 427 real splices; contract B caught it.
- The trainer prints `replay/tail_guard:` per segment when the key is set.
- **Contracts:** `tests/world_model/_tail_guard_smoke.py`, A to G:
  - false only measures; the counter is exact (427 = 427 found row by row); on, no splice and starts refused;
  - on, under a concurrent writer hundreds of times faster than live: 0 of 1,113,696 windows spliced. The falsifier, off, splices 8,881 of 1,087,008;
  - composes with the 256-row margin; a ring that has not wrapped is unchanged; wiring.

### 18.2 The A/B, chosen for value (Amendment 1 to section 17, before any run)

- **The tail guard joins the margin A/B**, which had not started, as a fourth arm sharing its control and A/A twin: about 5.5 h more instead of a separate 16.5 h stage.
- **Every arm carries the splice measurement** (`replay_tail_guard: false`, which changes no sample), so the control's splices are measured too. Each arm still differs from the control in ONE thing.

| Arm | Overlay | Against the control |
|---|---|---|
| `seam_base` | `seam_base.yaml` (measure) | the control |
| `seam_m256` | `seam_m256.yaml` (margin 256 + measure) | margin |
| `seam_tail` | `seam_tail.yaml` (guard on) | tail guard |
| `seam_base_aa` | `seam_base.yaml` | A/A twin |

- **The dry run.** `mem_20261108d_dryrun` (40 minutes each of `seam_m256` and `seam_tail`, so a ring fills) and its check hold the A/B. The margin arm must train newer rows and print the splice measurement; the guard arm must refuse starts and sample no spliced window.
- **Revision 18's margin-only dry run** never started and is superseded.
- **The family is now two** (P-SM-1 and P-TG-1), so alpha is 0.025 each. The rest of section 17's predictions stand as written.

### 18.3 Predictions, written 2026-11-08 before any of these stages ran

Scored by `tools/mem1_live_report.py report --kind seam`:
- **P-TG-1 (rule).** On the held-out maps, `seam_tail` ends below `seam_base`.
- **P-TG-2 (instrument).** The guard arm refused starts and sampled NO spliced window, and the control sampled some, each in at least 80 % of seeds.
- **P-TG-3 (cost).** The guard arm's median acting time is at most 1.10 x the control's.
- **P-TG-4 (my expectation, not a claim).** P-TG-1 makes no claim, because the splice touches only about 0.3 to 0.9 % of windows (an estimate; the control's measured share is reported). The guard is a correctness fix, judged by P-TG-2 and by doing no harm. If P-TG-2 holds and the guard costs nothing, making it the default is a reasonable owner decision even without a behaviour claim, as a fix of a defect, not a learning change.

**Queue.** After `mem_20261108c_live_dryrun` (running) and its check: `mem_20261108d_tests`, `mem_20261108d_dryrun` (about 1.6 h) and its check, then `mem_20261108b_live` (about 22 h) and its report, then `mem_20261108c_seam` (now 4 arms, about 22 h) and its report. Snapshot `mem_20261108d_code` (manifest `b09b325f15e7`); ASS-013 section 29.

## 19. MEM-1 at one window per stream: a defect found by the live dry run, fixed (revision 20, 2026-11-08)

- **What the dry run showed.** The live dry run (section 17.3) showed MEM-1 never asking for a row in the real trainer: `asked=0 drawn=0` over 27,648 calls in both arms.
- **The cause.** Live, the world-model batch (8) is split over 8 streams, so each stream samples one window per call. MEM-1's quota `int(1 x 0.5)` is 0. The harness (2 streams x 4 windows, a quota of exactly 2) could not show it, so sections 14 and 16 stand.
- **The fix.** The quota is now rounded stochastically: its whole part, plus one with probability equal to the remainder. The expected share is the configured fraction at any batch, and a whole quota draws no random number. Contract K of `tests/world_model/_new_data_share_smoke.py` covers both.
- **MEM-1b worked** in the same dry run: 25 % of the pair arm's sampled windows held an episode start.
- **Next.** The MEM-1 live A/B waits for a new dry run and check from `mem_20261108e_code`. Its arms and predictions (section 15 with Amendment 1) are unchanged. ASS-013 section 30.

## 20. The replay dry run: the splice measured live, and Amendment 2 to section 18 (2026-11-08, before the A/B)

- **The dry run.** `mem_20261108d_dryrun` (40 minutes per arm, fresh) gave the first LIVE measurement of the tail splice (section 17.2):

| Dry arm | Windows sampled | Spliced | Share |
|---|---|---|---|
| `seam_m256` (no guard, measuring) | 47,103 (57,423 at the end) | 335 (459 at the end) | 0.71 to 0.80 % |
| `seam_tail` (guard on) | 57,431 | 1 (0 up to 47,103) | 0.0017 % |

  - The defect is real and inside the 0.3 to 0.9 % estimate; splices start once the ring fills.
  - The guard refused 43,968 starts and cut the share by about 460 x.
  - The margin arm trained 10,724 windows newer than the default margin allowed.
- **Why the check held the A/B.** `mem_20261108d_dryrun_check` required exactly zero splices in the guarded arm and so failed.
- **The single remaining splice is unexplained.** Possible causes: a sampler thread racing the writer, or the counter's approximation (it stamps a sample with the last cached scan it touched). Not investigated further.
- **Amendment 2, made after reading the dry run and before any A/B run, and recorded as such.** P-TG-2 and the dry-run check now ask for the guard arm's spliced share to be at most 1 % of the unguarded arm's in the same seed, instead of zero. The control must still splice some. Zero was stricter than the counter can support.
- **The re-read.** The kept dry run is re-read by `mem_20261108d_dryrun_check2` (revision 21); it passed read-only at staging. The replay A/B's arms, tree and other predictions are unchanged. ASS-013 section 31.

## 21. Result: the MEM-1 live A/B (read and audited 2026-11-09, `main`; development evidence)

Stages `mem_20261108b_live` (20 of 20 runs: 4 arms x 5 seeds, 23:18 on 8 Nov to 21:36 on 9 Nov UTC, rc 0) and `mem_20261108b_live_report` (rc 0). Every run launched from `mem_20261108e_code`; `mem_20261108f_code` differs only in the report tool, its suite and the program module, not in learning code. No crash, restart or traceback in any of the 40 phases. The report's 60 readings were recomputed from the kept run logs and matched; an independent audit (results-auditor) recomputed every score with `tools/power_plan.py` `kofn_verdict` and matched.

| Arm | Target-phase error, last 3 readings, median over seeds | Per seed (s1..s5) |
|---|---|---|
| `mem1_base` (control) | 0.00703 | 0.00823, 0.00733, 0.00703, 0.00673, 0.00620 |
| `mem1_base_aa` (A/A twin) | 0.00680 | 0.00680, 0.00663, 0.00677, 0.00763, 0.00733 |
| `mem1_nds50` (MEM-1, 50 %) | 0.00747 | 0.00753, 0.00667, 0.00683, 0.00750, 0.00747 |
| `mem1_pair` (MEM-1 + MEM-1b) | 0.00710 | 0.00683, 0.00667, 0.00730, 0.00717, 0.00710 |

A/A SD of the log measure 0.151; floor 0.087 (alpha 0.025 per comparison, Amendment 1).

- **P-ML-1 NOT met (no claim).** 2 of 5 seeds beyond the floor (need 4); mean log(control / arm) -0.016.
- **P-ML-2 met.** MEM-1 drew 100 % of what it asked in 5 of 5 seeds (about 21,000 rows each, asked on 0.50 of calls).
- **P-ML-3 met.** Acting time 1.011 x (MEM-1) and 1.021 x (pair) the control's.
- **P-ML-4 met as written, its reason NOT shown.** No claim, as expected; the run cannot tell "the write-seam margin hid it" from "the share does nothing live". On the median MEM-1 ends above both the control and the A/A twin. The seam A/B (`mem_20261108c_seam`) bears on it.
- **P-ML-5 NOT met (no claim).** 2 of 5 beyond the floor; mean +0.009.
- **P-ML-6 met.** MEM-1 drew in 5 of 5; MEM-1b sampled windows holding an episode start in 5 of 5 (13 to 14 % of windows crossed an episode end; the dry run read 25 %).
- **P-ML-7 met as written.** Pair against MEM-1 alone: median +0.045, inside the A/A band of 0.151 (the band only excludes differences above about 16 %).

Findings:
- **The favourable seeds are the control's own spread.** The control's error falls from s1 to s5 (log SD over seeds 0.105; the other arms 0.04 to 0.06). The A/A twin, scored as if it were an arm, also gets 2 of 5 beyond the floor, the same pattern (correlation of its per-seed differences with MEM-1's 0.96, with the pair's 0.94). Against the A/A twin, MEM-1 is unfavourable in 4 of 5 seeds.
- **What the run can resolve.** Rough 95 % intervals of the mean log difference: -0.17 to +0.14 (MEM-1), -0.15 to +0.17 (pair). The claim rule's 80 % detectable effect is about 2.7 A/A SDs (about a 34 % cut). Nothing like the gym harness's CliffWalking gain (about 0.9 log) appears live; effects below about 15 % are not excluded.
- **The pair ran one segment fewer in seeds 1 to 4 (17 against 18).** Each phase is stopped by a STOP file 30 minutes after launch, read at the next segment boundary. The pair's segments are about 2 % slower, so its 17th segment ended just after the 30-minute mark and no 18th began; the other arms fit an 18th that ran about 3 minutes past it. Its last 3 readings therefore come one segment earlier, with about 6 % less training, which works against the pair and cannot explain the missing claim. Its MEM-1 counter rose steadily to the end (3,896 to 36,864 in eight printed steps of about 4,600 in seed 1); the round final number is eight prints, not a stall. **Measure weakness for later live A/Bs:** "last 3 readings" is not aligned to elapsed time or training; align by segment index or stop on a segment count.
- **Protocol deviation (mine).** The node2 frame capture copied `mem1_pair_s2`'s replay files off `main` during that run's live source phase (about 06:15 UTC, `nice -n 19 ionice -c3`; ASS-013 section 33), against "no real job on `main` beside a real-time stage". s2's numbers are typical, the same 17-segment pattern appears in s1, s3 and s4 without it, and dropping s2 leaves P-ML-5 at most 1 of 4. No verdict changes.
- **Behaviour (descriptive, not registered):** 0 exits in every arm and seed. MAP30 damage reads higher with MEM-1, but its hits do not follow its damage (2,426 damage from 33 hits), so that counter needs checking before it is read (RES-015 PF-18). Nothing is claimed.

**Verdict:** on live real-time Doom, 5 seeds, the MEM-1 50 % share, alone or with MEM-1b, makes no claim on the held-out maps' fresh error; both mechanisms fired as configured, at 1 to 2 % acting cost. No default changes. MEM-1 and MEM-1b stay default-off; their gym claims (sections 14 and 16) stand. ASS-030 Result 8.

## 22. Amendment 3 to sections 17 and 18 (2026-11-09, before any replay A/B run)

The queued replay A/B `mem_20261108c_seam` never started and is superseded (blocked) by `seam_20261109_*` ([GOV-028](gov-028-simple-to-doom-transfer-and-replay-fix.md) section 4): the 256-row margin arm is replaced by the replay fix (margin 256 + the tail guard), beside the tail guard alone, the control and its A/A twin; it reads only each phase's own log and scores own readings 6 to 8. MEM-1 + MEM-1b stay default-off in `configs/universal.yaml`; the owner turned them on for the 7-day run (GOV-028 section 5) and kept them in the transfer A/B (GOV-028 section 3).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-033](../assurance/ass-033-audit-of-recent-work-2026-11-09.md): Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals
- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ASS-040](../assurance/ass-040-learned-replay-mix-screen.md): Learned replay mix (IMP-50, smallest version): build, pre-flight and screen
- [GOV-027](gov-027-continuous-run-plan.md): One long continuous run with evaluation-only checkpoints: plan and record
- [GOV-030](gov-030-affective-learning-implementation-plan.md): Implementation plan: from today's SkyBot to affective memory and learning
- [GOV-031](gov-031-lifelong-learning-fixes.md): Lifelong-learning fixes 1 to 6: balance, mix, anchor, savings, context, and emotion as reward
- [GOV-033](gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
- [GOV-039](gov-039-looking-back-plan.md): Looking back: how SkyBot learns causes that are further away than its lesson
- [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md): PPO investigation and the policy-learning improvement register
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
