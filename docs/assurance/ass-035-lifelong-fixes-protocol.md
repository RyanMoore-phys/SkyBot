# Protocol and predictions for the lifelong-learning fixes

> **Document control:** [ASS-035](../README.md#assurance) · Assurance / protocol · **State:** Written 2026-11-16, before any stage ran · **Custodian:** Repository maintainer · Revision history: Git.

The fixes are [GOV-031](../governance/gov-031-lifelong-learning-fixes.md). Results are appended in section 6, never edited into the protocol.

## 1. The lifelong wave

The gym tour cartpole, cliffwalking, frozenlake, acrobot, taxi, mountaincar, then cartpole and cliffwalking again; the whole replay kept; the forgetting matrix; seeds 1 to 5. Arms: `control`, `control_aa` (its A/A twin, same settings), `fix1_balance`, `fix2_look`, `fix3_teacher`, `fix5_context`, `all` (1, 2, 3, 5 with MEM-1 at 50 % and MEM-1b).

Measures per seed (`tools/lifelong_fixes_report.py`; log ratios, lower = better):

- **learn**: mean log end error of each game met for the first time after the first (plasticity).
- **retain**: mean log (error on each earlier game after the last leg / its error when learned) (forgetting).
- **return**: mean log (error on coming back to a game / when it was left) (fix 4).
- **savings**: mean log (error at the end of the revisit / at the end of the first visit) (fix 4).

An arm with an untrained leg, or whose own switch shows no effect counter, is INVALID and not scored.

**The claim rule** (ASS-007 Amendments 9 and 10): `kofn_verdict` with `floor_rule="t"`, the A/A SD from control versus control_aa per measure, alpha 0.05 split over the 20 registered comparisons (5 arms x 4 measures). Five seeds detect only large effects; a "no claim" is not evidence of no effect.

## 2. The emotion wave

The hazard world (24 segments of 256 decisions, 2 streams), seeds 1 to 10. Arms: `measured` (the life value trains and is logged, weight 0), `measured_aa` (twin), `pain_fear` (pain 0.5, fear 0.1, warmup 1,024 decisions). The appraisal dump is on in all arms (measurement only). Measures over the last third of each leg: **deaths** per 1,000 decisions (lower = better), **life** = mean steps between deaths (higher = better). The pain arm is INVALID unless its life value paid (`pain_paid > 0`). Claim rule as above, 2 comparisons.

## 3. The dry run (holds both waves)

One short tour of all four switches together (cartpole, frozenlake, cartpole) and one short pain/fear run in hazard. Passes only if every switch's own counter moved (recon-balance calls, look-strata windows, teacher updates, a context module), the tour's legs trained, and pain was paid.

## 4. Predictions, written before any run

- **P-F1:** fix 1 improves **learn** (quiet games get their share of the gradient); **retain** no worse.
- **P-F2:** fix 2 improves **learn** and **retain** (each kind of scene keeps a share of every batch).
- **P-F3:** fix 3 improves **retain** and **return**; it may cost **learn** (stability against plasticity). A cost on learn is a finding, not a failure.
- **P-F5:** fix 5 improves **learn** and **retain**; at this scale it may read no claim, because c starts at zero in every 32-step training window.
- **P-F-all:** the combined arm improves **learn** and **retain**.
- **P-F4 (descriptive):** **savings** below 0 in the control (relearning beats first learning), and lowest in fix 3 and the combined arm.
- **P-F6-1:** pain and fear lower **deaths** in the last third against the measured arm. **P-F6-2:** they lengthen **life**.

## 5. Instruments

Contracts: `tests/world_model/_lifelong_fixes_smoke.py` A to D (each fix off = today, its effect on a known case, a falsifier each); `tests/environments/_lifelong_fixes_report_smoke.py` A to D (exact measures, invalid arms, the claim rule with an equal-arm falsifier, the emotion measures). Defects found while building, before staging: fix 2's first form did nothing (equal age bands hold equal rows); two test defects of mine (an era marker that itself changed the look; the teacher's KL assumed zero at equal weights, though every pass samples the latent).

## 5a. Cold review before staging (2026-11-16): defects recorded before their fixes

An independent reviewer read the change without my conclusions (change-preflight rule 7) and reproduced two of these:

1. **Fix 2 crashed once a growable replay grew:** the group array was sized to the capacity when built, and `maybe_grow` never extended it (`IndexError` at the next `add` past the old end). The gym ring is fixed, so every test was green; the live brain grows its replay.
2. **Fix 2's grouping collapsed on pixel games:** the signature was taken on the stored uint8 values (0 to 255) with a radius set for 0 to 1, so 32 groups filled with the first game's noise and every later frame joined one of them. Pixel games store uint8 by default, the gym tour included; the test used float buffers.
3. **Fix 3's teacher ran in eval mode** (argmax latents) while the student trains with sampled latents, so the pull was toward a different computation, not the model's own past.
4. **Fix 1's and fix 3's counters also counted evaluation calls** (held-out readings call `compute_loss`), so an effect check could pass with no training; and the teacher term ran in no-grad readings (an extra model copy on the acting copy live).
5. **Fix 3 paired teacher and student parameters by position;** a module built later would shift the pairs silently.
6. **Fix 5 on an existing brain refuses its world model** (the context weights are absent from the checkpoint), and growth does not know the context weights: irrelevant to fresh tour arms, a blocker for promotion; recorded, not changed.
7. **The emotion measure's life fallback** summed over streams, and the appraisal dump is opened for appending, so a re-run job would mix two runs' rows.
8. **The report's A/A degrees of freedom** used the seed count, not the number of pairs actually present.

Fixes: (1) the group array grows with the replay and is rebuilt after a load; (2) the signature is taken on the 0 to 1 scale; (3) the teacher runs in train mode, no gradient; (4) counters and the teacher term only when gradients are on (training); (5) pairs by parameter name; (7) life = decisions per death, pooled with one extra life per stream, and a job's old dump is removed before it runs; (8) degrees of freedom from the pairs present. New contracts: E (a grown replay keeps grouping), F (uint8 storage groups one scene as one group), and C and A extended (teacher in train mode; no counts under no-grad).

## 5b. Pre-flight on `main` and the real trainer (2026-11-17): three more defects, recorded before their fixes

1. **Revision 29 (never activated):** the report called `kofn_verdict(floor_rule="t")`, which only my local `tools/power_plan.py` has; the snapshot's is older (the GOV-029 ST-1/ST-2 helpers were never staged). My local test passed against my newer copy and the lint, given the snapshot's copy as parent, saw no change. Fix: revision 29b ships the local `power_plan.py` (scoring only; 65 lines: the GOV-029 ST-1, ST-2 and IP-4 helpers, including the t-adjusted floor of ASS-007 Amendment 10) with its suite `tests/campaign/_power_plan_smoke.py` in the pre-flight. Also one suite path was the local grouped layout, not the snapshot's.
2. **Revision 29b (never activated):** both real runs crashed at start: the loop passed `look_strata` to `BackgroundSampler(...)`, whose constructor did not take it. Every run through that path would have crashed, **the switch off included**. None of my suites ran the real trainer. Fix: the sampler takes and forwards it.
3. **Found by running the real trainer locally before re-staging:** fix 2 never drew in the real loop. The base configuration turns prioritized replay on, and the first form ran only without it; my tests built replays without priorities. Fix: a group is picked uniformly, then a window inside it by priority, and the probability actually used is written back so the importance weights stay correct. New contract H (prioritized replay on: new-era share 0.50, 1,600 of 1,600 draws through the groups, weights in (0, 1]); it fails on the previous form.

Checked after the fixes, the real trainer on the Mac (small worlds dot, walls, dot; every switch on): every leg trained, and each switch's own counter moved (balance 16 calls, look strata 64 windows over 32 draws, teacher 16 updates, the context module present); with every switch off, no counter exists. **Lesson: a pre-flight must run the real trainer with the switches on AND off before the waves are staged, not only the suites.**

## 5c. Two defects of mine in the queue (2026-11-18), recorded before their fixes; no wave had started

- **The dry run could never pass.** `lf_20261117_dryrun` failed on 2026-11-17 with pain paid: its check, and this report's emotion validity rule, read `life_value.pain_paid`, a key `LifeValue.summary()` never returns. Both now read `pain_sum` (the pain actually paid) through `pain_was_paid`; contract E of the report suite uses a real summary. Re-run as `lf_20261117_dryrun2` (revision 33b; ASS-013 section 38).
- **The emotion wave would have trained the world model 24 x harder than the lifelong wave.** It set `PORT_TRAIN_ITERS="0"`, which the harness reads as "no override": 384 steps every 32 decisions, a GPU sizing, projected at about 225 h on `main`'s CPU against its 15 h estimate. It now trains at `BASE`'s 16 iterations per block, as the lifelong wave does (revision 33c). The arms, seeds, leg shape (24 x 256), warmup and predictions are unchanged.

## Amendment (2026-11-18, before any affected wave ran): the A/A twin runs at seed + 1000

A CPU tour is deterministic (two same-seed hazard tours on `main` gave bit-identical curves), so a twin with its control's seed is an exact copy: every twin difference 0, the A/A SD 0, and the claim rule answers "no A/A SD" for every measure. The twin now runs at seed + 1000 under the same job name (paired by seed), as the replay-mix twins already did (revision 35; ASS-013 section 38). The floor is now between-seed noise, wider than a same-seed treatment's own divergence, so it is conservative. Arms, seeds, shapes and predictions are otherwise unchanged.

## Amendment 2 (2026-11-19, before the re-run): fix 6 run again with a leg-total pain counter, on fresh seeds

Owner, 2026-11-19: "yes, build the fix and queue the re-run". The first emotion wave gave no verdict (Result 1): the end-of-leg read of `LifeValue.summary()` saw a window a report had just emptied.

**The fix:** `LifeValue` keeps leg totals that no report resets (`steps_total`, `deaths_total`, `pain_total`, `fear_total`, `pain_paid_total`) and `summaries_before` (how many report windows came before a read); `pain_was_paid` reads `pain_total` (falling back to `pain_sum` only for results written before it existed). Contract F of `tests/environments/_lifelong_fixes_report_smoke.py`: a real LifeValue that paid, read right after a report emptied its window, counts as paid; the old window reading calls it unpaid (the falsifier). No learning code changes: the totals are counters only.

**Fresh seeds 11 to 20 (twins at 1011 to 1020).** A CPU tour is deterministic and the fix changes no behaviour, so seeds 1 to 10 would replay the first run bit for bit and the verdict would be one already seen (Result 1's descriptive reading). New seeds make this a test registered before its data.

**Stages (after FL-1's report, before FL-3a):** `lf_20261119_tests`; `_dryrun` (one hazard leg of 9 x 256 decisions with pain and fear paid, long enough that a report fires mid-leg; it holds the wave unless the leg trained, pain was paid over the leg and at least one report came before the read); `_emotion_wave` (arms `measured`, `measured_aa`, `pain_fear` as in section 4; 30 jobs, about 16 h); `_report` (`tools/lifelong_fixes_report.py emotion`).

**Measures and rule, unchanged:** deaths per 1,000 decisions in the last third (lower better) and decisions per death (higher better), family 2, the claim rule of ASS-007 Amendments 9 and 10 against the A/A twin. A `pain_fear` seed whose leg paid no pain is invalid.

**Predictions, written before the run:** (P-6a) every `pain_fear` seed paid pain (`pain_total` not 0); (P-6b) `pain_fear` dies less often than `measured` beyond the floor; (P-6c) `pain_fear` lives longer per death beyond the floor. **My expectation:** P-6a met; P-6b and P-6c met, because the first run's seeds showed 0.8 against 2.1 deaths per 1,000 in 8 of 10 seeds; but that reading was post hoc and the twin arms differed (2.1 against 1.5), so a weaker effect on new seeds would not surprise me.

**Pre-flight on `main` (revision 38; not evidence):** the three suites pass in the snapshot (contract F included); the wave builds 30 jobs on seeds 11 to 20 with twins at 1011 to 1020; `tools/stage_lint.py` PASS. The dry-run stage's own command (one hazard leg, 9 x 256 decisions, 16 iterations, pain 0.5 and fear 0.1) passed in 2,870 s: the leg trained, pain was paid over the leg (`pain_total` -27.26), one report came before the read, and the window alone held only -0.23 (the last report's window), which is the defect the new reading avoids. The fresh-seed hunk (the wave builder's `--seeds` flag and the stage's `--seeds 11-20`) was applied after the dry run and before activation; it touches neither the trainer nor the dry run's command.

## 6. Results

### Result 1 (2026-11-19, `main`, revision 33c onward, `lf_20261117_lifelong_wave`, `_emotion_wave`, `_report`): scored as written

All three stages exit 0. Lifelong wave: 35 of 35 jobs left results and every leg trained; 12 jobs failed the tour's own P4 ("learning continues": some leg's held-out error did not fall), a finding, not a crash.

- **Fixes 1 to 5 (lifelong wave): no claim on any measure, in any arm** (learn, retain, return, savings; 0 to 3 of 5 seeds beyond the floor). The A/A SD is about 0.21 in log units (floor about 0.35, so effects under about 1.4 x are not visible). The all-fixes arm comes closest (savings 3 of 5, mean +0.27) with one seed the other way.
- **Fix 6 (emotion wave): NO VERDICT, because of an instrument defect of mine, recorded before any fix.** The report marked all 10 `pain_fear` seeds invalid because `pain_was_paid` read `pain_sum == 0`. Cause: `LifeValue.summary()` returns its counters SINCE ITS LAST CALL and resets them; the loop calls it at every report, and the harness (`tools/brain_portability.py`, the leg's `life_value`) calls it once more at the end of the leg, so it reads an empty window (`steps 0`, `deaths 0`, `pain_sum 0`, `loss nan` after 97,289 trained rows). The dry run passed only because its short leg ended before a report reset the window. Contract E of the revision-33b fix tested the key against a real summary but not after a report had already reset it. The run's own training log was not kept, so whether pain was paid cannot be read back. The same-seed comparison cannot settle it either: `measured` and `pain_fear` already differ at the third dump row, before any pain could be paid (another draw differs between the arms), so the two are not a deterministic pair.
- **Descriptive only, post hoc, NOT a claim:** with the validity check set aside, `pain_fear` died 0.8 times per 1,000 decisions against 2.1 (`measured`) and 1.5 (`measured_aa`); 8 of 10 seeds are favourable beyond the floor on deaths and on life length. It is consistent with pain having been paid and having taught avoidance, but the mechanism is unverified and the rule was not met as written. A clean verdict needs the counter fixed (a leg total that no report resets) and the wave run again.

### Result 2 (2026-11-20, `main`, revision 38, `lf_20261119_emotion_wave`, `_report`): fix 6 on fresh seeds, scored as written and audited

**Provenance (audited):**
- Snapshot `lf_20261119_code`. All 30 jobs finished with rc 0 and every leg trained.
- Seeds 11-20; the `measured_aa` twins are 1011-1020.
- Budgets are equal: 12,288 decisions and 782,336 world-model frames a job.
- The dry run passed (`pain_total` -27.3 against a window of -0.23).
- `pain_fear` paid pain in every seed (`pain_total` -31.4 to -80.4, on about 11,980 of 12,288 rows). The measured arms paid 0 (weights 0).

| Prediction | As scored | Raw deaths, last third (of 4,096 rows a seed) |
|---|---|---|
| P-6a pain paid in every `pain_fear` seed | **met** | |
| P-6b fewer deaths than `measured` beyond the floor | **met**, 8 of 10, mean 0.95 fewer per 1,000 | pain_fear 30 (6, 0, 5, 1, 2, 0, 0, 4, 2, 10); measured 69; measured_aa 73 |
| P-6c longer life per death | **met**, 8 of 10 | the same deaths (see below) |

**What the audit adds:**
- **The floor sits just above one event.** One death is 0.244 per 1,000 and the floor is 0.2446, so "favourable" means at least two deaths fewer: a thresholded sign test.
  - The A/A SD (1.65) is inflated by two twin seeds with 16 and 19 deaths.
  - Seed 20 ties (10 against 10); seed 13 goes the other way (5 against 4).
- **P-6c is not independent evidence.** Life per death is 4,096 / (deaths + 2), a monotone transform of the same count, so family = 2 counts one comparison twice. One claim, not two.
- **The direction replicates the first run** (seeds 1-10: 32 against 87 and 63; that run's verdict was void, Result 1). Whole leg: 213 against 370 and 394.

**Confounds:**
1. Pain and fear are switched on together, so neither can be credited alone.
2. **The effect starts almost at once.** Deaths are equal in the first 256 decisions a stream (47 against 39 and 46) and already differ by 256 to 512 (21 against 55 and 53). Learning by PPO within a few hundred decisions is possible, but a mechanism that does not involve learning also fits.
3. Untested routes: a change of reward scale or advantage normalisation (and through it entropy), or less movement, so the agent reaches the hazard less. The run logs hold no entropy, action histogram or movement measure.

**What is claimed:** in hazard, on fresh seeds 11-20, the arm paid SkyBot's own pain and fear dies less (8 of 10 seeds, mean 0.95 fewer per 1,000 decisions in the last third), repeating the first run's direction. This is the first pre-registered behaviour claim of GOV-031.

**Not claimed:**
- That the pain signal taught avoidance (no scale-matched control).
- Which of pain or fear did it.
- That life per death is a second result.
- Nothing is promoted.

**Next measurement (audit, not built):** seeds 21-30 with `pain` only, `fear` only, `pain_fear`, `measured`, and a scale-matched arm paying a shuffled pain signal of the same size. Log policy entropy, the action histogram and distance travelled per segment.

## 7. Related records

[GOV-031](../governance/gov-031-lifelong-learning-fixes.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md), [ASS-029](ass-029-brain-portability-across-environments.md), [ASS-030](ass-030-lifelong-memory-protocol.md), [ASS-034](ass-034-affective-learning-evaluation-protocol.md).

**Note (2026-11-29): the death-label defect** ([ASS-038](ass-038-reward-repair-quick-ab-protocol.md) section 4.3) does not affect these results. Fix 6 ran in the minimal `hazard` world, so Result 2 stands. The lifelong wave toured gym games without life value or the appraisal.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-027](ass-027-learning-ladder-protocol.md): Learning ladder: measures, gates, predictions and proposed instrument
- [ASS-036](ass-036-fast-learner-protocol.md): Protocol and predictions for the fast learner
- [ASS-037](ass-037-default-path-audit-and-reference-test.md): Cold audit of the default path, and the reference test
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
<!-- backlinks:end -->
