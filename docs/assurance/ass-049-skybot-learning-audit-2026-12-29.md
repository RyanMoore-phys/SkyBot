# SkyBot learning audit and proposed experiments, 29 December 2026

> **Document control:** [ASS-049](../README.md#assurance-and-evidence) · Assurance / audit · **State:** Findings and proposals, 2026-12-29; acted on the same day (§7) · **Custodian:** Repository maintainer · Revision history: Git.

**Recommendation. Keep the two current experiments running. Before using either to change a default, independently score the saved records.** The highest priority is the whole-life reader. It can report acceptable reaching even when all five control distances are missing. The highest-value research question is whether SkyBot can keep the information needed for a delayed prediction while learning from pictures. Suppressing large updates alone has already failed that test.

This is an audit, not an amendment to an experiment. Sections 1–3 record observations. Sections 4–6 propose work for separate registration. No new jobs, holds, releases, weights, switches or scoring changes were applied. Read the original verdict first and keep any corrected interpretation beside it.

## 1. What changed since yesterday

Reviewed `Adjustments` at `44c1de9`, the reference run on the Slurm controller, the retained JSON summaries, job scripts, relevant training and evaluation paths and local CPU contracts. The deployed whole-life reader and launcher on `eyelife_20261229_code` matched the checkout by SHA-256. The data paths below are relative to the reference harness's `runs/`. This is a targeted audit of learning and its evidence, not a review of every repository subsystem or a fresh replication of the training runs.

**The old queue is obsolete.** [ASS-048 §8](ass-048-skybot-audit-2026-12-28.md) and [GOV-038 §§3.15–3.18](../governance/gov-038-learning-efficiency-plan.md) supersede the original sequence. The 8,192-decision control could reject a healthy learner. The level control chose by pay 0%, 0%, 0% and 1.5% on four retained records. Requiring every such control to choose by pay would select unusual runs. The six capped reach lives also targeted a failure absent from all four watched lives. Do not restore those dependencies or interpret the historical receipt as live state.

| Question | Evidence reviewed | Decision |
|---|---|---|
| Does the step cap prevent collapse? | `ordered_20261228/stability.json`, reader 1406. Seed 5 A collapsed at 18,415 despite 707 estimated cap matches. Final lamp sensitivity −0.0042, link 0.0001. Other runs retained sensitivity 0.965–0.999. | **Failed.** The same seed's B and C links were 0.9142 and 0.4832. Repeated draws on one saved brain measure instability, not three independent brains. |
| Does shortening the backward path preserve memory? | `round.json` under the same directory, reader 1464. All five stayed finite without detected collapse. Lamp sensitivity 0.963–1.007. Links A/B/C 0.0350, 0.0087, 0.0291. Seeds 6/7 0.0805, 0.0095 versus a 0.5 bar. | **Failed.** The three short restarts passed. A calm restart with good one-step error did not predict delayed learning over a full study. |
| Will more study rescue vision? | `vision.json`, reader 1407. Positive control peaked at 0.8893. Both seed-6 histories stayed at zero for 20,000 more lessons. Seed 4 peaked at 0.7980. | **Stuck** under §3.10.7. This concerns fixed recordings, different replay sampling and, for two brains, reset optimizer state. It does not prove impossibility in an active life. |
| Does larger loss on poorly drawn pixels help? | `harder.json`, reader 1424. Weighting acted, roughly 6.4 times the drawing loss on the control. Both stuck histories stayed blind. | **Failed.** Stop sweeping the same loss multiplier until a test shows usable image information reaches the slots. |
| Does spatial normalization help? | `eye.json`, reader 1474. The two old brains ended at 0.0178 and 0.3578. Three new brains first reached 0.5 at 8,000 lessons, two checkpoints after the 6,000 deadline. Final scores 0.8691, 0.9017, 0.6569 versus approximately 0, 0.5054, 0.0039. | **Both registered tests failed.** All three new brains met the final quality comparisons. The whole-life test asks a different question on new seeds. Do not move the original deadline. |

The cap and round results are governed by [GOV-039 §§8.22–8.27](../governance/gov-039-looking-back-plan.md). Lamp sensitivity is a projection ratio, not a probability. Negative values and values above one are possible. The link is the difference between predictions after the right and quiet memories. It measures something different from seeing a currently lit lamp.

### Live work at 08:24 UTC, 29 December

| Jobs | Observed state and next action |
|---|---|
| 1475–1479, reader 1493 | Five lower-rate studies running on `main`, reader pending on all five. Training tree `round_20261228c_code`. Reader output belongs in `eye_life_read/small_step.json`, despite the directory name. Verify 20,000 steps at 1e-4, treatment identity, all five sight scores ≥0.8, no collapse, links ≥0.5 on both 6 and 7. |
| 1480–1481, 1482–1491, reader 1492 | Dry life awaiting capacity. Ten lives wait on the dry reader. Five paired seeds 21–25. Inspect `eye_life_read/eye_life.json` and all ten source records. Apply §3.18 exactly, including the control ceiling and the separate 0.02 m reach margin. |
| 1425–1433 and 1434–1436 | Rich play and gentler tours held at 1425 and 1434. Do not release an obsolete tree if the chosen learner changes. The new-world and hidden-object series were cancelled before running. |

Both current experiments are separate. The lower rate and the opened eye are **not being tested together**. A pass in each cannot establish that the combination works. The live sequence differs from the old queue note in `CLAUDE.md`. Use controller dependencies and the dated registrations. All five learning-rate logs also contained a PyTorch gradient-stream warning. It warrants a recorded-versus-eager comparison, not a conclusion that any run failed.

## 2. Defects and interpretation risks

### P0 — the eye comparison can pass without a baseline

[learning_checks.py, lines 276–304](../../tools/devworld/learning_checks.py) handles nonfinite records through `broken()` before `reach_life()`. It drops the distance even when a valid exam is still present, averages the survivors separately and substitutes 1.0 m for an empty arm. This violates the intended comparison of five matched pairs. A numerical failure is an outcome for sight. It is not a measured one-metre reach.

**Reproduced locally.** In the existing ten-life fixture, set all five plain final sight values to NaN with blind true, leaving the 0.08 m exams intact. Output was plain 1.0 m, open 0.08 m, `helps=true`, `reaches_as_well=true`, `open=true`. Removing a failed control's treatment record still returned open. These are synthetic failures. No such outcome is asserted for the ten pending lives.

**Fix and acceptance test.** Validate arm, seed, configuration, duration and record identity before classifying breakdown. Keep a valid final exam independently of sight. A missing or unusable distance should make the five-pair reach comparison indeterminate. Publish each paired difference, contributing count and missing reason. Never impute a favourable baseline. Test zero, one and five missing outcomes on either side, crossed missing pairs, corrupt identity and exactly 0.0200 m. Preserve the sight rule that a failed plain twin does not automatically void the treatment's sight result.

### P0 — a successful reader can mean the scientific test failed

The same reader returns `open=true` for a completed eye study even if `helps` is false. This already happened in the retained `eye.json`. The whole-life reader likewise separates execution from success. Its dry branch checks finite data alone. A synthetic 624-lesson dry run with 20 pushes of 6 over a baseline of 1 at indices 350–369 returned `collapse=350` and `open=true`. Job 1481's exit status releases ten costly lives. The final reader depends on ten successful processes, so a crashed worker can instead prevent a report altogether.

**Fix.** Keep separate fields for record completeness, scientific verdict and permission to advance. For this pending series, inspect the dry report directly and preserve its original outcome. For future queues require the requested switch, all budgets, finite records and no collapse in the rehearsal. Run a reporting job after all workers terminate even on failure. Allow only an explicit decision job to authorize the next experiment. Test a valid negative, ceiling, one failed worker, missing file, stale output and collapsed dry run. Do not use a reader's zero exit as permission to change a default.

### P1 — the claimed sensory shortcut is not identified

The previous audit repeated the explanation that the lawful lamp was predicted from felt arm position. **That attribution was too strong.** [body_match.py, lines 65–77](../../tools/devworld/body_match.py) supplies zeros for proprioception in the babble exam. [play_goals.py, lines 212–230](../../tools/devworld/play_goals.py) uses those slots and the recorded actions. [WM2, lines 139–150 and 181–207](../../developmental_ai/world_model/wm2.py) sends body inputs to the scene state. With the play launcher's `scene_token=false`, the slot predictor has no direct route from that state. Body signals can still affect goal choice, action history and training.

A CPU probe on a fresh core changed all four body channels from zero to one over eight identical image/action steps. The maximum scene-state difference was 2.244, the slot difference was zero and decoded images were identical. The dark-lamp result shows the lamp's own pixels were unnecessary on that test. Visible arm geometry, action history and temporal correlations remain plausible. This distinction changes which system to repair.

### P1 — two rich-play checks can give false decisions

[play_life.py, lines 96–124 and 163–179](../../tools/devworld/play_life.py) uses a denominator of at least one for the lawful fraction among quiet goals. Zero quiet goals thus become a measured share of zero. A synthetic three-seed comparison with 100 noisy random goals, 20 lawful and 80 noisy progress goals, no dark goals and better progress prediction returned a valid pass. The dark-place control had no observations in random.

The preliminary ceiling check also validates the folder config but does not compare the embedded summary identity as the final scorer does. With correct rich random configs and summaries labelled lamps, progress, seed 99, scores of 0.95 produced exit 3, “too easy”, instead of invalid evidence. This could cancel the other arm prematurely.

**Fix before release.** Use one shared validator in both commands. Require nonempty quiet denominators, show counts and effective sample sizes, and classify empty controls as inconclusive. Register any stronger minimum on independent pilot records. Test copied summaries, swapped worlds and arms, all-noisy goals, one quiet goal, tied shares and the inclusive 0.90 ceiling. Retain exact fractions and the two-arm version 3 design. Do not reintroduce the ineffective level requirement.

### P1 — checkpoint identity is not a single transaction

The new guard in [developmental_loop.py, lines 162–180, 3208 and 11612](../../developmental_ai/core/developmental_loop.py) rejects mismatched eyes when metadata is sound. The save path at lines 11402–11425 logs a failed architecture write and can still write weights. [growth.py, lines 281–315](../../developmental_ai/world_model/growth.py) replaces the architecture file separately. A missing record with a closed-eye destination is accepted as legacy. Identically shaped weights cannot reveal which eye produced them. This is a failure-path risk, not evidence of a corrupted saved brain.

**Fix.** Write weights, exact model settings, optimizer state where required, schema version and a common generation identifier in a new directory. Verify the generation before switching a single current pointer. Retain the last complete generation. Make ambiguous modern saves fail closed and require explicit provenance for legacy migration. Fault-inject interruptions between every write, missing metadata, malformed boolean strings and mismatched generations on disposable copies. Confirm the prior complete brain still reloads and produces the same fixed-input prediction.

### P2 — precision, missing provenance and the unit of evidence

- [sight.py, lines 90–115](../../tools/devworld/sight.py) rounds the reported score to four decimals. The 0.25 flag uses the underlying value, while 0.5 decisions read the rounded value. The lamp reader also consumes rounded scores. Persist raw numerators and denominators, freeze which precision governs each test and flag values within half a display unit. Do not rescore completed registrations silently.
- [reach_seen_probe.py, lines 182–209](../../tools/devworld/reach_seen_probe.py) rounds individual distances before the later whole-life summary. Save raw paired distances and target IDs. The 120 balls refine one life's estimate. They do not turn five training seeds into 600 independent replications.
- [learning_checks.py, lines 44–89 and 129–136](../../tools/devworld/learning_checks.py) checks the recorded rate and round switch but cannot prove all other settings or the origin of a copied prediction file. Record effective optimizer groups, source checkpoint, world, replay identity, seed, code revision and trial ID in every artifact. Tie the exam to the weights actually read.
- Three seed-5 draws are useful stress tests of one difficult history. The newborns in §3.17 also share a single recorded life. Report results by source life and training draw separately. The next generalization screen needs independent histories.

## 3. What the evidence says about learning

**Acquisition and retention need separate tests.** The stuck lives never developed useful sensitivity in the sampled checkpoints. A different failure destroyed it during long studies. Both end with little effect from the picture. That shared endpoint does not establish one initiating cause. The encoder, spatial features after normalization, slot state, decoder and action selector can each lose information. An image reconstruction test alone cannot locate the loss.

**One likely tradeoff is visible in the code.** In [WM2, lines 108–133](../../developmental_ai/world_model/wm2.py), `open_eye` subtracts the spatial mean of each feature channel and divides by spatial standard deviation with a floor. It removes a potential brightness cue as it amplifies contrast. The position embedding is added before LayerNorm. A spatially uniform input is especially important to test. The separate `last_round` switch detaches the first update before the second. The residual path from the initial state remains. In a fixed synthetic core the forward sum was identical while the input gradient norm for squared slot output fell from 0.01860 to 0.00304. The full delayed-link loss is consistent with damaged temporal credit assignment. This probe cannot prove that mechanism.

**The optimization objective can hide the failure.** [WM2, lines 625–719](../../developmental_ai/world_model/wm2.py) combines reconstruction, one-step and horizon errors with other losses. The logged `kl` in this path is a prediction error. A lower aggregate number can coexist with an unusable representation. Gradient clipping precedes Adam. The experimental cap then shortens an already-applied parameter displacement in [lesson_watch.py](../../tools/devworld/lesson_watch.py). Adam's moments have already changed. That is a plausible source of repeated pressure after a spike. The old result does not establish it. Record the actual parameter displacement separately from gradient norm and the nominal learning rate.

**A pair is the experimental unit.** For the current five-pair eye screen, the documented chance estimate is sensible under an independent equal-rate null. Enumerating two independent binomial counts gives a sight-only pass probability of 13.38% when both see with probability 0.6 and 6.18% at 0.4. A perfect intervention facing controls at 0.6 can clear the improvement bar only 66.30% of the time. Actual twins share a seed. Report both directions of discordance and all five distance deltas. Do not present those illustrative probabilities as measured error rates. A ceiling is inconclusive, not evidence against the intervention.

## 4. Recommended experiments, in spending order

All entries below are proposals. Freeze metrics, budgets, exclusions and independent test data **before** running each candidate. Use existing checkpoints first. Keep all labels, masks and interventions evaluator-only. Use paired random streams, preserve failed attempts, count training decisions and optimizer updates separately, and report elapsed time and peak memory. Start from a measured baseline and change one mechanism at a time.

| Priority | Test and system | Comparison and decision |
|---|---|---|
| 0 | **Reader fault injection**, CPU | Reproduce §2 with the existing fixtures. Confirm the old false decisions first. Require an explicit inconclusive result for missing comparisons, a closed dry gate on collapse, and identical scores on complete historical records. Block promotion on any discrepancy. |
| 1 | **Read jobs 1493 and 1492 independently**, no retraining | Recompute thresholds from source files and reconcile paths, treatment metadata, counts, per-seed distances and failures with Slurm. Keep the pre-registered verdict. If missing data change the reach conclusion, mark advancement unresolved. |
| 2 | **Trace what predicts the lamp**, saved seed-11 brains | Replay identical held-out action sequences under intact pictures, dark lamp, masked arm with lamp intact, shuffled whole frames and constant images. Separately permute the supplied action history while keeping recorded pictures fixed. Compare lawful and noisy forecasts, decoded arm location and slot differences at horizons 1, 4 and 8. Include an unchanged-input duplicate and equal-area irrelevant mask. |
| 3 | **Locate the first loss of vision**, saved snapshots | Sample a stuck life, a late-seeing life and a collapse trajectory before and after onset. With fixed paired scenes record encoder response, post-normalization response, slot response, decoder response and touch-cost ranking. Fit identical lightweight probes on disjoint target positions. Include a random encoder, shuffled targets, transparent ball and pixel-only reference. |
| 4 | **Separate display from action**, saved whole brains | Compare the same reaching exam with the lived touch reader, a freshly fitted reader on frozen slots, and the existing told-posture diagnostic. Record initial, closest and final distance, contact, first contact time, overshoot and action saturation. Use the same target and action-noise IDs. |
| 5 | **Separate stability from speed**, only after §8.27 | If the smaller step preserves sight but misses the link, preserve that miss. On one predeclared failing history compare a bounded continuation against an equal-length baseline continuation, with optimizer state intact. Sample the link curve on a validation set, reserve the final exam. Stop if both remain flat beyond baseline variability. |
| 6 | **Test a single repair across tasks**, fresh tree | Only a candidate that survives the diagnostic should receive the original full stability panel, a paired reaching screen, the 32,768-decision `basic` check and the lamp-room brightness test. Report both performance at equal experience and cost at equal wall time. |
| 7 | **Return to rich play**, only after the learner is settled | Use version 3, random first and the registered ceiling. Compare predicted information gain with the actual change on a fixed unseen set matched for arm coverage. Record goals, realized visits and subsequent learning separately. Keep the 3/3 rule. A newer world needs its own registration. |

### Interpret the diagnostic before choosing the repair

- **Action history suffices on constant pictures.** Test visually identical action sequences with different initial arm states or a small unseen physical perturbation. If prediction remains tied to the expected motion, the model is integrating actions. Make the next task require correcting that prior from a picture.
- **The ball is decodable in features but disappears in slots.** Inspect the position-to-image amplitude ratio, slot competition, attention entropy and mass assigned to empty space. Change feature fusion first. Extra decoder loss is unlikely to address this specific failure.
- **The ball survives in slots but the decoder ignores it.** Test a small frozen-slot localization reader. A strong coordinate probe beside poor reconstruction localizes the limitation downstream. Avoid declaring the entire brain blind solely from the rendered output.
- **Current slots locate the ball, imagined slots lose it.** Compare direct observations with one-, four- and eight-step open-loop forecasts and an observation-corrected rollout. Investigate the transition and planning horizon before changing the encoder.
- **A fresh reader succeeds where the lived one fails.** Measure representation drift at fixed checkpoints and cross-test readers against earlier and later encoders. Prior young-reader replacement failed in life. Repeat it only if a paired drift test explains when the mapping becomes stale.
- **A told-posture plan still fails.** Examine the planner, actuator limits and target geometry. A perception intervention cannot by itself close that gap.

## 5. Repair options, including a redesign

### A. Keep visual contrast and global context separately

**First architecture candidate if the new eye helps sight but loses brightness.** Give slots the normalized local contrast. Preserve the original per-channel spatial mean and log scale in a small separate context projection with bounded gain. Recombine only after the local projection. Initialize the new contribution at zero and prove equivalence to the opened-eye baseline before training. Keep all parameters learned from SkyBot's own experience.

Test a matched pair of pictures with the same geometry and different global illumination, another with the same global statistics and a moved small object, and a uniformly blank pair. Compare the original eye, contrast-only and the proposed split on the same batches. Reject a design that recovers brightness by again suppressing local differences or that only responds to rendering borders. An inexpensive alternative is to normalize image features **before** adding positional features and learn a bounded mixing coefficient. Do not combine both changes in the first screen.

### B. Preserve partial gradient flow instead of cutting it completely

Use a diagnostic backward path between attention rounds. For intermediate state `s`, try `stopgrad(s) + a * (s - stopgrad(s))`. The forward value stays the same. Backward strength ranges from the previous detach at zero to the full path at one. Check both endpoints against the existing implementations, including recorded CUDA execution, then try one interior value such as 0.5. Compare per-module gradient norms and update-to-weight ratios at the retained A/B/C starts.

A candidate must improve stability **and** retain delayed credit. Add a short delayed-memory positive control to the restart panel. The old restart test could pass a model that stopped learning long dependencies. Reject a candidate that merely reduces every update or fails the positive control. If a partial path still destroys the link, abandon this family before a new five-run sweep.

### C. Find the unstable subsystem before changing Adam globally

Log gradient norms, proposed and applied update norms, parameter norms, Adam second moments, nonfinite skips and feature sensitivity for the encoder, attention projections, recurrent update, dynamics and decoder separately. Keep a rolling trace ahead of a detected event so the onset is observable. Capture the same panel on calm segments. Match examples by training age and sample source.

On the repeatable CPU failure, replay one update from a saved state. Compare the untouched trajectory with a single-group learning-rate reduction on the first group to diverge. As a mechanism check only, restore that group's optimizer moments together with its parameters and compare it against restoring parameters alone. Keep batch order and random state fixed. If Adam state changes the replay but the encoder is already insensitive beforehand, investigate both causes separately. Never apply experimental rollback to a continuing brain.

### D. Replace the shortcut-prone task before replacing curiosity

Construct two visually distinguishable contexts with the **same action sequence and arm trajectory** but different lawful lamp responses. An observed cue, not the arm position alone, determines the rule. Balance context, brightness, travel cost, accessible area and noisy alternatives. Hold out cue layouts, target positions and trajectories. Verify an action-only predictor fails, a pixel-and-action reference succeeds and a shuffled-cue control fails. If these checks fail, discard the world before spending a life on it.

Then compare random with progress and an offline replay control matched for realized visits. If progress changes visitation but not held-out improvement, revise the reward estimator. If both improve equally for the same data, prioritize better exploration. If the change vanishes under coverage matching, report the benefit as data collection rather than better learning per sample.

### E. Larger redesign if the same failures survive A–C

Separate **visual encoding**, **action-conditioned prediction** and **persistent event memory** behind explicit interfaces. Train a small visual bottleneck on local changes and masked regions from the same observed frames. Predict future visual state from prior slots and actions. Maintain a slower event state across gaps. Prevent the action stream from bypassing the visual test by evaluating matched trajectories with different observed events. A predictive latent objective on the same collapsed encoder is not an independent remedy.

Start with a frozen-data prototype and identical compute budgets. Compare frozen encoder plus new memory, new encoder plus frozen memory, and unchanged WM2 before training the full composition. Require a nonconstant representation, held-out object localization, sensitivity to genuine changes, immunity to irrelevant flicker, retained delayed links and a live behavioural gain. Reject it if only a probe improves, if training requires evaluator truth, or if the benefit disappears at matched compute. Keep the old model loadable and the replacement off by default.

## 6. Release and failure handling

| Observed outcome | Recommended action |
|---|---|
| Smaller step collapses or loses sight | Keep the default. Run C on the first divergence. Do not spend a longer budget on a broken trajectory. |
| Smaller step stays calm but misses delayed prediction | Preserve the failed verdict. Use test 5 to distinguish slower learning from lost capacity. |
| Smaller step passes | Run the registered transfer checks. The lower rate still requires owner approval before a default change under §8.27. |
| Eye helps, reach is complete and within margin | Check `basic` and lamp-room performance, including brightness and the saved-eye resume path. Compare with baseline before any promotion. |
| Eye helps but reaching worsens | Run tests 3–4. Identify whether the failing stage is localization, dynamics, readout or control. |
| Eye fails, ceiling is reached or pairs are incomplete | Keep it off. Report failure, ceiling and missing evidence separately. Any harder world or changed deadline is a new question. |
| Both interventions pass separately | First run a small factorial comparison of baseline, rate alone, eye alone and both together on shared histories. Check interactions before considering a combined configuration. |

For future Slurm work, use immutable trees, one treatment change per comparison, exact configuration receipts and explicit output paths. Gate training on a cheap known-answer test. Collect reports after termination even when a worker fails. Use separate output folders for reruns. Preserve jobs 1425 and 1434 on hold pending the revised plan. The owner can decide whether the cost of a larger redesign is justified after the saved-data diagnostics.

**Stop condition for this investigation.** A useful repair must preserve what the brain already predicts, acquire the missing information on independent experience and change what SkyBot does. Passing the scoring software, lowering average loss or producing an appealing clip is insufficient evidence for that decision.

## Appendix. Verification and reproduction

Checked Slurm again at 08:28 UTC. All five rate workers were still running, no final lamp exams existed, and the eye dry job was pending. Readers 1492 and 1493 were still waiting. No intermediate training curve was used for a decision. The live scripts were `rw/q_lr.sh` and `rw/q_eyelife.sh`. Job numbers are split across `q_20261229_lr_ids.txt` and `q_20261229_eyelife_ids.txt`. The second file also lists reader 1493.

All four existing suites passed locally at the audited revision. CUDA-only sections were skipped on the CPU host. These are software checks, not program evidence. The extra synthetic checks in §2 deliberately exercise cases that the suites did not reject.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=2
venv/bin/python tests/world_model/_open_eye_smoke.py
venv/bin/python tests/world_model/_last_round_smoke.py
venv/bin/python tests/devworld/_learning_checks_smoke.py
venv/bin/python tests/devworld/_play_life_smoke.py
```

| Additional probe | How to repeat without changing a real run | Expected after repair |
|---|---|---|
| Missing baseline | In a disposable copy of [fixture I](../../tests/devworld/_learning_checks_smoke.py), call `ten()`, replace `seen` with NaN and `blind` with true in each plain final sight file. Retain the exam. Then remove one treatment record. | Preserve all valid distances. Missing identity prevents a comparison. |
| Broken rehearsal | Create the 624-lesson dry fixture, set `push[350:370] = 6` with preceding unit pushes, then call `eye_life(root, True)`. | Report onset 350 and deny release. |
| Empty quiet control | Use the §2 counts for each seed 11–13, 10,240 decisions, 20 paid progress goals, zero paid random goals, lawful forecasts 0.2 versus 0.0. Call `judge(lives, "rich")`. | Insufficient quiet observations, no pass. |
| Swapped ceiling | Use three calm random folders with 2,000 complete pushes each, correct game configs and the wrong embedded identities specified in §2. Invoke `ceiling --toys rich`. | Invalid record before any ceiling decision. |
| Input routing | CPU, one thread, Torch seed 7, `WM2Core(2, proprio_dim=4).eval()`, two rows, eight steps. Share Gaussian actions and image embeddings, vary only the final four channels. Compare scene state, slots and decoded images. | Reproduce the documented route. Repeat with a separately configured scene token as a positive control before generalizing. |

The report proposes fixes. It does not certify a corrected reader, an observed failure in an unfinished job, a new default or a verified learning improvement.

## 7. What was done about it (2026-12-29)

Owner, 2026-12-29: "Follow its recommended and record the documents, do the fixes, and run more tests. If there is something that would seriously harm something or would outright not work or go against the goal of the project, please push back."

**The audit is right on every fault in §2.** The four false decisions were run on the old code (commit `3728213`) and all four happen: five broken twins count as 1.0 m each and reaching passes; a dry life that collapsed at lesson 350 opens the gate; three wrongly labelled lives call a ceiling; no quiet goal at all gives a clean pass. Each now has a case in the suites. No finished result changes: five recorded reports (`stability`, `round`, `vision`, `harder`, `eye`) come out identical with the new code, and 43 kept studies give the same collapse lessons.

| Finding | Done | Where |
|---|---|---|
| Reaching passed without a baseline | Compared pair by pair; a good exam is kept whatever the sight; one missing distance makes it "indeterminate" and nothing advances; nothing is filled in | `learning_checks.py` `one_life`, `eye_life` |
| "Read" meant "passed" | `complete`, `verdict`, `advance` are apart; only `--decide` gives permission; a collapsed dry life denies it; reports are made however the lives end | the same; [GOV-038](../governance/gov-038-learning-efficiency-plan.md) 3.18 |
| "Knows it from the feel of the hand" | Withdrawn, and asked properly: it is the movements alone, 3 of 3 brains | GOV-038 3.19, `lamp_trace.py` |
| Empty quiet control, swapped ceiling | No quiet goal in the control = inconclusive, with the counts shown; `ceiling` and `score` use one check of a life, its label included | `play_life.py` |
| Weights saved without their record | Such weights are put beside the last good pair under another name (`world_model_without_record.pt`): nothing learned is lost, nothing unreadable wakes as a brain, and a whole save is not sealed. An `open_eye` that is neither true nor false is refused | `developmental_loop.py` |
| Rounded evidence | `sight.py` keeps the two raw numbers, the reaching probe each ball's raw distances and seed; a study's log keeps its command, tree and optimizer settings | `seen_raw`, `raw`, `how` |

**My mending needed mending.** A second cold review of the changes above found nine faults, two of which could have cost or turned a result: the reader could not write its report for exactly the broken brains it was mended for, and one refused lesson counted as blindness. A drive that chases only the flicker had also become "inconclusive" where it must fail. All nine are mended, each serious one with a case in the suites (GOV-038 3.18).

The queue was changed before any life had started: jobs 1480 to 1493 and 1494 to 1507 were cancelled unlived; the third queue is on tree `eyelife3_20261229_code` (`runs/q_20261229_eyelife3_ids.txt`). The five smaller-step studies were not touched.

**Not done, and why:**

- **A second system of whole saves (§2, P1).** `loop.whole_save` already does it: a new folder, fingerprints, a check, then the switch, the last good save kept (GOV-040 G1 to G3 pass). It is off by default and is meant for the permanent brain. What remains is that ordinary throwaway lives write files one by one; the guard above covers the case that could hurt.
- **Test 4 (display against action).** Already answered for eight kept brains: own reader, a reader taught afresh, told posture, all on the same balls (GOV-038 3.9.19-3.9.20). It is asked again only if the opened eye helps sight and reaching gets worse.
- **Test 3 (where sight is lost).** Mostly answered in GOV-038 3.17: between the eye and the slots. Probes at more stages would not change the next step while the ten eye lives are waiting.
- **Tests 5 to 7, repairs A, B and C.** Each depends on a result that is not in. A only if the opened eye helps but brightness is lost; B and C only if the smaller step fails. Starting them now would spend the card on answers that may not be needed.
- **Repair D, a world where only a picture tells the rule.** Good, and the most useful idea of the audit. It waits for a brain that sees; a blind one would fail it for a reason already known.
- **Repair E, the larger redesign.** Not now. It would replace the eye, the prediction and the memory at once, so that nothing could be told from the outcome. It stays the road if A to C fail.

**Corrected (2026-12-29, after CodeRabbit's review of pull request #5):** "nothing learned is lost" in the table above was not true with `loop.whole_save` on: the next waking replaced the folder and the weights beside it with it. They are now moved to `rescued/` first ([GOV-040](../governance/gov-040-ready-for-birth-plan.md) section 4). With the switch off (every life so far) the sentence held.

**A limit that goes with every item:** masks, true positions and lamp colours are for the examiner only. None of it may reach a brain or its lessons.
