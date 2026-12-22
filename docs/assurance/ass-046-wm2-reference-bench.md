# WM2 reference bench: which world-model design learns infant physics from SkyBot's own clips?

> **Document control:** [ASS-046](../README.md#assurance-and-evidence) · Assurance / experiment protocol · **State:** Registered 2026-12-16 before the screen · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:**
- [GOV-037](../governance/gov-037-world-model-rebuild-plan.md) phase P1; [ADR-017](../decisions/adr-017-world-model-rebuild.md);
- the owner, 2026-12-16: "start implementing and queuing as many runs as necessary ... Lets try to run multiple tests during
  individual runs to save time".

## 1. Question

D0b ([ASS-045](ass-045-d0b-novelty-control.md)) found SkyBot's world model surprised by novelty, not by broken physics
(permanence 0 of 3). Which design, trained from scratch on exactly the clips SkyBot watched:
- is surprised by impossible events beyond novelty;
- and keeps a hidden object in its state?

The answer picks what P2 builds into SkyBot.

## 2. Design

**Models** (`tools/devworld/wm_bench.py`; all from scratch, ADR-016; no actions; same encoder size):

| Model | Representation | Trained to | Surprise read (primary) |
|---|---|---|---|
| `pixel` | whole scene, GRU h + categorical z (a miniature of SkyBot's RSSM) | redraw frames (64 x 64) + balanced KL | KL(posterior or prior), SkyBot's D0 instrument |
| `latent` | whole scene, GRU h | predict a slow encoder's embedding 1 and 8 steps ahead (open loop) | 1-step latent prediction error |
| `slots` | 5 tracked slots with a presence gate, transformer dynamics | redraw the 32 x 32 frame + predict 32 x 32 frames 1 and 8 steps ahead | low-res error of the frame decoded from the slots predicted before it was seen |
| `slotlat` | as `slots` | redraw 32 x 32 (weight 1.0 -> 0.2) + predict its own later slots 1 and 8 steps ahead | as `slots` |

**Data:**
- Training: the D0 clip set's 500 training clips (`/srv/openmc/skybot/devworld/d0_clips_20261206.npz`), the clips
  SkyBot watched.
- Tests:
  - its 100 held-out possible/impossible pairs;
  - the D0b novel set (60 pairs: impossible vs possible-but-never-watched, `d0b_clips_20261215.npz`);
  - the evaluator truths per clip (`d0_pos_20261216b.npz`: x per frame, colour, speed; physics only, never a learner input).

**Runs:**
- Seeds 1-3 per model; 15,000 steps (batch 16 windows of 20 frames; open-loop horizon K = 8).
- Code tree `wm2_20261216c_code` (section 6); job script `rw/wm_bench.sbatch`; prefix `wmb`.

**Many tests per run** (GOV-037 section 8): every run reads all measures at steps 0, 100, 500, 2,000, 6,000 and 15,000.
- Step 0 is its own untrained reference U.
- Step 100 is SkyBot's D0 exposure (about 32,000 frames, 1.6 passes over the clips).

## 3. Measures (all at the FINAL readout unless stated)

- **M1 D0b rate P:** the share of novel-control pairs whose impossible clip is more surprising, by the primary surprise
  in the 10 frames from onset; per event (permanence, support, gravity) and overall.
- **M2 Untrained reference U:** the same at step 0.
- **M3 Hidden object:** a DeepSets probe trained on the training clips' states; scored on held-out possible clips while the
  ball is fully hidden behind a screen (permanence, continuity):
  - colour accuracy (4 colours, chance 0.25);
  - speed R^2 (across clips).

  Neither can be read from elapsed time; position correlation is reported but not used.
- **Also reported:**
  - D0 VoE per event;
  - the secondary surprise readouts (`pixel` model: low-res predicted frame; slot models: per-slot state error);
  - effect counters (`latent`: embedding spread; slot models: slots in use and gate scale).

**Instrument checks** (a seed failing one is not read; it is recorded):
- I-1 (amended before the screen, section 6): at step 0 the same probe on the raw frame reads the visible colour >= 0.90
  and the hidden colour <= 0.40. Otherwise the probe or the truths are faulty, or the hidden measure leaks.
- I-2: `latent` embedding spread > 0.1. Otherwise it collapsed.
- I-3: slot models use >= 2 slots. Otherwise there is no object split.

## 4. Pass rules (registered)

- **Physics seed:** at the final readout:
  - P(all) >= 0.70;
  - P(permanence) >= 0.70;
  - P(all) - U(all) >= 0.20.
- **Holding seed:** hidden colour accuracy >= 0.60 and >= its step-0 value + 0.20, AND hidden speed R^2 >= 0.30 and >=
  its step-0 value + 0.20.
- **A design passes** if it has physics seeds in >= 2 of 3 valid seeds; holding is reported the same way and breaks ties.

**Decision rule for P2:**
1. `slotlat` passes: build `slotlat` (GOV-037's planned design).
2. Several pass: prefer `slotlat` > `slots` > `latent`, unless another design's mean P(permanence) is higher by >= 0.10.
3. Only `slots` passes: build `slots`; record that abstract prediction added nothing here.
4. Only `latent` passes: build the whole-scene latent model now; slots are re-tested with actions in P5.
5. `pixel` passes too: the bench differs from SkyBot's D0 (more training). Read the step-100 readout (SkyBot's exposure)
   as the comparison, and prefer a design that passes at fewer steps.
6. None passes: P1b (GOV-037: longer K, more watching, the motion target), registered before it runs.

## 5. Predictions (recorded before the screen)

- **P-B1** (instrument): `pixel` at step 100 reproduces D0b's pattern: P(gravity) >= 0.70 and P(permanence) <= 0.30.
- **P-B2:** `slotlat` passes physics in >= 2 of 3 seeds.
- **P-B3:** hidden colour accuracy ranks `slotlat` >= `slots` > `latent` > `pixel` (seed means).
- **P-B4:** `latent` does not pass P(permanence) >= 0.70 (nothing forces a whole-scene model to keep the hidden ball).
- **Honest expectation:** P-B2 is the least certain. From-scratch slot binding on 500 clips is not established anywhere.

## 6. Dry runs

**2026-12-16, tree `wm2_20261216_code`** (300 steps, readouts at 0 and 150):
- Under Slurm at 900 MB the dry run was killed (rc 137 at 1.45 GB). Slurm enforces `--mem`; ASS-013 section 50.
- Rerun directly on `main` at low priority beside F-1:
  - every design ran and wrote every measure;
  - peak RSS 2.7-2.9 GB, so the job requests 3,500 MB;
  - time per step on the shared GPU: `pixel` and `latent` about 0.06 s, `slots` about 0.32 s.

  Estimated full screen: about 3 h per seed set, about 5 h at two at a time.
- Defect found and fixed before the screen: the first hidden probe scored position R^2 over hidden frames. There the
  ball's position varies little and is explained by elapsed time, so the R^2 swung wildly (-0.3 to -80). The probe now
  reads colour and speed (tree `wm2_20261216b_code`; contract E of `tests/devworld/_wm_bench_smoke.py`, with a falsifier).

**Tree b dry run (2026-12-16) and an amendment made before the screen:**
- The colour truths were checked against the rendered clips: 200 of 200 agree.
- Even so, the `pixel` model could not read a VISIBLE ball's colour (0.21), and neither could anything at chance. So the
  registered I-1 ("the model reads the visible colour >= 0.90") would have voided exactly the model that loses small
  detail (ASS-041's finding). It tested the model, not the instrument.
- **I-1 now tests the instrument.** At step 0 the same probe reads the frame itself (16 x 16 x 3):
  - I-1: it must read the visible colour >= 0.90;
  - I-1b: it must NOT read the hidden colour (<= 0.40), which shows the hidden measure does not leak.

  Measured on the real clips: 1.00 visible, 0.20 hidden.
- "Visible" frames are now those with the ball fully in the open and in view (`in_open`). Before, they included frames
  with the ball outside the camera's view.
- A model's own visible-colour read is reported, not gated.
- Tree `wm2_20261216c_code` (commit b65be74) carries this; the screen runs on it.
- The slot models used all 5 slots and ran at about 0.34 s a step.

These numbers are dry-run checks of the instrument, not results.

## 7. Results

(appended; never edited into the sections above)

### 7.1 Screen read (2026-12-16; job 735, tree `wm2_20261216c_code`, `runs/wmb_*`, reader output `runs/wmb_check.json`)

**Registered verdict: NONE PASSES -> P1b.** No design has a physics seed at the final readout.

| Design | Valid | Final P(perm) / P(all) per seed | U(all) | Hidden colour / speed R^2 per seed | Holding |
|---|---|---|---|---|---|
| `pixel` | 3 | 0.00/0.00, 0.00/0.00, 0.00/0.37 | 0.47, 0.68, 0.37 | 0.20/-0.02, 0.20/-0.03, 0.97/0.77 | 1 of 3 |
| `latent` | 3 | 0.00/0.43, 0.15/0.53, 0.00/0.45 | 0.48, 0.37, 0.07 | 0.95/0.81, 0.65/0.90, 0.99/0.83 | 3 of 3 |
| `slots` | 3 | 0.00/0.57, 0.00/0.60, 0.35/0.77 | 0.02, 0.05, 0.07 | 0.50/0.25, 0.89/0.42, 0.49/0.57 | 1 of 3 |
| `slotlat` | **0** | void: non-finite loss at steps 1,638 / 1,095 / 2,075 | | | |

Instrument checks passed in every completed run (I-1 1.00 / I-1b 0.20; I-2 `latent` spread 0.81-0.85; I-3 5 slots).

**`slotlat` diverged in all 3 seeds (a defect of the bench, not a reading of the design).** The loss rose from about 3
to 10^6-10^8 within 250 steps before going non-finite. Its slot-space loss divides by the target slots' own variance
(floor 1e-4) and rolls the dynamics open-loop 8 steps on unbounded slot vectors; nothing bounds either. P-B2 is
therefore not read, and the registered decision rule cannot rank `slotlat`.

**Predictions:**
- P-B1 NOT met: `pixel` at step 100 P(perm) 0.35 / 0.40 / 0.40 (bar <= 0.30); gravity 0.90 / 0.00 / 0.95. Two of its
  three seeds then failed to train (final loss 114 and 97 against 3.1; visible colour 0.21 / 0.19; D0 VoE 0.00): the
  KL readout of a collapsed model.
- P-B2 not read (above).
- P-B3 NOT met: hidden colour seed means `latent` 0.86 > `slots` 0.63 > `pixel` 0.46.
- P-B4 met: `latent` P(perm) 0.00 / 0.15 / 0.00.

**Descriptive (not a claim; registered rules read the final step only).** The slot model passes the physics bars
(P(all) >= 0.70, P(perm) >= 0.70, over U by >= 0.20) at an EARLIER readout in every seed, then loses it:

| `slots` seed | step 500 | step 2,000 | step 6,000 | step 15,000 |
|---|---|---|---|---|
| 1 | 1.00 / 1.00 | 0.95 / 0.98 | 0.55 / 0.80 | 0.00 / 0.57 |
| 2 | 0.85 / 0.70 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.60 |
| 3 | 0.80 / 0.93 | 0.15 / 0.72 | 1.00 / 1.00 | 0.35 / 0.77 |

(P(perm) / P(all).) `latent` reaches P(perm) 1.00 at step 100 in all 3 seeds, then 0.00 by step 2,000; its D0 VoE
against the WATCHED distribution stays 1.00 on every event at the end. 15,000 steps of 16 windows is about 480 passes over
500 clips. Leading hypothesis (untested): with so few clips, longer training memorises them, and a memorised model is
surprised by anything unwatched, which is D0b's "novelty, not physics" signature. An infant never sees one clip 480 times.
This is what P1b's "more watching (new clips)" tests; a design that only passes when stopped early is not usable by a
lifelong learner, so early stopping is NOT an option.

## 8. P1b: more watching (registered 2026-12-16, before any run)

**Why this follow-up first.** GOV-037 lists three P1b follow-ups: longer K, more watching (new clips), the motion
target. Section 7.1's data point at one of them: every slot seed passed the physics bars at an earlier readout and lost
them with more passes over the same 500 clips, and `latent` did the same at step 100. More watching is the follow-up that
tests this directly. Longer K and the motion target wait for this answer (one question per wave).

**One difference from the screen: the training data.**
- Each run trains on a stream of 15,000 FRESH possible clips (3,000 per event; seeds 300000+, disjoint from the D0
  training and probe seeds), rendered once by `wm_bench.py stream` and read as a memory map. That is about 16 windows
  per clip over the run, against about 480 in section 7.
- Everything else is as in sections 2 to 4: the same four designs, seeds 1-3, 15,000 steps, readouts and probes.
  - The hidden probe is still fitted on the 500 D0 training clips.
  - The D0 / D0b test clips are unchanged.
- `slotlat` also carries the stability fix from section 7.1: its slot-space loss compares per-slot LayerNormed slots,
  which is bounded. Contract G of `tests/devworld/_wm_bench_smoke.py` checks this, with the first loss as its falsifier.
  It has no valid section 7 baseline, so this is not a second difference against one.
- Code tree `wm2_20261216d_code`; prefix `wmbs`; `STREAM=/workspace/devai/devworld_stream/p1b_stream_15000.npy`.
  `main` only, since the stream is on `main`'s disk.

**Stability gate (dry, before the screen).** `slotlat` seeds 1-3, 2,500 steps on the stream, readout at step 0 and the
end (prefix `wmbsdry`). In section 7 all three diverged by step 2,075. The screen is queued `afterok` on all three, so
one non-finite loss (rc 3) stops it, and that is recorded here.

**Pass rules and decision rule:** exactly section 4, read at the final step by `wm_bench_check.py --prefix wmbs`.

**Predictions (before any run):**
- **P-C1:** `slots` passes physics in >= 2 of 3 seeds on the stream (memorisation explained section 7's loss).
- **P-C2:** `slotlat` completes 3 of 3 and passes physics in >= 2 of 3.
- **P-C3:** `pixel` still has no physics seed. If it passes, data, not the design, was the main cause: decision rule 5
  applies, and SkyBot's own D0 watching (500 clips) is suspect too.
- **P-C4 (descriptive):** in >= 2 of 3 `slots` seeds, P(perm) falls by less than 0.5 from its best readout to the final.
- **If none passes:** longer K and then the motion target, each registered here before it runs.

**Queue order (the owner wants P0 first wherever it would change WM2's results).** F-2's tours do not touch the bench (it
has no policy), and P1b is the critical path to P2. So F-2's remaining tours (741-743) wait for this screen; the two
running tours (739, 740) are not touched.

**Queued (2026-12-16):**
- The stream is rendered on `main` (about 93 s per 1,000 clips).
- Stability dry: job 753 (`slotlat` seeds 1-3).
- Screen: job 754 (12 runs, 3 at a time), `afterok:753`.
- F-2 tours 741-743: now `afterany:754`.

### 8.1 P1b read (2026-12-16; dry 753, screen 754, `runs/wmbs_*`, `runs/wmbs_check.json`)

**Stability gate passed:** `slotlat` completed 2,500 steps in 3 of 3 seeds (rc 0), and then all 12 screen runs completed.

**Registered verdict: NONE PASSES.** P-C1 not met, P-C2 not met (completes 3 of 3, physics 0 of 3), P-C3 met, P-C4 not met.

| Design | Physics seeds | Final P(perm) / P(all) per seed | Holding |
|---|---|---|---|
| `pixel` | 0 | 0.00/0.00, 0.00/0.00, 0.00/0.03 | 0 of 3 |
| `latent` | 0 | 0.00/0.42, 0.00/0.65, 0.00/0.40 | 2 of 3 (speed R^2 0.90-0.94) |
| `slots` | 1 (seed 2) | 0.00/0.52, 0.75/0.90, 0.35/0.70 | 1 of 3 |
| `slotlat` | 0 | 0.25/0.43, 0.10/0.65, 0.00/0.67 | 0 of 3 (hidden colour at chance) |

- Fresh clips did not stop the swings: `slots` P(perm) across readouts still moves between 0.0 and 1.0 (seed 1: 0.00,
  1.00, 0.95, 0.00 at steps 500 / 2,000 / 6,000 / 15,000). So the memorisation hypothesis of 7.1 is NOT supported.
- Gravity is 1.00 in every completed `latent` / `slots` / `slotlat` seed; support varies; permanence is the failing event.
- Resources: peak RSS 7.0-8.5 GB per run against a 3,500 MB request, with no job killed. That RSS includes the memory-mapped
  stream's file pages, which the kernel can reclaim; anonymous memory is as in section 6.

**Instrument finding (measured on the clip files, after the read):** in the D0b permanence pairs, the impossible clip (the
ball vanishes while hidden) and its novel twin (the ball slows and stops while hidden) are pixel-identical throughout
the 10-frame window the measure reads: mean absolute difference 0.000, and no pixel differs. They differ only BEFORE the
onset (0.77), where the novel twin visibly slows. Every other compared pair differs inside the window (D0b support
2.57, gravity 1.76; D0 permanence 0.49).

- So D0b permanence can only be passed by a model that carries the ball's MOTION through the hiding and expects it to
  come back out (the constant-speed ball should re-emerge inside the window; the slowed one should not). It is a
  memory-based test, valid in principle, and the hardest one in the set.
- A model that does not carry the motion sees identical frames in both clips. Its surprise gap is then a near-tie, and
  the share of pairs with gap > 0 flips as a block between 0 and 1. This matches the swings in 7.1 and here.
- The same holds for ASS-045's SkyBot permanence reading (0.00 in 3 of 3); its support and gravity readings are unaffected.
- Consequence for the pass rule: P(perm) >= 0.70 as a share is fragile on near-ties. A measure that separates "expects
  re-emergence" from noise needs the size of the gap against an A/A reference (the novel twin against itself gives an
  exact tie by construction), not only its sign. Changing the measure is a registration change, so nothing is re-read
  under a new rule until it is registered (owner's call, recorded 2026-12-16).

### 8.2 Permanence by gap size: re-read registered (2026-12-16, before any re-read; owner: "Fix measure, re-read")

**Why.** 8.1: in D0b permanence, the impossible clip and its novel twin are pixel-identical inside the read window, so a
share of pairs with gap > 0 counts near-ties. The new rule asks that the gap be consistent AND large compared with the
model's own surprise there.

**Measure (tool `tools/devworld/wm_bench_reread.py`; primary surprise; the same 10-frame window from onset):**
- Per permanence pair i (20 pairs): gap_i = mean window surprise (impossible) - mean window surprise (novel twin).
- scale = the mean, over those pairs, of the novel twin's mean window surprise; rel = mean(gap) / scale.
- **Permanence passes** if at least 15 of 20 gaps are > 0 (one-sided sign test p = 0.021) AND rel >= 0.10.
- Support and gravity keep the share measure, since their clips differ inside the window (8.1): each >= 0.70.

**Physics seed (v2), all at the final model:**
- permanence passes;
- P(support) >= 0.70 and P(gravity) >= 0.70;
- the untrained model of the same seed (rebuilt from the seed; `train` seeds torch before `build`) does NOT pass
  permanence, and mean(P(support), P(gravity)) exceeds the untrained value by >= 0.20.

A design passes with physics seeds in >= 2 of 3 valid seeds, as before. Decision order as in section 4.

**Read on both sets:** `wmb_*` (section 7, 500 clips) and `wmbs_*` (section 8, 15,000 clips), final models only (the
only ones saved). `slotlat` in `wmb_*` has no final model (diverged) and is not read.

**Status: exploratory.** The rule was written after seeing 8.1, though before any re-read. A design that passes is
therefore confirmed on fresh seeds 4-6 (the same stream, the same rule, registered here now) before P2 builds it.
If nothing passes, the next step is longer K (section 8), read by this rule.

**Instrument check, before the verdicts are read:**
- each model's D0b novel twin scored against ITSELF gives gap 0 in every pair (the tool must report exact ties as not
  > 0);
- the re-read share for support and gravity matches the run's own final `bench.json` readout within 0.05. Differences
  come from the pixel model's sampling; a larger difference means the reload is wrong.

### 8.3 Re-read by 8.2 (2026-12-16; job 769, `runs/wmb_reread82.json`, `runs/wmbs_reread82.json`)

**Instrument checks passed in every model** (A/A: 0 positive gaps; support/gravity shares equal to each run's own final
readout). **Verdict: no design passes in either set; no physics seed at all.**

Permanence by gap size (rel = mean gap / the model's own surprise on the novel twin; bar >= 15 of 20 positive AND rel >= 0.10):

| Design | 500 clips (`wmb`): positive / rel per seed | 15,000 clips (`wmbs`): positive / rel per seed |
|---|---|---|
| `pixel` | 0/0.00, 0/0.00, 0/-0.28 | 0/0.00, 0/0.00, 0/0.00 |
| `latent` | 0/-0.24, 3/-0.13, 0/-0.25 | 0/-0.28, 0/-0.25, 0/-0.24 |
| `slots` | 0/-0.02, 0/-0.11, 7/+0.02 | 0/-0.13, 15/+0.06, 7/+0.01 |
| `slotlat` | (no final model) | 0/0.00, 12/0.00, 5/0.00 |

- No design expects the hidden ball to come back out. Where the sign is consistent, it is the WRONG way: `latent` is about
  25 % LESS surprised when a constant-speed ball fails to re-emerge than when a slowed ball does not, in 6 of 6 models,
  although it holds the ball's speed in its state (probe R^2 0.81-0.94).
- 8.1's single `slots` physics seed (`wmbs` seed 2, share 0.75) was a near-tie: 15 of 20 positive at rel 0.06.
- So "novelty, not physics" (ASS-045) holds for every design at K = 8: the motion is stored, but the predictor does not
  use it to predict re-emergence.

### 8.4 Longer K (registered 2026-12-16, before any run; the step 8 and 8.2 name)

- **One difference from 8 (the stream screen): open-loop horizon K = 16, against 8.** The read window is 10 frames from
  onset, and the D0 possible ball re-emerges inside it (8.1: D0 permanence differs there). At K = 8 the predictor is
  never trained to carry an unobserved ball as long as it stays hidden; at 16 it is.
- Designs `latent`, `slots`, `slotlat` (`pixel` has no open-loop term); seeds 1-3; the stream; 15,000 steps; window
  20; tree `wm2_20261216e_code`; prefix `wmbk16`.
- Read by 8.2's rule (`wm_bench_reread.py --prefix wmbk16`), with the section 4 reader reported beside it.
  Exploratory as 8.2 says: a passing design is confirmed on seeds 4-6 before P2.
- **Prediction P-K1:** at least one slot design passes permanence by 8.2 in >= 2 of 3 seeds. Honest expectation: uncertain.
- **If nothing passes:** next is the motion target (GOV-037 C-3b). If that fails too, the bench says these designs do not
  learn permanence from watching alone at this scale. ADR-015's path then moves permanence to P5, where SkyBot acts on
  hidden objects (an infant's permanence also follows reaching). That move is the owner's call.

### 8.4.1 Run record: one run lost to GPU memory (2026-12-17, recorded before the rerun)

8 of the 9 runs of job 771 completed (15,000 steps, `model.pt` saved). `wmbk16_slots_s3` failed after 16 s with
`torch.OutOfMemoryError: CUDA out of memory` (GPU 7.61 GiB, 6.69 MiB free; two other bench processes held 3.58 and
1.29 GiB). The re-read job 773 therefore never started (`DependencyNeverSatisfied`). Cause, my defect: the bench was sized
at three at a time on `main` from K = 8's footprint, and the dry run (770) ran its three designs one at a time, so it never
measured VRAM at K = 16 with three running together. K = 16 doubles the open-loop rollout per step. Not gaming or AI mode
(GPU otherwise empty; the gaming log has no entry since 2026-12-15). Fix: the failed folder kept as
`runs/wmbk16_slots_s3_oom_20261217` (never read); the same task rerun ALONE (job 783, array index 7, identical settings;
3.7 GiB on the GPU at start), re-read requeued as job 784 behind it. No setting or rule changed. Lesson for later waves:
a dry run measures peak VRAM at the wave's concurrency, not one job at a time.

### 8.5 Longer K read (2026-12-17; jobs 770, 771 + 783, re-read 784, `runs/wmbk16_reread82.json`): NO design passes

Read by 8.2's rule, as registered. Every model valid (A/A gives no positive gap; support and gravity match the run's own
final readout within 0.05). Physics seeds: 0 of 3 in every design; `passing` empty, no build candidate.

| Design, seed | Permanence gaps > 0 (of 20) | rel | Novel-window scale | Support | Gravity |
|---|---|---|---|---|---|
| `latent` 1 / 2 / 3 | 0 / 5 / 0 | -0.18 / -0.12 / -0.21 | 0.89 / 0.63 / 0.94 | 0.35 / 0.45 / 0.75 | 1.0 x3 |
| `slots` 1 / 2 / 3 | 0 / 0 / 0 | -0.09 / -0.16 / -0.03 | 5e-05 to 8e-05 | 0.85 / 1.00 / 0.95 | 1.0 x3 |
| `slotlat` 1 / 2 / 3 | 4 / 0 / 0 | 0.00 / 0.00 / 0.00 | 6e-05 / 0.007 / 7e-05 | 1.00 / 0.00 / 0.90 | 1.0 x3 |

**P-K1 not met.** Doubling the open-loop horizon did not make any design expect the hidden ball to re-emerge.
Descriptive: `latent` stays the wrong way in 3 of 3 (as at K = 8, 6 of 6): less surprised when the ball fails to return.
The slot designs' surprise in the read window is near zero for both clips (scale about 1e-4 of `latent`'s): they predict
an empty screen and are not wrong about the impossible clip either; where a gap shows it is negative. Gravity 1.0 in all 9.
`slotlat` seed 2 support 0.00 (one seed; not examined). By 8.4's branch the next step is the motion target (GOV-037 C-3b),
registered before it runs; if it also fails, moving permanence to P5 (acting on hidden objects) is the owner's call.

## 9. The motion target (registered 2026-12-17, before any run; owner: "go ahead and build the motion target test")

8.4's branch after 8.5 (no design passes at K = 16): GOV-037 C-3b, motion as the training signal.

- **One difference from section 8 (the stream screen, K = 8):** `--target motion`. In `slots` and `slotlat`, every pixel
  target becomes the low-res frame change, 0.5 + 0.5 x (frame t - frame t-1), where 0.5 means no change. That covers the
  reconstruction, the 1-step and K-step predictions, and the surprise readout. The input stays the colour frames.
- **Why this could matter (from 8.3 and 8.5):**
  - Under the colour target, the hidden ball is a tiny share of the loss; the slot designs' window surprise is about 1e-4
    and an empty-screen prediction is never wrong.
  - Under the motion target, the background and screens drop out of the target. The moving ball is nearly all of it, and
    its re-emergence is a large share.
  - The surprise then reads "motion expected where none appears", which is the violation of expectation itself, not the
    amount of scene.
- **Cost:** a still object is invisible to the target. Support, where an object rests, may read worse; this is
  descriptive and not in the rule.
- **Not run:**
  - `latent`: its target is its own encoder, not pixels, so there is no frame target to swap; C-3b is defined for the
    slot module.
  - `pixel`: no open-loop term.
- **Settings:**
  - designs `slots`, `slotlat`; seeds 1-3; the stream; 15,000 steps; window 20; K = 8;
  - tree `wm2_20261217a_code` (parent `wm2_20261216e_code` plus this change); prefix `wmbm`;
  - three at a time on `main`.
- **Equivalence:** the default (`colour`) gives byte-identical losses and surprise to the parent code for all four
  designs (cross-version check, same seed). Contracts `_wm_bench_smoke` I and `_wm_bench_reread_smoke` E. The falsifiers:
  - the motion loss must differ from colour on moving input;
  - the re-read must rebuild with the run's recorded target.
- **Dry run first, and it measures at the wave's concurrency (8.4.1's lesson):**
  - 200 steps, `slots` seeds 1-2 and `slotlat` seed 1, all three at once on `main`;
  - each records peak GPU memory (`nvidia-smi` beside the job);
  - effect check: `bench.json` `target` = `motion` and `job.txt` `target=motion` in every run, and a finite loss.
  - The screen waits on it.
- **Read** by 8.2's rule (`wm_bench_reread.py --prefix wmbm`), with section 4's reader beside it. Exploratory as 8.2
  says: a passing design is confirmed on seeds 4-6 before P2.
- **Prediction P-M1:** at least one slot design passes permanence by 8.2 in at least 2 of 3 seeds.
  - Honest expectation: unlikely. 8.1 showed the test is memory-only: the clips are identical after onset, so a motion
    target helps only if the slots carry the ball's motion while it is hidden, which no design has shown.
- **If it passes:** confirm on seeds 4-6.
- **If nothing passes:** per 8.4, the bench has tried longer horizons, more watching and the motion target. These
  designs do not learn permanence from watching alone at this scale. Moving permanence to P5 (acting on hidden objects)
  is the owner's call; no further watching variant runs without it.

### 9.1 Build and queue record (2026-12-17)

- **Build defect, mine (recorded before the rebuild):** the first snapshot `wm2_20261217a_code` received no files. I
  passed the five file names to `tar` as one unquoted zsh variable, zsh did not split it, and the ship was empty (CLAUDE.md
  section 4, "zsh does not split an unquoted `$VAR`"). The copy of the parent and its note were written anyway, so `a` is
  an unchanged copy of `e` labelled as the change. It was never used and is kept, renamed, as
  `wm2_20261217a_code_failedbuild`.
- **Rebuilt as `wm2_20261217b_code`:** parent `e` plus the five files of commit c9219cf, shipped as one checked archive.
  - The md5 of every shipped file matches the repo.
  - Exactly those five files differ from `e`; no `._*` files.
  - `_wm_bench_smoke` (A-I) and `_wm_bench_reread_smoke` (A-E) pass on `skybot` under the shared venv.
- **Settings:** the registration names `wm2_20261217a_code`; the wave runs on `wm2_20261217b_code`. Its contents are the
  registered change exactly. Nothing else differs.
- **Queued:**
  - dry 785 (`slots` s1, s2 and `slotlat` s1, three at once, prefix `wmbmdry`), with peak GPU memory logged to
    `runs/wmbmdry_vram.csv`;
  - screen 786 (`--array=0-5%3`, after the dry), prefix `wmbm`;
  - re-read 787 (after the screen; `runs/wmbm_reread82.json`).
- **Effect check:** read on the dry before the screen's result is read. If the dry's effect check fails, the screen is
  void.

- **Dry read (job 785), effect check PASSES:**
  - all three runs: rc 0, `done`, finite loss, `bench.json` `target` = `motion`, `job.txt` `target=motion`;
  - peak GPU memory with all three running together: 6,922 of 8,151 MiB (`runs/wmbmdry_vram.csv`), so three at a time
    fits with about 1.2 GB to spare;
  - the screen (786) started on `main`, three at a time.

### 9.2 Motion-target read (2026-12-17): NO design passes; P-M1 not met

All six runs finished (`done`, `model.pt`, `target` = `motion`). Re-read 787 by the 8.2 rule, `runs/wmbm_reread82.json`:
`passing: []`, `build_candidate: null`.

| Run | Valid | Permanence gaps > 0 | rel | Novel scale | Support | Gravity |
|---|---|---|---|---|---|---|
| `slots` s1 | yes | 2 of 20 | -0.150 | 1.7e-05 | 0.00 | 1.00 |
| `slots` s2 | yes | 16 of 20 | +0.163 | 6e-06 | 0.05 | 1.00 |
| `slots` s3 | no | 17 of 20 | +0.0003 | about 0 | 0.70 (run's own readout 0.50) | 1.00 |
| `slotlat` s1 | yes | 15 of 20 | 0.00 | 0 | 0.00 | 1.00 |
| `slotlat` s2 | no | 0 of 20 | 0.00 | 0 | 0.55 (0.50) | 1.00 |
| `slotlat` s3 | no | 5 of 20 | 0.00 | 0 | 0.00 (0.50) | 1.00 |

- **Physics seeds: 0 of 3 for both designs.** No run meets support >= 0.70 together with a permanence pass.
- **One run passes the permanence part alone:** `slots` s2 (16 of 20, rel +0.163). Its support is 0.05, so it is not a
  physics seed, and 1 of 3 is not the registered 2 of 3. Descriptive only.
- **Invalid seeds** fail the instrument check "support/gravity shares match the run's final readout within 0.05". All
  three have a novel-twin surprise scale of about zero, where the shares are decided by ties and rounding, not by the
  model. The verdict does not depend on them: none of the three passes permanence with rel >= 0.10.
- **`slotlat` collapses again** (surprise scale 0 in all three seeds, as at K = 16): its prediction of its own slots gives
  no surprise signal at all, so it cannot be read on any test.
- **Gravity stays 1.00 everywhere,** as in every earlier wave: an expectation of falling is the one thing these designs
  learn by watching.

**Branch taken (section 9):** the bench has now tried a longer horizon (8.5) and the motion target (here). These designs
do not learn object permanence from watching alone at this scale. **No further watching variant runs without the owner.**
Moving permanence to P5 (acting on hidden objects) is the owner's call.

### 9.3 Owner decision: permanence moves to P5 (2026-12-17)

Owner: "go ahead and move object permanence to P5". GOV-037 section 5.1 records the amendment: the bench's gate is now
support and gravity (section 4's other physics conditions, unchanged); the permanence gap is still read as a measure;
permanence is tested by acting in P5.

**Post-hoc re-read of the runs already done, under the amended gate (descriptive, NOT a pass).** Physics seed = valid,
support >= 0.70, gravity >= 0.70, and support or gravity >= 0.20 over untrained (from the four `*_reread82.json`):

| Wave | `slots` | `slotlat` | `latent` | `pixel` |
|---|---|---|---|---|
| `wmb` (500 clips, K = 8) | **3 of 3** (support 0.70 / 0.80 / 0.95) | no readings | 0 of 3 | 0 of 3 |
| `wmbs` (stream, K = 8) | 2 of 3 (0.55 / 0.95 / 0.75) | 2 of 3 | 1 of 3 | 0 of 3 |
| `wmbk16` (stream, K = 16) | **3 of 3** (0.85 / 1.00 / 0.95) | 2 of 3 | 1 of 3 | not run |
| `wmbm` (stream, motion target) | 0 of 3 | 0 of 3 | not run | not run |

- `slots` with the colour target meets the amended gate in 8 of 9 seeds across three waves; the motion target removes
  it (support 0.00-0.05 in its valid seeds).
- **Caveats:** this rule was written after these numbers were seen, so it proposes `slots` but does not choose it. The
  untrained models' shares are often 0.00 where their surprise scale is near zero (ties), which makes "over untrained"
  easy to meet; the fresh-seed check must read the untrained scale beside the share.

**Proposed confirmation (registered now, before any run; queued only on the owner's go-ahead):** `slots`, colour
target, the stream, K = 8, 15,000 steps, window 20, fresh seeds 4-6, code tree `wm2_20261217b_code` (the default target
is byte-identical to the earlier trees, 9.1), prefix `wmbc`, re-read by 8.2's tool. **P-C2:** at least 2 of 3 seeds
meet the amended gate, with the untrained surprise scale reported. Pass: `slots` is the design P2 builds. Fail: P2 waits
and the owner decides.

### 9.4 Confirmation queue record (2026-12-17; owner: "go ahead and queue the slots confirmation")

- Screen 795 (`--array=3-5%3`, `MODEL_LIST=slots`, `TARGET=colour`, the stream, prefix `wmbc`, tree
  `wm2_20261217b_code`); `job.txt` confirms seeds 4-6, target colour, K = 8, 15,000 steps, on `main`.
- **Run lost to GPU memory (recorded before the rerun):** seed 6 failed 18 s in with `torch.OutOfMemoryError` (7.61 GiB
  total, 27 MiB free; the other two `slots` runs held 2.73 GiB each). 9.1's 6,922 MiB peak was measured on a 200-step
  dry of `slots`, `slots`, `slotlat`; three full `slots` runs together do not fit. Same lesson as 8.4.1: measure VRAM at
  the wave's exact mix, not a neighbouring one. The folder is kept as `wmbc_slots_s6_oom_20261217`.
- Seed 6 reruns alone as 799 (after 795 ends, `afterany`); the re-read 796 (which could never run) was cancelled while
  pending and requeued as 800 (`afterok:799`, `runs/wmbc_reread82.json`). Nothing else changed.

### 9.5 Confirmation read (2026-12-17; jobs 795, 799, 800): P-C2 MET, 3 of 3; `slots` is the design P2 builds

All three runs finished (`done`, `model.pt`, rc 0, target colour). Every seed is valid (A/A gives no positive gap;
shares match the run's own final readout). The re-read's `physics`/`passing` fields still apply section 4's old rule
(permanence included), so they read `False`; the amended gate (9.3) is read from its per-check fields:

| Seed | Support | Gravity | Untrained support / gravity | Untrained surprise scale | Amended gate | Permanence (measure only) |
|---|---|---|---|---|---|---|
| 4 | 0.85 | 1.00 | 0.00 / 0.00 | 0.057 | **meets** | 20 of 20 positive, rel 0.027 |
| 5 | 1.00 | 1.00 | 0.00 / 0.00 | 0.056 | **meets** | 0 of 20, rel -0.24 |
| 6 | 0.75 | 1.00 | 0.00 / 0.00 | 0.051 | **meets** | 10 of 20, rel 0.020 |

- **P-C2 met (3 of 3, bar 2 of 3).** With 9.3's post-hoc seeds, `slots` (colour target) meets the support-and-gravity
  gate in 11 of 12 seeds.
- **9.3's caveat answered:** the untrained models here have a real surprise scale (0.05-0.06, larger than the trained
  models'), so their 0.00 shares are a real "no expectation", not ties at zero.
- **Permanence stays unlearned,** as expected under GOV-037 5.1 (no seed above rel 0.10; seed 5 the wrong way). It is
  P5's question now.
- **Decision by the registered rule:** `slots` is the design P2 builds into SkyBot (GOV-037 P2).

### 9.6 What the bench does and does not measure yet (2026-12-17; descriptive, from the `wmbc` runs' `bench.json`)

D0 has five events (GOV-035 3.4): permanence, solidity, support, continuity, gravity. Only three have a never-watched
possible twin (`voe_scenes.NOVEL_EVENTS`), so only three can be read against novelty. Final readouts of `wmbc` seeds 4-6:

| Event | Novelty-controlled (D0b) | Plain D0 (impossible vs its own possible), untrained -> trained | Readable? |
|---|---|---|---|
| Gravity | yes | 0.00 -> 1.00 x3 | yes; learned (9.5) |
| Support | yes | 0.00 -> 1.00 x3 | yes; learned (9.5) |
| Permanence | yes | 1.00 -> 0.00 x3 | yes; not learned (P5's question, GOV-037 5.1) |
| Solidity | **no** | 1.00 -> 1.00 x3 | **no**: the untrained model already "passes" |
| Continuity | **no** | 1.00 -> 0.55 / 0.95 / 1.00 | **no**: the untrained model already "passes" |

- **Solidity and continuity are unmeasured, not passed.** Their impossible clips differ from the possible ones in a way
  any network notices untrained, so the plain D0 rate says nothing about learning. They need never-watched possible
  twins, as gravity and support have.
- **Per-object surprise (C-5's slot readout) is not yet a working instrument.** The novelty-controlled support share by
  slot error is 0.35 / 0.90 / 0.10 against 0.85 / 1.00 / 0.75 by the decoded frame (primary), and the plain D0 slot shares
  fall below the untrained model's. Until it is fixed, P2 reads surprise from the decoded frame; the slot readout stays a
  logged measure, not a gate or a drive input.
- **Not tested at all yet** (planned later stages, GOV-035): shape and size constancy, collisions and launching
  (causality), containment, number.

**Proposed next bench step (registered here, runs only on the owner's go-ahead): D0c, novelty twins for solidity and
continuity.** Render never-watched possible twins for the two events (a new `voe_scenes` variant, contracts first:
twin pixel-matched to its impossible clip before the onset, as 8.1 checked for permanence) and re-score the twelve saved
`slots` models (`wmb`, `wmbs`, `wmbk16`, `wmbc`) with 8.2's tool. No training; CPU nodes. P-D0c: in at least 2 of 3
`wmbc` seeds, share >= 0.70 and >= 0.20 over untrained, per event. Either way it is recorded as a measure; it does not
change P2's design choice.

### 9.7 D0c registered (2026-12-17, before any model reads it; owner: "Yes please do this, follow your recommended")

**Continuity is withdrawn from D0c.** No fair novelty twin exists for it: any possible clip that shows what the
impossible one shows (the ball goes in behind screen 1, never appears in the gap, comes out of screen 2) is
pixel-identical to the impossible clip, as 8.1 found for permanence. Its violation is visible only to a model that
tracks a hidden object, so it is read with permanence in P5 (GOV-037 5.1).

**The solidity twin (`voe_scenes` `novel`, `D0C_EVENTS`):** the wall hangs from a hinge along its top edge (a 0.03 kg
flap); the ball, pushed exactly as in the pair, swings it open, passes under it and rolls on beyond the wall, as the
impossible ball does through the solid wall. Possible, never watched, the same onset, frames identical to the impossible
clip until the onset (contract F of `tests/devworld/_voe_novel_smoke.py`), and the possible/impossible clips unchanged.
Two designs were tried and dropped on the generator's own checks, before any model read them:
- a throw over the wall: at the rolling ball's speed it must rise to 2.2-3.1 m, out of the top of the view;
- a ball-sized hole through the wall: SkyBot's eye sees the wall nearly edge-on, so the hole is about 14 of 4,096
  pixels (a test of eyesight, not of solidity). Also recorded: my first hole was 0.12 m high for a 0.2 m ball, so the
  ball hit the wall; fixed before the hole was dropped. The first flap was declared before the ball, so its hinge took
  the ball's state slots and the push went to the hinge; fixed by placing it after the ball.

**Caveat, recorded before the read:** the flap's swing is more visible change (about 140-300 pixels a frame) than the
ball's path through the wall. A model surprised by any large change will find the twin MORE surprising than the
violation, so the test is hard: a pass is strong evidence of a solidity expectation; a fail does not show its absence.

**The set:** `make_voe_dataset.py --control novel --events solidity --probe 20` (held-out seeds 900000-900019), rendered
once on `main` as `/srv/openmc/skybot/devworld/d0c_clips_20261217.npz`; contract A run against D0's saved set on the
same host first (the pair is unchanged).

**The read:** `tools/devworld/wm_bench_d0c.py` (contracts `tests/devworld/_wm_bench_d0c_smoke.py` A-C, falsifier B) on
the saved `slots` models of `wmb`, `wmbs`, `wmbk16` and `wmbc` (12 models), CPU node, no training; per run the trained
and the untrained model, A/A must be all ties. **P-D0c:** in at least 2 of 3 `wmbc` seeds, share >= 0.70 and >= 0.20
over untrained; the other waves are descriptive. Honest expectation: unlikely, by the caveat above. Either way it is a
measure; P2's design choice stands (9.5).

### 9.8 D0c read (2026-12-17; jobs 801 render, 802 score; tree `wm2_20261217c_code`; `runs/d0c_slots.json`): P-D0c NOT met; uninformative, as the caveat predicted

- **Instrument:** on `main`, `_voe_novel_smoke` A-F all pass, including A (the possible and impossible clips match
  D0's saved pairs) and F (the twin). The set has 20 pairs. Scorer contracts A-C pass on the CPU node. All 12 runs are
  valid (the A/A gives no positive gap).
- **Result:** share 0.00 in all 12 trained models (`wmbc` 0 of 3 against the bar 2 of 3; the untrained models 0.00-0.10).
  In every trained model the violation's surprise is only about 10 % of the flap's (rel -0.82 to -0.91); the untrained
  models cannot tell them apart (rel about 0.00).
- **Reading:** the swinging flap is far more surprising than a ball passing through a wall, so this twin cannot show a
  solidity expectation, exactly as recorded before the read (9.7). It says nothing for or against solidity. What it
  does show: the trained models' surprise is dominated by large unfamiliar motion, which is the same "change, not
  physics" pull D0b found in the old model, here held in check only where the twin's change is smaller (gravity,
  support).
- **Solidity therefore stays unmeasured by watching.** No further watching variant for it runs without the owner. Like
  permanence and continuity, it is carried to P5, where SkyBot can push objects against walls itself.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [GOV-035](../governance/gov-035-developmental-curriculum.md): The developmental curriculum: from a physical world to games and robots
<!-- backlinks:end -->
