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

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [GOV-035](../governance/gov-035-developmental-curriculum.md): The developmental curriculum: from a physical world to games and robots
<!-- backlinks:end -->
