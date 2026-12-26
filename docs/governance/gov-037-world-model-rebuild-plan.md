# WM2: rebuilding SkyBot's world model after the infant mind

> **Document control:** [GOV-037](../README.md#governance) · Governance / program plan · **State:** Adopted (owner, 2026-12-16); P0 met; P1 closed 2026-12-17 (`slots`; permanence to P5); P2 complete 2026-12-18 (WM2 the default); body track next (5.4, 5.5) · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:** [ADR-017](../decisions/adr-017-world-model-rebuild.md) (the decision and the owner's words);
[ADR-015](../decisions/adr-015-human-artificial-intelligence-developmental-path.md) (the mission);
[GOV-035](gov-035-developmental-curriculum.md) (the stages); [ADR-016](../decisions/adr-016-no-llm-written-weights-in-skybot.md)
(no outside weights). The owner, 2026-12-16:

> "Please write up all of the documents and implementation plan pertaining to this project as well as a solid timeline and
> series of changes to be made along the way along with the benefits, cons, and reasonins behind each change. ... Lets try
> to run multiple tests during individual runs to save time if we can, I do not have that much compute. Remember we are
> focusing on new ground research towards the larger goal of this project of creating the most human-like ai which has
> been given the best possible tools and environments to learn in the best possible way. This is human artificial
> inteligence"

## 1. Why

**The finding.** SkyBot's current world model (an RSSM in the DreamerV3 family) learns to predict and redraw its next
frames. D0b ([ASS-045](../assurance/ass-045-d0b-novelty-control.md)) showed what that objective learns from watching:
- falling, which is large, visible change frame to frame (gravity: 3 of 3 brains);
- not that a hidden ball still exists (permanence: 0 of 3).

The same limit explains two earlier findings:
- the T-maze cue never reached its memory ([ASS-041](../assurance/ass-041-latent-memory-cue-tmaze.md) 8.2);
- no policy could learn from its features alone ([ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md)).

A pixel objective is paid for what covers the screen. It is never paid for remembering what is hidden, small, or
important only later.

**Why that matters for this project.** Every later stage of [GOV-035](gov-035-developmental-curriculum.md) stands on this
layer: reaching, acting on objects, games, robots and, at the end, finding itself in a mirror (D4b). A mind built on
pixel statistics would carry that flaw into every stage and need a workaround at each one. The policy LSTM
([GOV-036](gov-036-working-memory-plan.md)) was the first such workaround.

**What the outside work says** (leads to check, not facts relied on):
- models that predict in an abstract space, not pixels, show intuitive physics after self-supervised video training;
- object-slot models keep objects through occlusion;
- infants' physical knowledge grows with their own reaching and crawling.

None of these results was obtained from scratch on small data with no pretrained features, which is SkyBot's situation
(ADR-016). This is new research: each phase below can end in an honest null.

## 2. The target: what the finished world model should be

| # | Property | Human parallel | How we will know |
|---|---|---|---|
| T1 | Holds the scene as a few persistent **things** (with position, motion, appearance), not as pixels | infant object files; ~3-4 items held at once | a hidden object's colour and speed can be read from the state while it is hidden (P1 probe) |
| T2 | **Predicts events** seconds ahead, not only the next frame | expectation of where a rolling ball will come out | open-loop prediction error stays low through an occlusion |
| T3 | **Surprised by violations, not by novelty** | violation-of-expectation looking | D0b: impossible vs possible-but-never-seen, P >= 0.70 per event |
| T4 | Learns from **its own actions**: predicts their effects, and a self emerges as what its commands move | efference copy; contingency learning; mirror self-recognition | action-conditioned prediction beats action-blind; D4b later |
| T5 | **Seeks learnable surprise** | infants attend to what they are learning, not to noise or the mastered | learning-progress drive: more time on learnable objects than on noise or the known |
| T6 | Joins **touch and body sense** to what it sees | permanence through reaching; touching what it cannot see | a touched-but-unseen object stays in a slot |
| T7 | **Feeds behaviour**: the policy uses the objects to act | searching where a toy went (A-not-B, then correct search) | reaching for a hidden object in the playroom |
| T8 | Earns all of it: **learned, not declared**, from first person, with one learning process for every world | | the standing rules (CLAUDE.md section 2) and ADR-016 |

## 3. The design: changes, each with its benefits, costs and reasons

The order is the build order. A change is listed with the phase (section 5) that builds and checks it.

### C-0. Learner reliability first (policy; P0, before WM2's behaviour tests)

- **What:** about 1 in 4-5 SkyBot runs never starts learning `basic` within 32,768 decisions (GOV-036 7.1).
  - F-1 measures the fresh rate.
  - Then one-setting fixes are screened on the same seeds: R-A update batch 1,024 rows; R-B gamma 0.99; R-C entropy 0.01 if needed.
- **Benefit:** every WM2 test that involves acting (P3 on) reads the world model, not the policy's bad luck.
- **Cost:** main-GPU hours ahead of WM2's SkyBot runs; the reference bench (P1) does not wait, it has no policy.
- **Reason:** owner, 2026-12-16: "If there are other changes that need to come beforehand such as policy issues then please
  prioritize those especially if they will influence results for these other tests."

### C-1. Object slots that persist (P1 bench; P2 build)

- **What:** the scene is split into K slots (about 5-7) by slot attention, competing for image regions.
  - **Tracking:** each frame's slots start from the slots it predicted for that frame.
  - **Presence gate:** a slot that finds no evidence keeps its prediction instead of being overwritten, so an object
    file survives occlusion by structure.
  - The existing `developmental_ai/slots/attention.py` (SAVi-style, flow-decoding, built for GOV-026 and never tested on
    a working learner) is reviewed at P2 and either adapted or replaced by the bench's winner.
- **Benefit:** permanence and counting become representable at all; each object can be probed and predicted separately.
  It matches infants' object files and the human limit of about four tracked items.
- **Cost / risk:**
  - From-scratch slot models split realistic textures badly; the usual fix (pretrained features) is forbidden by ADR-016.
    Mitigations: a coarse or motion target (C-3, C-3b), and testing on Doom/Minecraft early (P3).
  - Slots can swap identities.
  - Compute rises: the bench measures about 5x the per-step time of the pixel model.
- **Reason:** structure, not knowledge (ADR-016 allows instinct from structure). The bench (P1) tests whether slots, and
  not only a better objective, are needed.

### C-2. Predict the future in an abstract space, several steps ahead (P1; P2)

- **What:** the model predicts its own representation of frames 1 to K steps ahead.
  - The predictions run from its imagined state alone (open loop), as it must through an occlusion.
  - For whole-scene models the target is a slow (EMA) copy of its encoder; for slot models, the slots it later infers
    (stop-gradient, scale-normalised).
  - Collapse is guarded: VICReg variance/covariance for the whole-scene model; the reconstruction anchor (C-3) for slots.
- **Benefit:** detail that cannot be predicted stops dominating, and what matters for what happens next wins. Open-loop
  steps force the model to carry hidden things.
- **Cost / risk:**
  - Collapse to a constant: it must be measured, not assumed away (embedding spread, slots in use).
  - Less direct to check than a redrawn image.
- **Reason:** the brain's sensory cortex predicts its own representations (predictive processing); the outside evidence
  favours abstract over pixel prediction for intuitive physics.

### C-3. Blurry-to-sharp vision: a coarse reconstruction anchor that fades (P1; P2)

- **What:**
  - Slots learn to bind objects by redrawing a 32 x 32 (blurred) version of the frame.
  - The anchor's weight falls from 1.0 to 0.2 over training while abstract prediction takes over.
  - Later, acuity rises (higher-resolution input) as a developmental schedule.
- **Benefit:** binding objects from scratch without pretrained features; fine texture cannot dominate at low resolution.
- **Cost:** it is still partly a pixel objective; the schedule is one more choice to verify.
- **Reason:** newborn acuity is about 20/400 and sharpens over months. Coarse-first learning ("starting small") is a
  human-like curriculum.

### C-3b. Motion as the binding signal (held in reserve; P3 if slots fail on textured games)

- **What:** decode optical flow or frame change instead of colour (the existing slot module's design).
- **Benefit:** what moves together is an object (Spelke's common-fate cue), and it is robust to texture.
- **Cost:** static objects are invisible to it; it needs a flow estimate.
- **Reason:** kept for the known failure (textured games). It is not built until that failure is seen.

### C-4. Predictions conditioned on its own actions (P2 interface; P5 tested in the playroom)

- **What:** the slot dynamics read an action token (an efference copy of its motor command) beside the slots.
- **Benefit:** it can learn what it causes, the basis for agency, tool use and a self (the D4b mirror test).
- **Cost:** in watching-only worlds (D0) the token is a constant no-op and adds nothing; it is checked only in P5.
- **Reason:** contingency learning is how infants discover their body; ADR-015 asks for a self discovered, not declared.

### C-5. Surprise per object (the instrument; P1; P2)

- **What:** surprise is the error of the prediction made before the frame was seen, read per slot: the frame decoded from
  predicted slots, and each slot's own state error.
- **Benefit:**
  - Local, like an infant looking longer at the misbehaving object.
  - It feeds C-7 (event boundaries) and C-8 (learning progress).
  - It is read beside the novelty control from the start.
- **Cost:** a gated slot that receives no evidence predicts its own absence poorly. That is why the primary readout is the
  decoded predicted frame (the ball expected and not seen). Measured, not assumed.
- **Reason:** D0's KL surprise followed novelty; the instrument must be one a physics-knowing model can pass.

### C-6. A scene state beside the slots (P2)

- **What:** a small recurrent whole-scene state h (context, background, uncertainty) next to the slots, as in SOLD and
  OC-1's design (`world_model/object_dynamics.py`), which found slots alone weak on simple control.
- **Benefit:** whole-scene context and the policy interface stay; the slots carry the things.
- **Cost:** two representations must agree; more parameters.
- **Reason:** humans hold scene gist and objects separately (gist vs object files).

### C-7. Events and memory at several timescales (P4-P5)

- **What:**
  - Event boundaries are marked where per-object surprise peaks (event segmentation).
  - Replay stores and replays whole events, as the hippocampus does in sleep.
  - It builds on MEM-1/MEM-1b (GOV-025), re-verified on WM2.
- **Benefit:** learning and memory organised by events, not fixed windows; efficient replay of what was surprising.
- **Cost:** another interacting mechanism; boundaries can be noisy.
- **Reason:** people remember in events; boundaries at prediction errors are a robust finding.
- **Carried out by [GOV-039](gov-039-looking-back-plan.md)** (owner 2026-12-23): a diary of the whole life, searched backwards from what stays unexplained.
  Its tests LB-1 to LB-4 do not wait for P5; LB-5 (trying it out) and LB-7 (peekaboo, the permanence gate of 5.1) belong to P5.

### C-8. The learning-progress drive: seek learnable surprise (P5; owner-approved 2026-12-16)

- **What:** an intrinsic reward for the recent DROP in WM2's per-object prediction error. It is high while SkyBot is
  getting better at predicting something, and zero for pure noise and for what is mastered (Oudeyer's learning progress).
  - The existing `curiosity/learning_progress.py` (bucketed, on the old ICM features) is rebuilt on WM2's own errors.
  - It never pays the error itself (the noisy-TV trap) and never multiplies by agency.
- **Benefit:** the most infant-like drive available. It puts practice where learning is possible, moves on when mastered,
  and creates its own curriculum.
- **Cost / risk:**
  - Learning progress is noisy and needs a significance test (the old module has one).
  - A drive can still be gamed: guard-becomes-latch and reward-channel checks apply (CLAUDE.md section 4).
  - Before the policy is reliable (C-0), any drive's effect is unreadable.
- **Reason:** infants look longest at what is moderately new and learnable (the "Goldilocks" effect).

### C-9. Touch and body sense joined to the slots (P6, with the MIMo body, GOV-035 D2)

- **What:** contact and proprioception enter as evidence for slots (a touched object updates its slot even unseen).
- **Benefit:** permanence and solidity grounded in more than vision; the start of a body schema.
- **Cost:** needs the infant body (MIMo's files on current MuJoCo, GOV-035 section 3) and touch sensors.
- **Reason:** infants' object knowledge grows with reaching; cross-modal binding is how humans learn objects.

### C-10. The policy reads the slots (P3)

- **What:** the policy keeps its own CNN and LSTM (`hybrid` + `lstm`, both proven) and adds attention over WM2's slots
  (detached at first). Whether reward should reach the slots is a later, separate test.
- **Benefit:** behaviour can use objects (T7) without losing what works.
- **Cost:** a wider policy input; the lesson that fixed features alone fail is respected, not retested.
- **Reason:** ASS-037; GOV-036.

## 4. Paths considered and not taken

| Path | Why not (as the whole plan) |
|---|---|
| Whole-scene abstract prediction alone | Its published success used millions of videos; nothing forces hidden objects to persist. Kept as a bench arm (`latent`). |
| Slots predicting pixels alone | Right structure, pixel objective. Kept as a bench arm (`slots`), so the objective's share is measured. |
| Keep the RSSM and add an object module beside it | Two models of the world, against "one brain"; a workaround like the LSTM. |
| Same model, more and richer data (acting, the body) | If the model cannot hold hidden things, data will not fix it. Data and acting come in P5-P6 on WM2. |
| Scale the current model | Not human-like; the pixel objective stays; does not fit an 8 GB GPU. |
| Pretrained features (the usual slot fix) | Forbidden (ADR-016). |

## 5. Phases, gates and timeline

Dates are plans, not limits (no task time limits). They assume `main` runs two SkyBot runs at once (memory-on runs peak at
5.5 GB) and the CPU nodes carry references and probes.

| Phase | What | Gate to move on | Planned |
|---|---|---|---|
| **P0** Policy reliability | F-1 (fresh `basic`, 10 seeds; running) then the R-A/R-B screen on the same seeds | a fix that lowers the never-learns rate without slowing learning, or F-1 shows the rate is low | 2026-12-16 to 12-20 |
| **P1** Reference bench ([ASS-046](../assurance/ass-046-wm2-reference-bench.md)) | four from-scratch world models on D0 clips (`pixel`, `latent`, `slots`, `slotlat`) x 3 seeds; D0 VoE, D0b and the hidden-object probe read at 6 points of each run | ASS-046's decision rule picks the design to build; if none passes, P1b | 2026-12-16 to 12-18 |
| **P1b** (only if P1 has no winner) | the cheapest follow-ups: longer K, more watching (new clips), the motion target (C-3b) | a design passes ASS-046's rule | 2026-12-18 to 12-23 |
| **P2** Build WM2 into SkyBot | the winner as `world_model.kind: wm2`, the DEFAULT; `rssm_v1` the control; scene state (C-6), action token (C-4), per-object surprise (C-5); the policy keeps `hybrid` + `lstm` | tier 1 (minutes): suites, composed config, a dry run with effect counters, one positive control that learns `basic` | 2026-12-19 to 12-31 |
| **P3** Re-verify everything built on the old model (section 6) and the foundation tour (section 8) | short checks per mechanism; slots on Doom textures; the policy reads slots (C-10) | foundation tour: D0b physics, maze memory, `basic`, retention all pass, each against the reference or the RSSM control | 2027-01-01 to 01-12 |
| **P4** Claim | 5 seeds + A/A twins of the foundation tour, WM2 vs `rssm_v1` | the claim rule (4 of 5 beyond the floor, positive mean) on physics, no loss elsewhere; then `rssm_v1` leaves the live code | 2027-01-12 to 01-20 |
| **P5** The playroom (GOV-035 D1): acting on objects | a MuJoCo playroom with a simple reaching effector; action-conditioned prediction (C-4); the learning-progress drive (C-8); event memory (C-7) | WM2 predicts its own actions' effects better than action-blind; **object permanence through acting** (moved here from P1, section 5.1); the drive shifts practice to learnable objects (vs noise and mastered controls); reference beside | 2027-01-20 to 02-20 |
| **P6** The infant body (GOV-035 D2-D3) | MIMo's body on current MuJoCo; touch and proprioception into slots (C-9); search for hidden objects | permanence via touch; correct search after the A-not-B phase; reference beside | 2027-02-20 to 04 |
| **P7** The continuing brain | the first WM2 brain to pass P4 becomes SkyBot and is never reset (ADR-017 item 6); every later stage continues it | GOV-035 stages D3+ | from P4 |

### 5.1 Amendment (owner 2026-12-17: "go ahead and move object permanence to P5")

P1 and P1b tried four designs, a longer horizon (K = 16) and a motion target: no design learns object permanence from
watching alone at this scale (ASS-046 8.3, 8.5, 9.2). Permanence therefore moves out of the watching gate:

- **P1's gate no longer requires permanence.** A design passes the bench on support and gravity (ASS-046 section 4's
  other physics conditions, unchanged); the permanence gap is still read and recorded at every point, as a measure.
- **P5 carries permanence**, tested where SkyBot acts on hidden objects in the playroom (covering, uncovering, reaching
  behind an occluder); P6 extends it to touch (C-9). Its test is registered with P5's protocol, before P5 runs.
- **No further watching-only permanence variants** run without the owner.
- What P2 builds is chosen by the amended gate on fresh seeds (ASS-046 9.3): the re-read of seeds already seen is
  post hoc, so it proposes a design but does not pick it.
- **2026-12-24:** three times the study on four times the clips taught no permanence either (GOV-038 3.2.2). P5's hidden objects come after reaching and a richer play world (order: GOV-038 3.10).

### 5.2 Status against the timeline (2026-12-17)

- **P0 met** (GOV-036 7.1). **P1 closed** on 2026-12-17, ahead of P1b's planned 12-23: `slots` (colour target) passes
  the amended gate on fresh seeds 3 of 3 (ASS-046 9.5) and is the design P2 builds.
- **Learned by watching:** gravity and support. **Not learned:** permanence (moved to P5). **Not yet measurable:**
  solidity and continuity (no novelty twins; ASS-046 9.6, D0c proposed).
- **For P2:** surprise is read from the decoded predicted frame; per-object surprise (C-5) is logged but is not yet a gate
  or an input to the learning-progress drive (C-8), because its slot readout does not yet beat the untrained model
  (ASS-046 9.6). Fixing it is P2 work before C-7 and C-8 use it.
- **Next:** P2 (2026-12-19 to 12-31 as planned; it can start now).

### 5.3 P2 build design (2026-12-17; owner: "Yes please do this, follow your recommended")

Source: a read-only map of the current world model's integration surface (every `WorldModel(` site, every attribute
other modules read, the policy handoff, every drive, checkpoints, tests). It found about 80 test files and 17,000 loop
lines touching it, so WM2 enters through an ADAPTER with the same interface, not by rewriting its callers.

**What the bench model lacks, and how P2 fills it:**

| Gap (bench `slots`) | Needed by | P2 answer |
|---|---|---|
| No fixed-width latent (slots are K x 64) | policy (`hybrid` reads `get_latent`), dream actor, glue, resume size checks | latent = [h, slots flattened]: a scene GRU state h (C-6) beside the K = 5 slots; width fixed by config |
| No actions | `observe_step`, `imagine_step`, `imagine_trajectory` | an action token in the dynamics transformer (C-4) |
| No reward / continue heads | imagination drives, prospection, dreams | MLP heads on the latent, trained as the RSSM's are |
| 64 x 64 input; live frames are 128 x 128 | encoder | 2 x average-pool to 64 inside the adapter (ADR-005: shrink the input before the model) |
| No body sense | `embed(obs, proprio)` | the proprio vector enters the scene GRU, not the slots |
| Surprise needs the frame, not only its features | C-5, C-8 | the decoded predicted frame against the 32 x 32 target, per stream per step (primary); per-slot error logged only (ASS-046 9.6) |

**RSSM-only machinery under `kind: wm2`** (the composed config switches it off there, listed in the dry run's record):
flow head and its senses (`flow_probe`, `sensors.surprise_grid`, spatial maps), inverse dynamics, FiLM, growth surgery
(`grow_brain`), the KL trust gate on dream distillation (replaced by the slot prediction error if dreams stay on).
The flow-residual curiosity input (learning progress, weight 1.0) is replaced by WM2's own surprise (C-8). Each removal
is a row in section 6's inventory with its check.

**Steps, each with its gate (tier 1 unless stated):**
1. `developmental_ai/world_model/wm2.py`: the model and the adapter. Gate: unit contracts (shapes of every adapter
   method, deep-copy and `state_dict` round trip, loss falls on a toy clip set, the bench `slots` loss and surprise
   reproduced exactly when actions, heads and proprio are zero and frames are 64 x 64).
2. The selector `world_model.kind: wm2 | rssm_v1` at `WorldModel(` construction and in `growth.build_from_arch`;
   `stage_lint` taught the new kind. Gate: with `rssm_v1` a short GPU run on `main` repeats the parent tree number for
   number (exact equivalence).
3. Composed overrides for `wm2` and the section 6 inventory. Gate: the boot smoke and the composed-defaults contract
   under `wm2`; a dry run with effect counters (WM2 loss falls, surprise logged, latent width, drives fed).
4. The positive control under `wm2`: ViZDoom `basic` at 32,768 decisions (the fixed learner's budget), as the RSSM
   default's +77. Pass: last tenth within the RSSM's three-seed range or above the reference. Then WM2 becomes the
   default (ADR-017; owner 2026-12-16), with `rssm_v1` kept as the control.
5. D0 / D0b on the live WM2 brain (the bench rule, 9.5's amended gate) as the first P3 check.

**Step 1 record (2026-12-17):** `developmental_ai/world_model/wm2.py` (`WM2WorldModel`, `WM2Core`) and
`tests/world_model/_wm2_smoke.py` A-G pass locally (CPU): shapes at 128 x 128 (latent 576 = 256 + 5 x 64); the bench
`slots` weights load and its machinery gives bench outputs bit for bit; deep copy and state_dict round trip exact; on a toy
moving square the loss falls 68.5 -> 7.7 in 40 steps and held-out surprise 0.238 -> 0.025; the action-token falsifier;
one surprise definition; `is_first` resets one row. Known difference from the bench, by design: the first prediction of
an episode is step(init, no action) rather than init itself, so the acting path and the training path agree. Local
pre-flight only; the step's gate on `main` runs with step 2.

**Steps 2-3 record (2026-12-17, commit 5340bda):** the `world_model.kind` selector (unset = `rssm_v1`), the overrides
for RSSM-only machinery (foundation shadow, flow head, dream trust gate, autoscaler: each logged), WM2's surprise as the
learning-progress channel the flow residual fed (C-8), and the body's vector fields only. Contracts H-I added. Local:
every suite passes except the known Mac-only `_incident_bundle_smoke`; a local FrozenLake tour under `wm2` trains (512
frames) and ends cleanly.

**Independent review of steps 1-3 (recorded before the fixes; change-preflight rule 7).** The default path was confirmed
unchanged. Defects, all under `wm2` only:
- **HIGH: a death collapses the slots.** The lifelong body's `death_reset` writes ZEROS into h and z, which is the
  RSSM's start state, but not WM2's, whose start slots are the learned `init`. With every slot zero, slot attention and
  the transformer are symmetric and the slots stay identical copies for good (measured: slot spread 1.08 from `init`,
  5.6e-8 from zeros after 3 steps). Every death in a lifelong run would leave that stream with one effective slot.
- **MEDIUM: `init` was never trained** (detached in `initial_state`, which the training unroll also used; the bench
  trained it).
- **MEDIUM: cross-episode and carry-across-death switches were silently ignored** (recorded, not implemented).
- **MEDIUM: a resume meant to relearn rewards kept WM2's reward head** (its name `reward_head` misses the loop's
  `reward_predictor` prefix).
- **LOW, to measure in the dry run:** WM2's surprise (pixel MSE, about 0.02) may be too small beside the ICM error it is
  added to, leaving the channel inert. **LOW, cosmetic:** the viewer applies `symexp` to WM2's [0, 1] decoder output.

**Fixes (2026-12-17):** a slot row of exact zeros now reads as the learned start slots (`init`, with gradient), so every
reset path that writes zeros restarts cleanly and `init` is trained; the three unsupported RSSM modes are refused when
switched on; the reward head is named `reward_predictor`. Contracts J (with the falsifier: identical zero slots stay
copies) and K added; A-K pass; the local `wm2` tour still trains and ends cleanly. The surprise scale and the viewer are
read in the lab dry run.

**Lab checks for steps 2-4, registered before any run (2026-12-17).** Tree `wm2p2_20261217_code` = `memdef_20261215e_code`
(the last tree with a positive control; commit 669b54a) + the 18 code files changed since (git diff 669b54a..b646f3a;
only the WM2 commits touch `developmental_ai/`). `rw/posctl.sbatch` gains `WM` (unset = the control exactly as before;
`WM=wm2` adds `world_model.kind: wm2` to the overlay, output tag `wm2_`). `main`, `--mem=6000` (memory-on), two at a time.
- **E-1, exact equivalence (step 2 gate):** `rssm_v1` (unset), seed 1, 3 segments (768 decisions). Pass: every episode's
  return, length and steps equal the first episodes of `posctl_memdef_20261215e_code_s1` (GPU runs repeat per seed).
- **E-2, WM2 dry run (step 3 gate):** `WM=wm2`, seed 1, 3 segments. Pass: exit 0, finite, the four overrides logged,
  the world model trains (frames > 0) and the WM2 surprise channel is non-zero (`flow_residual` metric). Recorded, not
  gated: the surprise's size beside the ICM error (the review's scale question) and peak memory.
- **E-3, the positive control under WM2 (step 4 gate):** `WM=wm2`, seeds 1-3, 32,768 decisions (128 segments), after
  E-2. The RSSM on the parent tree: last tenth 73.1 to 78.6 in 11 of 11 runs (s1, s5-s14). **Pass: at least 2 of 3 WM2
  seeds have a last tenth >= 73.1.** Pass -> WM2 becomes the default (ADR-017; owner 2026-12-16), `rssm_v1` the control.
  Fail -> no default change; the cause is found first.

**E-1, E-2 read (2026-12-17; jobs 803, 804; tree `wm2p2_20261217_code`, built and checked: md5 of the shipped loop and
`wm2.py` match the repo, no `._*` files, exactly the 18 files and the note differ from the parent):**
- **E-1 PASSES.** Stream by stream, all 45 episodes (29 on stream 0, 16 on stream 1) equal the parent's run
  (`posctl_memdef_20261215e_code_s1`) in return, length and steps. The file's global order differs at episode 21 only
  because the two streams append to one log in a different order. `kind` unset is the RSSM exactly as before.
- **E-2:** finite, no traceback, the four overrides logged (8 lines: two builds), the world model trains (94,208 frames;
  its held-out error 0.081 -> 0.0032), peak memory 3.47 GB (RSSM 3.95 GB). **Not shown:** the WM2 surprise channel, which
  this run never writes to its log. Read separately (E-2b) before the drive is used; E-3 does not depend on it (the
  positive control pays the score only, intrinsic weight 0).
- **My error, recorded:** I registered "exit 0" for E-2 and queued E-3 `afterok` on it, but `posctl.sbatch` exits 1
  whenever its LEARNING check fails, which a 3-segment run always does ("run too short"). E-3 (805-807) went
  `DependencyNeverSatisfied`; cancelled while pending (nothing lost) and requeued without the dependency as 808-810.

**E-2b read (job 811, CPU node; probe `rw/e2b_probe.py`: the real loop, FrozenLake, `wm2`, 768 decisions): PASSES.**
The WM2 surprise reaches learning progress: non-zero in 89 of 100 recorded steps, mean 0.102, 90th percentile 0.116, in
the range of the 0-1 flow residual it replaces (the review's "inert" worry does not hold at this scale). The probe found
no ICM error key in `training_metrics`, so the side-by-side scale is still unread: a P3 item before the drive is judged.

**E-3 read (2026-12-18; jobs 808-810; `WM=wm2`, 32,768 decisions): PASSES 3 of 3.** ViZDoom `basic` last tenth +78.27,
+76.60, +77.22 (first tenth -107.0, -150.1, -150.0), all >= 73.1 and inside the RSSM's 11-run range 73.1-78.6; no
traceback, no hung step, gaming mode off throughout; peak memory 4.84-4.98 GB (memory-on RSSM: about 5.5 GB). SkyBot
learns with WM2 inside it as it does with the RSSM. By the registered rule (ADR-017; owner 2026-12-16 and 2026-12-17:
"I like your recommended plan, please continue"), **WM2 becomes the default**, `rssm_v1` the control (step 4).

**Step 4, the default (2026-12-18):** `world_model.kind: wm2` in `configs/universal.yaml` (which wins in the composed
config) and `configs/minecraft_skybot.yaml`; `tests/infra/_composed_defaults_smoke.py` A now requires it for every
game and B falsifies it (universal.yaml set back to `rssm_v1` composes `rssm_v1`). A config with no `kind` (old trees,
unit harnesses) still reads `rssm_v1`. Local: every suite passes except the known Mac-only `_incident_bundle_smoke`.
**E-4, registered before the run:** tree `wm2def_20261218_code` (`wm2p2_20261217_code` + these files), the positive
control with NO `WM` setting, seed 1, 3 segments. Pass: stream by stream, every episode equals E-3 seed 1's
(`posctl_wm2_wm2p2_20261217_code_s1`) first episodes, so the default IS WM2 in what a run gets (the 2026-12-15
memory-default incident, ASS-013 section 49, is the reason for this check).

**E-4 read (2026-12-18; job 812): PASSES. P2 IS COMPLETE.** With no `WM` setting, tree `wm2def_20261218_code` repeats
E-3 seed 1 episode for episode (stream 0: 29 of 29, stream 1: 18 of 18), the wm2 overrides are logged, no traceback.
The default IS WM2 in what a run gets. From this tree on, every run uses WM2 unless it sets `world_model.kind: rssm_v1`.
Next (5.4, 5.5): the continuous action interface and B0's world, each with its reference learner; the benchmark P3/P4 on
throwaway brains in parallel.

**For P5 and P6 (owner 2026-12-17: "Perhaps if SkyBot could understand the idea of mass and weight then used that
knowledge to understand solidarity it could help?"):** the playroom varies object mass (light and heavy balls and
blocks, a light flap and a heavy door), and solidity is tested by acting: pushing objects into walls and into each
other. Expectations of weight are tested the same way (does it expect a heavy object to move less when struck or
pushed?), from P6 with felt effort (proprioception, touch). Mass is never labelled; it is learned from what objects do.

### 5.4 Amendment: the body first, kept for life (owner 2026-12-17)

Owner: "Yes please write it into the plan for the new P5 order, if you could possibly bring it up to a higher testing
phase (earlier in the testing) that would be great. Even if we could potentially use and retain a body for SkyBot
throughout all of the physics based runs that would be best ... a baby's first ways of interacting through a world is by
touch ... Think about it in-terms of guiding a child to do physical tasks incrementally the way parents might guide a
child ... retain a brain for SkyBot and follow through all of these challenges progressively to eventually walk on its
own, throw things, push and pull objects, jump, etc all with its own body".

**What changes:**
- **The body comes straight after P2.** Once WM2 is built into SkyBot and passes P2's gate, the next phase is the body
  track below. It replaces the old P5 (a playroom with a simple reaching effector) and P6 (the body later).
- **The continuing SkyBot brain is born in its body** and keeps it through every physical stage, never reset (ADR-015,
  ADR-017 item 6). The old rule "the first WM2 brain to pass P4 becomes SkyBot" becomes: the first WM2 brain to start the
  body track becomes SkyBot.
- **The old P3/P4 (the foundation tour and the WM2-versus-RSSM claim on the maze and ViZDoom) still run, in parallel, on
  separate benchmark brains** of the same design. They are throwaway (GOV-034: games verify the learner and are not the
  source of its reasoning until D5). The continuing brain never learns Doom first.
- **Watching (D0) is no longer a separate stage.** The body track's crib and playroom contain the D0 events (balls
  rolling behind screens, blocks on tables). The D0 and D0b probes are read on the continuing brain at every stage, as
  measures.

**The body track** (SkyBot's body, on current MuJoCo, first person only: its own eyes, touch over the skin, proprioception and
the vestibular sense; human senses only, ADR-015). Each stage adds degrees of freedom, as infants do. Ages are those
at which infants typically show the skill; they set the order, not the pace.

| Stage | Infant age | The body and the world | What it should come to do (measured, never paid) |
|---|---|---|---|
| B0 the crib | 0-3 months | lying and supported sitting; arms and head only; its own body in view | self-touch, hand-watching; predicts the sight, touch and feel of its own movements (WM2 action-conditioned better than action-blind) |
| B1 within reach | 3-5 months | toys hung or placed within reach, of different masses | batting, then reaching; expects heavy things to move less when struck (the owner's mass suggestion) |
| B2 hands | 5-9 months | the fingers unlocked; toys to grasp, two hands, cloths and cups | grasping, picking up, passing hand to hand; uncovering a hidden toy (permanence by acting); pushing into walls (solidity by acting); A-not-B |
| B3 moving | 6-12 months | the trunk and legs unlocked; floor play | sitting balance, rolling, crawling to a toy; continuity by following a toy that rolls behind a screen |
| B4 upright | 9-18 months | furniture to pull up on; push and pull toys | pulling to stand, cruising, walking alone; pushing and pulling objects |
| B5 skilled | 18 months + | balls, steps, simple puzzles (stacking, nesting cups, shape sorters) | throwing, kicking, jumping; puzzles of slowly rising difficulty |

Then games and robots, the same brain (GOV-035 D5 onward).

**How the "caregiver" guides (learned, not declared):**
- **It arranges the world, it never moves SkyBot.** It places a toy just within reach, then a little further; hides it
  under a cloth only after SkyBot grasps; opens a harder setting when the current one is mastered. This is the
  zone of proximal development done through the environment.
- **SkyBot chooses what to practise** inside that world, by the learning-progress drive (C-8): what it is just getting
  better at.
- **Demonstrations are allowed only as something seen through its own eyes** (a hand stacking blocks in view), never as
  moving its limbs or copying weights (ADR-016).
- **No pay for a pose or a skill**, and no scripted skills (`_no_scripted_skills_smoke`). Mastery opens the next stage;
  it is never a reward.
- **Every gate has an escape** (CLAUDE.md "guard becomes latch"): if SkyBot stalls, the earlier worlds stay open and the
  caregiver can make the current task easier again.

**The hard parts, recorded now:**
- **Action interface.** SkyBot's policy chooses among discrete actions; a body needs continuous joint control. A
  continuous (or factored per-joint) action head for the policy, beside the LSTM, is new work before B0, with the
  reference learner beside it (GOV-034).
- **Degrees of freedom.** SkyBot's body has about 90 actuators. Stages unlock them a few at a time (B0 arms and head first), as
  infants freeze and free degrees of freedom.
- **Forgetting.** One brain over months of stages rests on the forgetting protections (GOV-036 section 7, MEM-1/MEM-1b).
  Each stage re-reads the earlier stages' skills as retention.
- **Speed.** MuJoCo with SkyBot's body runs on the CPU; the learner on `main`'s GPU. B0's dry run measures steps a second before
  any budget is set.
- **Built-in reflexes: none** (owner decision, section 5.5). Every movement, gripping included, is learned.
- **WM2's body input.** Touch and proprioception join WM2 from B0 (C-9 moves up from P6), not only the body's vector
  fields as in P2.

**Order from here:** P2 (WM2 in SkyBot, ViZDoom `basic` positive control) -> the action interface and B0's world, each
with its reference -> B0 with the continuing brain; the benchmark P3/P4 in parallel.

*Amended 2026-12-24 (owner):* between B0's world and "B0 with the continuing brain" stands the gate of
[GOV-040](gov-040-ready-for-birth-plan.md): whole saves, pause at any time, 12-hour backups, security, a dress rehearsal and
the owner's yes. Until it has passed, every brain in the crib is a throwaway.

### 5.5 Owner decisions on the body (2026-12-17)

Owner: "Don't call it MIMo's body, call it what it is, SkyBot's body, and before B0, don't include any reflexes like
gripping. But yes I like your recommended plan, please continue."
- **Name.** It is SkyBot's body, in every plan, record, tool and log from here on. Its model files start from the
  published MIMo infant model (MIT licence); the licence requires that credit to stay with the copied files, so the body's
  source files carry it, and this line records the provenance once. Earlier records that name MIMo (GOV-035 section 3:
  the download and checks) stay as written: results are never edited.
- **No built-in reflexes.** SkyBot's body has no grasp, rooting or other reflex wired into its mechanics or its
  controller. A hand closes only because the policy learned to close it. The body supplies muscles, joints, skin and
  senses; nothing chooses an action for it.
- **The plan in 5.4 is adopted as recommended:** P2, then the continuous action interface and B0's world (each with
  its reference learner), then B0 with the continuing brain; the benchmark P3/P4 on throwaway brains in parallel.
- **Issues are reported to the owner as they arise** (owner: "Let me know if anymore issues arise").

### 5.6 The action interface, before B0 (design, 2026-12-18)

What exists (read 2026-12-18): SkyBot's actor-critic already has a Gaussian (continuous) head (`ActorNetwork
continuous=True`), the loop already branches on `env.is_discrete`, the replay already stores actions as float vectors,
and WM2's action token is a linear map of any action vector. None of it has run on the working learner (hybrid + LSTM,
minibatch 256, 4 epochs). The reference `tools/reftest/ppo_ref.py` is discrete-only.

**Rungs, each with its reference beside it (GOV-034) and its gate:**
- **A0, the reach world.** A first-person MuJoCo world (`tools/devworld/reach_world.py`, beside D0's scenes): a two-joint
  arm seen from its own shoulder camera, 64 x 64, joint targets as continuous actions in [-1, 1], a target ball placed
  within reach. A diagnostic reward (minus the hand-to-target distance) is used only to TEST the learner (ADR-011),
  never in the continuing brain. Gate: contracts (the arm obeys its actions, frames change with movement, the target is
  reachable, a random policy does not reach it).
- **A1, the reference.** `ppo_ref.py --action continuous` (SB3's PPO recipe for Box actions: a state-independent log-std,
  clipped actions, the same rollout and normalisation as R0). Gate: it learns A0 (last-tenth distance well below a
  random policy's) in 2 of 3 seeds. If even the reference cannot, A0 is made easier first (the reference decides the
  rung's difficulty, not SkyBot).
- **A2, SkyBot on A0.** The working default (WM2, hybrid, LSTM) with `continuous` actions through a game adapter for
  Box spaces; WM2 reads the action vector. Gate: a dry run whose check asks for the effect counters (continuous actions
  issued, log-std moving, WM2 trained), then 3 seeds against A1's result: SkyBot learns A0 where the reference does.
- **A3, factored joints.** As B0 unlocks more joints, the same head over more dimensions; the reference first again.

Then B0's world: SkyBot's body in the crib (arms and head, no reflexes, 5.5), its own eye cameras, touch and
proprioception into WM2 (C-9), no diagnostic reward (the drives only), the caregiver arranging the world (5.4).

**A0 record (2026-12-18):** `tools/devworld/reach_world.py` built; `tests/devworld/_reach_world_smoke.py` A-F pass locally
(MuJoCo 4.1, CPU): first-person 64 x 64 frames; the joints reach commanded targets; frames follow movement; all 40
placed targets reachable by the joint solution within 7 steps; FALSIFIER random 0/40 and still 0/40. Defects found and
fixed during the build, before any learner touched it: (1) MJCF angles default to DEGREES, so the first arm was pinned
at 1.4 degrees (contract B now checks radians); (2) 7 of 20 targets needed joint angles outside the ranges (targets are
now placed only where a joint solution fits, either elbow posture); (3) the first camera showed the arm small with an
empty band above; it now looks at the middle of the reach. Next: A1, `ppo_ref.py --action continuous`.

**A1 registered (2026-12-18, before any reach run).** `ppo_ref.py` takes continuous actions when the env says so (a
Gaussian with a state-independent log-std; SB3's Box defaults clip 0.2, entropy 0; the discrete path is unchanged:
`_ppo_ref_smoke` A-C as before, D new: the continuous colour bandit learns its mean, -0.79 -> -0.29 in 8,192 decisions;
the spread shrinks slowly, Adam moving log-std by about lr a step). Tree `wm2a1_20261218_code` = `wm2def_20261218_code` +
`reach_world.py`, its contracts, `ppo_ref.py` and its contracts. CPU nodes (EGL renders there). A dry run of 4,096
decisions measures the speed and sizes the budget (no run longer than it needs). **Rule:** 3 seeds; a seed LEARNS when
its last-tenth mean episode return is at most half its first-tenth mean (the hand's average distance halved; a random
arm stays at its start, measured -0.30 m final). **Pass: 2 of 3 seeds learn.** Fail: A0 is made easier (the reference
decides the rung's difficulty) before SkyBot runs it.

**A1 dry run (2026-12-18).** Job 813 failed before training: it landed on `node1`, which has no libEGL, so MuJoCo cannot
render there (`skybot` has it). Issue reported to the owner; `rw/a1_reach.sbatch` is pinned to `skybot`. Job 814 on
`skybot`: both contract suites pass; 4,096 decisions in 331 s (about 12 decisions a second; peak 1.7 GB); 80 episodes,
mean return -15.0 (first tenth -14.6, last -13.9: no learning yet, as expected that early). `skybot` has 4 cores and
7 GB: one reference job at a time. **Pilot, registered now:** seed 1 at 262,144 decisions (about 6 h) on `skybot`; its
curve sizes the 3-seed budget (no run longer than it needs). The A1 rule above is read on the 3-seed wave, not the pilot.
- **My error, recorded:** `rw/a1_reach.sbatch` had no `--time`, so the pilot (job 815) got the partition's default
  limit and was cancelled after about an hour, at 38,800 decisions (return -15.0 -> -14.1: no learning yet). Every other
  lab script sets `--time=7-00:00:00`; this one now does. The partial run is kept as
  `runs/a1_reach_s1_262144_timelimit_20261218`; the pilot restarts unchanged.

**A1 pilot read (job 816, `skybot`, 262,144 decisions, 5 h 55 min, peak 1.76 GB): the reference LEARNS A0.** Mean return
by tenth: -14.84, -14.27, -12.01, -10.64, -9.17, -9.23, -8.42, -8.51, -8.37, -7.99 (last / first = 0.54: just short of the
rule's 0.5 at this budget, still improving slowly at the end; log-std -0.22 / -0.16). The 3-seed wave is therefore sized
at **524,288 decisions** (twice the pilot, where the curve's last stretch projects clearly under 0.5), seeds 1-3 fresh,
on `skybot` one at a time (about 12 h each). The rule is unchanged. If the owner allows reference runs on `main` (asked
2026-12-18), the seeds not yet started move there, all three on one machine.

**Open decision for the owner before A2 (raised 2026-12-18): how the one brain acts in a body AND in games.** The
universal brain acts through a fixed set of discrete controller slots that every game maps onto
(`GymPixelsAdapter`: "slot 0 plus one entry per native action"); a body needs continuous joint targets.
- **(a) The body is the only way to act.** All action becomes joint movement; games are played later as a person plays
  them, with SkyBot's own hands on a virtual controller. Most human; a large change; games become very hard until the
  hands are skilled.
- **(b) One brain, two action heads (recommended now).** The same policy gains a continuous head beside the slot head;
  each world's interface declares which it offers (a body world: joints; a game: slots). No branch on game identity, one
  learning process, one brain that keeps what it learns in both. Games move to (a) when the hands can play them (D5).
A2 waits for this decision; A1 runs meanwhile.

**Owner decisions (2026-12-18): "I prefer 1a. One brain for both body and games. 2 You may install the missing graphics
library. Run everything you can on main."**
- **(a) is adopted: the body is the only way to act.** The continuing SkyBot acts through its body alone; games are
  played later with its own hands on a virtual controller in its world. The game benchmarks that verify the learner
  (GOV-034) keep their slot interface on separate, throwaway benchmark brains (5.4), which never become SkyBot. A2 runs
  SkyBot's policy with continuous joint actions only; the slot head is not part of the continuing brain's design.
- **`node1`:** `libegl1`, `libegl-mesa0`, `libgbm1`, `libgl1-mesa-dri`, then `libgl1`, `libglx-mesa0` installed (the
  first four were not enough: PyOpenGL also needs libGL). MuJoCo renders there now.
- **Runs go to `main` wherever they can.** A1 moved: the `skybot` wave (817 running 4 h 37 min, 818/819 pending) was
  cancelled and requeued on `main` as 820-822 (one machine per wave; the partial seed kept as
  `runs/a1_reach_s1_524288_skybot_cancelled_20261218`). Job 822 failed contract F (same-seed frames) before training:
  on `main`'s renderer the same seed differs by 1 level in up to 0.13 % of values (positions identical, 4 trials), over
  the contract's 0.1 % bar. The bar now comes from this measured precision (0.5 %, positions still exact); seed 3 is
  requeued on the same tree (its learner and world files are unchanged).
- Seed 3 runs on `wm2a1b_20261218_code` (= `wm2a1` + only the fixed contract file; `ppo_ref.py` and `reach_world.py`
  md5-identical), job 823.
- **Seeds 1-2 read (jobs 820, 821; `main`, 31 min each, 20 x faster than `skybot`, which renders in software):** mean return
  by tenth, seed 1 -13.81 -> -6.99 (last/first 0.51), seed 2 -14.37 -> -7.46 (0.52). **By the registered rule neither
  "learns" (<= 0.50), although both halve their distance.** Recorded now, before seed 3: (1) on `main` the first tenth
  (52,000 decisions) already contains much of the learning, so the ratio rule penalises fast learning; (2) both curves
  flatten near -7 (about 14 cm on average, against REACHED 4 cm), plausibly the exploration noise of the stochastic policy
  the returns are measured under (log-std -0.55 / -0.31 at the end). The rule stands as registered; seed 3 decides the
  wave, and a FAIL takes the registered branch (A0 made easier, or measured differently, decided before any rerun).
- **Seed 3 blocked twice by contract F, cause found (2026-12-18):** job 823 failed F at the 0.5 % bar too. Measured on
  `main`'s GPU renderer (NVIDIA RTX 5050 EGL, the same inside Slurm): positions always identical, frames never more than
  1 level apart, in 0-0.13 % of values in a lone process and up to 0.65 % inside the suite (5 runs, job 825; the suite
  now closes its first world before F). F's share bar is now 2 % (3 x the largest measured); its level bound (1) and
  exact positions are unchanged, and a failure prints the measured numbers. Seed 3 runs on `wm2a1d_20261218_code` (learner
  and world files md5-identical to seeds 1-2's tree).

**A1 read (2026-12-18; seeds 1-3, jobs 820, 821, 826, `main`): FAILS as registered, 0 of 3.** Last/first 0.51, 0.52,
0.52 (seed 3: -14.17 -> -7.38; log-std -0.48 / -0.34). Every seed halves its average distance, consistently; the bar
(<= 0.50) is missed by all three. By the registered branch the measure is changed before any rerun, and the change is
recorded here before it runs:
- **Why the measure, not the task:** an episode's return sums the distance over all 50 steps, including the 5-10 steps
  any arm needs to cross from its start to the target (a perfect arm scores about -2), and it is read under the
  exploration noise of the stochastic policy. The question A1 asks is whether the TRAINED policy puts the hand on the
  target.
- **A1b, registered now:** the same three runs (524,288 decisions, `main`), plus `ppo_ref.py --eval 40`: 40 fresh
  episodes (env seeds never trained on) acting on the policy's best guess (the Gaussian's mean, clipped). **A seed
  LEARNS when its mean final hand-to-target distance is <= 0.10 m** (random arm 0.30, still arm 0.25); the share reached
  (<= 4 cm) is recorded. **Pass: 2 of 3.**
- **Found while building the evaluation (contract E):** the learned Gaussian mean can OVERSHOOT the [-1, 1] clip (on the
  +-0.5 colour toy the best guess scored -0.250: every action clipped to +-1). In the reach world actions are joint
  targets clipped to their ranges, so an overshooting policy would press joints against their limits; A1b's best-guess
  read will show whether it does.

**A1b read (2026-12-18; jobs 827-829, `main`, tree `wm2a1e_20261218_code`; every contract passed): FAILS, 0 of 3.**
Best-guess final distance 0.135 / 0.130 / 0.131 m (bar <= 0.10; random arm 0.30, still arm 0.25); reached 2.5 % / 7.5 % /
7.5 %; best-guess return -6.80 / -6.68 / -6.70 against the stochastic last tenth -7.34 / -7.41 / -7.68. The arm closes
most of the distance but is not precise, and acting on its best guess helps little. The reference therefore does NOT
yet solve A0 as built. Before the registered branch (an easier A0) is chosen, one DIAGNOSTIC run (not a test; no rule)
looks for the cause: `ppo_ref.py` saves the trained agent and the evaluation records how often a best-guess action is
clipped at the [-1, 1] limit (the overshoot found in contract E). Candidate causes, none established: clip overshoot
(joints pressed to their limits); too few decisions (the curves still fall slowly); the target too small at 64 x 64 for
precise aiming; position targets needing finer action precision than the policy's noise allows.

**A1b scrutiny (owner 2026-12-18: "Can we look into these failed results before marking it as failed and moving on? lets
look into this with greater scrutiny"; also "could we possibly increase the 64x64 view?").** The verdicts above stand as
recorded (results are never edited); the CAUSE is investigated before any branch is chosen. Diagnostics, none a test:
- **The target's size:** at 64 x 64 the ball covers 7-18 pixels (about 3-4 across); at 128 x 128, 28-83. The arm's
  13 cm error is many pixels, so resolution alone does not obviously explain it.
- **Job 830 (seed 11, 524,288, saved agent): the elbow is pinned at its limit.** Best-guess final distance 0.130 m,
  reached 0 %; **72 % of best-guess action components lie outside [-1, 1]** (shoulder 44 %, elbow 100 %; the elbow's
  raw mean about +-2.9 at the episode's end). With the elbow always fully bent the hand moves on a fixed circle about
  0.15 m from the shoulder, so the final error follows the target's distance (correlation 0.96) and not its bearing
  (0.05): 5 cm for a target at 0.18 m, 20 cm at 0.33 m. The joint solution needs moderate actions (mean |a| 0.40
  shoulder, 0.71 elbow; |a| > 0.9 for only 5 % / 12 % of targets). The hand settles (no wobble) and passes closer
  mid-episode (best 6.2 cm on average) than where it ends.
- **Mechanism (established for this run):** the clipped-Gaussian policy's mean drifted past the action bound; every
  sample beyond the bound acts the same, so the policy gradient barely pulls the mean back (the overshoot contract E
  found on the toy). A known weakness of PPO with an unbounded Gaussian and clipped actions; SkyBot's own continuous
  head is built the same way, so the fix matters for A2 too.
- Running: job 831 (twice the budget), 832 (`reach_state`: numbers, not pixels: vision or control?), 833 (`reach128`).
- **Job 831 (twice the budget, 1,048,576):** best-guess 0.106 m, reached 10 %, 62 % of components still past the bound.
  More practice helps a little; the jamming stays.
- **Job 832 (`reach_state`: joint angles and target as numbers, no vision):** 0.081 m, reached 7.5 %, 63 % past the bound.
  **Without any vision the learner still jams its joints: the limit is how actions are drawn, not what it sees.**
- **Fix comparison (jobs 834-845; `reach_state`, 2 seeds each, 524,288, 40 best-guess episodes; diagnostics, no rule):**
  | Action draw | Mode | Final distance (m) | Reached | At the bound |
  |---|---|---|---|---|
  | gauss (the recipe) | target | 0.089 / 0.074 | 25 / 22 % | 64 / 65 % |
  | **tanh (squashed)** | **target** | **0.063 / 0.049** | **32 / 42 %** | **18 / 17 %** |
  | beta | target | 0.069 / 0.061 | 25 / 22 % | 0 / 0 % |
  | gauss | delta | 0.059 / 0.056 | 32 / 42 % | 14 / 12 % |
  | tanh | delta | 0.060 / 0.080 | 32 / 22 % | 9 / 7 % |
  | beta | delta | 0.201 / 0.187 | 8 / 0 % | 0 / 0 % |
  Squashing the sample with tanh removes most of the jamming and aims best while keeping the world unchanged (actions
  are still joint targets); acting by changes ("delta") helps about as much; Beta stays in bounds but aims less well
  and fails with deltas.
- **A1c, registered now (before any run):** the rung as built (A0: pixels, 64 x 64, joint targets) with ONE change from
  A1b: `--policy tanh`. Seeds 1-3, 524,288 decisions, `--eval 40`, `main`, tree `wm2a1h_20261218_code`. **Rule as A1b:
  a seed learns when its best-guess mean final distance is <= 0.10 m; pass 2 of 3.** Recorded beside it: reached share,
  edge share. If A1c passes, SkyBot's own continuous head (A2) is built with the same squashed draw, not the clipped
  Gaussian. The 128 x 128 diagnostic (job 833) is read when it ends, as a measure of what resolution adds.
- **Job 833 (`reach128`, gauss, seed 11, 524,288; 1 h 54 min, 3.7 x the 64 x 64 run; peak 2.7 GB):** best-guess 0.134 m,
  reached 0 %, 74 % past the bound: the same as 64 x 64 (0.130 m, 72 %). **More pixels do not help while the joints jam.**
  Whether resolution limits the finer aiming that remains is read after A1c, on the fixed draw.

**A1c read (2026-12-18; jobs 846-848, `main`; every contract passed): PASSES, 2 of 3.** Best-guess final distance seed 1
0.118 m (does not learn by the rule), seed 2 **0.058**, seed 3 **0.081** (bar 0.10); reached 7.5 / 35 / 20 %; at the bound
56 / 3 / 13 %; stochastic return by tenth -13.75 -> -6.37, -13.81 -> -4.80, -12.57 -> -5.54. **The reference solves A0
with the squashed draw: the action interface is learnable from first-person pixels.** Noted: seed 1 still drifted to
the bound (56 %): squashing weakens the jamming but does not remove it in every run; SkyBot's head is watched for it.
- **Resolution, the owner's question, registered now as a measure:** the same three seeds with `--policy tanh` at
  128 x 128 (`reach128`), compared seed for seed with A1c's 64 x 64. Recorded: best-guess distance, reached, edge, time.
  No rule decides the rung; the result informs whether SkyBot's body worlds render above 64 x 64.
- **Next (A2):** SkyBot's own continuous head with the squashed (tanh) draw, body-only actions (owner 2026-12-18, (a)),
  WM2 reading the action vector; its reference is A1c.

**Resolution read (jobs 849-851, `reach128`, tanh, seeds 1-3, 524,288; about 2 h 18 min each, 3.8 x the 64 x 64 runs):**
best-guess 0.072 / 0.137 / 0.115 m (64 x 64: 0.118 / 0.058 / 0.081), reached 22.5 / 5 / 10 %, at the bound 17 / 51 / 51 %
(64 x 64: 56 / 3 / 13 %). **128 x 128 does not help (1 of 3 within 0.10 m against 2 of 3 at 64 x 64) and costs 3.8 x the
time.** What decides a seed is still whether its joints drift to the bound (1 of 3 runs at 64 x 64, 2 of 3 at 128 x 128):
the tanh squash weakens the jamming but does not prevent it reliably. For A2's head this favours a draw that keeps
actions off the bound in EVERY run (the "delta" action mode: 12-14 % at the bound; Beta: 0 %, but aims less well); Q1's
`reach_delta` pixel runs read it. Body worlds stay at 64 x 64 for now.

**A2 build plan (2026-12-18, before building).** Read: `ActorNetwork(continuous=True)` draws an unbounded Gaussian (a
state-independent log-std) and its "deterministic" action is the raw mean: the draw A1b showed jams at the bound.
1. **The squashed draw in SkyBot's head:** `policy.continuous_draw: tanh` (the sample u is stored for PPO's ratio, the
   body receives tanh(u); the best guess is tanh(mean)); `gauss` kept as a switch for comparison only. Contracts: the
   ratio is exactly 1 at lr 0 (no acting/training mismatch), the body never receives an action outside [-1, 1], the
   learned mean on the edge toy (A1 contract E's task) does not jam, and the discrete path is byte-identical.
2. **A body interface for the loop:** an adapter that offers the reach world to SkyBot as a body with continuous joint
   targets (`is_discrete` false, `action_dim` = joints), first-person 64 x 64 frames, the diagnostic reward only for this
   test (ADR-011). WM2's action token already reads any action vector. Every loop path that assumes a slot index
   (option slots, masks, the action-surprise and controller code) is inventoried and switched off or made
   body-compatible, logged as the wm2 overrides were.
3. **A2 itself:** the working default (WM2, hybrid, LSTM) on A0 with the squashed head. A dry run first whose check
   reads the effect counters (continuous actions issued and inside [-1, 1], WM2 trained on them, log-std moving), then
   3 seeds at A1c's budget. Rule (registered before the seeds run): SkyBot's best-guess final distance <= 0.10 m in 2 of 3
   seeds, beside A1c (0.058 / 0.081 m in the seeds that learned).

**48-hour queue (2026-12-18; owner: "schedule over 48 hours worth of tests onto the homelab based on the implementation
plan").** All on `main`, FIFO in this order, script `rw/queue48.sh`, ids in `runs/queue48_ids.txt` (jobs 852-898), behind
the 128 x 128 tanh measure (849-851). Each block is read by the rule or record named here:
- **Q1, reference reach (5.6), 18 runs, tree `wm2a1h_20261218_code`:** tanh 64 x 64 seeds 4-6 at 524,288 (A1c's rule:
  more seeds of the same); tanh 64 x 64 seeds 1-3 at 1,048,576 and 2,097,152 (the budget curve for A2's budget);
  `reach_delta` gauss seeds 1-3 (acting by changes, on pixels); `reach128` tanh seeds 1-3 at 1,048,576 (resolution at a
  longer budget). Read: best-guess distance, reached, edge share (`summary.json` `eval`).
- **Q2, SkyBot learns `basic` with WM2, seeds 4-23 (20 runs), tree `wm2def_20261218_code`, 32,768 decisions:** WM2's
  never-learns rate, the F-1 count of GOV-036 7.1 on WM2 (RSSM: 0 of 10 failed). Read: `posctl.json` per seed (pass,
  last tenth); compare with the RSSM's 73.1-78.6.
- **Q3, tours under WM2 (maze -> `basic` -> maze, 32,768 a leg), seeds 6-15 (10 tours), `fx_tour_mem.sbatch`,
  `OUTNAME=fxwm2_tour32k_s<seed>`:** F-2 on WM2 (RSSM: 5 of 5 passed C1-C3). Read with `fx_check.py` as F-2 was.
- **Q4, WM2 bench `slots` seeds 7-12 (prefix `wmbd`), then `wm_reread` (job 898):** support and gravity on six more
  fresh seeds (9.5's amended gate), the robustness of P1's choice.
Readers are the existing tools; nothing in the queue changes a default.

**48-hour queue, first reads (2026-12-19; partial, appended as blocks finish):**
- **Q1 budget curve (tanh, 64 x 64, best-guess final distance):** at 1,048,576: 0.094 / 0.133 / 0.096 m; **at 2,097,152:
  0.060 / 0.033 / 0.032 m, reached 45 / 72 / 78 %, at the bound 18 / 10 / 3 %: 3 of 3 within 0.10 m.** Practice is what
  makes the reference precise; A2's budget is therefore 2,097,152 decisions. Seeds 4-5 at 524,288: 0.092 / 0.117 m (with
  A1c, 3 of 5 seeds within 0.10 m at that budget). `reach128` tanh at 1,048,576: 0.125 / 0.029 / 0.104 m (no consistent
  gain over 64 x 64). `reach_delta` (gauss, pixels): 0.228 / 0.199 / 0.138 m, at the bound 100 / 27 / 76 %: acting by
  changes does NOT carry over from numbers to pixels; dropped.
- **Q1 job 854 (tanh seed 6) failed before training:** contract C ("a still arm changes no frame") still had the 0.1 %
  share bar that F had to drop (renderer noise, 1 level). C now uses F's measured bar (2 %); seed 6 requeued after the
  queue.
- **Q2 (SkyBot learns `basic` with WM2) seeds 4-5:** seed 4 does NOT learn (last tenth -99.6), seed 5 does (+76.0). With
  E-3, WM2 has failed 1 of 5 so far; the RSSM after the reliability fix failed 0 of 10 (GOV-036 7.1 F-1). Not a reading
  yet: the remaining 18 seeds measure the rate. If WM2's never-learns rate is clearly above the RSSM's, it is a P0 matter.
- **Q4:** `wmbd` seeds 7-8 finished; seeds 9-12 and the re-read wait behind the SkyBot runs (memory).

**Next program (owner 2026-12-20):** planning, early infancy on SkyBot's own worlds, hierarchy, novelty versus violation and
hidden-object memory are planned and gated in [GOV-038](gov-038-learning-efficiency-plan.md); its P-A (plan-to-reach) and
P-B (early infancy at scale) run before the body track's A2.

**Q2 read (2026-12-20; seeds 4-23 all finished): WM2 learns `basic` in 17 of 20** (last tenth +62.8 to +78.9 in those);
seeds 4, 10, 17 do not (-99.6, -112.2, -142.0). With E-3, WM2 fails 3 of 23 (13 %); the RSSM after the reliability fix
failed 0 of 11 (F-1 + seed 1). Not a significant difference: at a 13 % rate, 0 of 11 happens by chance about 22 % of the
time, and in this control the world model only reaches the policy as a detached input (intrinsic pay is 0). **How the
failures fail (returns by tenth):** they never make the jump the learners make. Learning seeds jump within 1-2 tenths
(seed 6: -154.7, +42.0, +74.6, ...; seed 23 jumps late, at the 6th tenth, and ends +62.8). Failing seeds drift slowly
(seed 4: -150 -> -63 -> -95; seed 10: -153 -> -110; seed 17: -169 -> -139), kill the monster in about half their late
episodes (share with return > 0: 0.53 / 0.49 / 0.44) and time out in the rest (`life_end` 75 / 69 / 76 of the last
tenth). This is GOV-036 7.1's "settles on a mediocre behaviour without finding the reward": a partial policy (it hits
when the monster happens to be in its line) that does not explore its way to aiming. **The cause is policy-side
exploration, not WM2.** Q3 tours 6-7 finished (unread); Q4 bench seeds 7-8 finished.

**Q1, Q3 and Q4 reads (2026-12-21):**
- **Q1 tanh seed 6 rerun (901):** 0.082 m, reached 25 %, at the bound 23 %. Tanh 64 x 64 at 524,288 over six seeds:
  0.118 / 0.058 / 0.081 / 0.092 / 0.117 / 0.082 m: 4 of 6 within 0.10 m. A2's budget stays 2,097,152 (3 of 3 there).
- **Q3 tour seed 6 (`fxwm2_tour32k_s6`, `fx_check.py` at 32,768):** C1 FAILS (the maze rises to 0.31 in the 2nd tenth,
  then 0.00 for the rest: never learned on the first visit); C2 passes (`basic` after the maze: -147.9 -> +14.3 -> +59.6
  ... last tenth +76.6); C3 passes (maze relearned on the second visit, last tenth 0.957, first tenth 0.144); C4 passes
  (posctl 76.7). **Correction:** the line above said tours 6-7 finished; seed 7 did NOT (its folder has no exit
  status; job 888 is back in the queue, restarted once, and its job script moves the partial folder aside).
- **Q4 (`wmbd` seeds 7-12, re-read 898, `runs/wmbd_reread82.json`):** five readable seeds (7, 8, 10, 11, 12) all meet
  9.5's amended gate: support 1.00 / 0.95 / 0.95 / 1.00 / 0.90, gravity 1.00 in all five, untrained 0.00. With 9.5,
  `slots` now meets support + gravity in 8 of 8 readable fresh seeds (4-8, 10-12): P1's choice holds. Permanence 0 of
  5 (as expected, P5). **Seed 9 is unreadable:** its run did not finish (no exit status recorded, no final model); it is
  requeued when the owner says.
- **Seed 9 requeued** (2026-12-21; owner: "yes the restart was on purpose, requeue seed 9"). `main` was restarted on
  purpose by the owner at about 23:48 on 2026-12-20. That restart cut seed 9 short (at step 2,000) and requeued tour s7
  (888). It is not an outage.
  - The partial folder is kept as `runs/wmbd_slots_s9_interrupted_restart_20261220`.
  - The re-read without seed 9 is kept as `runs/wmbd_reread82_without_s9_20261220.json`.
  - Bench job 960 runs with unchanged settings (`rw/requeue_wmbd_s9.sh`), then re-read 961 (`runs/wmbd_reread82.json`).
  - It runs on `main` right after the P-A diagnosis (GOV-038 3.1.2). `rw/pa_diag_reorder2.sh` holds the pending
    tours and P-B tasks until 960 starts, and releases them after 6 h regardless.
  - **960 never trained (found 2026-12-22; my defect).** It exited in 0.1 s: `wm_bench.sbatch` had gained `--occlude 0` for P-D,
    which tree `wm2def_20261218_code` does not know. The job still ended normally, and 961 then failed on the missing file
    (and on my archived results file, whose name matched its search). The script now passes the option only when it is not 0;
    the archives are renamed (`archive_wmbd_reread82_without_s9_20261220.json`; two `wmbd_slots_s9_requeued_*` folders).
    Requeued unchanged: bench 996, re-read 997.
  - **Seed 9 read (2026-12-25; 996, 997): it meets the amended gate too:** support 0.95, gravity 1.00, untrained 0.00 with a real surprise scale (0.053). So Q4 is 6 of 6, and `slots` meets
    support + gravity in 9 of 9 readable fresh seeds (4-12). Permanence 0 of 6 (rel -0.10 in seed 9): watching does not teach it; it stays with P5. Q4 is closed.
- **Dream distillation OFF under WM2** (owner 2026-12-21; ASS-013 51.3). The plan above replaced the RSSM's trust gate with
  "the slot prediction error if dreams stay on"; dreams stayed on and the replacement was never built. Until it is,
  `dream_training.distill_measure_only: True` under `kind: wm2` measures the copying and never applies it.
  - **Corrects Q2's reasoning:** "the world model only reaches the policy as a detached input" is incomplete. Dream
    distillation was a second route, active in 18 of the 23 full WM2 `basic` runs, so "not WM2" is not established for
    the 3 failures (nor is the opposite: the gate does not separate them from the passes).
  - **Q3 moves to the real default** as X-4 (`fixd_20261221_code`, seeds 6-15, `fxwm2d_tour32k_s<seed>`), after X-1 (exact
    repeat) and X-3 (positive control). The nine pending Q3 tours are cancelled; seed 6's old run stays as a pair.

**What can change the policy, listed before the birth (2026-12-21; owner: "yes start on the list"):**
[ASS-047](../assurance/ass-047-what-can-change-the-policy.md). Nothing was changed. The drive has no evidence that it
points at anything, C-8 (learning progress on WM2) is almost silent as wired today, and a changed reward or a new joint
would erase the action head. Its section 5 proposes the birth set (B-1 to B-8), each the owner's call.

**Gate rule (owner):** "we cannot move ... onto another step without proven equivalence or satsifactory results from the
new brain for specific changes". Equivalence is checked by exact-repeat comparison where nothing should change (GPU runs
repeat per seed); satisfaction by the registered rule of each phase. A failed gate stops that line of work and records
the null.

**A2 build record (2026-12-22; owner: "Okay perfect otherwise, please keep going").** Steps 1 and 2 of the plan above are built.
- **Step 1, the squashed draw** (`policy.continuous_draw: tanh`, default `gauss` = unchanged; `_squashed_action_smoke` A-F pass).
  - Buttons and the old Gaussian are identical to the commit before in 8 of 8 settings (actions, weights, random state).
  - The first form of contract D failed and was changed only after measuring why: a target that JUMPS between -0.9 and 0.9 parks
    0.55 of the best guesses at the bound (plain Gaussian 0.8), a smooth one 0.00. An entropy bonus that counts the squash
    lowered 0.56 to 0.29 at weight 0.03 but aimed worse (0.19 against 0.16), so it was not added.
- **Step 2, a body in the loop** (`tools/devworld/reach_body.py`, `configs/games/body/reach_body.yaml`, `game.body: true`;
  `_reach_body_smoke` A-D and `life` pass). SkyBot's real loop runs start to finish on two joints: no button table, skill slots
  off, WM2 trained on the movements, imagined movements drawn from the same head, no traceback at DEBUG level.
  - Found on the way: the loop steps worlds from a pool, and a renderer belongs to the thread that made it (the first run
    stalled); a dropped world's renderer hung on the wrong thread. Each body world now lives and closes on its own thread.
  - Button games, old tree against new on the laptop: the same to 6 digits. That is not exact there, because the old tree also
    differs from itself by as much (three runs each); the exact check belongs on `main`.
- **The registered budget does not fit (open, the owner's call).** SkyBot's loop makes about 6.8 decisions a second on `main`
  (65,536 over two streams in 2 h 40 min, `posctl` seeds 18-23); the reference makes about 240. A2's 2,097,152 decisions would be
  about 3.5 days a seed, 524,288 about 21 hours. No seed is queued at that size. P-A2 reached 0.020-0.036 m from 220,000 of its
  own movements by planning (GOV-038 3.1.7), so the proposal is: a dry run of the head, then arm control in the main brain
  through planning first, with the policy head learning beside it.

**Where a decision's time goes (2026-12-22; owner: "3.5 days per seed is quite alot ... explore ways where we can increase the number
of movements per second, either by refining, shirking code or by potentially rewritting in rust?").** Measured on `main` beside three
benches, boost off, the real loop on the reach body, `posctl`'s settings (development tree, not evidence; ratios, not absolutes).

| Form | Decisions a second | Note |
|---|---|---|
| As it is | 7.0 | WM2 training is 87 % of the time: 240 steps for 1,024 decisions, 0.53 s each |
| WM2 trained a quarter as often | 19.4 | effect on learning unknown |
| Eight arms, almost no WM2 training yet | 82 | then out of GPU memory; acting speed only |

- **Inside one WM2 step** (about 445 ms alone): walking through the 32 moments is 278 ms, and there the processor's time to SEND the work
  equals the whole time, so the card waits. Decoding pictures is real card work.
- **Compiling the moment** (`torch.compile`): 445 -> 324 ms, gradients equal to 1.6e-7 (plain against itself 1.1e-9). Compiling the whole
  walk gave the same 324 ms. Removing the per-moment question to the card gained nothing; the processor alone took 2,065 ms.
- **Rust:** physics and pictures are 1 % of the time and everything but WM2 training is 13 %, so rewriting all of it could give at most
  1.15 x. WM2's own work already runs in compiled code; the waste is in how it is sent, which compiling and larger batches address.
- **Learning to reach by imagining needs far fewer movements:** P-A2's method on 50,000 decisions reached 0.013-0.029 m (3 of 3, development,
  GOV-038 3.5) with 20,000 WM2 steps.
- Not measured: larger batches (the card's memory is taken by the benches), and any effect on learning.

**Walking the moments side by side (2026-12-22; owner: "Is there a way we not walk through 32 moments one by one, but by doing them all at
once, like parallelized training?").** Yes, in part. Each moment needs the one before it, because that is how WM2 knows an object is still
the same object. `world_model.wm2.stride: 8` first walks the clip once in order without learning (cheap), which gives the true state at every
cut, then learns from the four pieces of 8 side by side. `world_model.wm2.compile_step: true` compiles one moment. Both default OFF.

| One training step, 8 clips x 32 moments, `main` | ms |
|---|---|
| As it is | 443 |
| Pieces of 8 / of 4 | 300 / 278 |
| Pieces of 8, compiled | 244 |
| The same, and the three look-aheads side by side | 183 |

- **Same numbers:** the losses agree to nine digits; starting the pieces from nothing instead of the true state changes them (falsifier).
- **Not the same lesson:** nothing learned in one piece reaches back into the piece before it. On random clips the gradient keeps its
  direction only in part (cosine 0.74 at pieces of 4), so it needs a learning check: GOV-038 3.7. Compiling alone is the same lesson (6e-7).
- Doing ALL moments at once would mean giving up the slots' step-by-step tracking, a different model: not proposed.
- Tests: `tests/world_model/_wm2_speed_smoke.py`.

**One recorded job: the full lesson, faster still (2026-12-23; owner: "If there are better options for the lesson being short than 8 moments,
that would be best, otherwise learning would be extremely hurt in the future for longer lessons").** `world_model.wm2.record: true`
(default OFF) replaces `stride` and `compile_step`, which are removed; no run ever used them. The card records the whole walk through a clip,
forward and backward, once (`torch.cuda.make_graphed_callables`), then replays it, so the thousands of small jobs are sent as one.

| One training step, 8 clips x 32 moments, `main`, beside three benches | ms | Longest lesson |
|---|---|---|
| As it is | 456 | 32 moments |
| Pieces of 8, compiled, look-aheads side by side (removed) | 183 | 8 moments |
| Recorded walk | 222 | 32 moments |
| **Recorded walk and look-aheads** | **153** | **32 moments** |

- **The same lesson:** gradients 2e-7 apart; after 40 updates the weights are 4e-4 of the distance moved apart (the plain walk against itself:
  2e-4). The last moment still teaches the first. So no learning test is needed, and P-S (GOV-038 3.7) is withdrawn.
- **It cannot go stale:** a recording is tied to the addresses of the weights. Loaded weights are followed, moved or copied ones recorded again;
  with that guard blinded the lesson is wrong by a factor of 2 (falsifier). A reset or hidden frames inside a clip: the plain walk.
- **Limits:** CUDA only; at most 4 clip shapes; the longest lesson is still the clip, 32 moments. Longer clips are now affordable in time,
  not yet in memory. Memory for the recording: about 0.2 GB.
- Tests: `tests/world_model/_wm2_speed_smoke.py` (A to F, C to F on the card).

**Independent review of A2 steps 1-2 (2026-12-22), to fix before any counted run.** The squashed PPO was found exact and buttons unchanged. Open:
(1) nothing measures the registered best-guess distance; the episode log is the sampled one, and a perfect aim with spread 0.5 would read
0.116 m; (2) the 50-step limit is stored as a death, the reference bootstraps it; (3) a crash before `close()` can hang the process;
(4) the entropy bonus counts the draw before the squash (weight 0.03; the reference uses 0 for joints); (5) `rssm_v1` crashes on a body when
its flow head is on; (6) targets repeat after a rebuild; (7) the options-off path hands the policy no body sense; (8) the `life` test cannot
see a drive that died quietly; (9) the dream actor is not squashed; (10) the curiosity gate's "idle" is mid-range, not holding still;
(11) the draw type is not saved with the brain; (12) misleading readouts.
Fixed 2026-12-22: (3), (5), (11), and the running total in (12). Open, and required before the policy head is judged on the arm: (1), (2),
(4), (6)-(10). None of them touches reaching by imagining, which uses neither the policy head nor the end-of-episode label.

### 5.7 Using all of `main`: graphics memory, RAM and processor (owner 2026-12-23)

Owner, after fitting 32 GB (about 38 GB usable; 32 threads since 2026-12-22): "include the graphics memory limit in the slurm update. Move smaller jobs to the processor, and if we could measure how
much jobs actually use so we could potentially trim their vram usage ... Redoing some scratch work instead of storing on vram would be great as well, even if they run slightly slower ... Careful
not to cut quality learning ... test the graphics usage first then set limits". **Order: measure, trim, then limit.** Slurm's file is changed once, after the new cooler is in.

**Where the memory goes** (`tools/perf_vram.py`, `main`, one lesson of 4 clips x 32 moments, beside two other jobs). The weights are about 5 MB. A lesson draws about a thousand pictures (5 slots x every moment, three
times over) and keeps every half-drawn one until the end.

| Setting | Memory needed | Held by PyTorch | Whole process | Time a lesson |
|---|---|---|---|---|
| plain | 916 MB | 934 MB | 1,182 MB | 568 ms |
| `lean` | **484 MB** | 534 MB | 782 MB | 602 ms |
| `record` | 930 MB | 1,206 MB | 1,566 MB | 174 ms |
| `record` + `lean` | **469 MB** | 878 MB | 1,238 MB | 122 ms |

Times share a busy card (`record` + `lean` faster than `record` is noise): read them as "no large cost". About 250 MB of every process is the card's own overhead.

- **`world_model.wm2.lean`** (default OFF): the pictures' workings are let go and drawn again on the way back. The lesson is the same: loss and weights equal to the last bit on the processor (contract O of
  `_wm2_smoke.py`); on the card the losses are equal and the weights differ in the ninth digit, as they do between the other settings.
- **Never trimmed to save memory:** clips a lesson, moments a clip, amount of study, precision (half precision has rounded the picture away before, GOV-038 3.5.2).
- **Seen whole:** a SkyBot `basic` run grows from 2.7 to 3.2 GB in its first ten minutes. Two of them and a reaching life do not fit in 8 GB; a limit set from the first minutes would be wrong.

**Next:** (1) the true peak of each kind of whole run, with and without `lean`; (2) one `basic` run with `lean` against a known run, number for number, before any counted job uses it; (3) Slurm: memory and threads
as they are now, and the card shared out by measured need; (4) scoring, readers and small checks as processor jobs, timed first. One comparison never mixes the two.

#### 5.7.1 The new cooler, and Slurm's one update (2026-12-24)

- **Cooler** (fitted by the owner): every thread at full load for 150 s reached 59 C with boost on, all cores at about 4.1 GHz; the old cooler hit the 95 C limit. 167,240 sums compared, 0 wrong. About 32 GB
  of memory in use for two minutes, 142 rounds of patterns written and read back, 0 wrong. **Boost stays on; own checks on `main` need not be kept light any more.**
- **Slurm** (`homelab-infra`, its Slurm role alone): `main` is now 32 CPUs, 38,000 MB (35,952 for jobs) and a countable `vram:7600`. A job asks for its share with `--gres=vram:N` (MB). Slurm counts it and does not
  enforce it: **a job that shares the card and does not ask is invisible to the count.** Proven: two jobs of 3,000 run and a third waits; 9,000 is refused.
- **Until whole runs are measured** learning jobs ask for 3,700 and the bench 3,000, so two share the card. A read-only recorder notes each job's real use every 20 s
  (`/workspace/experiments/vram_20261223/use.csv`); the requests come down to the measured peaks plus a margin.
- The card is the limit, not the processor: two learning jobs keep it 99 % busy with 8 of 32 threads.

#### 5.7.2 The processor and the spare RAM (2026-12-24; owner: "can't we use the cpu memory + other threads for more jobs, even if they are learning?", then "yes go ahead")

**What fills a lesson.** 4 clips x 32 moments, counted once per block of memory: 855 MB kept, of which 761 MB is drawing, 66 MB looking, 27 MB the rest; the weights are 4.3 MB. A lesson draws 348 scenes (128 to check what was seen, 124 the
next moment, 96 further ahead) x 5 slots = 1,740 small pictures, and each keeps its half-drawn stages (about 0.45 MB) until the way back.

**One lesson, measured beside two learning tests:** the card 186 to 251 ms (`record` + `lean`). The processor: 1,247 ms on 4 threads, 974 ms on 8, and 3,170 to 3,700 ms each when six run at once, about twice the work of one: more threads
do not help much further. Bigger batches on the card save at most a fifth (8 clips 354 ms, 16 clips 856 ms), so several brains in one batch is not worth building.

- **Moving weights between RAM and the card, as local language models do, is not worth building:** the weights are 4.3 MB. The scratch work is what is large, and `lean` halves it without moving anything.
- **Learning on the processor** is about 5 to 6 times slower: fit for tests nobody waits for. A comparison stays on one kind of hardware.
- **X-2 learns on the processor but draws on the card:** `ppo_ref.py` has no CUDA path, and its MuJoCo pictures take 729 MB of the card a run. Found by starting three at once (2026-12-24): the card stood at 6,985 MB with 812 free beside
  two counted lives that were still growing. Two were stopped within four minutes, their started folders kept as `..._stopped_20261224`; no life was hurt. One (job 1031) goes on. The other five are resubmitted with the registered settings
  (ASS-013 51.1) and `--gres=vram:800` (ids in `runs/x2_ids.txt`). **Lesson: "learns on the processor" is not "does not use the card": read `nvidia-smi` for graphics (G) processes too.** The recorder's own list
  (`--query-compute-apps`) leaves them out; the total it notes includes them.
- Slurm does not cleanly take back a `vram` request once a job has one: cancel it and submit it again.
- **The 27.5 GB clip stream** is read once into spare RAM from outside the job when a watching test starts (a job's own reads count against its memory limit). The clips a job gets are the same.
- **Next:** a third test on the card once a whole life's peak is known.
- **Whole runs, measured (2026-12-24):** a see-it-and-reach life peaks at 2,545 MB of the card (next ones ask 2,800, not 3,700); the watching bench at 2,794 MB (asks 3,000). `basic` and the tours are not measured to the end yet: they keep 3,700.
- **The clip stream read once into spare RAM** (166 s; bench seed 2, job 1010): 2,000 steps at 787 s and 6,000 at 2,181 s, against 2,576 s and 7,328 s for seed 1: about 3.3 times faster. Seed 1 ran on an older tree that read
  through a memory map, and beside other jobs, so the single reads and the spare RAM are not told apart.
- **`basic`, measured to the end (2026-12-24, jobs 1006-1008):** 3,178, 2,950 and 3,178 MB of the card and about 4,000 MB of RAM (next ones ask 3,400). Two such runs leave about 1,400 MB, so a third test on the card has to be a small one,
  or learning runs need `lean`. The tours are not measured yet: they keep 3,700.

- **Correction (2026-12-24, same day): the RAM figure for `basic` above is wrong.** About 4,000 MB is what the recorder caught every 20 s; the runs' own record says a peak of 5,057, 5,020 and 5,048 thousand kB, about 4,940 MB, under
  a limit of 5,000 that Slurm enforces by killing the job. `posctl.sbatch` now asks 6,000. **Read the peak from the run's `time.txt`, not from the recorder.**

#### 5.7.3 Does SkyBot learn as well with `lean`? Registered 2026-12-24 before it runs (owner: "Could we prioritize the memory saving tests?")

Tree `lean_20261224_code` (a commit's full archive). `tools/reftest/posctl.sbatch`, everything as BR-1 (GOV-039 8.11): `basic`, 32,768 decisions, seeds 1-3. BR-1's tree has no `lean`, so step 1 ties the two trees together.

1. **The new tree changes nothing by itself** (`NAME=short`, `lean` off, seed 1, 3 segments): its episodes equal the first ones of `posctl_body_20261223_code_s1`, return for return. If not, the three runs of step 2 are compared with
   nothing and a plain run of the new tree comes first.
2. **`lean` on, seeds 1-3, whole runs.** It passes when ALL hold:
   - at least 2 of 3 learn `basic` (last tenth above -50), the rule BR-1 used. Without `lean` 20 of 23 WM2 seeds did;
   - the card's peak falls by at least 15 % against the same seed's plain run (3,178 / 2,950 / 3,178 MB). This is also the proof that the switch acted.
- Reported, not judged: the episode at which each run first differs from its plain twin (the weights differ in the ninth digit on the card, so they must part at some point); when each begins to score; hours a run.
- **What a pass allows:** `lean` in counted runs on throwaway brains, and a third test on the card where the sums allow it. It does not change the default, which is the owner's. **What it cannot show:** a small loss of learning; three seeds are too few.

**First read, and a fault of mine (2026-12-24; jobs 1049, 1050).**
- **Step 1 passes:** the new tree with `lean` off repeats BR-1's seed 1, all 43 episodes of the check. (Its line `POSCTL FAIL` only says that 768 decisions are too few to learn in.)
- **The fault, recorded before its fix:** I submitted the whole runs with `SEGS=32`, which is 8,192 decisions, not the registered 32,768 (`SEGS=128`). Job 1050 therefore ends at -106.9 and is marked FAIL. **It says nothing about `lean`:**
  the plain run of the same seed stands at -106.90 at the same point. It is kept as `runs/posctl_lean8k_...`; jobs 1051 and 1052 were cancelled before they started.
- **What it does show:** with `lean` on, SkyBot lived the same life as without it, all 400 episodes of 8,192 decisions, return for return, learning included. The card's peak was 2,482 MB against 3,178 (22 % less). 42.3 minutes against 38.1 to decision 8,000,
  beside other jobs in both.

**Amended before the whole runs start.** Seed 1 runs first, 32,768 decisions; seeds 2 and 3 are held.
- If seed 1 repeats BR-1's seed 1 return for return to its end, `lean` changes nothing SkyBot does. Then it passes on that and on step 2's memory bar, and seeds 2 and 3 are not run: they would repeat known runs.
- If it parts from its twin anywhere, seeds 2 and 3 run and step 2's rule is read as first written.

#### 5.7.4 `lean` on a whole run: PASSES (read 2026-12-25; job 1061)

Rule: 5.7.3 as amended.

| `basic`, seed 1, 32,768 decisions | Plain (BR-1) | `lean` |
|---|---|---|
| Episodes | 6,687 | 6,687, the same ones: every return and length equal, stream by stream, to the end |
| Last tenth | +78.72 | +78.72 |
| Peak of the card (MB) | 3,178 | 2,484 (21.8 % less; bar 15 %) |
| Peak of RAM (MB, `time.txt`) | 4,939 | 4,894 |
| Hours | 2.7 | 6.4 |

- **`lean` changes nothing SkyBot does in this run.** Seeds 2 and 3 (1062, 1063) are not run and were cancelled before they started.
- **What it allows:** `lean` in counted runs on throwaway brains, asking 2,700 MB. The default is unchanged and the owner's. Shown for `basic` only: a body run with `lean` first repeats a known one.
- **The hours are not a price of `lean` as such.** Job 1050, the same switch, tree and seed, took 42.3 min to decision 8,000; this run took 103 min to 8,192. What differed is what shared the card: here two tests that study without
  pause. What `lean` costs by itself was not isolated (5.7.3: 42.3 min against 38.1, beside other jobs in both).
- **For planning:** a third test that fits in the card's memory is not free. Beside two studying tests `basic` ran about 2.4 times as slowly as beside two `basic` runs. Put tests that study all the time beside each other only when nobody waits.

#### 5.7.5 `lean` is the DEFAULT (2026-12-25; owner: "Can we turn on the memory saver by default? Does the memory saver influence results?")

`configs/universal.yaml`: `world_model.wm2: {lean: true}`. It takes effect from the first code tree built after this change; jobs already running or queued use older trees and are not touched. `LEAN=0` in `posctl.sbatch` is now the plain control.

- **Does it influence results? Not in anything measured.** On the processor the lesson is the same to the last bit; contract O of `_wm2_smoke.py` now also shows it with SkyBot's 13 body feelings, and beside `scene_token`, the inverse lesson and hidden
  frames. On the card the losses are equal and the weights differ in the ninth digit (5.7). A whole `basic` run was the same, episode for episode (5.7.4).
- **Not shown:** a whole BODY life. 5.7.4 asked that one first repeat a known life; that cannot be done, because a body life does not repeat itself even without `lean` (GOV-038 3.9.6). The lesson-level evidence stands in for it.
- **The rule that follows:** both sides of a comparison use the same setting. A new result is not set against an old plain body life as if only the thing under test differed.
- **Its price is time,** 602 ms a lesson against 568 on a busy card (5.7); what a whole run pays was not isolated. A job that has the card to itself may turn it off.
- **Before the first wave of a tree with this default:** its positive control (R-1), which should repeat the known `basic` run.
- **Tools that build WM2 themselves** (`play_goals.py`, `reach_plan.py`, the bench) do not read this config and stay plain.
- **Checked:** the 55 suites that read the shipped configs. 50 pass (`_replay_mix_smoke` only when given more than seven minutes). Five fail, and fail alike without the change: `_reward_fixes_rf0_smoke`, `_config_keys_smoke` (`body_planner` and
  `diary` are not declared optional), `_fast_learner_smoke`, `_hybrid_policy_smoke` (G) and `_ta_grpo_smoke`. They are older faults, to be repaired on their own.
- **The older faults repaired (2026-12-26):** these five and four more old failures (`_async_wm_smoke`, `_consequence_smoke`, `_scout_reward_smoke`, `_streaming_loop_smoke`) now pass, 9 of 9. Every one was the test that had fallen behind, none a fault in
  SkyBot: stand-ins without a newer setting (four), a default changed by the owner (one), a renamed or undeclared key (two), a check of the old form of the code (two). `_streaming_loop_smoke` is stricter than before: the state a segment starts from must
  equal the one the last ended with, value for value. `_fast_learner_smoke` H measures speed and fails when many suites run beside it.
- **The positive control of the first tree with this default (read 2026-12-26; job 1082, `young_20261226_code`): the same run.** All 400 episodes of its 8,192 decisions equal those of the known `basic` run (209 and 191, in order, on both streams). Its own verdict reads
  "fail" (last tenth -106.9) only because the run is a quarter as long as the learning needs; the known run stood at the same place.

## 6. What the change affects, and how each is re-checked

Owner: "if everything needs to be rebuilt and rechecked then that must be so (in very short verification tests)".

**Rule:**
- A mechanism that is **on by default** and reads the world model gets a tier-1 check on WM2 (minutes to an hour). If it
  fails, it is rebuilt or removed.
- A mechanism that is **off by default** and reads the world model is **retired** (switch and code removed in P4) unless a
  phase here needs it, in which case it is rebuilt then.

P2 starts with an inventory made by reading the COMPOSED config (`compose` of `configs/universal.yaml` over
`configs/minecraft_skybot.yaml`), not the files: every enabled key whose code reads `WorldModel`/`rssm` outputs. It is
recorded in this section before any check.

| Area | Examples | Check on WM2 (tier 1 unless stated) |
|---|---|---|
| Training loop and replay | sequence replay, `replay_mix`, MEM-1/MEM-1b, prioritised replay | dry run with the counters (rows drawn, windows); MEM-1's share effect re-read in P3 (tier 2, 3 seeds) |
| Dreams / imagination | `dream_training`, imagined rollouts, `imagination_curiosity` | off unless the inventory shows on; if on, a dream-off vs dream-on `basic` check |
| Intrinsic drives | ICM, E3B, episodic and lifelong novelty, `learning_progress` | replaced by C-8 on WM2; the others retired unless on by default |
| Affect | death predictor, appraisal, anticipation, emotion pay | the death predictor's AUC on WM2 features (it was 0.94-0.96 on the RSSM); emotion pay stays off (futility, ASS-038) |
| Old object and latent work | `slots` (GOV-026 OC-2), `object_dynamics` (OC-1), `latent_target` (WP-22), `feed_probs` | absorbed into WM2 or retired |
| Policy interface | `hybrid` reads the detached latent; the LSTM | `basic` positive control and the maze memory screen (the foundation tour) |
| Symbolic / knowledge graph / skills | symbolizer, grounding head, skill bank, glue layer | inventory decides; any that is on gets a "runs and its counter moves" check |
| Telemetry and tools | z-info, viewer, `cue_hprobe`, `voe_probe`, portability tour | each tool gets a WM2 path or is marked RSSM-only |
| Checkpoints | `world_model.pt` shapes | old brains do not resume into WM2 (refused clearly, as for `rssm` policies) |

## 7. Risks

| Risk | Sign | Response |
|---|---|---|
| Slots do not bind objects from scratch | slots in use stays at 1 or all K equally; the hidden probe at the untrained level | C-3b motion target; more iterations; lower K |
| Abstract prediction collapses | embedding spread falls to 0; the loss falls while the probes do not improve | stronger guard; EMA rate; the reconstruction anchor stays higher |
| The bench passes but SkyBot's build does not | P2/P3 fail where P1 passed | the bench model IS the reference for P3 (GOV-034's rule: the reference passes, SkyBot fails = a suspected defect) |
| Slots fail on Doom/Minecraft textures | P3 texture check | C-3b; acuity schedule |
| Compute | runs too slow for two at a time | smaller K, smaller decoder, fewer readouts; the bench's measured per-step cost sets budgets |
| The policy, not the world model, limits behaviour | P3 behaviour fails with physics passing | C-0 first; the policy reads slots only in P3 |
| Novelty again | D0b P near 0.5 | the D0b control runs in every readout, so it cannot be missed |

## 8. Compute plan: many tests per run

Owner: "Lets try to run multiple tests during individual runs to save time if we can, I do not have that much compute."
- **Every bench run reads all its tests at six points** (P1):
  - step 0 is its own untrained reference (no separate untrained runs);
  - step 100 matches SkyBot's D0 exposure (about 1.6 passes over the clips);
  - later points show where learning shows, which sizes any later budget.
- **The foundation tour** (P3, P4): one brain, one run, four tests: watch D0 clips (physics probes) -> the hidden maze
  (memory) -> ViZDoom `basic` (control) -> the maze again (retention). Each leg's result carries its effect counters. It
  replaces four separate waves.
- **Readers and probes run on the CPU nodes** (`skybot`, `node1`, OPS-012 section 13); SkyBot learning runs stay on `main`.
- **Slurm enforces `--mem`** (found 2026-12-16: a bench dry run was killed at 1.45 GB under a 900 MB request; ASS-013
  section 50). Requests are sized from measured peaks: bench 3,500 MB; memory-on SkyBot runs 6,000 MB, so two at once
  on `main`.

## 9. Records

- Every phase registers its protocol before its runs (ASS-046 for P1) and appends its results there.
- CLAUDE.md section 1 carries the current phase.
- Each new code tree on the cluster names this plan in its `SNAPSHOT_NOTE`.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-018](../decisions/adr-018-care-of-the-permanent-brain.md): The care of SkyBot's permanent brain
<!-- backlinks:end -->
