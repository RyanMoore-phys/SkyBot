# Learning without a mountain of experience: planning, early infancy, hierarchy, novelty and hidden objects

> **Document control:** [GOV-038](../README.md#governance) · Governance / program plan · **State:** Adopted (owner, 2026-12-20); P-A and P-B registered and queued · **Custodian:** Repository maintainer · Revision history: Git.

Builds on [GOV-037](gov-037-world-model-rebuild-plan.md) (WM2, the body track) and [ADR-016](../decisions/adr-016-no-llm-written-weights-in-skybot.md).

## 1. Why

The owner, 2026-12-20: "We need to figure out how to solve the issues of SkyBot's learning without feeding it a sheer
amount of experience ... 2 million decisions for 2 joints is absurd". The evidence:
- the reference PPO reaches the A0 target within 0.10 m only at about 2,097,152 decisions (GOV-037 5.6); trial and error
  costs millions of decisions for two joints; SkyBot's body has about 90 actuators;
- full SkyBot acts at about 4 decisions a second on `main`; at that rate one simulated infant-year takes more than a year;
- watching alone, at our scale, learned gravity and support but not permanence or solidity (ASS-046); pixel-error surprise
  tracks visual change, not violation (D0b, D0c);
- 13 % of WM2 runs settle on a mediocre `basic` behaviour (GOV-037 5.6, Q2): exploration by trial and error stalls.

## 2. The owner's decisions (2026-12-20)

"Pretrain SkyBot on its own world, give it a long 'early infancy' before it acts. We need 5, 4 with the goal driven by
curiosity, avoid 3 for right now, 2, and 1."
- **Early infancy on its own world (self-pretraining).** SkyBot watches a large amount of its OWN worlds' first-person video
  before it acts. These are SkyBot's own experiences: ADR-016 (no outside-model weights) is unchanged.
- **(4) Planning, with goals from curiosity.** Actions chosen by imagining candidate sequences inside WM2 (model-predictive
  control); the goal comes from curiosity (learning progress), not from a teacher.
- **(5) A hierarchy of world models** (fast motion, slow events and goals).
- **(2) Novelty versus violation** solved in the measure and the model.
- **(1) Hidden-object memory.**
- **(3) Human approval: not now.**

## 3. The work, in order, each with its gate

| Step | What | Gate |
|---|---|---|
| **P-A** plan-to-reach | `tools/devworld/reach_plan.py`: motor babbling -> WM2 learns its actions -> CEM planning to a goal picture on A0 | registered in 3.1, queued first |
| **P-B** early infancy at scale | render a large stream of SkyBot's own first-person physics video (`wm_bench.py stream`); train `slots`, `latent`, `slotlat` far longer on it | registered in 3.2 |
| **P-C** novelty versus violation | the bench's surprise read in WM2's object space and relative to a habituated baseline, beside the pixel reading | built after P-B's read; contracts first |
| **P-D** hidden-object memory | occlusion training (frames withheld at random, the slots carried through the gap and scored when the object returns), then by acting in B2 | a screen against WM2 without it on the permanence gap rule |
| **P-E** curiosity-chosen goals for the planner | the planner's goal is a predicted state of high learning progress (C-8), not a teacher's picture | on A0 after P-A passes: reaching emerges without a goal image |
| **P-F** hierarchy | a slow world model over WM2's states (events, a few steps per slow step) proposing subgoals the fast planner reaches | after P-E; on a two-stage A0 task |

The policy's exploration plateau (13 % in `basic`) is read beside P-A: planning may make it matter less.

### 3.1 P-A, registered before any run (2026-12-20)

`reach_plan.py` (contracts `tests/devworld/_reach_plan_smoke.py` A-C), tree `wm2pa_20261220_code`, `main`. Babbling budgets
10,000, 50,000 and 200,000 decisions x seeds 1-3; WM2 20,000 gradient steps on the babbling; CEM 256 candidates, horizon 8,
3 refinements, replanned every step; 40 fresh targets. The goal is a first-person picture of the hand on the target (the
experiment tests planning; curiosity-chosen goals are P-E).
- **Rule:** a seed REACHES when its mean final hand-to-target distance is <= 0.10 m (A1's bar; random arm 0.30, still 0.25).
- **P-A passes when, at 200,000 babbling decisions or fewer, 2 of 3 seeds reach** (the reference: 2,097,152 decisions).
- Recorded beside it: the smallest budget at which 2 of 3 reach, reached share, wall time.
- If it fails: is the model or the planner short? Read the model's prediction error on held-out babbling before any change.

### 3.2 P-B, registered before any run (2026-12-20)

A stream of 60,000 fresh possible clips (8 x P1b's 15,000 clips; `wm_bench.py stream`, seeds disjoint from training and
probes) rendered once on `main`'s disk; `slots`, `latent`, `slotlat` seeds 1-2 at 45,000 steps (3 x P1b), colour target,
K = 8, read by ASS-046 8.2's re-read (support, gravity, the permanence gap rule).
- **P-B passes ("scale helps") when a design that failed at P1b's scale passes 9.5's amended gate (support and gravity)
  in 2 of 2 seeds, or when any design meets the permanence gap rule (>= 15 of 20 gaps > 0 and rel >= 0.10) in 2 of 2.**
- Recorded: every design's shares and gaps beside its P1b values.

## 4. Queue (2026-12-20)

Ids in `runs/queue_gov038_ids.txt`. To put GOV-038 first (owner: "queue the tests for these changes as soon as
possible"), the eight GOV-037 Q3 tours not yet started (889-896, all PENDING, checked) were cancelled and resubmitted behind
it (916-923: seeds 8-15, unchanged). Running jobs were not touched.
- **P-A:** 902-910 (`rw/plan_reach.sbatch`; budgets 10,000 / 50,000 / 200,000 x seeds 1-3; contracts first;
  `runs/pa_reach_b<budget>_s<seed>/summary.json`).
- **P-B:** 911 renders the 60,000-clip stream to `main`'s large drive (`/mnt/temp_drive/devworld_stream/`); 912-914 train
  `slots`, `latent`, `slotlat` seeds 1-2 at 45,000 steps (prefix `pb45k`) after it; 915 re-reads them (`runs/pb45k_reread82.json`).
  Note: the stream generator's seeds start where P1b's did, so its first 15,000 clips are P1b's stream; all are disjoint
  from D0's training and probe clips.

### 3.3 P-D, built and registered before any run (2026-12-20)

**Built:** `WM2WorldModel(occlusion_p, occlusion_len)` (default 0: training exactly as before; `tests/world_model/_wm2_smoke.py`
L, with its falsifier) and the bench's `wm_bench.py train --occlude P` (default 0: unchanged; bench suites pass). In
training, a sequence with probability P has a 4-frame gap it does not see: its slots keep their prediction there, and the
gap and the frame after it are still scored, so predicting what comes back needs the objects carried through the gap.
**Screen:** `slots`, colour target, the P1b stream (15,000 clips), 15,000 steps, K = 8, `--occlude 0.5`, seeds 1-3, prefix
`pdocc`, beside P1b's `wmbs` `slots` seeds 1-3 (identical except the gaps; permanence gap rule met 0 of 3, ASS-046 8.3).
- **P-D passes when the permanence gap rule (>= 15 of 20 gaps > 0, rel >= 0.10) is met in 2 of 3 seeds AND 9.5's amended
  gate (support, gravity) still holds in 2 of 3.** Read by ASS-046 8.2's re-read (`runs/pdocc_reread82.json`).

### 4.1 Queue update (2026-12-20)

P-D queued: 924 (`slots`, `--occlude 0.5`, seeds 1-3, tree `wm2pd_20261220_code`; `rw/wm_bench.sbatch` gained `OCCLUDE`,
unset = as before, backup `wm_bench.sbatch.pre_occlude_20261220`), 925 its re-read. The eight Q3 tours (916-923, all
PENDING, checked) were cancelled and resubmitted behind it as 926-933 (seeds 8-15, unchanged). Order on `main` now: the
running tours (s6, s7), the WM2 bench seeds 9-12 and their re-read, the reach seed 6 rerun, **P-A (902-910), P-B (911-915),
P-D (924-925)**, then the tours. Next to build while they run: P-C (novelty versus violation in object space and against a
habituated baseline), then P-E (curiosity goals) and P-F (hierarchy) after P-A's read.

### 3.4 P-C, built and registered before any model is read (2026-12-20; owner: "go ahead and build P-C")

**The question.** Is a never-watched possible event (the novel twin) surprising only because it is new, while an
impossible one is surprising because it breaks what the model knows? Pixel surprise cannot say: it follows how much
changes (ASS-046 9.8: the flap twin was about 10 times as surprising as the ball through the wall, in every trained model).

**Why not "habituate, then test".** Letting the model get used to the twin and then comparing it with the impossible clip
favours the impossible clip for ANY learner, physics or not (the twin is now familiar, the impossible clip is not). That
design was considered and dropped before it was built.

**The measure: habituation RATE, as in infant studies.** Infants' interest in a new but lawful event falls off fast with
repetition; at an impossible event it falls off slowly. Here, by the model's own learning (no outside signal):
- a copy of a saved model takes S = 200 steps of its own training loss (batch 8, 20-frame windows, its training learning
  rate and K) on 20 clips of ONE family: the twin family or the impossible family, seeds 700000-700019 (never the probe
  clips; disjoint from D0's training, the P1b/P-B stream and the probes);
- `drop` = 1 - (window surprise after) / (window surprise before) on the held-out probe clip of that family (the 20
  D0b / D0c probe pairs per event, the bench's window of 10 frames from the onset);
- per pair, **D = drop(twin, after habituating to twins) - drop(impossible, after habituating to impossibles)**. D > 0:
  the lawful event's surprise wore off faster (novelty); D <= 0: no difference;
- read for the trained model and the untrained model of the same seed (no physics: the reference), and an A/A (the twin
  family habituated twice with other minibatches: the measure's own noise).

Tool `tools/devworld/wm_bench_habituate.py` (`render`, `read`, `merge`); contracts
`tests/devworld/_wm_bench_habituate_smoke.py` A-H, with falsifiers (all pass on the Mac).

**Channels.** `primary` (the decoded frame, the bench's instrument) carries the verdict. `object` (each slot's prediction
error against the slot it later inferred, weighted by the slot's share of the image) is reported with the same rule but
is descriptive, because the object readout is not yet a working instrument (ASS-046 9.6).

**Per event and run (primary):**
- the read is **valid** if habituation did something: the trained model's mean drop >= 0.20 on both families. An invalid
  read is "not measured", never "no violation";
- it **favours violation** if the share of pairs with D > 0 is >= 0.70 AND that share is >= 0.20 above both the untrained
  model's and the A/A's.

**Registered set:** `wmbc` `slots` seeds 4-6 (9.5's confirmation models; gravity and support learned there). Events:
support, gravity (learned and fair twins: the measure must find them), solidity (the flap twin, unreadable so far, 9.8)
and permanence (pixel-identical in the window, 8.1; expected to read nothing).
- **P-C passes ("the measure separates novelty from violation") when the reads are valid for every event in >= 2 of 3
  seeds AND support and gravity each favour violation in >= 2 of 3.**
- Then, read under it: solidity (and permanence) favours violation in >= 2 of 3 = a solidity expectation is measurable
  by watching after all. If P-C fails, this measure is not used and solidity stays with P5 (9.8).
- **Recorded before the read:** this is a new instrument with an untested premise: that, for a network, a lawful new
  event is absorbed faster than an impossible one. If the twins' and impossible clips' drops are both near 1 or both near
  0, D is noise and the read is uninformative. The untrained control covers differences in clip structure; it does not
  cover a twin that is simply easier to learn for reasons other than physics (the flap's motion is larger and regular).

**Where it runs.** The habituation clips are rendered once on `node1` (EGL; `main`'s memory is full with two tours), with
a check against `main`'s saved probe clips: more than 0.1 % of values off by more than 2 levels stops the chain. The
reads run on the CPU nodes, one task per run and event, two threads each, and are merged.

### 3.4.1 Independent review before any read (2026-12-20): findings, and the rule amended before any model is read

A cold review of the tool (results auditor, change-preflight rule 7) found, before any saved model was read:
1. **A verdict bug:** the "0.20 above" margins compared floating-point shares, so a margin of exactly 0.20 failed
   (0.70 against 0.50 was refused). The same pattern exists in `wm_bench_d0c.py` and `wm_bench_reread.py`; their past
   reads had untrained shares of 0.00, so no past verdict changed.
2. **The main confound:** `drop` = 1 - after/before grows with the starting surprise when habituation pulls surprise
   toward a floor the model cannot go below. Solidity's violation starts at about 10 % of the flap's surprise, so solidity
   could "favour violation" by this artefact alone; support and gravity would be biased the other way. Neither the
   untrained control nor the A/A covers it (on a toy, two lawful families differing only in size gave D > 0 in 6 of 6).
3. Support's impossible clip starts from a pose watched hundreds of times; its twin from one never watched. A model that
   memorised training trajectories could show D > 0 without general physics (recorded as a limit of interpretation).
4. Reads did not repeat: the model draws its open-loop starts from numpy's global generator, which `habituate` did not
   seed.
5. The "measure works" verdict required EVERY event to be valid, so an unmeasurable permanence would have failed it.
6. Validity required the IMPOSSIBLE family to drop too, which is exactly what a violation should resist; and it used
   means of ratios, which one tiny baseline can swing.
7. One time point (200 steps) is not a rate.
8. Smaller: the object channel can drop by gate drift alone (descriptive only, unchanged); P-D models were habituated
   without their occlusion setting; `merge` did not check that parts agree; the renderer check covered the twin only.

**The rule as amended (replaces 3.4's measure and rule; set, tasks and places unchanged):**
- **Floor-corrected removal.** Per probe clip: `removed(S)` = (before - after(S)) / (before - f), where f is the model's
  own median window surprise, before habituation, on WATCHED-KIND possible clips of the same event (D0's 20 held-out
  possible probe clips of that event). It is the share of the surprise above the familiar level that habituation took
  away, so a clip that starts higher does not drop "more" by construction. A clip less than 10 % above f is
  unreadable (no excess to remove); `removed` is clipped to [-1, 2].
- **A rate, not a point.** `rate` = the mean of `removed` at S = 25, 50, 100 and 200 steps of one habituation run.
  Per pair, D = rate(twin | twins) - rate(impossible | impossibles).
- **A/A on both sides.** Each family is habituated twice (minibatch seeds s and s + 1000); the per-pair A/A
  D' = [rate_tw(s) - rate_tw(s')] - [rate_im(s) - rate_im(s')] gives D's own noise. Floor = 2 x sqrt(2) x SD(D') /
  sqrt(pairs).
- **Valid** (per event, run): habituation took on BOTH families' own habituation clips (median in-sample drop at 200
  steps >= 0.20), and >= 15 of 20 pairs are readable.
- **Favours violation:** of the readable pairs, D > 0 in >= 70 % (counts, not floats); that count is >= 4 pairs above the
  untrained model's; and mean D - mean D(untrained) >= the A/A floor.
- **P-C passes when support AND gravity each are valid and favour violation in >= 2 of the 3 registered seeds.** Each
  other event is judged on its own validity: solidity (or permanence) "reads as violation" only if valid and favourable in
  >= 2 of 3; an invalid event is "not measurable" and does not touch P-C's verdict.
- Recorded per event, descriptive: the correlation between D and log(twin's / impossible's starting excess) over pairs
  (a strong correlation would mean the starting size still drives D), the plain and habituated shares, and the object
  channel.
- Every read repeats exactly (numpy's generator seeded inside habituation); P-D models habituate with their own
  occlusion setting.

### 3.4.2 Second review before any read (2026-12-20): the floor is each family's own; amended again before any read

The reviewer re-read the rewritten tool (no crash on real shapes) and found:
1. **Code and text disagreed:** 3.4.1 says ">= 4 pairs above the untrained model's"; the code compared SHARES of readable
   pairs, which differ when the two models have different readable counts; the code also counted an untrained model with
   no readable pair as the null 0.5, which 3.4.1 does not say.
2. **The familiar level f came from other clips** (D0's possible clips). `removed` is unbiased only if each family's
   reachable floor equals f; the flap's large motion likely has a higher floor (the old artefact again, toward
   "violation"), support's static clips a lower one. Contract I built both curves to decay to exactly f, so it could
   not catch this.
3. **The readability gate dropped the success case:** a model that knows the physics finds the lawful twin unsurprising,
   so the twin sits near f, the pair is unreadable, and the better the model, the more likely "not measurable".
4. **The untrained control would mostly vanish** (its surprise is about level across clips, so few readable pairs).

**Amended (replaces 3.4.1's `removed`, readability and untrained rules; everything else stands):**
- **Each family's own floor:** f_family = the median window surprise (from each clip's onset) on that family's OWN
  habituation clips after the 200 steps (minibatch seed s): where this family's surprise goes once it is learned.
  `removed` = (before - after) / (before - f_family), clipped to [-1, 2]. A probe clip that starts less than 10 % above
  its family's floor has nothing left to learn: `removed` = 1 (already absorbed), counted and reported. No pair is
  dropped, for the trained or the untrained model.
- What D then reads: how much of each held-out clip's excess over what its family CAN reach was removed. A violation
  that the model can memorise on its practice clips but that does not carry to a new clip of the same kind gives D > 0;
  that is the intended signal, stated here before any read.
- **Favours violation:** D > 0 in >= 14 of the 20 pairs; that count >= 4 above the untrained model's (counts, both
  models over all 20 pairs); and mean D - mean D(untrained) >= the A/A floor (2 sqrt(2) SD(D') / sqrt(20)).
- **Valid:** median in-sample drop >= 0.20 on both families' habituation clips (the readable-pairs condition goes).
- D0's familiar level f is still computed and reported, descriptive only.
- Contract I is rebuilt with family floors that differ from each other and from f (FALSIFIER: one shared floor gives
  D != 0), and a clip already at its floor reads `removed` = 1.
- Repeatability is shown on CPU, where these reads run; a GPU read would need its own repeat check first.

### 4.2 P-C queue record (2026-12-20)

Tree `wm2pc_20261220b_code` (= `wm2pd_20261220_code` + the P-C tool and contracts as amended in 3.4.2; checked by md5
and `diff -rq`; `wm2pc_20261220_code` holds the 3.4.1 version and is superseded, never used). On the CPU nodes, because
`main`'s memory is full with two tours (about 1.4 GB free) and its queue holds P-A/P-B/P-D for about a day:
934 the contracts on `node1` (G renders there) -> 935 the habituation clips rendered on `node1`
(`/srv/openmc/skybot/devworld/pc_hab_20261220.npz`, with the renderer check against `main`'s saved D0b/D0c pairs, both
variants) -> 936 the reads, `wmbc` `slots` seeds 4-6 x 4 events, one task each (`runs/pc/`) -> 937 the merge
(`runs/pc_wmbc_merged.json`). Job scripts `rw/pc_render.sbatch`, `rw/pc_read.sbatch`, `rw/pc_merge.sbatch`,
`rw/pc_submit.sh`. Note for the P-B and P-D re-reads (915, 925; trees built before 3.4.1): `wm_bench_reread.py`
compares its "0.20 over untrained" margin in floating point (3.4.1 finding 1), so any share difference that lands on
exactly 0.20 is re-checked by hand when they are read.

### 4.3 P-C run record: the `node1` render failed its own check (2026-12-20)

934 (the contracts on `node1`) passed A-I. 935 rendered the 160 habituation clips on `node1` in 14.7 min (peak 550 MB),
then FAILED its registered renderer check, as designed: re-rendering pair 900000 of every event and variant on
`node1` (Mesa software EGL) gives frames 21-27 % of whose values differ by more than 2 levels from `main`'s saved
D0b/D0c clips (up to 118 levels; bar 0.1 %). `node1`'s renderer does not reproduce `main`'s, so clips rendered there
would not look like the probe clips; no read ran (936 never satisfied its dependency). Lesson: physics worlds are
rendered on `main` only (its GPU EGL); a CPU node's software renderer is not interchangeable even when the scene is
identical. The rejected set is kept as `pc_hab_20261220_node1_rejected.npz`. Requeued (936/937 checked PENDING,
cancelled): 938 renders on `main` (`rw/pc_render_main.sbatch`, 1,500 MB, two threads, while the two tours run; `main`
had about 6.7 GB available) to `pc_hab_20261220m.npz` with the same check; 939 the 12 reads (CPU nodes, unchanged);
940 the merge.
938 did not start at 1,500 MB (Slurm leaves about 950 MB on `main` beside two 6,000 MB tours); its request was lowered
to 940 MB while pending (the `node1` render peaked at 550 MB). On `main` it rendered the set in 1.9 min (peak 480 MB) and
PASSED the renderer check exactly (0 values off in every event and variant). The 12 reads (939) started on `node1` and
`skybot`, four at a time.

### 3.4.3 P-C read (2026-12-21; jobs 939 reads, 940 merge; `runs/pc_wmbc_merged.json`): P-C NOT met; the measure reads how learnable a motion is, not whether it is lawful

All 12 reads ended rc 0 (3.1-3.4 h each on `node1` / `skybot`; peak 2.42-2.51 GB against a 2,500 MB request: any rerun
asks 3,000). Nothing missing. By 3.4.2 (decoded-frame channel, `wmbc` `slots` seeds 4-6):

| Event | Valid | Favours violation | What the numbers show |
|---|---|---|---|
| Support | 3 of 3 | **0 of 3** | trained D > 0 in 17 / 11 / 15 of 20 pairs, but the UNTRAINED model's twin also wears off faster in 20 of 20 pairs in every seed (mean D +0.011 to +0.019): the resting-ball twin is simply easier to learn, so the "4 above untrained" bar cannot be met |
| Gravity | **1 of 3** | 0 of 3 | backwards: the trained model absorbs the IMPOSSIBLE clip faster (mean D -0.52 / -0.24 / -0.19; D > 0 in 4 / 6 / 3 pairs); the thrown-ball twin barely habituates even on its own practice clips (in-sample drop 0.26 / 0.12 / 0.11), so 2 seeds are invalid |
| Solidity | 3 of 3 | 1 of 3 (seed 6: 20 of 20, mean D +0.21) | seeds 4 and 5: D > 0 in 6 and 8 of 20 (mean D -0.07, -0.01) |
| Permanence | 3 of 3 | 1 of 3 (seed 4) | the window surprise is about 1e-4 (both clips are blank there); D follows the starting-size ratio almost exactly (r = 0.98 / 0.95 / 1.00), so the floor correction did not remove the baseline at this scale; seed 5's 20 of 20 is matched by its untrained model's 20 of 20 |

- **P-C is not met** (support 0 of 3, gravity 0 of 3). By the registration, this measure is not used: solidity stays with
  P5 (ASS-046 9.8) and no event is declared "read as violation".
- **Why (descriptive):** how fast a model absorbs an event by practice depends on how hard its motion is to predict, not
  on whether it is lawful. A ball hanging in the air (gravity's impossible clip) is static and easy; a ball thrown
  upward (its lawful twin) is a fast arc and hard, so the impossible one habituates faster. Support's resting twin is
  easier than its falling impossible clip even for an untrained network. The untrained control caught the support case
  as registered; the gravity case is the premise itself failing (recorded as a risk in 3.4 before the read).
- The object channel (descriptive) was valid in at most 2 of 3 per event and favoured violation in at most 1.
- **What this says for novelty versus violation:** neither raw surprise (D0b, D0c) nor habituation rate separates them
  for this model. A measure alone does not solve it; the difference has to come from what the model knows, i.e. from
  the model side (P-D's occlusion training, and acting in the body, P5) rather than from how surprise is read. Nothing
  further is built for P-C without the owner.

### 3.3.1 P-D read (2026-12-21; jobs 924, 925; `runs/pdocc_reread82.json`): P-D NOT met

`slots`, `--occlude 0.5`, seeds 1-3, by ASS-046 8.2's re-read (all three valid):

| Seed | Permanence: gaps > 0 of 20, rel (bar: >= 15 and >= 0.10) | Support | Gravity | Untrained |
|---|---|---|---|---|
| 1 | 20, +0.042 | 0.75 | 1.00 | 0.00 / 0.00 |
| 2 | **15, +0.138 (passes)** | 1.00 | 1.00 | 0.00 / 0.00 |
| 3 | 0, -0.079 | 0.90 | 1.00 | 0.00 / 0.00 |

- The amended gate holds 3 of 3 (occlusion training did not cost support or gravity). The permanence gap rule is met in
  1 of 3 (2 needed): **P-D is not met.**
- Beside P1b's `wmbs` `slots` seeds 1-3 (identical except the gaps; permanence 0 of 3, ASS-046 8.3), two of three seeds
  moved the right way (seed 1 consistent in 20 of 20 pairs but small; seed 2 passes), one did not. A lean, not a claim.
  The window surprise is about 1e-4 of the frame scale (ASS-046 8.5): the slots carry little through the gap.
- Next, per GOV-037 5.1 and this plan: hidden-object memory is tested by acting in the body (B2); no further watching
  variant runs without the owner.

### 3.1.1 P-A first reads (2026-12-21; partial, appended as runs finish)

At 10,000 babbling decisions: seed 1 0.215 m, seed 2 0.240 m (reached 0 %; the bar is 0.10 m; a random arm ends 0.30,
a still arm 0.25). Training 2.0 h and evaluation 14 min a run on `main`. Seed 3 at 10,000 and seed 1 at 50,000 are
running; the larger budgets follow. No reading until 200,000 is in.

### 3.1.2 P-A read (2026-12-21; jobs 902-910; `runs/pa_reach_b<budget>_s<seed>/summary.json`): P-A NOT met

Mean final hand-to-target distance over 40 fresh targets (bar 0.10 m; a random arm 0.30, a still arm 0.25):

| Babbling | Seed 1 | Seed 2 | Seed 3 | Reached (any seed) |
|---|---|---|---|---|
| 10,000 | 0.215 | 0.240 | 0.183 | 0 % |
| 50,000 | 0.218 | 0.174 | 0.196 | 2.5 % (seed 3) |
| 200,000 | 0.233 | 0.186 | 0.189 | 0 % |

- **0 of 3 seeds reach at 200,000: P-A is NOT met.** No budget reaches, and the smallest budget at which 2 of 3 reach
  does not exist. The planner does better than a still arm (0.17-0.24 against 0.25), so it moves the hand towards
  the target, but nowhere near the bar.
- **More babbling did not help** (seed means 0.213 / 0.196 / 0.203). One reason, recorded and not tested: the run
  fixes WM2 at 20,000 gradient steps whatever the budget. At 10,000 decisions the model sees each frame about 500
  times; at 200,000 about 25 times. The budget changed the variety of the data, not the amount of training.
- **The model's last loss falls into two groups, by run, not by seed or budget.**
  - Low, 0.27-0.34: 10,000 s1 and s3, 50,000 s2, 200,000 s2. These runs' loss drops suddenly late in training (906:
    0.74, then 0.51, then 0.34 over the last 6,000 steps).
  - High, 0.65-0.73: the other five runs.
  - The low-loss runs plan slightly better: mean 0.190 m, against 0.215 m for the high-loss runs. Neither group comes
    near 0.10 m. No conclusion.
- Wall time: 1.7-2.1 h training and 9-15 min evaluation per run on `main`.

**Registered branch, followed: "is the model or the planner short? Read the model's prediction error on held-out
babbling before any change."** Tool `tools/devworld/reach_plan_diag.py`, contracts
`tests/devworld/_reach_plan_diag_smoke.py` A-D (all pass on the Mac). It is read-only on P-A's saved models and runs on
tree `wm2pad_20261221_code`: `wm2pa_20261220_code` plus these two files, so the models load with the `wm2.py` they were
trained with. Three checks, registered before any of them runs:
- **model:** on fresh babbling (seed 900000, 32 episodes), observe 8 / 24 / 40 frames, then imagine 8 steps with the
  true actions, with another episode's actions (shuffled, a derangement) and as the copy-last frame. The measure is
  error on the 32 x 32 frame at step 8, over the MOVING pixels (where the true frame changed: the arm).
  - **The model uses its actions** when true/shuffled <= 0.80. An untrained WM2 reads 1.00 (contract C).
  - Also read: true against copy-last.
- **cost:** for P-A's 40 evaluation targets, 200 random arm poses each. Read the cost (MSE of the 32 x 32 frame to the
  goal picture) against the true distance (Spearman rho), and the distance of the cheapest pose. Falsifier: the same
  against another target's goal picture.
- **oracle:** P-A's CEM unchanged (256 candidates, horizon 8, 3 refinements, the same cost), with the TRUE simulator in
  place of WM2. 10 of P-A's evaluation targets, the full 50 steps. **The oracle reaches** at mean final distance
  <= 0.10 m (P-A's bar).
- **Reading:**
  - **The oracle does not reach:** the cost or the planner is short, whatever the model. Fix that first; a better
    model cannot pass P-A with this planner.
  - **The oracle reaches and most runs (5 of 9 or more) have true/shuffled > 0.80:** the model has not learned what its
    actions do. The model is short.
  - **The oracle reaches and the model uses its actions:** the model knows its actions but not precisely enough over
    8 steps. The model's accuracy is short (horizon, sharpness); next is the owner's call.

Found while building the check, before any run: contract B first asked the cost's rank correlation with distance to fall
when the goal picture is another target's. It did not (Mac, 4 targets: 0.23 real against 0.40 shuffled; 16 targets: 0.38
against 0.34). The cost is local: it has its minimum at the goal (cost 0 at the goal pose), but it is nearly flat far from
it, so far poses all score about the same. The cheapest of 200 random poses does separate the two (0.071 m with the real
goal, 81 % within 0.10 m, against 0.221 m and 6 % with another target's goal). The contract now reads the cheapest pose;
rho stays a reported number. A flat cost far from the goal is a candidate cause on its own: the oracle answers whether
CEM can follow it.

Run record: job 959 (`rw/pa_diag.sbatch`, `main`, 2 CPUs, 2,000 MB; output `runs/pa_diag/`). `main`'s 12 CPUs were all
held by P-B (912-913), and nine tours and P-B's rest were ahead of it in the queue, so the diagnosis would have waited
about 10 h. `rw/pa_diag_reorder.sh` holds those pending jobs until 959 starts, then releases them, and releases them
after 6 h regardless (log `rw/pa_diag_reorder.log`). It delays them by about the diagnosis's length (an hour estimated).
A Mac preview of the oracle check is development evidence only.

Mac preview of the oracle check (2026-12-21; development evidence only, ASS-007 14.1; the reading is job 959 on `main`):
with the TRUE simulator in place of WM2 and P-A's planner unchanged (10 targets, 256 candidates, 50 steps), the hand
ends 0.181 m from the target on average (median 0.179; start 0.259; 1 of 10 within 0.10 m, none within 0.04 m; 31 min).
That is about where P-A's learned models ended (0.17-0.24 m). If `main` agrees, the planner and its picture cost are short
whatever the model, and a better world model alone cannot pass P-A.
