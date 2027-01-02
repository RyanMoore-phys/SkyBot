# Learning without a mountain of experience: planning, early infancy, hierarchy, novelty and hidden objects

> **Document control:** [GOV-038](../README.md#governance) · Governance / program plan · **State:** Adopted (owner, 2026-12-20); reaching by imagining MET (3.8.3); P-A, P-B, P-C, P-D, P-E, P-G and seeing-and-reaching (3.9) read, not met (the ball is seen, too few touches: 3.9.8); next steps in 3.10 · **Custodian:** Repository maintainer · Revision history: Git.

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
| **LB-1 to LB-7** looking back | a diary, open questions, comparing, stitched lessons, trying it out ([GOV-039](gov-039-looking-back-plan.md)); **first of all new building** (owner 2026-12-23) | GOV-039 section 5; LB-4 decides |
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

### 3.2.1 P-B's jobs were held back by the hard drive (2026-12-23)

Three P-B benches ran at once on `main` for 19 to 22 hours with the card mostly idle: all three were waiting for the 5.5 TB drive. A step uses 4 MB of clips
(16 stretches of 20 frames), but through the memory map the system read ahead **103 MB** a step to fetch them (measured on the same file); together they
had read 11 TB. `wm_bench.windows` now reads each stretch by itself: 4 MB a step, the same bytes (checked on the real file and in
`tests/devworld/_wm_bench_windows_smoke.py`). How much faster a whole run gets is not measured yet: with the old jobs still holding the drive, a step's reading
took 1.96 s against 2.61.

The running jobs cannot be changed and go on. The three P-B runs not yet started (`slots` seed 2, `latent` seed 1, `slotlat` seed 2) are resubmitted from
tree `bench_20261223_code` with every setting the same; only the reading differs (the tree also holds P-D's switch, off). They start once the
goal-choosing, looking-back, body-at-reset and reaching jobs have started, and so now come behind the tours. The re-read 915 waits for them. The two folders of
`latent` seed 1 and `slots` seed 2 left by the restart of 2026-12-22 (stopped after step 6,000) are kept under `_partial_20261222`.

### 3.2.2 P-B read: NOT met (2026-12-24; jobs 911-914, 1010-1012, re-read 915; `runs/pb45k_reread82.json`)

All six runs finished and are valid. Seeds 1 and 2 start from the same newborn models as P1b's seeds 1 and 2, so each is set beside its own smaller run (15,000 clips, 15,000 steps -> 60,000 clips, 45,000 steps).

| Design, seed | Support (bar 0.70) | Gravity | Amended gate | Permanence: gaps > 0 of 20, rel (bars 15 and 0.10) |
|---|---|---|---|---|
| `slots` 1 | 0.55 -> **0.10** | 1.00 -> 1.00 | no -> no | 0, -0.13 -> 2, -0.15 |
| `slots` 2 | 0.95 -> 0.75 | 1.00 -> 1.00 | yes -> yes | 15, +0.06 -> 0, -0.16 |
| `latent` 1 | 0.25 -> 0.75 | 1.00 -> 1.00 | no -> yes | 0, -0.28 -> 0, -0.22 |
| `latent` 2 | 0.95 -> 0.25 | 1.00 -> 1.00 | yes -> no | 0, -0.25 -> 2, -0.19 |
| `slotlat` 1 | 0.05 -> 0.75 | 1.00 -> 1.00 | no -> yes | 0, 0.00 -> 0, 0.00 |
| `slotlat` 2 | 0.85 -> 1.00 | 1.00 -> 1.00 | yes -> yes | 12, 0.00 -> 0, -0.11 |

- **Permanence: no design, no seed.** Three times the study on four times the clips does not make a hidden object expected back; where there is a gap it points the wrong way. This agrees with its move to P5 (acting).
- **Support and gravity:** only `slotlat` meets the gate in 2 of 2, and it had already met it in 2 of 3 at P1b's scale (ASS-046 9.3), so it is not "a design that failed" there. `slots` and `latent` are 1 of 2 each.
  **The rule's wording left room:** by P1b's own verdict of the day, permanence included, every design had failed, and then `slotlat` would pass P-B. The rule names the amended gate, so that is the one used for both sizes; 2 of 2 against 2 of 3 is no evidence that scale helped.
- **`slots`, the design SkyBot uses, is lower on support in both seeds.** Two seeds, and support moves this much between seeds at one size (0.55 to 1.00), so this is not shown to be harm; it is no sign of help.
- **`slotlat`'s readings are real, not ties:** its surprise is as large as `slots`' (1.7e-5 and 3.4e-5 against 7.7e-5 and 4.5e-5). Its slots do not give a ball's colour or speed to the reader, though (at chance in both seeds; `slots` 1.00 and above 0.90).
- **Nothing changes:** `slots` stays WM2's design. More of the same watching is not the next step; what comes next is acting.
- **Time:** the three runs with the new reading took 4.0 h (`slots`), 4.6 h (`slotlat`) and 0.8 h (`latent`) against 25 to 27 h before. The machine and what ran beside them changed too, so not all of it is the reading.
- **Correction to 3.2:** 60,000 clips are 4 times P1b's 15,000, not 8.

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

### 3.4.4 The owner's idea for new against impossible (2026-12-22; a design note, nothing built)

Owner: telling impossible from new "will take massive amounts of data. Once we can establish and guide SkyBot to understand that
the rules it has learned in the physics world as truth, that would help distinguish impossible and new."
- **What it adds:** P-C and D0b read only HOW surprised SkyBot is. This asks how SURE it was. New = it was unsure, and wrong.
  Impossible = it was sure, from long experience, and wrong.
- **How it stays learned, not declared:** nobody hands SkyBot a list of rules. The sureness has to come from its own record: an
  expectation that held thousands of times, over many objects and places, is held firmly; one met a few times is not.
- **What it needs:** WM2 to state its own uncertainty beside each prediction (it does not today), checked for calibration on
  held-out lawful clips, and enough variety that a rule is seen to hold beyond one scene.
- **Where:** P5, with acting. SkyBot can then test a rule itself: push, drop and lift. The caregiver may arrange such scenes (5.4 of
  GOV-037), never state the answer. To be registered, with an untrained control and a new-but-lawful twin, before any run.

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

### 3.1.3 The diagnosis read (2026-12-22; job 959; `runs/pa_diag/`): the cost or the planner is short, not the model

- **Oracle: does not reach.** With perfect physics in WM2's place the hand ends 0.160 m from the target (median 0.169;
  start 0.259; bar 0.10; 2 of 10 within 0.10 m, none within 0.04 m). By the registered rule: **fix the cost or the
  planner first; a better model cannot pass P-A with this planner.**
- **Model: it uses its actions, 9 of 9 runs.** Error at step 8 over the moving pixels, true against shuffled actions:
  0.18-0.27 (bar 0.80); against copying the last frame 0.10-0.17. WM2 learned what its arm does.
- **Cost: says almost nothing about distance far away.** Rank correlation with the true distance 0.31 with the right goal
  picture and 0.31 with another target's. Close by it works: the cheapest of 200 poses lies 0.088 m from the target (80 %
  within 0.10 m; 0.243 m and 15 % with another target's picture).

**Next check, registered before it runs: is it the cost or the search?** The oracle again, same 10 targets and same search,
scored by the TRUE hand-to-target distance (`oracle --score distance`). A diagnostic only: it reads the simulator, so
nothing in SkyBot may use it.
- **It reaches (mean <= 0.10 m):** the search is good enough and the picture cost is what is short. Next is a cost in
  the world model's own terms.
- **It does not reach:** the search itself (8 steps ahead, 256 candidates) is short too, and is fixed first.

**Read (2026-12-22; `runs/pa_diag/distance_parts/`, development tree `dev_wmprog_20261222`): it does not reach.** 0.117 m on
average (3 of 10 within 0.10 m, none within 0.04 m). The ten targets ran in five parts, each target with its own search
noise. So the search is short too, even with perfect physics AND the true distance as its score.

### 3.1.4 Why: the plan jitters and the arm swings (2026-12-22)

Development checks on the Mac, perfect physics, true distance as the score:
- **The hand never settles.** It passes within 0.08-0.10 m, then swings back out; joints still move at up to 13.7 rad/s
  after 30 steps. The planner's copy of the world predicts the real step exactly (gap 0), so this is not a copy defect.
- **Cause: the plan's shape.** An action is a joint TARGET on a springy arm. The planner draws a new random target for every
  imagined step, so every candidate is a jerky movement, and a steady "go there and stay" is almost never drawn.
- **One held action per plan reaches:** same score, 96 candidates, 10 targets: **0.012 m, 9 of 10 within 0.04 m**, against
  0.162 m and 0 of 10 for a new action every step.

P-A's babbling already HOLDS each random target for a few steps, so held plans are also closer to what WM2 was trained on.
Switch: `reach_plan.cem_plan(plan="held")`, `reach_plan_diag.py replan --plan held`; the default stays `free` and is
number-for-number the committed planner.

**P-A2, registered before it runs: SkyBot's own world model with held plans.** P-A's saved 200,000-decision models (seeds
1-3; nothing is retrained), P-A's evaluation (40 episodes, 256 candidates, 8 steps, PICTURE score), on 40 fresh targets
(target seeds 101-103), `held` and `free` on the same targets.
- **Pass:** `held` ends at 0.10 m or less on average in 2 of 3 seeds (P-A's own bar), and below `free` in 3 of 3.
- **Pass:** the planner was the main fault. P-A is re-read with held plans and P-E may be built on it.
- **Fail with `held` below `free` in 3 of 3:** the picture score is the next limit; build a distance in the world model's
  own terms (section 3.1.3's cost finding).
- **Fail otherwise:** the held plan does not carry over from perfect physics to WM2; diagnose before building.

**P-A2 held back, not run (2026-12-22).** A development check on `main` answered it more cheaply: perfect physics with
SkyBot's own PICTURE score, same ten targets, best 8 of 64 candidates, 30 steps (`runs/pa_diag/picture_parts/`).

| Perfect physics, 10 targets | Final distance | Within 0.10 m | Within 0.04 m |
|---|---|---|---|
| picture score, free plan | 0.182 m | 1 | 0 |
| picture score, held plan | 0.137 m | 4 | 1 |
| true distance, free plan (256 candidates, 50 steps) | 0.117 m | 3 | 0 |
| true distance, held plan (Mac; best 12 of 96, 50 steps) | 0.012 m | 10 | 9 |

**Both faults are real, and each alone keeps the hand short:** the plan jitters and the picture score misleads. The search
sizes differ between rows, so the sizes of the gaps are indicative only. P-A2 would spend GPU hours on a score that misses
the bar even with perfect physics, so it waits for a better score. A first Mac version of the picture check kept 32 of 48
candidates (almost no selection); its numbers are not used.

**Next (proposed): a distance in the world model's own terms.** First offline on P-A's saved models: how well does the
distance between WM2's internal states rank 200 poses against the true hand-to-target distance? The picture's rank
correlation is 0.31. To be registered with its bar before it runs; then P-A2 with the better score and held plans.

### 3.1.5 A distance in WM2's own terms: the offline check, registered before it runs (2026-12-22)

`reach_plan_diag.py latent` on P-A's three saved 200,000-decision models: the same 40 targets and 200 poses as the picture's
check. WM2 looks at each still picture for 3 steps from a fresh start; the score is the distance between its slots and the
goal picture's slots under the best pairing (slots have no fixed order). Nothing is trained.
- **Pass, in 3 of 3 models:** median rank correlation with the true distance >= 0.60, and at least 0.20 above the same score
  with ANOTHER target's goal picture (the falsifier the picture score fails, 0.31 against 0.31).
- **Pass:** wire it into the planner and run P-A2 with held plans.
- **Fail:** WM2's slots describe looks, not reachability. Next is a distance LEARNED from SkyBot's own babbling (how many steps
  apart two of its own moments are), on frozen slots: its own experience, no outside weights.

**Read (2026-12-22; the Mac, one process a model): NOT met, 0 of 3.** Offline and descriptive of the saved models only.

| Score | Rank correlation, right goal | Another goal | Gap | Beyond 0.15 m | Cheapest of 200 poses |
|---|---|---|---|---|---|
| picture | 0.31 | 0.31 | 0.00 | 0.26 | 0.108 m |
| slots, seed 1 | 0.57 | 0.34 | 0.23 | 0.58 | 0.167 m |
| slots, seed 2 | 0.51 | 0.39 | 0.13 | 0.49 | 0.101 m |
| slots, seed 3 | 0.53 | 0.36 | 0.17 | 0.53 | 0.144 m |

The slots do know something the picture score does not (a gap of 0.13-0.23 against 0.00), mostly far from the goal; close to it
they are no better. By the registered rule the next step is the learned distance.

**The yardstick was wrong, mine (found right after the read, 2026-12-22).** Perfect knowledge of the arm's posture (the distance
between joint angles) has a rank correlation of only **0.26**, because two elbow postures reach the same place and far poses
rank at random; yet its cheapest pose lies 0.038 m from the target. So neither the 0.60 bar here nor 3.1.3's "0.31, so the
picture says almost nothing" is a fair reading of a score. What counts is whether the planner reaches with it. 3.1.4's planner
results stand: they measure reaching.

**What a good enough score is** (development, the Mac: perfect physics, best 12 of 96, 10 targets, 50 steps):

| Score | Plan | Final distance | Within 0.10 m | Within 0.04 m |
|---|---|---|---|---|
| posture, exact | held | 0.002 m | 10 | 10 |
| posture, exact | free | 0.146 m | 2 | 0 |
| posture, goal off by 0.2 rad (SD, each joint) | held | 0.029 m | 10 | 8 |
| posture, goal off by 0.4 rad | held | 0.055 m | 9 | 3 |

So posture is a sufficient score, a rough one will do, and the held plan is needed whatever the score.

### 3.1.6 Seeing its own posture: the learned score (design, 2026-12-22; owner: "go ahead with both")

SkyBot feels its joints (its body sense) and sees its arm. A small network learns, from its own babbling, which feeling goes
with which sight: WM2's frozen slots in, body sense out. A goal picture then becomes a goal FEELING, and the planner scores an
imagined moment by how far its read-out feeling is from the goal's. Nothing is given: no joint solution, no distance, no
outside weights. It replaces 3.1.5's "steps apart" idea because the table above shows directly that it is enough.

**Development trial (2026-12-22, the Mac; model seed 1, 5,000 babbling decisions, 4 targets; not evidence).** First try: 0.189 m.
The posture read from tracked slots was right (0.02 / 0.04 rad, shoulder / elbow) but the elbow read from ONE still goal
picture was 0.65 rad off: the slots need motion to settle. A second reader, on WM2's visual features of the single picture,
reads it to 0.03 / 0.11 rad. Second try: **0.035 m, 4 of 4 within 0.10 m, 3 of 4 within 0.04 m.** Mismatched pairs read 0.9 rad off.

**P-A2, registered before it runs (replaces 3.1.4's P-A2, which never ran).** `tools/devworld/body_match.py`, tree
`wm2pa2_20261222_code`, `rw/pa2.sbatch`, `main`. P-A's three saved 200,000-decision models, frozen; readers learned from 20,000
fresh babbling decisions (seeds 910001-3); held plans, 256 candidates, 8 steps ahead; 40 fresh targets a model (target seeds
101-103; the trial used 50). Arms on the same targets: see-and-feel score; picture score; see-and-feel learned from mismatched
pairs (the falsifier).
- **Pass:** see-and-feel ends at 0.10 m or less on average in 2 of 3 models (P-A's own bar), and below BOTH other arms in 3 of 3.
- **Pass:** SkyBot reaches by imagining, from 220,000 decisions of its own babbling (the reference PPO needed about 2,097,152 to
  come within 0.10 m). P-A is met in this form; P-E (its own goals) can be built on it.
- **Fail:** read the readers' errors first (tracked, look, imagined 8 steps ahead), then the plan.
- Reported, not bars: share within 0.04 m; the reader errors. The goal picture is still rendered by the evaluator, as in P-A.

### 3.1.7 P-A2 read (2026-12-22; job 992; `runs/pa2_s{1,2,3}/`): PASSES, 3 of 3

| Model | Start | See-and-feel, held | within 0.10 m | within 0.04 m | Picture score, held | Mismatched pairs |
|---|---|---|---|---|---|---|
| 1 | 0.292 m | **0.029 m** | 39 of 40 | 33 | 0.093 m | 0.330 m |
| 2 | 0.277 m | **0.036 m** | 39 of 40 | 26 | 0.089 m | 0.397 m |
| 3 | 0.225 m | **0.020 m** | 40 of 40 | 36 | 0.079 m | 0.389 m |

- **SkyBot reaches by imagining,** with WM2 frozen as P-A left it, from 220,000 decisions of its own babbling. P-A (free plans,
  picture score) ended at 0.17-0.24 m on the same kind of targets. A1c's reference PPO needed about 2,097,152 decisions
  (0.058 / 0.081 / 0.118 m); different targets and method, so a comparison of cost, not a matched test.
- **The held plan was the larger fault.** The picture score WITH held plans also ends under 0.10 m in 3 of 3. So 3.1.4's inference
  from perfect physics (0.137 m: "a score that misses the bar even with perfect physics") was wrong: that check searched 64
  candidates for 30 steps, the test 256 for 50. Holding P-A2 back on it was a mistake. The learned score then cuts the
  remaining distance by a factor of 2.5 to 4.
- Readers (median error, shoulder / elbow): tracked 0.01 / 0.02 rad, one picture 0.02-0.03 / 0.08-0.13, imagined 8 steps ahead
  0.02-0.04 / 0.05-0.08.
- **Limits.** Two joints, one flat world, a goal picture made by the evaluator, plans of ONE held action (enough for reaching; a
  movement in stages will need a few held parts). Not a change to the default brain.
- **Next, proposed:** P-E (goals SkyBot picks itself, by curiosity), and A2 (the continuous action head) for the same body.
### 3.5 P-E, SkyBot chooses its own goals (owner 2026-12-22: "Start with SkyBot choosing its own goals")

**First, a check on P-A's small models (development, 2026-12-22, not evidence; `runs/pe_dev/`):** see-and-feel with held plans, readers
from 5,000 more babbling decisions, 20 targets.

| Babbling | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 10,000 | 0.143 m | 0.028 m | 0.046 m |
| 50,000 | 0.029 m | 0.013 m | 0.013 m |

So about 15,000 to 55,000 decisions are enough to reach, not 220,000: 3.1.2's "more babbling did not help" was the planner. It
also means the plain reach world cannot test choosing: random movement already teaches nearly all of it.

**The play world** (`tools/devworld/play_world.py`): the reach world plus two lamps. The hand on one side lights the LAWFUL lamp, its
colour a fixed function of where the hand is. The hand on the other side lights the NOISY lamp, its colour drawn at random from the
same colours. Between them both are dark. Sides swap between seeds. Nothing pays and no lamp teaches a skill.

**The loop** (`tools/devworld/play_goals.py`): SkyBot is born (2,000 random decisions), then, round after round, picks a posture it has
FELT before, plans there inside WM2 (3.1.6's held plan and see-and-feel score, two goals an episode) and learns from what it lived. No
goal picture, target, distance or reward is given. Three ways to pick (a fourth was added in 3.5.1), all from the same newborn:
- **curiosity:** where WM2 has lately got better (`curiosity.wm_progress`, ASS-047 5.1);
- **random:** any posture it has felt (the control);
- **surprise:** where WM2 is most wrong (the noisy-TV trap, a control, never a drive).

**Found while building (contract B):** choosing the places with the best AVERAGE pay still follows luck: with strong flicker only 25 % of
the best places were truly learnable. A place now counts only when its average exceeds twice its own standard error: 90 % of
curiosity's goals then fall where WM2 improves. One goal in five stays random, so no place is closed off for good.

### 3.5.1 Independent review before any counted run (2026-12-22): findings and fixes

No leak, misalignment or random-number bug was found. Two findings would have made a wrong claim possible:
- **The doubt rule alone favoured the lawful lamp.** It avoids flicker, and it counted 25 moments of one held goal as 25 separate
  proofs. On made-up pay with NO learning in it, "curiosity" put 0.58-0.67 of its goals on the lawful side (random 0.42).
  Fixed twice: the error is now counted over tries (goals pursued), at least 3 of them; and a fourth arm, **flipped** (the same
  rule with the sign of the pay turned round), must be beaten too. Contract B2: with nothing learned, curiosity 0.44, flipped 0.46.
- **P-G's sensitivity is trained by its own lesson** (0.87 on random slots from that term alone). P-G is judged on reaching, posture and
  lamps; the check is also read in the imagined pictures, which the lesson does not train.
Smaller: round 0 (no older copy yet, so pay 0) no longer dilutes the first choices; a skipped optimizer step cannot silence the drive for
a round; an episode's last moment is now trained on; P-G's losses are compared without the lesson's own term. The arm hides part of a
lit lamp in about 14 % of postures, so a lamp score of 0.03 or less is not foresight.

### 3.5.2 The practice seed (91; development, not evidence; `runs/pe_dev/pilot_a/`), and a defect it uncovered

One newborn (2,000 decisions), then 10,000 decisions of its own goals; run on the code before 3.5.1's fixes, so it only sizes the test.
- **The lamp is learnable in this budget.** Share of the lamp's colour foreseen 4 steps ahead, newborn to end: lawful -0.08 to 0.75
  (curiosity) and 0.65 (random); noisy about 0 throughout. Curiosity stayed at the lawful lamp in rounds 2-6 (0.58-0.68 of its goals)
  and left it in rounds 7-8 (0.35), once most of it was learned.
- **It gets better at its own goals:** median miss 0.8-1.0 rad in round 0, 0.10-0.17 in round 9.
- **The goal picture was misread (a defect of mine in `body_match.looks`).** The picture test got WORSE with practice (0.157 to
  0.196 / 0.214 m). A young WM2's visual features differ by only about 0.001 between pictures, on a base of 0.36, and they were stored in half
  precision, whose steps there are 0.0002; the reader also never rescaled them. Elbow misread by 1.7 rad. Full precision and
  each feature rescaled: 0.055 rad, and the same trained WM2 ends at **0.065 m instead of 0.217 m** from a picture. Told the goal as a
  FEELING it ends at 0.049 m. Contract C2 of `_body_match_smoke.py` (its falsifier is the old reader).
- **P-A2 stands** (its models had long training and strong features; it passed with the old reader). 3.5's small-budget table above was
  read with the old reader, so it may understate reaching.
- Reaching is now tested both ways, by feeling and by picture, with the misreading reported beside it.

### 3.5.3 P-E registered before any counted run (2026-12-22)

`rw/pe_goals.sbatch` MODE=goals, tree `wm2pe_20261222_code`, `main`, seeds 1-3, all four arms of a seed in one process from the
same newborn: 2,000 random decisions and 1,500 WM2 updates, then 10 rounds of 1,000 decisions and 400 updates.
- **(a) It acts:** curiosity ends at 0.10 m or less on average, goals given by feeling, on 40 fresh targets, in 2 of 3 seeds.
- **(b) It steers:** the lawful share of curiosity's goals (rounds 2-9) is above random's AND above flipped's in 3 of 3.
- **(c) It pays off:** the lawful lamp is foreseen better after curiosity than after random AND after flipped, in 3 of 3.
- **P-E passes on (a), (b) and (c).** (a) alone: SkyBot learns to reach from goals of its own, but how it picks them does not matter
  yet. (b) without (c): the drive steers, without benefit at this budget. A pass is a screen, not a claim (3 seeds).
- Reported, not bars: surprise (expected on the noisy side), reaching by picture, pay per round.

**Queued 2026-12-22:** P-E is job 998, P-G is 999 behind it (tree from commit 2674af5). They go before the X-4 tours, which were held
until 998 starts and then released, unchanged (`rw/pe_submit.sh`, `rw/pe_guard.sh`).

**Time limit corrected before the start (2026-12-22):** the job script set no limit, so 998 and 999 carried Slurm's default of ONE hour
against about 17,500 updates a seed; they would have been cut off. Raised to 7 days while both were still waiting. Nothing else changed.

### 3.5.4 P-E read (2026-12-23; job 998): NOT met; and seeds 2 and 3 were cut off by a fault of mine

**The fault, recorded before its fix.** `main` killed seeds 2 and 3 for memory during their third way of picking (flipped). The job asked for
3,000 MB; the process held 2.9-3.0 GB of its own by then, because it keeps every life in memory and grows from one arm to the next. I
sized the request without a measured peak, against this repo's own rule. Seed 1 stayed just under the limit. The kernel's record: usage 3,072,000 kB
of 3,072,000 kB at 11:20 and 12:35 UTC. The job's `Exit status: 0` in `time.txt` is wrong for a killed run; `PE_DONE` is missing in both.

**What is complete:** all four arms of seed 1; curiosity in seeds 2 and 3 (measured and saved before the kill); random's ten rounds in seeds
2 and 3 (where it aimed, not its final tests).

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Curiosity: distance to a goal told as a feeling (bar 0.10 m) | 0.176 | **0.070** | 0.1007 |
| Newborn, the same test | 0.236 | 0.268 | 0.236 |
| Lawful share of goals, rounds 2-9: curiosity | **0.72** | 0.42 | 0.46 |
| ... random | 0.37 | 0.33 | 0.34 |
| ... flipped | 0.40 | cut off | cut off |
| Lawful lamp foreseen: curiosity | 0.699 | 0.703 | 0.679 |
| ... random | 0.713 | cut off | cut off |
| ... flipped / surprise | 0.552 / 0.702 | cut off | cut off |
| Noisy lamp foreseen: curiosity | -0.04 | -0.05 | -0.03 |

- **(a) It acts: not met,** 1 of 3 (2 needed). Seed 3 misses the bar by 0.7 mm and is counted as a miss.
- **(b) It steers: open.** Above random in 3 of 3 and above flipped in the one seed that has it; the rule needs flipped in all three.
- **(c) It pays off: not met.** In seed 1 random foresees the lawful lamp as well as curiosity (0.713 against 0.699); 3 of 3 were needed.
- **So P-E does not pass, whatever the cut-off arms would show.**

**What it says.** In seed 1 every way of picking taught WM2 the lawful lamp (-0.14 newborn, 0.55-0.71 at the end) without any pay. Curiosity aims at the learnable lamp more than chance does, but
aiming there bought nothing here: in seed 1 three of the four ways of picking end at the same 0.70, so the lamp is learned within this budget however goals are
picked, and choosing well cannot show. Reaching in seed 1 is poor in every arm (0.108-0.269 m), so that is not curiosity's doing alone. Not tested:
whether aiming at one side for 72 % of its goals cost seed 1 its reaching on the other side.

**The rerun:** seeds 2 and 3 whole and unchanged (same tree, script and arms), with 4,500 MB. Fixed before it starts: the numbers
above stand for (a) and (c); the rerun answers only (b), and shows whether curiosity's numbers repeat. A better second draw does not reopen the verdict.

### 3.5.5 The rerun read (2026-12-24; job 1017, seeds 2 and 3 whole): (b) MET, 3 of 3; P-E stays NOT met

| Lawful share of its goals, rounds 2-9 | Seed 1 (job 998) | Seed 2 | Seed 3 |
|---|---|---|---|
| Curiosity | **0.72** | **0.47** | **0.69** |
| Random | 0.37 | 0.33 | 0.34 |
| Flipped | 0.40 | 0.38 | 0.37 |

- **(b) It steers: met.** Curiosity aims at the learnable lamp more than random and more than flipped in 3 of 3. So SkyBot's own drive picks what it can learn, and it is the drive that does it: turned round, the preference goes.
- **It still buys nothing here** (c, decided in 3.5.4): the lawful lamp is foreseen at 0.743 and 0.770 by curiosity, 0.701 and 0.773 by random. The world is too easy for the choice of goal to show in what is learned.
- **Curiosity's numbers do not repeat from run to run:** its share was 0.42 and 0.46 in the cut-off runs of the same seeds, its reach 0.070 and 0.1007 m, now 0.041 and 0.095 m. The newborns differ already. Read each run as a draw of its own;
  a miss or a hit by a millimetre says nothing. This time both seeds reach within 0.10 m, which does not reopen (a), as fixed beforehand.
- Memory: 3,613 MB at the peak, which is why 3,000 was too little; 3,439 MB of the card. About 1 h 50 a seed.

### 3.6 P-G, keeping WM2 plannable (owner 2026-12-22: "Can we add the Keeping JEPA World Models Plannable for SkyBot")

Strohm et al. 2026 (arXiv 2610.03137): a world model can predict well while ignoring what the body does, when little of the picture
moves; planning then fails (3 of 1,200 trials). Reading the action back from two moments cures it (0.35 of trials; 0.002 with the actions
shuffled). Most of the gain comes from the part that teaches the eye.

- **The cheap check, read first** (`tools/devworld/plannable.py probe`; how far apart the futures of 32 different actions lie; the
  paper found nothing plannable below 0.05). P-A's 200,000-decision models: **0.46 / 0.46 / 0.47** (0.44 / 0.46 / 0.42 in the imagined pictures). About 5.7 % of our picture
  moves a step (the paper's failing world: 0.37 %; its counting may differ). **WM2 does not have this disease** in the reach world,
  probably because it must also redraw the picture. So little or no gain is expected here; the lesson matters later, when the
  body is a small part of a large view.
- **Built, default off:** `world_model.wm2.inverse_weight` (0.0 = the model, its start and its training exactly as before; contract N of
  `tests/world_model/_wm2_smoke.py`).
- **One change from the paper, needed for WM2.** The paper encodes each picture alone. WM2's tracked slots were already told
  the action, so they could answer without looking (contract N shows it). The lesson for the eye therefore uses slots read from the two
  pictures alone; the lesson for the imagination holds the present fixed and teaches the dynamics only.

### 3.6.1 P-G registered before any counted run (2026-12-22)

`rw/pe_goals.sbatch` MODE=plannable, same tree, `main`, behind P-E, seeds 1-3: 2,000 babbling decisions in the play world, 4,000 updates,
three arms from the same weights on the same data: `off`, `on` (weight 1.0, the paper's), `shuffled` (the paper's control).
- **Passes if** `on` ends nearer the target than BOTH other arms in 3 of 3 seeds, goals given as pictures, by at least 10 % on
  average, and the lawful lamp's score is on average no more than 0.05 below `off`.
- **Expected: no pass,** since WM2 already answers to its actions. One place it could help: a YOUNG WM2's eye is faint (the
  features' spread over pictures is 0.3 % of their size in the practice seed), and the lesson trains exactly that; `eye_signal` reports it.
- **If it does not pass** it stays off, and is asked again when the body is a small part of a large view.
- Not bars: `sensitivity` (trained by the lesson itself, 3.5.1), `seen_sensitivity`, `eye_signal`, posture error.

### 3.6.2 P-G read (2026-12-23; job 999): NOT met, 2 of 3; the first sign that the lesson can help a young WM2

All nine arms finished (`runs/pg_s1` to `pg_s3`). Mean final distance to the target, goals given as pictures, 40 targets an arm:

| | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| Start | 0.269 | 0.271 | 0.261 | 0.267 |
| `off` | **0.160** | 0.254 | 0.338 | 0.251 |
| `on` | 0.268 | **0.042** | **0.063** | 0.124 |
| `shuffled` | 0.163 | 0.105 | 0.151 | 0.140 |
| Lawful lamp foreseen: `off` / `on` | 0.436 / 0.509 | 0.658 / 0.674 | 0.638 / 0.584 | 0.577 / 0.589 |
| Posture error (mean of 2 joints, rad): `off` / `on` / `shuffled` | 0.121 / 0.051 / 0.116 | 0.088 / 0.054 / 0.101 | 0.110 / 0.048 / 0.081 | 0.106 / 0.051 / 0.099 |

- **Nearer than both other arms: 2 of 3** (3 needed). In seed 1 `on` is the worst arm: it ends where it started.
- By at least 10 % on average: yes, on the means (50 % nearer than `off`, 11 % nearer than `shuffled`, the latter carried by seeds 2 and 3).
- The lawful lamp no more than 0.05 below `off`: yes (+0.012).
- **So P-G does not pass, and the lesson stays off,** as registered. "No pass" was the registered expectation; the reason given for it was not borne out: gains of
  this size in two seeds were not expected.

**Seen after the fact, not bars.** With the lesson the arm's posture is read 1.6 to 2.4 times as accurately in 3 of 3 seeds, against both other arms. That is not enough
to reach: seed 1 has the good posture reading and does not move nearer. `shuffled`, which teaches nothing true about actions, also beats `off` in seeds 2
and 3, so part of the difference between arms is not the lesson's content. `off` alone runs from 0.16 to 0.34 m: at this budget (4,000 updates) reaching
is a noisy measure, and three seeds cannot size an effect. `eye_signal` rose in one seed only (seed 2), so the registered guess (a faint eye) is not supported.

**Not tested:** whether the gain remains once WM2 has studied enough to reach without the lesson (these arms studied 64,000 clips; in 3.8.1's loop 40,000 was too few and about 80,000 enough), or whether the lesson lowers the study needed.
That is a new question, needing fresh seeds and its own registration; the owner's call.

**Memory:** peak 3.05-3.09 GB against a request of 3,000 MB, too close. A later run of this script asks for 4,000 MB.

### 3.7 P-S, does the faster training learn as well? Registered before any counted run (2026-12-22)

Owner: "yes go ahead ... Is there a way we not walk through 32 moments one by one". What was built and timed: GOV-037 5.6, "Walking the
moments side by side". `tools/devworld/pspeed.sbatch`, `main`, seeds 1-3: WM2 trained with `stride` 8 and `compile_step` on the same
50,000 babbling decisions, seeds and 20,000 updates as P-A's `pa_reach_b50000_s1` to `s3`, which are the control. Both are read by the
same program (held plans, goals given by feeling, 40 targets, target seed 100 + seed).
- **P-S passes if** the fast model ends at 0.10 m or less in 3 of 3 AND its mean final distance over the seeds is at most 0.02 m above
  the control's. Then the two settings are proposed as defaults (the owner's call).
- **If it fails:** compiling alone, which is the same lesson, is proposed instead.
- Reported, not bars: the joint error 8 imagined steps ahead, and the training time against P-A's 2.0 hours.
- **Limit:** training windows are 16 moments here and 32 in SkyBot's loop; the longest lesson is 8 moments in both.

**Queued 2026-12-22:** job 1000 (seeds 1-3, one at a time), tree `wm2ps_20261222_code` (commit 485997a), behind P-E's first seed; it may
run beside P-E when memory allows, so its training time is only comparable with P-A's in part.

**Withdrawn 2026-12-23, before it started (job 1000 cancelled while waiting):** the recorded walk (GOV-037 5.6) is faster and keeps the full
lesson, so there is nothing left for P-S to decide. `pspeed.sbatch`, `stride` and `compile_step` are removed.

### 3.8 Imagining first, in SkyBot's own loop (owner 2026-12-23: "go ahead and build imagining first into the main brain")

`body_planner.enabled` (default OFF; `developmental_ai/policy/body_planner.py`), for a body with joints under WM2. In the continuous loop:
1. **Newborn:** random movements, each held 3 to 12 decisions, for the first `birth` decisions (2,000).
2. **Feels itself:** a small reader learns, for life, to tell from WM2's slots what the body feels (its own sight against its own body sense).
3. **Chooses:** a posture it has felt before; one aim in five is random movement instead, for good, so nothing is ever closed off.
4. **Imagines:** one held movement whose imagined feeling comes closest, searched again at every decision (P-A2's planner, unchanged).

- No reward, target or distance enters. The policy head does not act, so its rows are NOT stored: PPO may only learn from its own choices.
  Turning practised plans into habits (the policy head) is the next step, not built.
- How it picks aims is plain chance for now: curiosity's choice waits for P-E's read (3.5.3).
- `game.body_sense` gives the reach body its joint angles and speeds. `game.exam_every: 5`: every fifth episode the evaluator TELLS the posture
  that puts the hand on the target, as a feeling. An exam for throwaway brains, never part of the continuing brain's world.
- The reader, what it learned from and its age are saved with the brain, and read back only together with the WM2 they belong to.
- Refused, not ignored: buttons, skill options, the RSSM, no body sense.
- Tests: `tests/policy/_body_planner_smoke.py` (falsifiers: another moment's feeling; an imagination blind to the movement).

#### 3.8.1 The first two development lives do NOT reach, and why (2026-12-23; development on `main`, one seed, not evidence)

10,240 decisions each, seed 1, batch 4, 32 WM2 updates every 32 decisions. Told goals, mean final distance over the last eight: a still arm is about 0.25 m.

| Life | Told goals end at | Posture reader's error |
|---|---|---|
| `im_b1`, as first built | 0.348 m | 0.50 rad |
| `im_b3`, reader fixed | 0.327 m | 0.14 rad |

- **First cause, a defect of the build:** the reader learned from slots kept from earlier, but WM2 had changed since, so they were seen with other
  eyes. A fresh reader on a 4,096-decision life's WM2 (`im_b2`) reached 0.119 m where the lived one reached 0.474 m (6 tries). **Fixed:** it learns from the
  clips WM2 replays, as WM2 sees them now. Contract B2 of `_body_planner_smoke.py`, with the old way as its falsifier.
- **Second cause: WM2 has studied too little to know what a movement does.** Joint error after 8 imagined steps: 0.82 rad in `im_b3`, 0.04 to 0.05 in P-A's
  models. The clips are in order: the movement stored at t explains the posture change from t to t+1 (0.99), and sudden jumps are as common as in
  P-A's babbling (7.4 % against 8.0 %). The loop studied about 20,000 clips; P-A's models 320,000.
- **Checked on its own:** P-A's babbling and trainer with the loop's amount (5,088 updates, batch 4) gives 0.73 rad. The amount is enough to explain it.
- **How much study is enough** (`dose_b8`, the same babbling, batch 8; joint error after 8 imagined steps): 0.73 rad at 40,000 clips, **0.09 at 80,000**,
  0.05 at 160,000. It comes suddenly, between 40,000 and 80,000. One seed.
- Next: the same life with about 81,000 clips of study (`im_b5`: batch 4, 128 updates every 32 steps; first written here as 160,000, a slip). No counted run is queued before a
  development life reaches.

- **`im_b5` REACHES** (2026-12-23; one development seed): the same life with 128 updates every 32 steps instead of 32: 20,352 updates of 4 clips, about
  81,000 clips, 4 times the lives above (the log's `learned 81408` counts the reader's own steps, 4 an update). Told goals in the
  last 120 of 200 episodes end at **0.028 m** on average, 23 of 24 within 0.10 m (`im_b1` 0.352, `im_b3` 0.370 over the same episodes). It passes 0.10 m for
  good at about 4,000 decisions, 17 minutes in; the life took 43 minutes beside three other jobs. The same length as the lives that did not reach:
  what was missing was study, not experience. Posture reader 0.04 rad; WM2's joint error after 8 imagined steps 0.08 rad.

**Cold review of the build (2026-12-23), all acted on except the last:** recording beside a background trainer is refused; a told goal never becomes an aim of
its own; a crashed step is no posture; the unseen-reading error no longer freezes; a wrapped memory comes back newest first; planned rows are not
written to replay as the policy's choices; the planner is refused, not ignored, outside the continuous life. Open: the first replay row of an episode carries
the previous episode's body sense (older than this change).

#### 3.8.2 The counted test, registered 2026-12-23 before it runs

`tools/devworld/reach_imagine.sbatch`. Three fresh lives (seeds 2, 3, 4; seed 1 was development), 10,240 decisions each, set as `im_b5`. Beside each a life
of the same seed that plans just the same but hardly studies (1 update every 32 steps instead of 128). (First written as a life that only babbles; the
dry run showed that a told goal is acted on even then, so that was no control. Changed before any counted run.)
- **Read:** the hand's final distance to the target over the told goals from episode 80 on (every fifth episode of each stream; about 24 a life).
- **A seed passes** if that mean is at most 0.10 m and at most half the unstudied life's.
- **MET** if at least 2 of 3 seeds pass. A life with fewer than 20 told goals read, or whose updates are not as set, makes the test invalid, not failed.
- **What it does not show:** the goal is told as a feeling (the posture), not seen; the arm world has two joints and nothing to bump into. No default changes.
- Queued: job 1009, tree `reach_20261223_code`, behind P-E, LB-1 and BR-1.

#### 3.8.3 Read (2026-12-23; job 1009): MET, 3 of 3. SkyBot reaches in its own loop, by imagining first

Six lives, all valid (24 told goals read in each; 81,408 lessons in each studied life, 636 in each unstudied one). Recomputed from the raw episode records: the same numbers.

| Hand's mean final distance (m), told goals from episode 80 on | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|
| Studies and imagines (bar 0.10) | **0.043** | **0.037** | **0.024** |
| Same life, hardly studies | 0.294 | 0.309 | 0.330 |
| Within 0.10 m, of 24: studied / unstudied | 23 / 2 | 23 / 2 | 24 / 0 |
| Worst single reach, studied | 0.108 | 0.122 | 0.086 |

- **Learning over the life** (told goals in episodes 0-39, 40-79, 80-119, 120-159, 160 on): 0.32, 0.13, 0.05, 0.05, 0.03 (seed 2); 0.27, 0.21, 0.05, 0.05, 0.02
  (seed 3); 0.30, 0.08, 0.04, 0.02, 0.02 (seed 4). The unstudied lives show no such fall.
- **What it cost:** 10,240 decisions over the two streams, 105 to 117 minutes a life beside other jobs. The reward-taught arm (A2) was budgeted at 2,097,152 decisions, 3.5 days a
  seed: about 200 times as many. A2 never ran, so this compares budgets, not results.
- **No reward was paid for reaching.** SkyBot was born random, moved, learned what its movements do, set itself postures it had felt before, and was examined on told goals.
- **What it does not show** (as registered): the goal is told as a posture, not seen; two joints, nothing to touch or bump into; one arm world. 3 seeds are a screen, not a claim.
  No default changes: `body_planner.enabled`, `wm2.record` and the larger study stay settings of this test until the owner decides.
- Memory: peak 4.23 GB of 5,000 MB asked.

**Proposed next, the owner's call:** the same life with the goal SEEN (a target in view) instead of felt, which is what reaching for an object needs, before the crib (B0).

#### 3.8.4 One life recorded for the README (owner 2026-12-28: "make the first-person clip too"), written before it runs

Not a test and not counted with 3.8.3. The counted lives kept scores but no pictures, so one more life is lived with 3.8.2's studied settings and its diary on:
seed 11, tree `look_20261228_code`, jobs 1437 (dry run, clean) and 1438, `tools/devworld/film_reach.sbatch`. The tree is later than 3.8.3's: the memory saver and the body-feeling
fix are now defaults. `tools/devworld/readme_media.py clip` shows its FIRST four told reaches beside its LAST four, whatever they look like, and checks each end distance against the
diary's own pictures. If this life does not reach (over 0.10 m from episode 80 on), that is recorded here and reported, not replaced quietly by another.

**Read** (2026-12-29; job 1438): **it reaches.** From episode 80 on, its 9 told reaches end 0.017 m from the ball on average, all within 0.10 m. The clip is `assets/readme/reaching-first-person.gif`: the first four end at 0.17, 0.42, 0.22 and 0.19 m,
the last four at 0.010, 0.022, 0.017 and 0.008 m. The diary's own pictures agree with the evaluator to 0.006 m (middle of the 35 reaches of 40 in which the arm does not hide the ball; worst 0.065 m). One life, not added to 3.8.3's three.

### 3.9 See it and reach for it (owner 2026-12-23: "yes go ahead and build the see it and reach test")

Until now the exam handed SkyBot the posture to reach (3.8). Now it only says "touch it": where the ball is, SkyBot has to see.

- **How it can want something it only sees.** The hand has skin: it feels 1 while it meets the ball (hand and ball 3 cm each, so within 0.06 m), 0 otherwise. Touch is one of a human
  body's senses. By chance its own random movements touch the ball in about 3 % of moments. A second small reader learns from the clips WM2 replays what a touch LOOKS like
  in WM2's slots, exactly as the posture reader learned what a posture looks like. To reach, SkyBot imagines held movements and takes the one that would most likely end in the feeling of touching.
- **Nothing is given:** no posture, position, distance or reward. The exam is one word. Its own aims are still postures it has felt; choosing to touch things by itself is not built.
- **Switches, all default off:** `body_planner.touch` (the column of the body sense), `game.touch`, `game.exam: touch`, `game.ball: glass`. Off, the planner moves and learns
  exactly as the committed one (compared bit for bit). `configs/games/body/reach_seen.yaml`.
- **The control: a glass ball.** The same life, with the ball there and felt when touched, but not seen. A brain that ignores the picture can learn where balls usually lie. Computed over
  20,000 targets: the best single spot is 0.147 m away on average and touches 1 ball in 8.
- **Cold review (2026-12-23):** nothing that breaks the test. It corrected one claim: 0.147 m is the floor for a blind arm that stays in ONE spot. A blind arm that sweeps and stops where it
  feels a touch ends at 0.054 m (800 scripted episodes). The planner cannot do that: what it feels never enters what it imagines while `wm2.scene_token` is off, so the job pins it off. `touch_seen`
  is about 0.79 for a brain that only knows its own posture, not 0.5: compare it with the glass life. Fixed as well: what the touch reader learned survives a time with the sense switched off. Left: the
  first decision of an exam is still SkyBot's own (as in 3.8, the same in both arms).
- **Feasibility, development** (`main`, P-A's frozen 200,000-decision model of seed 1, 40 targets, not evidence): told only "touch", 0.292 -> **0.080 m** with the touch reader learned from 10,000 babbling
  decisions, 0.083 m from 30,000; a reader with four votes instead of one, 0.079 and 0.086 m. So neither more touches nor a larger reader is the limit. The hand comes within 0.045 to 0.052 m at its closest
  and then drifts: the reader tells a touch from a near miss (within 0.15 m) only 80 to 85 % of the time. A posture goal ended at 0.029 m on this model (3.1.7).
- Tests: `_body_planner_smoke.py` F (falsifiers: a glass ball; another moment's touch), `_reach_body_smoke.py` E, `_reach_seen_score_smoke.py`.

#### 3.9.1 The practice life reaches (2026-12-23; development on `main`, seed 1, not evidence)

10,240 decisions, set as 3.8.2's studied lives, told only "touch". Mean final distance over its exams in episodes 0-39, 40-79, 80-119, 120-159, 160 on: 0.245, 0.153, 0.096, 0.077, **0.052 m**. From
episode 80 on: **0.075 m**, 17 of 24 within 0.10 m, 13 of 24 ending on the ball, worst 0.20 m. It learns later than the life that was told the posture (`im_b5`: 0.028 m over the same episodes). It touched
the ball in 769 of its moments; `touch_seen` 0.94. 53 minutes. A first attempt was cut at episode 98 when the owner fitted new memory; it was started again from the beginning, unchanged.

#### 3.9.2 The counted test, registered 2026-12-23 before it runs

`tools/devworld/reach_seen.sbatch`, tree `seen_20261223_code`. Seeds 2, 3, 4 (seed 1 was development), 10,240 decisions a life. Beside each the same life, same seed, with a glass ball.
- **Read:** the hand's final distance to the ball over the exams from episode 80 on (24 a life), `tools/devworld/reach_seen_score.py`.
- **A seed passes** if the mean is at most 0.10 m AND at least 0.05 m less than the glass life's.
- **MET** if at least 2 of 3 seeds pass. Invalid, not failed: a life with fewer than 20 exams read, study not as set, or no touch ever felt.
- **If the glass life is near too** (0.10 m or less), SkyBot is not using its eyes, or something leaks: the test says nothing about seeing until that is explained.
- Reported, not bars: share ending on the ball, `touch_seen` beside the glass life's, the distance over the life.
- **What it does not show:** one ball, always in view, in a flat world; the hand passes through it; "touch it" is asked by the evaluator. SkyBot does not choose to touch things by itself yet. No default changes.
- **Queued as three jobs, one a seed** (`SEEDS=`, `OUT=`; job ids in `runs/reach_seen.txt`), so that the coming change of the cooler costs at most one seed's work; read together afterwards with the same reader.

#### 3.9.3 Read (2026-12-24; jobs 1021-1023): NOT met, 1 of 3

Six lives, all valid (24 exams read, 81,408 lessons, touches felt in each); no errors. Recomputed from the raw episode records: the same numbers.

| Mean final distance (m), exams from episode 80 on | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|
| Sees the ball (bar 0.10) | **0.079** | 0.159 | 0.193 |
| Glass ball | 0.182 | 0.193 | 0.162 |
| Nearer than the glass life by (bar 0.05) | 0.102 | 0.034 | -0.031 |
| Passes | yes | no | no |
| Seeing life, by thirds of those exams | 0.132, 0.065, 0.040 | 0.145, 0.194, 0.137 | 0.186, 0.235, 0.158 |
| Within 0.10 m, of 24: sees / glass | 18 / 4 | 5 / 3 | 6 / 4 |
| `touch_seen`: sees / glass | 0.93 / 0.72 | 0.85 / 0.70 | 0.67 / 0.64 |
| Moments with a touch: sees / glass | 719 / 356 | 348 / 266 | 270 / 273 |
| Posture reader's error on unseen clips, seeing life (rad) | 0.036 | 0.042 | 0.029 |

- **What holds:** seeing can guide the hand (seed 2, and the development seed: 0.075 m, `touch_seen` 0.94). It does not do so reliably. No glass life came within 0.10 m, so nothing leaks.
- **Seed 4 did not use its eyes at all:** its touch picture is no better than its glass twin's, and it ended no nearer.
- **Pattern, not a cause:** over the four seeing lives the distance falls as `touch_seen` rises (0.94: 0.075; 0.93: 0.079; 0.85: 0.159; 0.67: 0.193). The arm is not the difference: every life reads its own posture well.
- **Two explanations, not told apart:** (a) too few touches early on to learn what one looks like (`touched` is also a RESULT of reaching well, so its total proves nothing); (b) WM2's slots do not show where the ball
  is in some brains. Against (a): on P-A's frozen model 10,000 babbling decisions were enough and 30,000 no better (3.9), so (b) is the first to test.
- **Gap in the design (mine):** the job keeps no brain, so (b) cannot be read from these lives.
- **Proposed, the owner's call, not queued:** run the seeing lives of seeds 2 and 4 again with the brain kept, then ask of each brain (i) can the ball's place be read from its slots, and (ii) does a touch reader trained on
  many more touches of that same brain reach? (i) no: WM2 must learn to see small things first. (i) yes, (ii) yes: more is to be learned from few touches. Diagnosis, development only; about an hour a life.
- Memory: a whole life peaks at 2,545 MB of the card and 3,988 MB of RAM (asked: 3,700 and 5,000).

#### 3.9.4 The two lives again, with their brains kept: registered 2026-12-24 before they run (owner: "Can you rerun seeds 2 and 4 and keep their brains")

Development, a diagnosis; 3.9.3's verdict stands whatever they show. `reach_seen.sbatch` with `KEEP=1 ONLY_SEEN=1`, tree `seen_20261223_code`, seeds 2 and 4, every setting as in 3.9.2.

- **First:** are they the same lives? The exam distances are compared with 3.9.3's, exam by exam. If they repeat exactly, these are the brains of 3.9.3. If not, each kept brain is a new draw, judged by its own distances.
- **Then two questions of each brain,** nothing in it changed by the asking: (i) can the ball's place be read from its slots, better than from the slots of the same brain looking at a glass ball? (ii) does a touch reader
  taught with many more of that brain's touches reach the ball? The probe's exact numbers are frozen here before it is run.
- **What each answer means** (3.9.3): (i) no: WM2 has to learn to see small things first. (i) yes and (ii) yes: more must be learned from few touches. (i) yes and (ii) no: the fault is in the touch reader or the planning.
- Correction to 3.9.3: a life's RAM peak is 4,173 MB (its own `time.txt`), not the 3,988 the recorder caught.
- Two brains show what happened in them, not how often it happens.

#### 3.9.5 The questions frozen (2026-12-24, before either brain exists)

`tools/devworld/reach_seen_probe.py` and `.sbatch`, exam seeds of their own. Reviewed cold; its five findings changed the tool before anything was read (the first version's "many more touches" was only about 1.5 times a life's own;
its glass exam used a reader taught on balls it could see; its verdict ignored its controls; what is imagined was not looked at; "partly there" had no name). Pass marks:

| Question | Mark |
|---|---|
| **Is the ball's place in the slots?** Reader taught on 1,600 balls, scored on 400 others | **There:** at most 0.06 m wrong AND at most half as wrong as beside a glass ball. **Not there:** at least 0.8 times as wrong. Between: **partly** |
| ... counts only if | the same reader finds the hand, and a small network finds the ball in the pictures, both within 0.06 m |
| **Do more touches make it reach?** A new touch reader on at least 5 times the life's touches | mean final distance at most 0.10 m AND 0.05 m nearer than a glass-ball reader with glass balls, on the same 40 balls |
| ... counts only if | told the right posture, the same brain reaches 0.10 m, and the touches are enough |
| Reported beside | the brain's own touch reader on the same exam; the ball's place in slots imagined 8 moments on; `touch_seen`; the posture reader's error |

- **Read together:** place not there: WM2 has to learn to see small things first. There, and more touches reach: it had too few touches. There, and more touches do not reach: the planner or what it imagines; the imagined place says which.
  Place not there, yet more touches reach: my place reader is too weak, and the first line says nothing.
- **Seed 2 is also the check of the tool:** that brain reached (0.079 m), so if the place reads "not there" in it while it still reaches, the tool is at fault, not the brain.
- **Tried on a brain that had hardly studied** (every line, full size, 14 minutes beside three other jobs): the picture network finds a ball it never met to 0.016 m, so the ball is there to be seen and 1,600 are enough; the brain's own slots
  give neither ball nor hand, and the tool says so (`place_valid` false). Eight worlds at once: forty crashed the card's driver in the tool's own process; the running jobs were not touched.

#### 3.9.6 Seed 2 again, read (2026-12-25; job 1059): NOT the same life, and it reached less well

Written before the probe (1064) has read this brain. The run is clean (exit 0, 24 exams, 81,408 lessons) and the brain is kept.

| Seed 2, seeing life | First run (3.9.3) | This run |
|---|---|---|
| Mean final distance (m), exams from episode 80 on | 0.079 | 0.143 |
| By thirds of those exams | 0.132, 0.065, 0.040 | 0.208, 0.115, 0.106 |
| Within 0.10 m, of 24 | 18 | 10 |
| `touch_seen` | 0.93 | 0.92 |
| Moments with a touch | 719 | 456 |
| Posture reader's error on unseen clips (rad) | 0.036 | 0.044 |

- **The two part at the 8th of 204 episodes.** Same tree, settings and seed. So by 3.9.4 this brain is a new draw, judged by its own distances. Why it does not repeat is not established.
- **One seed gives 0.079 and 0.143 m.** A single life is a noisy measure of a brain that can or cannot reach: 3.9.3's differences between seeds may partly be this. Its verdict (NOT met) stands.
- **3.9.3's pattern does not hold here:** `touch_seen` 0.92 went with 0.079 before and goes with 0.143 now. A good touch picture is not enough to reach well.
- **The check of the tool is weaker than planned.** 3.9.5 counted on seed 2 as a brain that reached; this one does not meet 0.10 m. If the ball's place reads "not there" in it, that no longer shows a fault in the tool by itself. What is left:
  3.9.5's own controls (the hand, the pictures) and its line "place not there, yet more touches reach". The pass marks are unchanged.
- **For the reaching fix (3.10, step 2):** the same life without the fix must run beside it, and 3 seeds may be too few against a spread this wide. Settle the number of seeds before registering it.
- It took 1 h 52 min beside two other jobs; the first run took 1 h 11 min between its first and last episode.

#### 3.9.7 Seed 4 again, read (2026-12-25; job 1060): not the same life either, and again no reaching

Written before either probe has ended. Clean run (exit 0, 24 exams, 81,408 lessons), brain kept. It parts from 3.9.3's seed 4 at the 7th of 204 episodes: a new draw.

| Seed 4, seeing life | First run (3.9.3) | This run |
|---|---|---|
| Mean final distance (m) | 0.193 | 0.177 |
| By thirds | 0.186, 0.235, 0.158 | 0.168, 0.188, 0.175 |
| Within 0.10 m, of 24 | 6 | 4 |
| `touch_seen` | 0.67 | 0.62 |
| Moments with a touch | 270 | 259 |

It does not get nearer as it lives, and its touch picture is again poor. So the two kept brains are one that half learned to reach (seed 2, 0.143) and one that did not (seed 4, 0.177). Neither meets 0.10 m. Of the six seeing lives so far
(the development seed, 3.9.3's three, these two) two did.

The probe's own `SAME_LIFE` line says the lives part at line 2 (seed 2) and line 0 (seed 4). That is the two arms' records written in swapped order, not a difference. Matched by arm and episode, they part at the 8th and the 7th line.

#### 3.9.8 The questions answered (read 2026-12-25; jobs 1064, 1065): both brains SEE where the ball is, and a better-taught touch reader reaches

Marks: 3.9.5, unchanged. Every control passes in both brains, so both reads count.

| | Seed 2 | Seed 4 | Mark |
|---|---|---|---|
| Ball's place read from the slots (m wrong) | 0.017 | 0.052 | at most 0.06 |
| ... beside a glass ball | 0.147 | 0.147 | place at most half of this |
| **Read** | **there** | **there** | |
| Controls: the hand from the slots / the ball from the pictures (m) | 0.025 / 0.002 | 0.023 / 0.014 | 0.06 |
| Ball's place in slots imagined 8 moments on (m) | 0.032 | 0.096 | reported |
| Touches: the life's / the new reader's | 456 / 10,844 | 259 / 10,844 | at least 5 times |
| Exam, 40 fresh balls: its own touch reader (m; within 0.10) | 0.114; 19 | 0.140; 16 | |
| **... the new touch reader** | **0.055; 37** | **0.099; 24** | 0.10, and 0.05 nearer than glass |
| ... the new reader's glass twin | 0.220; 7 | 0.188; 8 | |
| ... told the right posture | 0.017; 40 | 0.032; 40 | 0.10 |
| `touch_seen`: own / new / glass | 0.88 / 0.98 / 0.81 | 0.79 / 0.94 / 0.81 | reported |

- **By 3.9.5's table: there, and more touches reach: the brain had too few touches.** WM2 is not blind to the ball in these two, and arm and planner are good enough. So the bigger ball and the backup plan (3.10.2) are not the next step.
- **Seed 4 passes by a hair** (0.099 against 0.10) and imagines the ball's place poorly (0.096 m, against 0.146 for always naming one spot). In it, what it imagines is a second weakness.
- **What "too few touches" does not yet separate.** The new reader had 24 and 42 times the touches, but also 3,200 different balls where a life meets 204, a touch in 15 % of its moments where the lives had 5 % and 3 %, and a brain that had
  finished learning. Which of these matters decides the fix. Asked next (3.9.9), before any fix is built.
- Two brains: this says what was wrong in them, not how often.

#### 3.9.9 What was too little? Registered 2026-12-25 before it runs

Development, a diagnosis on the same two kept brains, which nothing here changes: it chooses the fix of 3.10's step 2. `tools/devworld/reach_seen_few.py` and `.sbatch`; test `tests/devworld/_reach_seen_few_smoke.py`. The same touch reader is
taught in the same way (4,000 steps) on different experience, and each is examined on the same 80 balls (new ones, not 3.9.8's 40). A life met 204 balls and touched 71 (seed 2) and 69 (seed 4) of them.

| Arm | Taught on |
|---|---|
| `lived` | the touch reader the brain made for itself |
| `own` | the brain's whole own life again, through its finished WM2 |
| `own_half` | the same, and half of every batch are touches |
| `random` | 400 balls, random movements: as many moments as a life |
| `helped` | 400 balls, half of the movements steered to the ball by the evaluator: as many moments, many more touches |
| `random_4x` | 1,600 balls, random movements |
| `all` | 3.9.8's: 1,600 random and 1,600 helped |

**An arm reaches** at a mean final distance of at most 0.10 m (no glass arm ever came below 0.16). **A brain counts** if `all` reaches again and the brain's posture reader reads its replayed life within 0.12 rad (the replay is right).

| First line that holds | What was wrong | The fix to test |
|---|---|---|
| `own` reaches | the lesson: a life holds enough, but the reader keeps only the last batches | teach it from the whole life |
| `own_half` reaches | touches are drowned by the other moments | half of its lesson are touches |
| `helped` reaches | too few touches in a life of this length | the caregiver places balls nearer first |
| `random_4x` reaches | too few balls and moments | a longer life |
| none | only everything together is enough | a longer life with nearer balls first; the owner's call |

- If the two brains name different lines, the lower line of the two is tested, as it helps both. If one brain does not count, the other decides alone and that is said.
- The first two fixes cost no more experience and hold for every game, so they come first. The third is the caregiver arranging the world (GOV-037 5.4): it pays nothing and tells SkyBot nothing.
- What it cannot show: that the fix works in a life. A better reader early on also changes what the brain goes on to touch. That is what the counted test is for.

#### 3.9.10 The question amended before any run (2026-12-25), after a cold review

Only a dry run on 8 balls had been made. The review found no fault in how the life is replayed, and four in how the answers would have been read. **This replaces 3.9.9's arms, marks and table.**

- **A statement of mine was wrong:** 3.9.9 says the reader "keeps only the last batches". `BodyPlanner.lesson` keeps the last 4,096 rows, about 35 batches, but each batch is drawn from the WHOLE life so far. It does not forget old touches.
- **`own` differed from a life's lesson in several things at once.** New arm **`lesson`**: the real `BodyPlanner.lesson`, as often as in the life (20,352 calls), on the same clips, but through the finished WM2. Only WM2 stands still.
- **`random` was run but had no line.** It has about a life's touches on twice the balls.
- **A cut at 0.10 m on one reader could be luck** (seed 4 stood at 0.099). Now three readers an arm, 40 balls each, the same balls for every arm, compared ball by ball.
- **"The lower line helps both brains" was false** and is withdrawn. `helped` shows that more touches help; it does not show that nearer balls bring them.

**An arm gives it** when it wins back at least half of the distance between `lived` and `all`, and its gain over `lived` is more than two standard errors. **A brain counts** when `all` gains at least 0.03 m and two standard errors, and the posture
reader reads the replayed life within 0.12 rad. An arm's "no" does not count if its `touch_seen` on 400 other balls fell by more than 0.02 from its best while it was taught (overlearning).

| First arm that gives it | What was wrong | What to test in a life |
|---|---|---|
| `lesson` | the reader was taught while WM2 was still changing | a stretch in which the reader learns and WM2 rests |
| `own` | the lesson's recipe (its constant rate, its small store) | that recipe |
| `own_half` | touches drowned by other moments | half of the reader's lesson are touches |
| `random` | too few different balls | shorter turns: more balls in the same life |
| `helped` | too few touches | the caregiver arranges more touches, for example nearer balls first |
| `random_4x` | too short a life | a longer one |
| none | only all of it together | the owner's call |

- **If the two brains name different arms,** no fix is chosen by rule: both are told to the owner. A fix that needs no more experience (the first three) goes before one that does.
- It shows what a touch reader can be taught from, not that a fix works in a life; the counted test does that.

#### 3.9.11 What was too little: read (2026-12-25; jobs 1070, 1071). Both brains name `lesson`

Rule: 3.9.10. Both brains count (`all` gains 0.053 and 0.066 m; posture read within 0.030 and 0.034 rad); no arm is overlearned. Mean distance over 3 readers x 40 balls, and balls within 0.10 m of 120:

| Arm | Seed 2 | Seed 4 | Gives it (2 / 4) |
|---|---|---|---|
| `lived` (as in its life) | 0.106 (60) | 0.150 (29) | |
| **`lesson`** (the life's own lesson and clips, WM2 finished) | **0.062 (101)** | **0.103 (67)** | **yes / yes** |
| `own` (a better recipe, same clips) | 0.047 (109) | 0.111 (63) | yes / yes |
| `own_half` (half of it touches) | 0.057 (106) | 0.103 (62) | yes / yes |
| `random` (400 balls, about as many touches) | 0.053 (112) | 0.087 (74) | yes / yes |
| `helped` (400 balls, 323 touched) | 0.080 (95) | 0.109 (57) | yes / yes |
| `random_4x` (1,600 balls) | 0.042 (117) | 0.080 (82) | yes / yes |
| `all` (3,200 balls) | 0.054 (107) | 0.084 (73) | |

- **By the rule the fault is that the touch reader was taught while WM2 was still changing.** Standing still wins back 0.044 of 0.053 m and 0.047 of 0.066 m (each more than 3 standard errors). The fix to test: a stretch in which the reader learns and WM2 rests.
- **It may not be enough by itself.** Seed 4 ends at 0.103, just outside the 0.10 m a life has to reach. There more balls gave more (0.087, 0.080), and its best teaching reaches only 0.084: that brain also imagines the ball poorly (3.9.8).
- **Every arm but `lived` has a finished WM2,** so all their gains include this one. `random` against `lesson` is what other balls add on top: 0.009 and 0.016 m, not tested as a pair.
- **`helped` is no better than `lesson`** although it has five to nine times the touches: more touches as such are not the lever.
- **Not shown:** that a rest works inside a life, how long it must be, or that it holds while WM2 goes on learning afterwards.

#### 3.9.12 How long must the rest be? Registered 2026-12-25 before it runs (development: it sizes the fix, it does not test it)

`lesson` repeated a whole life of lessons (20,352) with a newborn reader. A life cannot stop that long. `tools/devworld/reach_seen_rest.py` (+ `.sbatch`), on the same two kept brains, nothing in them changed: the reader the brain **really has** goes on
learning on its own clips while WM2 stands still, and is examined after 320, 1,280, 5,120 and 20,352 lessons. Beside it `lived` (no rest) and a newborn reader after 5,120. Three runs of lessons, 40 balls each that were in no earlier exam (seed 20), the same for every arm.

- **The length:** the shortest rest that gives at least 0.75 of the longest one's gain over `lived`, and more than two standard errors. A brain counts when the longest gains at least 0.03 m and two standard errors. The two brains differ: the longer one is taken.
- **Only the longest is enough in either:** a rest costs as much as the life's own lessons; the owner is told before a fix is built.
- **The longest gains less than 0.03 m in a brain:** 3.9.11's gain needed a newborn reader. If `newborn_5120` has it, the fix is a fresh start for the reader, not a rest.
- **Then the fix** (default off), registered on its own: fresh seeds, three kinds of life side by side: as now; with rests; and with as many extra lessons but WM2 NOT resting. Without the third nobody could say whether the rest helped or the extra lessons did.

#### 3.9.13 A fault in 3.9.12's tool, and its reading amended (2026-12-25), after a cold review and before any result

**The fault, mine.** The three `rest` runs of a brain were handed the same saved optimizer state. PyTorch puts it in memory the worker processes share, and Adam takes it over without a copy: the three runs wrote over each other's learning state. Reproduced by the
reviewer (the same run alone repeats exactly; beside two others it does not; with a copy for each it does again). Contract G compared only the readers' weights and passed. The real runs had just been queued (jobs 1073, 1074): both were cancelled, no result was read.
3.9.11 is untouched: its lessons load no saved state.

**Replaces 3.9.12's reading:**
- **What there is to gain** is the BEST rest's gain over `lived`, not the longest one's: a reader taught twice as long at a constant rate can end lower. A brain counts when that is at least 0.03 m and two standard errors.
- **The length:** the shortest rest with at least 0.75 of it, more than two standard errors, and a gain in each of its three runs. The longer one of the two brains; if only one counts, that brain's, and it is said.
- **A newborn reader after 5,120 AND after 20,352 lessons.** The second repeats 3.9.11 on other balls. **No rest gains in a brain:** the newborn that gains at least 0.03 m and two standard errors names the fix, a fresh start for the reader. No arm gains at all: 3.9.11 does not repeat, and nothing is built on it.
- The reader's store of recent moments is not in a saved brain. It is filled first, without teaching, or the shortest rest would learn from a handful of clips.
- **The answer is a starting size, good to about one step (a factor of four).** Here WM2 is finished and every ball of the life is there; in a life a rest comes earlier, WM2 goes on changing after it, and the gain may fade. The life test registers when the rests come and how long after one the exam is.

#### 3.9.14 Read (2026-12-25): a rest does not help; a fresh touch reader does

Jobs 1076 (seed 2) and 1077 (seed 4), by 3.9.13's rule; `rest.json` in each brain's folder. Mean final distance in metres (tries within 0.10 of 120), and the gain over `lived` with two standard errors:

| Arm | Seed 2 | Gain | Seed 4 | Gain |
|---|---|---|---|---|
| `lived` | 0.111 (64) | | 0.138 (53) | |
| `rest_320` | 0.117 (68) | -0.006 +- 0.012 | 0.149 (34) | -0.011 +- 0.014 |
| `rest_1280` | 0.126 (63) | -0.015 +- 0.013 | 0.146 (35) | -0.008 +- 0.013 |
| `rest_5120` | 0.125 (60) | -0.014 +- 0.013 | 0.144 (39) | -0.006 +- 0.014 |
| `rest_20352` | 0.117 (57) | -0.006 +- 0.016 | 0.123 (45) | +0.015 +- 0.014 |
| **`newborn_5120`** | **0.055 (105)** | **+0.056 +- 0.014** | **0.100 (64)** | **+0.038 +- 0.015** |
| `newborn_20352` | 0.067 (95) | +0.044 +- 0.013 | 0.108 (56) | +0.030 +- 0.016 |

- **No rest counts in either brain** (0.03 m needed): the best gives nothing in seed 2, and 0.015 m after a whole life of lessons in seed 4. **By the rule the fix is a fresh start for the reader, not a rest.** `newborn_5120` has it in both, in every one of the three runs of lessons.
- **3.9.11's words were too strong.** Its `lesson` arm had a finished WM2 AND a newborn reader, and the gain was put down to the first. The rule named the fault "taught while WM2 was still changing"; what is shown is that the reader that lived through it does not recover by more lessons.
- **The full-length newborn repeats 3.9.11 on other balls in seed 2 and just misses in seed 4** (0.0297 against 0.03). It is behind the short one in both brains; that pair was not tested.
- **Seed 4 only reaches the edge** (0.0997, bar 0.10). Its ball is imagined poorly too (3.9.8); this fix alone may not carry such a brain.
- **Not shown:** why the old reader is stuck (its weights, its optimizer's state or what it settled on first), and whether a fresh start works in a life, where WM2 changes during and after it.
- **Proposed fix, not built, the owner's call,** since it replaces a small part of a brain that is never reset: a young touch reader learns beside the old one from the same lived clips and takes over only when it reads SkyBot's own newest touches better, before learning from them. Nothing else changes: WM2, posture reader, memories and felt postures stay.

#### 3.9.15 The young touch reader: built, default off, and its test registered before any run (2026-12-25; owner: "yes go ahead and build the young touch reader")

**What it does** (`body_planner.touch_young`, in lessons; 0 = off; `policy/body_planner.py`). A young touch reader learns beside the old one, from the same lived clips. At that age the two are compared on the newest moments, each read before anybody learned
from it. The better one stays and the other goes; then another young one is born. So a young one that loses never grows old waiting, and the guard cannot become a latch. Too few touches (under 20): it goes on learning until there are enough.
Moments whose movement the touch reader chose itself do not count: its own mistakes pile up there, which would favour the young one. WM2, the posture reader, the memories and the felt postures are not touched.

**Can that comparison see a stuck reader?** From 3.9.11's records, 400 balls neither had met: `touch_seen` 0.898 for seed 2's own reader against 0.941 to 0.950 for the three `lesson` ones; seed 4 0.831 against 0.883 to 0.893. Yes, on 400 balls. A life has
about 45 for it, so that is asked first: `tools/devworld/reach_seen_young.py proof`, on the two kept brains. **Mark:** over 1,000 draws of 45 balls the young reader (5,120 lessons) wins at least 0.8 of them in both brains. If not, the age or the evidence is changed before any life.

**The lives** (throwaway brains, a new tree, whose positive control comes first because it is the first with `lean` on): seeds 5 to 8 with `touch_young: 5120`, and the same seeds without it. With the test-only `touch_elder` the replaced FIRST reader goes on learning
the same clips to the end, exactly as if it had stayed; it never acts. So the comparison is made inside each brain: same WM2, same life, the same 120 new balls (`reach_seen_young.py read`). Two lives differ too much for a comparison between them (3.9.6).

- **It helps** if the acting reader ends at least 0.03 m nearer than the first one, and by more than two standard errors, in at least 3 of 4 brains, and in none is it that much further. A brain in which the young one never took over counts as no gain.
- **SkyBot reaches** if the acting reader ends at most 0.10 m away in at least 3 of 4 brains. The two are read apart: 3.9.14 warns that a brain that imagines the ball poorly may gain and still not reach.
- The lives without it are told beside them, not judged. What differs in them besides the reader (what the hand goes on to touch) is not separated by this test.
- **Limits:** the last possible takeover is at three quarters of a life; WM2 goes on changing for the last quarter.

**Checked so far** (contract G, `_body_planner_smoke.py`): off, the planner is the old one to the last bit; a stuck reader is replaced; a young one taught other moments' touches never wins; a healthy old reader kept its place in 9 of 9 comparisons in the stand-in world; the replaced one
goes on as in a life without a young one, to the last bit; all of it is saved. Three faults on the way, all in the test and none in the reader. Still to do before anything runs: a cold review, the reading tool's own contract, a dry run.

#### 3.9.16 The young reader after a cold review: 3.9.15 amended before anything ran (2026-12-26)

The review found the reader itself sound: the first reader kept beside it is exactly the one that would have existed (weights, optimizer, next draw), and off, the planner is the old one. What it found wrong, all mine:

- **`proof` asked an easier question than a life does.** 3.9.15 says a life has about 45 balls for the comparison. It has about 20: 2,560 lessons are 1,280 decisions, 25.6 balls, and one in five is an exam. Touches come in clumps, so balls are what counts. And `proof` read them
  with the young reader at its full age, where a life's evidence comes from every age between half and full.
- **The first young reader was not young.** It was born with the old one, so the first comparison was between equals. Now it is born after 5,120 lessons. A life has two comparisons, at about 10,240 and 15,360 lessons, not three.
- **A life whose first reader was not kept read as "no gain".** Now refused; the job checks that both switches are in the life's own config.
- **A birth set the card's random numbers to a fixed value** (the processor's were put back, the card's not). Now both are put back, also for the two older births. Contract G checks it where there is a card.
- **"None grows old waiting" was not true** in a world with very few touches: now a young one that waited four times its age is let go and another is born.
- **"The last possible takeover is at three quarters" was too strong:** waiting for 20 touches can move it later. Each comparison's lesson is in the record.
- Contract G now replaces a trained reader (0.90 against 1.00), not an untrained one; compares the saved optimizers' values; and holds that a healthy old reader keeps its place in every comparison of a run. The reading tool has its own contract (`_reach_seen_young_smoke.py`).

**`proof`, amended.** A life's evidence: 20 balls of 47 moments, more only while there are under 20 touches, each read by the young reader as old as it would then be; 1,000 draws from 400 fresh balls, three young readers. It is also read with the evidence counted from a quarter of the
young one's age (31 balls). **Rule:** the young one must win at least 0.8 of the draws on average in BOTH brains. If it does from half its age, nothing changes. If only from a quarter, `FROM` becomes 0.25 before any life. If neither, no life runs: the comparison cannot be trusted with
what a life gives, and the owner is asked. WM2 stands still in `proof`; in a life it does not, so `proof` can still flatter.

**The lives and their marks stay as 3.9.15 has them,** with `tools/devworld/reach_seen_young.sbatch`: one job a life, then its exam. Order: positive control and dry run of the new tree, `proof`, the eight lives.

#### 3.9.17 `proof`: PASSES in both brains (read 2026-12-26; jobs 1080, 1081)

Rule: 3.9.16. How often a life's 20 balls name the better touch reader, over 1,000 draws and three young readers (bar 0.8):

| Brain | Evidence from half its age | From a quarter |
|---|---|---|
| seed 2 | **0.992** | 0.997 |
| seed 4 | **0.967** | 0.983 |

It holds from half its age, so nothing changes and the gate (1083) let the eight lives start waiting for the card. WM2 stands still in `proof` and not in a life, so this can still flatter. The lives decide.

#### 3.9.18 The young touch reader in a life: it does NOT help (read 2026-12-26; jobs 1084-1091)

Rule: 3.9.15, 3.9.16. The gain is measured inside each brain, acting reader against the first one, on the same 120 new balls; metres, with two standard errors:

| Seed | Took over (first / second comparison) | Gain | Ends at, with it | The same seed without it |
|---|---|---|---|---|
| 5 | no / yes | -0.018 +- 0.020 | 0.112 | 0.052 |
| 6 | yes / yes | +0.005 +- 0.009 | 0.101 | 0.147 |
| 7 | yes / yes | +0.003 +- 0.013 | 0.078 | 0.073 |
| 8 | no / no | 0 | 0.069 | 0.059 |

- **It helps: NOT met, 0 of 4** (3 needed, 0.03 m each). **SkyBot reaches: NOT met, 2 of 4** (3 needed). `body_planner.touch_young` stays off.
- **It worked as built and still gave nothing.** It took over in 3 of 4 lives because it read the newest touches better, by little (0.01 to 0.08), and reading them better did not bring the hand nearer. 3.9.14's gain (0.056 and 0.038 m) came with a finished WM2; which difference matters is not established.
- **Without it 3 of 4 lives reach** (mean 0.083 m; 0.090 with it). Told, not judged. 3.9.3 had 1 of 3 on an older tree; lives vary too much for "better" to be claimed.
- **For the tests that wait on reaching** (3.12, 3.13; seeds 5 to 7): two plain brains reach and one young one does, so by the registered gate the plain ones are used. Seed 6 (0.147) does not reach; it goes along as registered.

#### 3.9.19 Why one brain in four misses: registered 2026-12-27 before any answer (owner: "yes start the reaching diagnosis", "schedule processor + ram tests, if there is room")

The eight kept brains of 3.9.18 are asked 3.9.4's questions, tool, marks and seed unchanged (`reach_seen_probe.py`, tree `eight_20261226_code`, `reach_why.sbatch`), all on the processor, one after another. Five reach (lived miss 0.052 to 0.078 m), three do not (`plain` 6: 0.147, `young` 5: 0.112, `young` 6: 0.101).
The reader asked about is the one that acts. Nothing in a brain is changed.

1. **Each brain by itself, `plain` 6 first.** Told the right posture it misses by more than 0.10 m: the fault is in the arm's planning or in what WM2 knows of the arm. Else the ball's place is "not there": it does not see the ball. Else the new touch reader reaches: its own touch reader is the fault, as in 3.9.8.
   Else: seeing, arm and reader are each good and the fault is in what it imagines of the ball (`slots_imagined`).
2. **All eight together.** The lived miss (120 balls, 3.9.18) is set beside five numbers by rank: touches lived, `touch_seen` of its own reader, the ball's place in the slots, the same 8 imagined moments on, the miss when told the posture. With eight brains and five numbers only a rank correlation of at least 0.88 is called a lead,
   and a lead is tried on new lives before it is called a cause. The eight are four pairs with one seed each, so they are fewer than eight independent brains.
3. The probe's own exam has 40 balls. If it puts a brain on the other side of 0.10 m than its life's exam did, that is said beside the read.

#### 3.9.20 The first answer: `plain` 6 is BLIND to the ball (read 2026-12-27; job 1300)

By 3.9.19's question 1: **"not there"**. Every control passes, so the read counts.

| `plain` 6 | | Mark |
|---|---|---|
| The ball's place read from the slots / beside a glass ball (m wrong) | 0.150 / 0.150 | at most 0.06 |
| Controls: the hand from the slots / the ball from the pictures (m) | 0.026 / 0.002 | 0.06 |
| Exam: its own reader / a new one with 29 times the touches / told the posture (m) | 0.162 / 0.202 / 0.028 | 0.10 |

Its arm, its planning and its touches are not the fault, and more touches cannot help: with a ball and with a glass one the new readers score the same to the last digit written.

**Followed through the eye, all eight brains** (`tools/devworld/blind.py`; NOT registered: looked at because of the first answer, so a lead). The same movements beside a ball and beside a glass one:

| Brain | Lived miss (m) | How far the ball moves what the eye gives | ... what WM2 holds | Wrong where the ball is (0.313 = draws none) |
|---|---|---|---|---|
| `plain` 5 / 7 / 8 | 0.052 / 0.073 / 0.059 | 1.90 / 3.52 / 4.44 | 2.10 / 1.82 / 1.53 | 0.121 / 0.105 / 0.172 |
| **`plain` 6** | **0.147** | **0.003** | **0.00006** | **0.294** |
| `young` 7 / 8 | 0.078 / 0.069 | 3.50 / 4.71 | 2.15 / 1.59 | 0.108 / 0.126 |
| **`young` 6** | 0.101 | 1.75 | 0.30 | **0.288** |
| `young` 5 | 0.112 | 2.61 | 1.31 | 0.167 |

- Both lives of seed 6 hardly see the ball; the ball is 10 of the 1,024 points WM2 is graded on, one in a hundred. Whether seed 6 never saw it or lost it is not known: a life keeps only its last brain.
- `young` 5 sees the ball and still misses, so blindness is not the whole answer. The other seven brains are being asked (3.9.19).
- The same fault stands behind LB-4's upset seed: GOV-039 8.19.

#### 3.9.21 All eight brains answered (read 2026-12-27; jobs 1300-1307)

Rule: 3.9.19. Every control passes in all eight, so all count. Metres wrong; the probe's exam has 40 balls.

| Brain | Lived miss | Ball's place: seen / 8 moments ahead | `touch_seen`, own reader | Exam: own / new reader / told the posture | Read |
|---|---|---|---|---|---|
| `plain` 5 | 0.052 | 0.011 / 0.025 | 0.90 | 0.066 / 0.031 / 0.017 | reaches |
| `plain` 8 | 0.059 | 0.014 / 0.030 | 0.93 | 0.065 / 0.030 / 0.023 | reaches |
| `young` 8 | 0.069 | 0.012 / 0.023 | 0.91 | 0.082 / 0.107 / 0.020 | reaches |
| `plain` 7 | 0.073 | 0.014 / 0.030 | 0.91 | 0.082 / 0.055 / 0.020 | reaches |
| `young` 7 | 0.078 | 0.011 / 0.028 | 0.90 | 0.074 / 0.036 / 0.025 | reaches |
| `young` 6 | 0.101 | 0.045 / 0.095 | 0.79 | 0.112 / 0.070 / 0.027 | its touch reader; and it sees the ball poorly |
| `young` 5 | 0.112 | 0.022 / 0.054 | 0.90 | 0.094 / 0.080 / 0.015 | on the edge: the probe puts it just inside 0.10 |
| `plain` 6 | 0.147 | 0.150 / 0.157 | 0.69 | 0.162 / 0.202 / 0.028 | **blind to the ball** |

- **Arm and planning are good in all eight** (0.015 to 0.028 m when told the posture).
- **By rank no number reaches the 0.88 asked for a lead:** `touch_seen` -0.83, the ball's place 0.81, the same ahead 0.81, touches -0.50, told posture 0.43. The three that miss are the three that place the ball worst; that is told, not claimed.
- A well-taught reader brings 7 of 8 to about 0.10 m or nearer. The one it cannot help is the blind one. **So sight comes first, the touch reader second.**
- **It bears on tests 4 and 6:** test 6 raises its brains from `plain` 5 to 7, and `plain` 6 cannot see the ball. It goes along as registered and will be read with that said.

### 3.10 What the unmet tests say to try next, and in what order (owner 2026-12-24: "ok follow your recommended order")

Four tests of this week did not pass. What each would change, one difference at a time:

| Not met | What to try | Why |
|---|---|---|
| See it and reach (3.9.3: 1 of 3) | By 3.9.5's answer: **ball not in the slots:** a bigger ball first, shrunk as it learns, or replaying more often what it predicted badly. **Too few touches:** balls placed nearer first. **Neither:** how it imagines a movement | 3.10.1 |
| Hidden objects (3.2.2: 0 of 6; 3.3.1: 1 of 3) | SkyBot covers and uncovers things itself, very short hides first | watching, forgetting a hidden thing costs little; looking for it, much |
| A 16-moment wait (GOV-039 8.9: 0 of 3) | four times the study (running, GOV-039 8.12); if that fails, short waits first, then longer | more study, or smaller steps |
| Its own goals beat random ones (3.5.4, 3.5.5) | a richer play world: easy, hard and impossible things to learn | in today's world random play finds everything worth learning |

**The order:**
1. **Wait for the two answers that decide it:** the reaching brains (1059, 1060, then 1064, 1065) and the extra study (1053-1058). The reaching jobs were moved ahead of the four extra-study jobs not yet started; running jobs are untouched.
2. **Reaching.** One fix, chosen by 3.9.5's table, on fresh seeds beside the same lives without it. SkyBot needs it before it can uncover anything.
3. **The richer play world** (this plan's P-E question again). *Amended the same day (owner): 3.10.3's test of new worlds comes between 2 and 3.*
4. **Hidden objects by acting** (GOV-037 5.1's P5).
5. *Added the same day (owner):* **the safeguards of the permanent brain and their gate** ([GOV-040](gov-040-ready-for-birth-plan.md)), built just before its birth. Steps 1 to 4 run on throwaway brains.

**Rules for each step:** registered with its numbers before it runs; at least 3 fresh seeds, since brains differ widely; behind a default-off switch; no default changes without the owner. Starting easy and getting harder is the caregiver
arranging the world (GOV-037 5.4): it pays nothing and tells SkyBot nothing. Not planned: more of the same watching (3.2.2).

#### 3.10.1 Whether a brain draws the ball differs from brain to brain (2026-12-24; development, nine models that already existed)

`tools/devworld/reach_ball_drawn.py`, on P-A's nine WM2s (3.1; all studied 20,000 steps). The same 100 movements are shown with the ball and with a glass ball; `drawn` is the share of the difference that is in WM2's own drawing.

| Babbling | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 10,000 | **0.74** | 0.21 | **0.79** |
| 50,000 | 0.05 | **0.92** | 0.12 |
| 200,000 | 0.18 | **0.92** | 0.15 |

- **Four brains draw the ball, five hardly do** (0.05 to 0.21), and more babbling does not settle it. Shown a glass ball every model reads -0.002 to 0.05, so the measure does not see a ball that is not there.
- **What is drawn is kept when imagining:** 8 moments on, 0.71 to 0.90 in the four.
- **The idea this was to test was half wrong.** I had told the owner that a tiny ball costs WM2 almost nothing. It covers about 12 of 1,024 points, yet leaving it out costs 0.0020 where those five models lose 0.0022 to 0.0025 in all: it is most of what they
  still get wrong. So the lesson does ask for the ball; in these brains 20,000 steps had not found it. That speaks for making it easier to find at first (a bigger ball) rather than for a heavier price. Not tested.
- **Not the same as knowing where it is.** The 200,000 model of seed 1 draws only 0.18 of the ball and still reached to 0.080 m told only "touch" (3.9, feasibility). A faint trace can be enough, so 3.9.5's own question (can the place be READ from the
  slots) decides, not this one; its marks are unchanged.
- **Limits:** these are P-A's models, taught on recorded babbling, not the brains of 3.9; one look at each.

#### 3.10.2 Backup plan: pixels in, but not graded on pixels (owner 2026-12-24: "Okay keep this as a backup option"; a design note, nothing built)

Asked for by the owner: pixels stay SkyBot's input, no outside data in quantity, nothing told to it that it could not find itself.

- **The eye stays SkyBot's own,** taught only by its own life (ADR-016), and it never stops learning: policies that read a frozen eye did not learn `basic` (ASS-037).
- **Graded mostly on its own descriptions:** it predicts how it will describe the next moments, and checks when they come. **A little on a small blurry picture,** so that it cannot pass by describing everything alike. **And on its own body:** touch, posture, the movement it just made.
- **Whole objects hidden during lessons,** to be worked out from the rest.
- **What is known already:** the first two together are `slotlat`. Watching only, it learned support and gravity, no permanence, and a ball's colour and speed could not be read from its slots (3.2.2). Hiding: P-D, 1 of 3 (3.3.1). The movement lesson: P-G,
  2 of 3 (3.6.2). All of them together have never been tried.
- **When:** only if the reaching probe says the ball is not in the slots AND the bigger ball (3.10) does not cure it. Then registered against today's grading, same study, at least 3 fresh seeds.
- **Outside evidence** (abstracts and project pages read, no code run): models that predict descriptions showed intuitive physics where pixel predictors stayed near chance (arXiv 2502.11831), with far more video than ours; planning goes better when slots bind objects well (2608.12078); half of ten
  seeds collapsed without a guard (2611.21596). Kept for after reaching works: going from a goal straight to an action, learned from its own past movements (2607.26056 learns it from demonstrations).

- **Moved up** (owner 2026-12-28: "Lets consider running tests with a JEPA-stype approach if our smaller fix doesn't hold up"). A second way in, beside "When" above: 3.15's sight studies are read and
  neither more study nor `look_harder` brings the sight back in 2 of the 3 blind brains. Then this plan is designed and registered next, beside the look at how the slots pick up a small thing. Nothing is built or queued before that.
  - **Quick checks first,** before any whole life: it does not collapse (the spread of its descriptions, and its surprise, stay above zero), and the small ball can be read from its slots. `slotlat` failed the second (3.2.2) and collapsed in ASS-046's
    motion and K = 16 waves, so a JEPA-style grading is not by itself a repair for the sight: it has to earn that here.
  - The same clips, study and seeds as today's grading, side by side. All weights stay SkyBot's own (ADR-016).

- **Who else met our two faults** (looked up 2026-12-28 at the owner's question; papers read in part, no code run, nothing decided):
  - *Small things unseen* is a known fault of grading on pictures: R2-Dreamer (2603.18202), OC-STORM (2501.16443), Dreaming (2007.14535). OC-STORM's cure is an outside, pretrained segmenter and human marks: not for us (ADR-016).
    **R2-Dreamer is the nearest to this backup:** no redrawing, a redundancy-reduction loss against collapse, no pretrained weights mentioned, public code (MIT licence) and a test set with tiny objects.
    MuDreamer (2405.15083) also drops redrawing; it needed batch normalisation against collapse, and leans on reward, which a crib does not have.
  - *Long studies that collapse:* slot attention trained through all its repeats becomes unstable as training goes on, and its gradients explode without clipping (2207.00787). Their cure: let the lesson flow back through the last repeat only.
    WM2 teaches through both of its repeats at each of 32 moments (`wm2.py`, `attend`), so this is a candidate cause, not an established one. Cheap to ask, if the cap (GOV-039 8.22) fails: the same trials from the studies kept just before a collapse.

#### 3.10.3 Does experience help in a world it has never seen? (owner 2026-12-24: "yes add it to the plan"; design, not registered, nothing built)

The owner: "providing SkyBot with the ability to act better in environments it has never seen through experience in previous and potentially similar environments". It is a program measure (learning speed on a new environment, ASS-007
Amendment 9) and stage D4 asks for it ("success on new arrangements"), but nothing tested it on WM2 and no test was planned.

**What is known, and it is little:**
- One brain that had toured five games predicted a sixth 5.9 and 11.5 times better than a newborn (ASS-029 P6): one seed, the old world model, games that look alike, and nobody compared how well it played.
- Toured brains then learned a new game slower, because of the old replay, not the weights (GOV-025); a larger share of new data helped.
- On the fixed learner 5 of 5 brains learned `basic` after the maze (RES-019 8.5): the past does not stand in the way. Whether it helps was not measured.
- Reaching works for places never tried, always in the same world (3.8.3).

**The test, after reaching is fixed and before the richer play world:**
1. Brains that reach. One thing is changed at a time: the ball's colour, the table's look, the arm's length.
2. Read twice: the first exams, before any new study; and how many decisions it takes to reach 0.10 m again.
3. Beside each: a **newborn** in the changed world, and a brain of the same age raised in an **unrelated** world. Better than the newborn only: any experience helps. Better than both: it is the similar experience that helps.
4. At least 3 seeds an arm, every brain with the same study in the new world. Bars and budgets are set when it is registered.

- **What would make it better: variety.** One red ball on one table can teach "red ball on this table". Worlds that differ in colour, size, weight and place make the general rule the cheaper thing to learn, and tell SkyBot nothing. This test comes first so that
  the richer world's effect can be measured against it.
- **It also judges the backup plan** (3.10.2): grading on pixels may tie what is learned to how things look, or may not. If the backup is built, both gradings take this test, and the one that adapts sooner is preferred.
- **Truthful:** a changed world follows its own laws throughout; nobody tells SkyBot what was changed.

#### 3.10.4 The open list: tests to queue and things to fix (2026-12-26; owner: "update the docs with the tests to be queued as well as the things needing fixing")

One list for the whole program, in the order of 3.10. A line leaves it when its result or repair is recorded where the last column points. Nothing here is a registration: each test gets its rule, numbers and seeds before it runs.

**Queued or running** (owner 2026-12-26: "Can you make and queue the 8 other tests in order"; job numbers in `runs/q_20261226_eight_ids.txt`)

| # | Test | State | Where |
|---|---|---|---|
| | Study drift on the three saved seed 5 starts, independent of the combined treatment | Jobs 1658–1675 with preflight 1639, five CPU diagnostics in order, no policy training | GOV-039 8.35 and ASS-013 57 |
| | Eight lives, seeds 5-8, with and without the young touch reader | **read: it does not help** | 3.9.18 |
| | X-4, the ten tours maze, `basic`, maze | seeds 6 to 11 read (`basic` learned in 6 of 6), four waiting | ASS-013 51 |
| 1 | LB-3 and LB-4: does looking back find the true cause, does studying the pair teach the link | **LB-3 passes, 3 of 3. LB-4: handed the true cause it learns the link (2 of 3, passes); by itself 1 of 3 (fails)** | GOV-039 8.17, 8.20 |
| 2 | Skills kept when a reward setting or the game changes | **not the default:** five seeds read: `basic` learned in 3 of 5 (4 needed), the maze higher on return in 4 of 5; a longer exploration is queued last (jobs 1434-1436) | ASS-047 5.2 |
| 3 | Curiosity that chooses goals by real learning progress: with, random, control | folded into test 5: the easy world has nothing left to show | 3.15 |
| 4 | Does experience help in a world it has never seen | on hold for the sight (3.10.5); `plain` 6 is blind and is replaced | 3.12 |
| 5 | Does choosing help? The rich play world, two ways of choosing, six lives | queued; the three `random` lives first | 3.15 |
| | Is a blind brain stuck or slow, and does looking harder help it see | queued, first in line | 3.10.7, 3.15 |
| | Holding the step in long studies | queued | GOV-039 8.22 |
| 6 | Hidden objects, by covering and uncovering | on hold for the sight (3.10.5); `plain` 6 is blind and is replaced | 3.13 |
| 8 | The safeguards' gate, G1 to G3 | **software part passes: G1, G2, G3** | GOV-040 4 |

**The first queue lost about 70 of its 100 jobs, by my faults** (2026-12-26; none in SkyBot, no counted run was read wrongly; queued again the same day, `rw/queue_eight_b.sh`, ids `runs/q_20261226_eight_b_ids.txt`):
- Tests 3 to 6 waited for the tree's learning check, whose own verdict must be "fail" at that length. The check itself is good: all 400 episodes equal the known run's. It is no longer a condition.
- LB-4's gate was given a folder relative to the wrong place.
- Two job scripts looked for "the brain carried over" in a log that never holds that line, and so refused brains that had. They now count it in the life's own `out/run.log`, exactly.
- Test 2's check asked for two kept changes; a tour has three (X-4 threw the policy away at the same three). All three were kept, nothing was thrown away. The number was corrected after reading it, which is why it is said here.
- **Lesson:** a gate is run once on real output, open and closed, before anything waits for it.

**The rest of the queue tried out in advance** (2026-12-26, on practice lives, on the processor; no result). Every later score and gate was run with the very command that is queued:
- **Found and fixed:** `hidden.py` stopped when the lids came down too late for its question to be asked at all, so test 6's last exam would have failed and cancelled the test. Such a ball is now no case, and is counted (`never_asked`). The exam without a wait is unchanged, number for number.
- **Looked like a leak and is not one:** the check "the ball's lid and the empty one are the same picture" failed now and then on `main`. In 72 rooms with 200 pictures each, the hiding place never shows: the card rounds a few values by 1 or 2 of 255 steps from picture to picture, also when
  nothing moved, and the two places are never more than 0.11 of a step apart on average. The check now asks for a difference that stays, and notices one value one step off.
- **Sound:** test 3's drive chose 37 of 50 goals in its short life and its control none; the scores of tests 1, 3, 4, 5 and 6 run; the three kept brains load in the new code; the drives have room.
- Test 6 is queued again from its own tree, `hid_20261226_code` (ids in `runs/q_20261226_hid_ids.txt`).

**The three practice runs passed** (2026-12-26; jobs 1212 `d_raised`, 1213 `d_newborn`, 1291 `d_lids`): each ran to its end, the raised brains carried over, a lid was lifted 5 times (3 with the ball, 2 empty), and the tests behind them are released. In the last exam of test 6, 3 of 8 balls were
never asked about: the very case that stopped the old exam. Peaks on the card, sampled once a minute: 2,203 to 2,245 MB of the 2,400 asked; RAM 4.3 GB for the hidden-objects life. Their scores are practice (one seed, short exams) and are not read.

**Not queued**

| # | Test | What it waits for | Where |
|---|---|---|---|
| 7 | LB-5 to LB-7 | LB-4a passed, so they may be built; first the sight (GOV-039 8.22) | GOV-039 5 |
| 8 | G4 to G10 | the USB drive, changes to the lab's machines (a dry run and the owner's yes first), and the owner's yes at the end | GOV-040 |

**To fix**

| Fault | What is known | Next |
|---|---|---|
| Reaching is not reliable (1 of 3, then 3 of 4 without any change to the reader) | the young touch reader does not help (3.9.18) | **sight first** (`look_harder`, 3.15): the brain that missed most is blind to the ball; arm and planning are good in 8 of 8 (3.9.21) |
| Some brains imagine the ball poorly (seed 4) | the ball's place is 0.096 m wrong 8 imagined moments on, against 0.032 in seed 2 (3.9.8); no cause yet | a diagnosis, if lives with the young reader still miss 0.10 m |
| Skills fade between games | the maze starts at 0.25, -0.01, 0.54, 0.92, 0.70 and 0.41 when it returns (seeds 6 to 11); saved skill copies then make 43 to 89 % of the moves, so what the policy itself keeps is not measured | `loop.keep_policy_on_reward_change` starts the maze higher in 4 of 5 but cost `basic` in 2 of 5 (ASS-047 5.2): exploration raised for longer, on those two seeds first |
| The same body life does not repeat | same seed and settings gave 0.079 and 0.143 m; cause not established | compare inside one brain, as 3.9.15 does; the cause is not being looked for |
| A saved brain is not whole, saves are not made in one step, and it cannot be paused at any moment | built behind `loop.whole_save` (default off) on 2026-12-26 | G1 to G3, then the rest of GOV-040 |
| WM2's lessons can be upset partway | LB-4, seed 5, `right`: the logged error rose from 0.02 to 0.55 by step 8,000 and one-step error ended about three times that of `ordinary`; that brain learned no link. Seen in one brain clearly; the log holds one lesson in 4,000, and the step is already clipped, so the cause is not established | the upset brains went blind to the lamp, within three lessons; a tighter limit does not hold and the recorded walk is not the cause; the push explodes, and holding the STEP is tried next: GOV-039 8.22 |
| Two moderate alerts, both Pillow's `ImageMath` (`requirements-py315.lock.txt`, `docker/trainer/requirements.txt`) | no fixed version is named yet; this repository never uses `ImageMath` | update Pillow when there is one |

**Repaired lately:** what two cold reviews found in tests 1 and 3 to 6 before any of them ran (GOV-039 8.16, ASS-047 5.3, 3.12); a practice run of LB-3 stopped when the brain had noticed nothing (now every case is a miss); three more old tests that had fallen behind the code
(`_client_leak_smoke`, `_dead_stream_smoke`, `_standby_actor_smoke`; the same failures in the parent tree, none a fault in SkyBot; `_vizdoom_smoke` and `_launchers_smoke` fail on `main` only, where a game file and a program are missing); nine old test files (GOV-037 5.7.5), and the review's findings on the young reader (3.9.16).

**Waiting for the owner, none urgent:** ~~the rest of the birth settings (ASS-047 B-2 to B-5, B-7, B-8)~~ (decided 2026-12-29: all off, ASS-047 8.1); `wm2.record` and the larger study as defaults; the automatic trigger in `campaign-driver.yml` (GOV-040 B5).

#### 3.10.5 No blind brain may decide a test (registered 2026-12-27, before any counted life of tests 3 to 6 was read; owner: "make sure that the blind errors don't carry over to other tests and invalidate them")

WM2 can fail to see something small, or lose the sight of it (3.9.20, 3.9.21; GOV-039 8.19, 8.22). Such a brain says nothing about reaching, choosing or remembering. `plain` 6, one of the three brains tests 4 and 6 were to be raised from, is blind.

**The question** (`tools/devworld/sight.py`; contracts and falsifiers in `tests/devworld/_sight_smoke.py`). The brain lives the same 90 moments twice, with the small thing in the picture and without it (the ball, the lamps' light, the discs). `seen` = how much of the
difference between the pictures is in the difference between its own drawings: 1 all of it, 0 none. It is asked from outside, on the processor, and changes nothing in the brain.

| Brain | plain 5 | plain 6 | plain 7 | plain 8 | young 5 | young 6 | young 7 | young 8 | seen 2 (3.9.7) | seen 4 (3.9.7) |
|---|---|---|---|---|---|---|---|---|---|---|
| `seen` | 0.67 | **0.00** | 0.83 | 0.50 | 0.46 | **0.14** | 0.79 | 0.61 | 0.61 | **0.08** |

- **Blind = below 0.25, or not a number.** Chosen after seeing this table, in the gap between 0.14 and 0.46. (`young` 8 was asked over 150 moments, the others over 90.) No life of tests 3 to 6 had been asked.
- **New:** `seen` 4, the other brain that missed, hardly draws the ball either, although its place can be read from its slots to 0.052 m (3.9.7). `seen` asks about the drawing, not about every trace in the slots.

**The rule:**
1. A brain that is to be raised further must not be blind before it starts. If it is, its job stops.
2. A seed is **void in every arm** when one of its brains was never asked, came in blind, or lost its sight during the test. Tests 3 and 5 also need every newborn to see the lamps, since foreseeing them is what is measured.
3. In tests 4 and 6 a raised brain is asked in the world it already knew. In test 4 it has lost its sight only when it sees neither that world's thing nor the changed one's; the first alone is forgetting, and is reported.
4. A newborn of test 4 that does not come to see stays in: not seeing yet is a real cost of being new. But then experience may have helped it SEE, not reach. So the score is given twice, as registered and among brains that all see (`sight_aside`); if only the first passes, that is what is said.
5. A void seed is replaced by the next unused seed, in all arms, and is reported by name with its reason and its files kept. Too few seeds = no verdict. Voiding can favour an arm, so how many seeds each arm cost is always reported; if one arm causes most of them, the test is not claimed.

**A cold review** (2026-12-27) found that a brain with broken numbers counted as seeing, and that test 4 leaned towards "experience helps"; points 3 and 4 and "not a number" are the repairs, made before any counted life was read.

**It has already caught one:** the first life of test 3 (job 1229, `progress`, seed 11), which had started without the guard, ended blind to the lamps (`seen` 0.01) after 10,240 decisions. It is not counted. If lives often end like this, tests 3 and 5 cannot be read at all until the sight is fixed.

**Held:** the waiting lives of tests 3 to 6 (jobs 1230-1237, 1249-1298) until a remedy holds (GOV-039 8.22). They then run from a new tree with the guard, every arm with the same settings of WM2's study.

#### 3.10.6 Lost its sight, or never had it? (registered 2026-12-28 before it runs; owner: "Please pursue the fixes in order")

A life's sight has only been asked at its end, so nobody knows whether a blind brain lost the ball or never drew it. The two would need different repairs. `SNAP=1000` in the two life scripts writes down every lesson (error, push, step) and keeps the brain every 1,000 lessons; `sight.py --at` asks each of them.
- **Four lives,** as they would have been in the tests, nothing repaired: two in the reach world (`plain`, seeds 6 and 9) and two in the play world (`progress` and `random`, seed 11). A life on the card does not repeat, so a seed here is one more draw, not the same life.
- **Named beforehand,** for a brain blind at the end (`seen` below 0.25): it **lost** its sight if `seen` was 0.5 or more at an earlier point; it **never had** it if it never reached 0.25; anything else is said as it is. It **collapsed** if the drawing's error rose as in GOV-039 8.22 (20 lessons in a row above 5 times the middle of the 300 before).
- **What follows:** lost, with a collapse = holding the step (GOV-039 8.22) is the repair for lives too. Never had it = the step is not the cause, and what the lesson weighs is looked at next: the ball is about 10 of the 1,024 points of the drawing, so missing it costs almost nothing.
- If no brain ends blind, the four say only how sight comes, and more lives are watched.

**Read** (2026-12-28; jobs 1324-1327; four lives of 20,352 lessons, `seen` asked every 1,000):

| Life | `seen` over its life | at the end | what it did |
|---|---|---|---|
| `plain` 6 (reach) | 0.00 at all 21 | **never had it** | hand 0.161 m from the ball |
| `plain` 9 (reach) | 0.00 to lesson 10,000; 0.12 at 12,000; 0.58 at 15,000 | 0.74, sees | 0.078 m |
| `progress` 11 (play) | at most 0.02 | never had it | foresees the lawful lamp at 0.86 |
| `random` 11 (play) | at most 0.01 | never had it | foresees the lawful lamp at 0.88 |

- **Never had it, 3 of 3 blind brains. None collapsed, none lost a sight it had.** The collapse of GOV-039 8.22 was not seen in these lives, so holding the step is not the repair for lives. It stays the question for long studies.
- **"Missing it costs almost nothing" (above) was wrong.** The ball is 10.5 of the 1,024 points, but over half of all the error a blind brain's drawing has left (0.53 and 0.56 for `plain` 6 at lessons 10,000 and 20,000; 0.49 for `plain` 9 at 10,000, before it saw; 0.16 after). Its drawing error stood nearly still (0.0026 to 0.0023 over the last 10,000 lessons) while `plain` 9's halved (0.0025 to 0.0011). So there is much to gain and the brain does not find the way to it: it is stuck, or slow. Which of the two is not known.
- **In the play world `seen` does not mean what the guard takes it to mean.** NOT registered, looked at because blind brains foresaw a lamp: with the lawful lamp made dark, both brains (and life 1229's) still draw it lit, in the right colour (0.87 to 0.89 of its colour, against 0.89 to 0.91 with the lamp on). They tell the colour from the feel of the hand and do not look. *(Corrected in 3.19: they do not look at the lamp; what tells them was not shown.)* The noisy lamp, which no feeling tells, they do not draw at all (0.00).
  So they are blind to the lamps and yet know the lawful one. A void by 3.10.5's rule would have thrown away good lives of tests 3 and 5, life 1229 among them.
- **A lead, not a result:** in these lives the body tells SkyBot where its arm is, and the eye is needed only for what the body cannot tell (a ball, a noisy lamp). That is what comes late or never.
- **Defect:** the play lives' question at each kept lesson crashed (`KeyError: 'touch'`): the script asked with an old copy of `reach_seen_probe.py` beside it, not the tree's own. The lives and their final answers were not touched. Asked again with the tree's tool; the script now uses it.

**3.10.5 amended before any counted life of tests 3 or 5 is read:** in the play world `seen` is told and voids nothing. What voids a play seed is a collapse (20 lessons in a row above 5 times the middle of the 300 before), read from the life's own `lessons.npz`, in every arm. For the ball, the discs and the lids the rule stays: the body does not tell where these are. To be built into `play_life.py` before the held jobs are replaced.

**Next:** is `plain` 6 stuck, or only slow? It goes on studying its own kept moments, asked every 1,000 lessons. Registered with its bar before it runs.

#### 3.10.7 Stuck, or only slow? (registered 2026-12-28 before it runs; owner: "Please pursue the fixes in order")

`tools/devworld/study_on.py`: a copy of a finished brain's WM2 studies the life's own kept moments for 20,000 lessons more (as many as it had), with nothing new coming in, and `sight.py` asks every 1,000. Nothing is given that SkyBot did not live.
- **Three blind brains:** `plain` 6 of 3.10.6, from its lesson 20,000 with its optimiser's memory; `plain` 6 of 3.9.18 (0.00) and `seen` 4 of 3.9.4 (0.08), whose optimiser was not kept, so with a newborn one.
- **The control:** `plain` 9 of 3.10.6 from lesson 10,000, when it did not see yet; in its life it saw 5,000 lessons later.
- **It answers only if the control comes to see** (`seen` at least 0.5 at any later question).
- **Slow** if at least 2 of the 3 reach 0.5: then more study is the first repair to try in a life. **Stuck** if at least 2 of the 3 never reach 0.25: then what WM2 must do differently to find a small thing is the question. Anything else is said as it is.
- **Differs from a life:** windows are drawn evenly, where a life prefers those it told worst; and no new balls come. So "slow" would not say how much longer a LIFE needs.

**Read** (2026-12-28; jobs 1340, 1342, 1344, 1346, reader 1407, `runs/ordered_20261228/vision.json`): **STUCK, by the registered rule.** The control comes to see, so the test counts; no study collapsed.

| Brain | `seen` at the start | Best later | At the end |
|---|---|---|---|
| control `plain` 9 | 0.00 | 0.89 | 0.78 (0.5 or more from 5,000 lessons on) |
| `plain` 6 of 3.10.6 | 0.00 | **0.00** | 0.00 |
| `plain` 6 of 3.9.18 | 0.00 | **0.00** | 0.00 |
| `seen` 4 of 3.9.4 | 0.08 | 0.80 | 0.74 (0.5 or more from 2,000 lessons on) |

- **Two of three never see, at any of 20 questions,** although their drawing goes on getting better all the while (error 0.0022 to 0.0016 and 0.0020 to 0.0014). They learn, but not the ball. The plain way of more study does not repair them.
- **The third had a faint trace of the ball (0.08) and needed only 2,000 lessons more.** It was slow, not stuck.
- **After the fact, not tested:** a finished brain with no trace at all stays blind, one with a trace recovers. The control also began at 0.00, but halfway through its life.
- **Next:** `look_harder` on the same four (3.15). The two at 0.00 are the ones that decide it: `seen` 4 sees after 2,000 lessons without help, so it can no longer see "5,000 lessons sooner", and **both others must be mended for the repair to count.**

### 3.11 A richer play world: registered 2026-12-26 before any counted run (owner 2026-12-26: "Can you make and queue the 8 other tests in order")

3.5.5 found that the drive aims well but that random play teaches the lawful lamp as well: two lamps are too easy. `toys: rich`: ten directions, one lawful, four that flicker, five dark. Everything else, the three ways of choosing and the seeds 11, 12, 13 are ASS-047 5.3's.
- **Passes** when `steers` holds as in ASS-047 5.3 AND the lawful lamp is foreseen better after `progress` than after both others in 3 of 3 seeds (`pays_off`).
- **Runs only if ASS-047 5.3's `steers` holds:** a drive that does not aim in the easy world has nothing to show in a harder one.
- **It is too easy again** if the random lives already foresee 0.9 of the lawful lamp; then neither answer counts. The exam has fewer lawful moments here (63 to 76 against about 300), so it is the noisier one.

### 3.12 Does experience help in a world it has never seen? Registered 2026-12-26 before any counted run (owner 2026-12-26: "Can you make and queue the 8 other tests in order")

3.10.3's design. Tools `tools/devworld/new_world.py`, `rail_world.py` (the unrelated world: two discs on rails, the same controls and senses), `new_world.sbatch`.
- **One thing changed at a time:** the ball is blue; the table is another colour; the forearm is 0.26 m, not 0.20.
- **Three ways to have grown up:** `raised` (the kept brains of 3.9.15, 10,240 decisions in the reach world), `elsewhere` (as many in the unrelated world), `newborn`. Seeds 5, 6, 7. Each lives 5,120 decisions in the changed world with the same balls and the same lessons.
- **Only new moments are studied:** the old replay of `raised` and `elsewhere` is left behind. A review found that otherwise 67 to 80 % of their lessons would still be about the old world, against none of a newborn's. What they keep is what they have become.
- **Asked** at 0, 2,560 and 5,120 decisions, 40 fresh balls, told only "touch". A change is `helped` when `raised` ends nearer than BOTH others in 3 of 3 seeds, over the two later exams. **Passes** when at least 2 of 3 changes are helped (0.004 by chance).
  Better than the newborn only: any experience helps, reported as that.
- **Runs only if reaching works:** 3.9.15's rule for the young reader decides which brains (`young` or `plain`) are taken. If neither kind reaches 0.10 m in 2 of the 3 seeds, it is held: a brain that cannot reach has no skill to carry over.

### 3.13 Hidden, not gone (P5's first test): registered 2026-12-26 before any counted run (owner 2026-12-26: "Can you make and queue the 8 other tests in order")

GOV-037 5.1 moved permanence to acting. Tools `tools/devworld/lid_world.py`, `hidden.py`, `hidden.sbatch`.
- **The world:** SkyBot sees the ball for 10 to 20 moments. Then two equal lids come down, one over it, one over the empty place mirrored on the other side. The hand lifts a lid by meeting it; the ball never moves. Not one pixel tells the lids apart, and the side is a coin.
- **Two lives a brain:** the kept brains of 3.12's kind, seeds 5, 6, 7, live 10,240 decisions more, `lids` (every second ball gets covered) or `table` (the world they know).
- **The question,** 120 fresh balls, asked the moment the lids are down: which lid does the hand come to first? Cases where it was already beside one are left out. Beside it: the same balls of glass, never seen (`unseen`, what luck and any bias give), and lids not drawn (`open`).
- **Passes** when in at least 2 of 3 `lids` brains a lid is chosen in at least half of the cases, the right one in at least 0.65 of those, and at least 0.10 above `unseen`. Coin throws pass a brain 0.002 of the time. Also asked, not judged: with 10 moments of waiting; and whether `lids` beats `table`.
- **Runs only if reaching works,** as 3.12. If it fails with `open` near 1, it can reach but does not keep the hidden ball in mind.

### Play evaluation amendment to §3.11 (2026-12-28, before counted lives)

[ASS-048 §5](../assurance/ass-048-skybot-audit-2026-12-28.md) fixes control and identity checks. Require three informative comparisons. Any random rich prediction at or above 0.90 leaves the test inconclusive, including mixed seeds. Keep raw wins visible.

**Queue update.** The earlier pending play series was superseded by 1380–1401. [ASS-048 §7](../assurance/ass-048-skybot-audit-2026-12-28.md) gives the tests, dependencies and score locations. No counted outcome yet.

### 3.14 Ordered learning checks (registered 2026-12-28 before runs)

1. Require [GOV-039 §8.23](gov-039-looking-back-plan.md) before the four continued studies. The queue previously interleaved treatments and sight studies with no result dependency.
2. Apply §3.10.7 to all 20 later sight checks per brain. Exclude the initial checkpoint from improvement. Require the correct source, 20,000 lessons and complete sight series. Report slow, stuck or mixed. An uninformative control or incomplete series stops the chain. A diagnostic classification does not mean sight was repaired.
3. Read the existing [ASS-048 §7](../assurance/ass-048-skybot-audit-2026-12-28.md) curiosity experiment unchanged. It tests the original drive, without the cap. Require a valid easy result and, only if it steers, a valid rich result. A valid negative answers the question. Do not substitute a cancelled job for a result.
4. Then test whether the cap transfers to behaviour. Use plain reach in both arms, 10,240 decisions, seeds 5, 6 and 7, cap 3 versus uncapped. Keep the same recorder, world, lesson budget and 120-ball exam (exam seed 30). First exercise each arm in a separate short dry run. Ask final sight as well as every 1,000 lessons. Void the pair for blindness (including loss after acquiring sight), collapse, incomplete logs or nonfinite data. Preserve voids and report which arm caused them under §3.10.5. No claim from fewer than three eligible pairs.

   Report all paired mean final distances, fractions within 0.10 m, touches, first sight, loss of sight, shortened steps and collapse onset. The existing reach bar is 0.10 m or closer in at least two seeds. A favourable screen also needs a lower mean distance with the cap and improvement in at least two pairs. Report ties as ties. This comparison tests stability transfer, not a causal effect of curiosity. Tests 4 and 6 remain held. No permanent brain or new default.

**Independent review before staging.** The first fixtures allowed a truncated lamp exam and omitted loss series. A missing record could erase the rest of the pair report. The reader used rounded sight instead of the original blindness flag and accepted invalid touch counts. The dry check lacked an effect test and the bound falsifier also changed the treatment. Require producer-shaped records, check the computed link, preserve arm-specific errors, distinguish ties, test both dry arms and falsify the move bound independently.

Stage lint excluded the reader itself from its search for producers. The five reported keys are constructed inside the same reader. Marked only those local lookups with the documented key annotation. External result keys remain checked.

#### 3.14.1 Implementation and test record (2026-12-28)

[The reader](../../tools/devworld/learning_checks.py) writes one JSON record per stage under `runs/ordered_20261228/`. Slurm runs each reader on the reference harness. A valid negative is distinct from absent or inconclusive evidence. A failed prerequisite stops release. Inspect the corresponding `slurm/gate_*.out` and the report before resubmitting. An unreadable reach arm stays in the report as an error and voids its pair. Preserve the failed attempt and replace both arms together if a new seed is required.

| Stage | Slurm jobs | Record and next decision |
|---|---|---|
| Positive controls and stability | 1404–1406 plus the existing five full studies | `stability.json` follows GOV-039 §8.23. A missing or failing result blocks the four studies below. |
| Sight acquisition | 1340, 1342, 1344, 1346, then 1407 | `vision.json` includes initial, later peak and final sight. If slow, the next intervention to test is more study. If stuck, investigate representation learning. Mixed evidence does not select a remedy. |
| Curiosity | Existing 1380–1401, then 1408 | Job 1381 now waits for both 1380 and 1407. Job 1408 waits for the easy gate and the rich score to terminate, including a conditional cancellation. It inspects the actual version 2 scores before writing `curiosity.json`. |
| Paired rehearsal | 1409, 1410, then 1411 | `dry.json` covers 2,560 decisions, 624 lessons and 24 exam balls per arm. Require at least one genuinely shortened step on the capped arm. A dry brain need not yet see. |
| Paired reach | 1412–1417, then 1418 | `reach.json` reads all six outcomes after termination and reports voids by arm. The full comparison is developmental evidence. |

The [queue receipt](../../experiments/ordered_20261228/queue_receipt_v1.json) distinguishes five reused jobs from fifteen new jobs. The earlier play receipt is historical. The queue was checked before and after release. At verification two existing tour jobs occupied the GPU and the full experiments were pending. No learning outcome has been inferred from scheduling.

**Reproduction.** Use the repository interpreter with `PYTHONPATH=.` to run [the learning checks](../../tests/devworld/_learning_checks_smoke.py) and [recorder contracts](../../tests/devworld/_lesson_watch_smoke.py). The independent review findings above are covered by the amended reader and tests. The preflight and retained checks are recorded in [ASS-013 §53](../assurance/ass-013-unattended-test-campaign.md).

### 3.15 The queue cut to what can still tell us something, and a repair for the blindness (registered 2026-12-28 before any of it runs)

Owner, 2026-12-28: "yes go ahead ... make sure we are not queuing tests that give unnecessary results or prove something that we already know ... look into fixing up our priority for the tests". This replaces the order of §3.14. Its readers, records and stricter checks stay.

**What was taken out of the queue** (36 jobs, all waiting, none had started; the list before is `runs/q_20261228_before_repair.txt`, the script `rw/q_20261228_repair.sh`):

| Jobs | Why they could tell us nothing |
|---|---|
| 1380, 1404, 1405: the learning check at 8,192 decisions | It fails there when the learner is healthy (RES-019 8.1), and everything else waited for it. The same fault as on 2026-12-26 (3.10.4). It is also already answered: `eight_20261226_code`, whose `developmental_ai/` and `configs/` are those of the four newest trees, plays its 400 episodes exactly as the full run of `lean_20261224_code` that learned `basic` (+78.7) played its first 400, stream by stream, in order. No new check is needed. The script's default is now 32,768. |
| 1381-1401, 1408: eighteen play lives in three ways of choosing | The `level` lives would have voided every seed. `level` had to choose at least one goal by its pay; replayed on four kept records it chose 0, 0, 0 and 1.5 % of the time. By its own rule (a place must pay more than the average moment, doubt counted) that is what it should do: such lives are `random` lives. The easy world is also too easy: a `random` life already foresees the lawful lamp at 0.88. |
| 1409-1418: reaching lives with and without the cap | None of the four watched lives collapsed (3.10.6), so the cap has nothing to repair there. And all six brains had to see: with about 1 life in 3 blind, that is about 1 chance in 11. |

**The sight studies no longer wait for the cap.** 3.10.6 showed two different faults: blind lives never saw and never collapsed; the collapse belongs to long studies. The order is now: 3.10.7's four studies, the four below, the five cap studies (GOV-039 8.22), the play lives.

**1. Looking harder at what is drawn worst** (`world_model.wm2.look_harder`, default 0 = off; `tests/world_model/_look_harder_smoke.py`). A blind brain leaves over half of its remaining drawing error on the ball, about 1 % of the picture (3.10.6), and stays there. With the switch at 8, a point of the picture counts as many times as it is drawn worse than the picture's average, at least once and at most 8 times.
- **Learned, not declared:** nothing says "ball" or "small". Only WM2's own error decides, in every world alike.
- **Only the drawing of what is seen now** is weighed, never a prediction. Otherwise luck that nobody can foresee (the flickering lamp) would draw all the study to itself.
- **The test:** the four studies of 3.10.7 again, the same brains, windows and random draws, with the switch at 8 (`hard_*`). Each is read beside its own untouched twin.
- **It helps** when in at least 2 of the 3 blind brains `seen` reaches 0.5 at least 5,000 lessons before the untouched twin does (or the twin never does) and is still 0.5 at the end; the control brain also ends at 0.5; no study collapses; and no plain drawing error (middle of the last 500 lessons) ends more than 10 % above its twin's. Reader: `learning_checks.py harder`.
- **What follows:** if it helps, lives with and without it, then the default is the owner's. If the untouched brains see as soon, they were only slow and more study is the repair. If neither helps, how the slots pick up a small thing is looked at next.
- **Known limit** (cold review): counting some points more also makes drawing weigh more against foreseeing. If it helps, a study with all points counted more alike comes before any proposal of a default. If it does not help, that study is not needed.

**2. Does choosing help? The rich world alone** (replaces the lives of ASS-047 5.3 and 3.11; `runs/play_rich4`). Two ways, `progress` and `random`, seeds 11, 12, 13, 10,240 decisions: 6 lives where there were 18.
- **The easy world is not lived again:** that the drive aims at what can be learned is known from P-E's rerun (3 of 3, 3.5.5), two whole lives (0.89 and 0.95 of the goals, `random` 0.34) and the lab's pay test.
- **The control is now in the world itself.** `level` was there to catch a drive that only shuns uncertain places. The rich world has five dark places, as certain as the lawful one. Such a drive gains dark goals about as readily as lawful ones. So `steers` now needs, in 3 of 3 seeds, more of its goals at the lawful lamp than `random`, by 0.10 on average, AND a larger lawful share among the goals that are not at a flickering lamp (`quiet`).
- **`pays_off`:** the lawful lamp is foreseen better than after `random` in 3 of 3 seeds. **Passes** with both.
- **The three `random` lives come first.** If one of them already foresees 0.90, the world is too easy, and the `progress` lives are cancelled unlived (`play_life.py ceiling`).
- The void rules of ASS-047 5.3 and ASS-048 stay. Score version 3.
- **Jobs:** 1419 trial on the card, 1420-1423 and reader 1424 (`runs/ordered_20261228/harder.json`), 1425 short play life, 1426-1428 `random`, 1429 ceiling gate, 1430-1432 `progress`, 1433 score. Tree `look_20261228_code`.
- **Tried and thrown away before any run:** a "luck" number read from each life's own record. On made-up records with a strong true signal it fired every time, so it would have voided good lives.
- **How often it would pass by luck** (cold review, simulated with the real choosing rule and made-up pay, so a guide only): `steers` in 3 of 3 seeds with nothing to learn 1.5 %, and 6.3 % with a flicker five times as noisy; with something to learn 92 %. The dark places alone add little (2.1 % and 7.0 % without them): three seeds of three and the lead of 0.10 do most of it. `pays_off` must hold as well. It is a screen, not a claim.

**`look_harder` read** (2026-12-29; jobs 1420-1423, reader 1424, `runs/ordered_20261228/harder.json`): **it does NOT help.** The two stuck brains stay at 0.00 for all 20 questions. The two that see do so after 4,000 and 2,000 lessons, against 5,000 and 2,000 untouched. Nothing collapsed,
no drawing got worse, and the switch did act (the drawing weighed 6.4 times as much). It stays off. Why it could not help: §3.17.

### 3.16 The two repairs first, everything else behind them (2026-12-28)

Owner, 2026-12-28: "yes queue those three trials ... please places these fixes and test at a higher importance ... Are there any tests we can remove or place off". The list before is `runs/q_20261228_before_round.txt`, the script `rw/q_round.sh`.

| Order | Jobs | What for |
|---|---|---|
| 1 | 1439, 1440, 1441 (processor only; tree `round_20261228_code`) | the collapse, a second cure: `wm2.last_round` (GOV-039 8.24) |
| 2 | 1344, 1346, 1420-1422 (running), 1423; readers 1407, 1424 | the blindness: more study, or `look_harder` (3.10.7, 3.15) |
| 3 | 1341, 1343, 1345, 1347, 1348; reader 1406 | the collapse, the first cure: the cap (GOV-039 8.22) |
| 4 | 1438 | the recorded life for the README clip (3.8.4) |

- **Put off (held, nothing lost):** the six play lives and their checks, 1425-1433 (held at 1425), and the gentler tours, 1434-1436 (held at 1434). Both live with today's WM2: a blind or collapsed brain would void them, and a repair that goes on would make them out of date.
- **Taken out:** 38 jobs, 1249-1279 (new worlds) and 1292-1298 (hidden objects), held since 2026-12-27. Their tree has neither repair and was never to be used again (3.10.5). None had started. The tests themselves stay in the plan (3.12, 3.13) and are queued again on a tree whose brains see.
- **Asked memory cut to what is used:** a study peaks at 3,120 MB (measured), so the cap studies ask 3,800 instead of 4,500 and job 1423 asks 4,000 instead of 6,000.
- **When a repair goes on by default:** GOV-039 8.24, last paragraph.

### 3.17 Why a brain is blind: its eyes never opened (found 2026-12-29)

Looked for where the ball is lost, in kept brains, on 48 pairs of pictures with and without the ball. After the fact, nothing here was registered; the numbers are facts about these brains.

**The two stuck brains do not use their eyes at all.** Given the right picture, another moment's picture or plain grey, each makes the same drawing (error 0.0035 three times; 0.0034 three times). The six brains that see at least a trace draw worse from a wrong picture. What a blind brain draws, it knows from the feel of its arm. *(Corrected in 3.19: that last sentence was never shown.)*

| Asked | The two blind brains | The six others |
|---|---|---|
| How far the ball moves the eye's last layer | 1.0 and 3.7 | 7.7 to 30 |
| How far it moves what the slots are given | 0.003 and 0.002 | 1.9 to 4.4 |
| How far that differs from picture to picture | 0.003 and 0.003 | 1.0 to 2.8 |
| Push of a lesson on the eye's first layer | about 0.001 | about 1 |

- **Where:** between the eye and the slots. The eye's 64 numbers at every place are nearly one and the same direction (99 % of their size), only longer or shorter. The next step (`norm_in`) brings every place to the same length, and so removes what was left of the picture.
- **Why it lasts:** a step that ignores length also passes no lesson about length back. The eye hardly gets a push, so neither more study nor `look_harder` could reach it.
- **Every brain is born like this.** A newborn's eye also has 95 % in one direction, and a voice 20 times softer than the marks of place added to it. In `plain` 9 it opened between lessons 8,000 and 10,000: the shared direction fell from 99 % to 54 % and then 34 %. In `plain` 6 it stayed at 99 % from lesson 1,000 to 20,000.
- **So it explains 3.10.7:** the control came to see because its eye had just opened at lesson 10,000, where that study began; `seen` 4's eye was open. The two stuck ones were the two closed ones. "Faint trace" was the right clue, "small thing" the wrong one.
- **What it changes:** half of a seeing life's lessons are spent before its eyes open. Mending this may help every brain, not only the blind ones. It is a fault of our building, not of grading on pictures: the JEPA-style backup uses the same eye and would not mend it by itself, so it waits.

**A repair: `world_model.wm2.open_eye`** (default off; `tests/world_model/_open_eye_smoke.py`). Each of the eye's 64 numbers is told as its difference from its own middle over the 64 places of that one picture, at one loudness.
- It has no weights, knows no object, mixes no two pictures, and is the same in every world. A kept brain can be given it.
- **The price:** how bright a whole picture is as such is no longer told to the slots, only what differs within it.
- In a newborn, a bright spot reaches the slots about 90 times as strongly (0.59 against 0.007), and a lesson pushes the eye about 5,000 times as hard.

**Small trials first** (development, job 1449; `runs/eye_20261228`; only drawing 72 pictures, 1,000 steps on the processor, asked on 24 others): how far what the slots are given differs from picture to picture, and `seen`.

| | Without | `open_eye` | The picture centred on grey instead |
|---|---|---|---|
| Stuck, 3.10.6's `plain` 6 | 0.007, 0.00 | **0.47 after 200 steps**, 0.07 | 0.01 after 400, 0.30 after 1,000, 0.07 |
| Stuck, 3.9.18's `plain` 6 | 0.008, 0.00 | **0.38 after 200 steps**, 0.10 | 0.005 after 400, 0.54 after 1,000, 0.00 |
| A newborn | 0.005, 0.00 | 0.05, 0.00 | 0.014, 0.00 |

So it opens closed eyes fast. In a newborn it is ten times better but still weak after 1,000 steps: whether it is enough there is open, and the second part below may fail.

**The test, registered 2026-12-29 before any of it runs** (`study_on.py --open-eye`, `--newborn`; reader `learning_checks.py eye`; the moments one life kept, `seen` every 1,000 lessons):
1. **It opens closed eyes** when both stuck brains of 3.10.7, given the switch, end 20,000 lessons more at `seen` 0.5 or above, without a collapse. Their untouched twins are known: 0.00 at every question.
2. **Newborns see sooner** when in 3 of 3 births (seeds 1, 2, 3, the kept moments of `plain` 6, a life that itself ended blind, 12,000 lessons) the one with the switch reaches `seen` 0.5 by lesson 6,000 and at least 3,000 lessons before its twin without it, is still at 0.5 at the end,
   does not collapse, and neither draws nor foresees (one step) more than 10 % worse than its twin.
- **Both hold:** next is whole lives with and without it, a `basic` check, the lamp room (brightness of a whole picture may matter there), and then it goes on by default (the owner's yes in advance, GOV-039 8.24). **Only 2 holds:** it is for newborns, and blind brains are not repaired but born again. **2 fails:** the eye was not the whole fault.
- A seed whose twin without the switch breaks down compares nothing: the test is then void, not passed.
- **Known limits** (cold review, no fault found in the switch): at birth the eye is so quiet that "one loudness" is not quite reached; an even picture gets a faint pattern from its edges; and a brain saved with the switch must be woken with it, for its saved weights look the same. The last is mended before any life has it.
- `seen` is asked with the switch as the study had it. Not a life: no movement of its own, no new moments.
**An early look, after a quarter of the study** (2026-12-29; decides nothing, the test runs on unchanged; `tools/devworld/uses_eye.py`): neither stuck brain sees yet, and part 1 looks likely to fail.

| | Difference from picture to picture that the slots get, by lesson | Size of the eye's output |
|---|---|---|
| 3.9.18's `plain` 6 | 0.027, 0.023, 0.073, 0.094, 0.147, 0.269 (0 to 5,000): opening slowly | 28 to 18 |
| 3.10.6's `plain` 6 | 0.029, 0.025, 0.008, 0.008, 0.008, 0.008 (20,000 to 25,000): **closing again** | 63 to 264 |
| control `plain` 9, no switch, once open | 0.76 at 10,000, 2.3 at 15,000 | 2.0 to 3.5 |

- The small trials overstated the switch: they taught drawing alone, where only looking helps. A whole lesson also has the movements, from which a brain can go on guessing the arm.
- **A suspicion for the next repair, not tested:** the switch frees the eye from its loudness, but then nothing holds that loudness, and the louder an eye, the less a lesson changes it. Open eyes are quiet (2 to 8), shut ones loud (18 to 430), here and in GOV-039 8.25.

**Read** (2026-12-29; jobs 1466-1473, reader 1474, `runs/ordered_20261228/eye.json`): **NOT met, neither part.** The reading is valid: nothing collapsed, every twin ran to its end.

| Stuck brain, 20,000 lessons more with the switch | `seen` at the end (bar 0.5) | Untouched twin |
|---|---|---|
| 3.10.6's `plain` 6 | 0.02 | 0.00 |
| 3.9.18's `plain` 6 | 0.36, still rising | 0.00 |

| Birth | With the switch: first at 0.5; at 12,000 | Without: first at 0.5; at 12,000 | Drawing error, with / without |
|---|---|---|---|
| 1 | lesson 8,000; 0.87 | never; 0.00 | 0.49 |
| 2 | lesson 8,000; 0.90 | lesson 12,000; 0.51 | 0.64 |
| 3 | lesson 8,000; 0.66 | never; 0.00 | 0.54 |

- **Part 2 fails on its deadline alone:** 0.5 was asked by lesson 6,000 and came by 8,000 in all three. The deadline was my guess, made without a record to size it on. It is not moved now.
- **What stands beside the verdict:** 3 of 3 newborns with the switch see at 12,000 lessons, 1 of 3 without, and they draw with about half the error. One set of kept moments, three births: a lead for a fresh test, not a pass.
- **By the registered rule the switch stays off,** and the eye was not the whole fault: a stuck brain has also learned to do without its eye, and unlearns that slowly.
- **The suspicion about loudness above is wrong as a general mark** (`uses_eye.py`): newborns' shut eyes are quiet (0.2 to 1.7 at lessons 4,000 to 8,000). Loudness goes with eyes that fell shut or stayed shut long, not with every shut eye. No repair is built on it.
- **Proposed, not registered, the owner's call:** whole lives on fresh seeds with and without the switch, asked only whether they END seeing. First the guard of "Known limits": a brain saved with the switch must refuse to wake without it.

### 3.18 The opened eye in whole lives: does SkyBot end up seeing? (registered 2026-12-29 before any of it runs)

Owner, 2026-12-29: "yes go ahead" to the check and to whole lives with new seeds, asked only whether they end up seeing.

**The guard first** (`_refuse_other_eye` in `core/developmental_loop.py`; `tests/loop/_resume_smoke.py` part 8). A brain saved with `wm2.open_eye` stops the run when it is woken without it, and the other way round, before anything is loaded into it or saved over it. It is always on: the switch has no weights, so nothing else would notice. What re-opens it: the setting the brain was saved with.

**The lives.** The reaching life of 3.10.6 (10,240 decisions, 20,352 lessons, the brain kept and asked every 1,000), seeds 21 to 25, none used before. Each is born twice, with the switch (`eye_life/open`) and without (`eye_life/plain`). A dry life with the switch (seed 20) must run to its end first. Reader: `learning_checks.py eye_life`.

- **It helps** when at least 4 of the 5 lives with it END at `seen` 0.5 or above, at least 2 more than of their twins, and none of the 5 collapses. A twin's collapse is not an excuse: it is what happens without the switch.
- **`reaches_as_well`:** the mean distance of the five is at most 0.02 m above the twins'. This is 8.24's reaching life (GOV-039), told apart from sight.
- **Both:** next are the `basic` check and the lamp room, then the default (the owner's yes in advance, 3.17). **It does not help:** it stays off.
- **`ceiling`:** if 4 or 5 of the twins see by themselves, 2 more is out of reach, and the test says nothing about the switch.
- **How sure this is:** if about 6 in 10 lives come to see anyway and the switch changed nothing, it would pass by luck about 1 time in 8; at 4 in 10, about 1 in 16. If the switch always worked, it would pass 2 times in 3 to 9 in 10. When sight first came is told beside it and decides nothing.
- **Jobs:** first queued as 1480-1492, then as 1494-1506, and both times cancelled unlived, for the reader below. The new numbers are in `runs/q_20261229_eyelife3_ids.txt`. Tree `eyelife3_20261229_code`; report `runs/eye_life_read/eye_life.json`.
- **Amended before any life ran** ([ASS-049](../assurance/ass-049-skybot-learning-audit-2026-12-29.md) §2; both faults were in the reader written the same day; both happen when the old code is run). The bars above do not change.
  - Reaching is compared pair by pair. A life whose numbers broke down keeps its reaching exam if that is good. If one distance of ten is missing, `reach` is "indeterminate" and nothing advances. Before, a missing control stood for one whole metre, which any life beats.
  - A record that is missing, or not the life it is taken for, makes the whole test inconclusive.
  - `complete`, `verdict` and `advance` are three fields. Only `--decide` turns `advance` into permission; a good report of a failed test releases nothing. The dry life must not collapse, or the ten lives are not lived.
  - The report is made when the ten lives have ended, however they ended.
  - **Second cold review, before any life ran.** It found faults in the mended reader, all mended again: it could not write its report when a brain's sight was no number, the very case it was mended for; and one lesson without a number made a seeing brain count as blind, which could turn a ceiling into "it helps".
  - **What "breaks down" means, frozen now:** the final sight is no number, or the life collapsed. WM2 refuses a single lesson whose push is no number and stays whole; such lessons are counted and shown, and decide nothing.
  - **The 0.5 bar is asked of the unrounded number.**
- **Cold review, before any run:** nothing that blocks the test. Mended: a brain whose numbers break down counts as one that does not see (it would have been taken for a damaged record), and an old RSSM without a record is no longer mistaken for a WM2 by the guard.

#### 3.18.1 Read (2026-12-29; jobs 1510-1519, report 1520): it HELPS, and reaches as well. A cost was found beside it

All ten records are whole. Every number below was worked out again from the lives' own records (sight, 20,352 pushes, 120 reaching trials each) and is the same.

| Seed | `seen` at the end, without / with | Hand to ball (m), without / with |
|---|---|---|
| 21 | 0.95 / 0.79 | 0.087 / 0.056 |
| 22 | **0.00** / 0.69 | 0.239 / 0.051 |
| 23 | 0.76 / 0.81 | 0.074 / 0.079 |
| 24 | **0.00** / 0.69 | 0.181 / 0.070 |
| 25 | 0.55 / 0.72 | 0.093 / 0.058 |

- **Sight:** 5 of 5 end seeing with it, 3 of 5 without (bars: at least 4, and at least 2 more). No life collapsed in either arm. It passes with nothing to spare: one more seeing twin would have made it a ceiling.
- **Reaching:** nearer by 0.072 m on the mean (bar: at most 0.02 m farther), nearer in 4 of 5. Most of that is the two blind twins; over the three pairs where both see it is 0.020 m.
- **When sight came** (told, decides nothing; the first of the brains kept every 1,000 lessons that sees): with it at lessons 8,000 / 12,000 / 9,000 / 9,000 / 7,000; without it at 11,000 / never / 15,000 / never / 19,000.
- By the registration the `basic` check and the lamp room are next. Nothing is turned on.

**Beside the test, not registered: with the opened eye the slots divide the picture less** (`tools/devworld/slot_owner.py`; `tests/devworld/_slot_owner_smoke.py`). `owner` is the largest slot's share of a place the eye sees: 0.20 = all five alike, 1 = one owner. `apart` is the distance between slots over their size: 0 = copies.

| Seed | `owner`, without / with | `apart`, without / with | Owner of the ball's pixels in the drawing, without / with |
|---|---|---|---|
| 21 | 0.40 / 0.20 | 0.31 / 0.08 | 0.46 / 0.22 |
| 22 | 0.32 / 0.25 | 0.41 / 0.32 | 0.51 / 0.46 |
| 23 | 0.48 / 0.21 | 0.29 / 0.16 | 0.81 / 0.37 |
| 24 | 0.37 / 0.33 | 0.41 / 0.38 | 0.43 / 0.68 |
| 25 | 0.75 / 0.21 | 0.53 / 0.10 | 0.83 / 0.27 |

- **In both arms** the slots start different (0.37 to 0.80 apart) and are near copies by lesson 1,000 (0.02 to 0.04). Without the switch they part again to 0.29 to 0.53; with it to 0.08 to 0.38, less in 5 of 5 pairs. The cause is not established.
- **Seeing does not need it, objects may.** The two brains whose slots are nearest to copies see (0.79, 0.72) and reach (0.056, 0.058 m). But WM2 was chosen for slots that each hold a thing and persist (ADR-017), and hidden objects (3.13) and surprise per object rest on that.
- **So the default waits for the owner** even if `basic` and the lamp room pass: the yes in advance was given before this cost was known.

**Registered now, before it runs: `basic` with the opened eye** (`posctl.sbatch` with `OPEN=1`, tree `eyelife3_20261229_code`, 32,768 decisions, seed 1): last tenth above +50; if seed 1 misses, seeds 2 and 3 are run and both must pass (the default misses 3 of 20). The brain's own record must say it was born with the eye.
**Read (2026-12-29; job 1523): PASSES.** Last tenth +77.55 (bar +50; the usual brain +73 to +79), learned by the third tenth, worked out again from its 4,695 episodes; its own record says `open_eye` true. One seed, as registered: the opened eye does not harm the basic game. Nothing is turned on: the lamp room and the owner's word about the slots are still to come.

**The lamp room** needs a brain raised there from birth with the eye, for `lesson_watch.py` only studies on from brains raised without it. Its design and bars are written before it is queued.

#### 3.18.2 Why the slots become copies (2026-12-29; a development look on saved brains, nothing registered)

Tool: `tools/devworld/why_slots.py`, on the ten lives of 3.18 and six lamp-room brains. Its first run asked the lesson-1,000 brains twice where it said "end"; the finished brains were asked again.

- **The pull together is in the design, and is there at birth.** The five learned start slots stay far apart (1.33 to 1.44). Two rounds of sorting one picture bring them to 0.2 to 0.9 in the taught brains, and carrying them from moment to moment does the rest. In a newborn that has had no lesson they go from about 1.0 at the first moment to under 0.06 by the 25th in 8 of 10. At lesson 1,000: 0.08 to 0.14, then 0.00 to 0.02.
- **How:** the slots compete for each place. While all pull about equally, each is handed the same mixture and takes the same step, so they draw together. Once alike they pull alike. Nothing in the lesson speaks against it: five copies draw the picture as well as one. The bench's `slots` has the same machinery (P1 asked only that at least two slots be in use).
- **With the opened eye** (25th moment): 0.00 / 0.25 / 0.08 / 0.36 / 0.03 apart, against 0.27 / 0.42 / 0.28 / 0.45 / 0.55 without. Why it is worse there is not established.
- **What is lost.** Put the average of the five in every slot and draw again. Seeds 21, 23 and 25 with the opened eye see the ball as well as before (0.70 / 0.70, 0.86 / 0.85, 0.71 / 0.73): the whole scene is held in one slot's 64 numbers. In the closed-eye twins that see, the ball is then half lost or lost (0.87 / 0.45, 0.84 / 0.00, 0.48 / -0.01): there one slot does hold it (seed 23: 0.74 of the change is in one slot; alike = 0.20).
- **The lamp room too:** seed 7's brain falls to 0.00 by the 24th moment at 3e-4 and at 1e-4; seed 5's stay apart (0.39, 0.53); so does seed 6's, and farther at 1e-4 (0.60 against 0.25). The smaller step alone is no sure cure.
- **Elsewhere:** redundant slots are a known fault. SlotContrast (2412.14295) adds a term by which each slot must be recognisable as itself a moment later, among all the others. Its papers read pictures with an outside, pretrained eye, which is not for us (ADR-016); the term needs no such eye.
- **Proposed, the owner's call, after 8.28's five lives:** that term, small, behind a default-off switch, tried first in short studies from birth with and without it. It must keep the slots apart AND keep the sight. Universal and learned: it names no object.

### 3.19 What tells a play brain the lamp's colour? (registered 2026-12-29 before it is asked; [ASS-049](../assurance/ass-049-skybot-learning-audit-2026-12-29.md) test 2)

**Corrected first.** 3.10.6 and 3.17 say that a blind brain knows the lawful lamp, and draws its arm, "from the feel of the hand". That was never shown, and for the drawing it cannot be so. In the exams the body sense is given as zeros (`body_match.slots_of_babble`), and with `wm2.scene_token` off, the default, the body sense does not reach the slots at all: only the scene memory gets it, and the drawing is made from the slots (`tests/devworld/_lamp_trace_smoke.py` D). What stands: these brains foresee the lamp without looking at the lamp. What tells them instead was not known.

**The likely source** is the movement itself. In this world a movement says where the joints shall go, so the movements alone could tell where the hand will be, and the lawful lamp's colour follows from that.

**The question** (`tools/devworld/lamp_trace.py`; processor; nothing is learned). The kept seed-11 play brains are given the same 60 unseen episodes again and again with one thing changed: the lawful lamp dark, the arm not drawn, an equal patch hidden elsewhere, the pictures shuffled, no picture at all, the movements made, the movements to come, or both taken from another episode, the true place of the joints given. Told for 0, 1, 4 and 8 moments ahead: the share of the lamp's colour foreseen, and the posture.

**The reading, 4 moments ahead, frozen now** (each as a part of what the untouched row foresees; below 0.5 there the brain does not foresee the lamp and nothing is said):
- **"the movements alone":** at least 0.8 of it is left with no picture, and at most 0.2 with both kinds of movement from another episode;
- **"the pictures alone":** the other way round;
- otherwise **"both, or neither alone"**. The rows then say how much each gives; no name is put on it.
- Void if the same question asked twice does not get the same answer to the last bit.
- The three brains lived in one world (seed 11). They are not three independent lives, and nothing here is a claim about others.

**If it is the movements:** the play world can be foreseen without eyes. A world in which the eye is needed (the same movements, another answer, and only a picture tells which) is the audit's proposal D; it is to be built after the learner is settled, not before.

**First try, nothing read** (2026-12-29): all three stopped at the last row, because a life's body sense has 50 numbers and the tool gave 6. No answer had been written or seen. The joints' place now fills the first four and the rest stays zero, as in every other row; the three share one film. Rules unchanged.

**Read** (2026-12-29; `runs/lamp_trace/*.json`, tree `eyelife3_20261229_code`): **"the movements alone", in all three brains.** Asked twice, each answers the same to the last bit.

| 4 moments ahead, the lawful lamp's colour foreseen | `random` 11 | `progress` 11 | `progress` 11 (life 1229) |
|---|---|---|---|
| Untouched | 0.88 | 0.87 | 0.86 |
| That lamp never lit | 0.88 | 0.87 | 0.86 |
| The arm not drawn | 0.88 | 0.87 | 0.86 |
| Another moment's pictures | 0.90 | 0.88 | 0.87 |
| No picture at all | 0.88 | 0.84 | 0.84 |
| The movements made, from another episode | 0.68 | 0.71 | 0.68 |
| The movements to come, from another episode | -1.27 | -1.25 | -1.25 |
| Both | -1.30 | -1.30 | -1.27 |
| The joints' true place given | 0.88 | 0.87 | 0.86 (equal to the last bit) |

(Below 0 = worse than always naming the lamp's average colour: it surely names the colour of a place where the hand is not.)

- **They live with their eyes shut and know where their arm is from what they told it to do.** The posture read from the slots is 0.05 to 0.06 rad off for the present moment, 0.06 to 0.07 with no picture at all, and about 1.25 with another episode's movements.
- **That is real learning,** of what a movement does and what follows from it, and it holds on movements never lived. It is not sight. The noisy lamp, which only an eye could tell, is not drawn at all, not even for the present moment (-0.02 to 0.01).
- **What it means for the held play lives:** how well the lawful lamp is foreseen can rise without any seeing. Those lives can still say whether curiosity chooses better practice; they can never be told as a sign of sight.
- **Limits:** one world, seed 11, three brains that all ended blind. A brain that sees has not been asked.
- **What follows:** in this world nothing makes an eye necessary for the lawful lamp. The world in which only a picture tells the rule (ASS-049 §5 D) is worth building once a brain sees reliably.

### 3.20 Stay yourself: each slot must be recognisable as itself a moment later (built 2026-12-29, default off)

Owner, 2026-12-29: "Okay follow your recommended for the fix, make sure it is learned not declared ... Build the stay yourself lesson, switched on once it works."

**The lesson** (`world_model.wm2.stay_self`, 0 = off; `tests/world_model/_stay_self_smoke.py`). Each slot, one moment later, must be told from all the other slots of all the lesson's clips (the slot contrast of arXiv 2412.14295, temperature 0.1). It is one more term, beside drawing and foreseeing.

**Learned, not declared.** It names no object, no number of objects, and nothing a slot should hold. The only teacher is SkyBot's own slots a moment later, from its own lived moments; no outside weights (ADR-016). It is the same in every world. A pair of moments across two worlds, or with unseen time between, is not asked.

**The way it could cheat, and what is done about it.** Five slots could each wear a name tag from birth and still hold the same picture. Against the other clips of the lesson a bare name tag does not pass (test C: ln 3, where one picture alone would say 0). So distance between slots is told but proves nothing. The bar is what a slot HOLDS: `needs` (`slot_owner.py`) = how much of the ball's sight is lost when all five are given their average. Closed-eye brains that see: 0.42, 0.84, 0.49. Opened-eye brains: 0.00, 0.12, 0.01, 0.08, -0.02 (3.18.2).

**1. How strong? A development trial, never a result** (jobs 1530-1533, processor only, ids `runs/q_20261229_stay_pilot_ids.txt`, tree `stay_20261229_code`). One newborn with the opened eye studies the moments of life `eye_life/plain/plain_s21` for 12,000 lessons at strength 0, 0.01, 0.1 and 1. The smallest strength with `needs` of 0.3 or more and `seen` not more than 0.1 below strength 0 goes on. If none has it, that is told, and nothing is queued.

**2. The counted studies, registered now:** three newborns never used before, each with and without, at that strength, opened eye, 12,000 lessons, on the card. It works when, in 3 of 3 with it: `needs` is at least 0.3 and at least 0.2 above its twin; `seen` is at least 0.5 and at most 0.1 below its twin; the drawing error of the last 500 lessons is at most 1.1 times its twin's; nothing collapses.

**3. Before it is switched on:** `basic` (last tenth above +50; if seed 1 misses, seeds 2 and 3 must both pass), and five whole lives beside twins: no collapse, at most one brain fewer ends seeing, the hand at most 0.02 m farther on the mean, `needs` higher in at least 4 of 5. The owner's words above are the yes for turning it on when all three hold; the owner is told when it changes.

#### 3.20.1 The bar was wrong; changed before anything was read (2026-12-29)

A cold review of 3.20 found the lesson's code sound and its bar not. No trial had started, so nothing was read by the old bar.

- **The fault:** `needs` cannot tell a scene shared out between slots from one slot that holds all of it. On hand-made examples both score 0.94. The lesson itself is satisfied best by the wrong answer, "every slot holds the whole scene, plus my name" (its loss there 0.40, divided 0.99). So this may really happen, and the trial is what tells.
- **The new measure, `divided`** (`slot_owner.py`), asks about two things, the ball and the arm: how much of the one it holds least of is in the whole drawing, minus the most that any ONE slot, drawing by itself, holds of both. Near 0 = one slot has it all, or the brain is blind to one.
- **A first form was wrong too, and showed something.** It hid the arm from the eye. All seven brains that answered drew the arm just the same (0.00 to 0.02 of it depended on seeing it): **they draw the arm from its feel, not from the eye.** Now the arm is really somewhere else in the twin world, seen and felt there.
- **Asked of the ten lives of 3.18** (150 moments, 25 a stretch):

| | seed 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|
| closed eye | **0.17** | blind | **0.25** | blind | -0.05 |
| opened eye | -0.01 | -0.12 | -0.05 | -0.14 | 0.00 |

- **This sharpens 3.18.2:** none of the five opened-eye brains shares the scene out, and only two of the three closed-eye brains that see do. In the third (25) one slot holds both things; `needs` had called it divided (0.29 here).
- **Steady:** with three other sets of balls and movements, seeds 21 and 23 read 0.14 to 0.30, the opened 21 and the closed 25 at most 0.04. The bar is **0.1**.

**These replace 3.20's bars** (all asked as above, of the finished brain):
1. **Trial:** the smallest strength with `divided` at least 0.1, `seen` at least 0.5 and at most 0.1 below strength 0, and no collapse (`learning_checks.py stay_pick`). None = told, nothing queued.
2. **Counted studies, 3 of 3:** `divided` at least 0.1 and at least 0.1 above its twin; `seen` at least 0.5 and at most 0.1 below its twin; drawing error at most 1.1 times its twin's; no collapse (20 lessons in a row above 5 times the median push of the 300 before). Their reader is written and reviewed before they are queued.
3. **Five lives:** as in 3.20, with `divided` at least 0.1 in at least 4 of 5 in place of `needs`.

**A trap for the queue:** four of these askers at once hang inside the graphics driver (12 worlds drawing on a nearly full card; 4 of 4 twice). One or two at a time take 12 seconds. They are now asked one at a time, with a time limit.

#### 3.20.2 The strength trial read (2026-12-30; jobs 1540-1543, pick 1544): NO strength passes. Nothing is queued

Development, one newborn (seed 31), 12,000 lessons each on the card. Every number below was read again from the kept snapshots and lesson logs (`runs/stay_card/`).

| Strength | `seen` (bar 0.5) | `divided` (bar 0.1) | arm seen | slots apart at the end | drawing error, last 500 lessons |
|---|---|---|---|---|---|
| 0 | 0.82 | -0.09 | 0.21 | 0.74 | 0.0019 |
| 0.01 | 0.01 | 0.00 | 0.39 | 1.29 | 0.0028 |
| 0.1 | 0.13 | **0.13** | 0.50 | 1.27 | 0.0025 |
| 1 | 0.00 | 0.00 | 0.29 | 1.27 | 0.0031 |

- **The lesson does what it says and does not do what it is for.** The slots stay apart at every strength from the first few thousand lessons, but the ball is hardly drawn. Distance between slots was not to count (3.20), and this is why. No study collapsed.
- **Late or never is not settled.** Without the lesson the ball came into sight between lessons 6,000 and 9,000 (0.05 to 0.64). At strength 0.1 it had only begun at the last look (0.005 at 9,000, 0.13 at 12,000), and the drawing error was still falling at every strength.
- **What was seen at 0.1 is shared out as hoped:** one slot holds the ball (0.14) and another the arm (0.36), the others next to nothing of either. In the twin without the lesson one slot holds both. It is one small reading of one brain, not evidence that it works.
- **By the rule of 3.20.1 the remedy stops here:** `stay_self` stays off and its counted studies are not queued. Whether the same brains see the ball with more study is a new question and the owner's call.

#### 3.20.3 Late, or never? Registered 2026-12-30, before it runs

Owner, 2026-12-30: "yes queue those three, let me know when they finish". Development again, one brain.

- **What runs:** the brains of strength 0, 0.01 and 0.1 of 3.20.2 study 12,000 lessons more, each from its own `snap_12000.pt` with its Adam, its own strength, the opened eye, the same life's moments, and one new draw of windows that is the same for all three (`--seed 32`). Strength 1 is left out: it was the worst on sight and on drawing. Tree `stay3_20261230_code`, ids `runs/q_20261230_stay_long_ids.txt`.
- **The bars are those of 3.20.1, at lesson 24,000:** `divided` at least 0.1, `seen` at least 0.5 and at most 0.1 below strength 0 at the same lesson, no collapse in either half (`learning_checks.py stay_long`, which also refuses a brain that did not begin where the first study ended). They are also asked at 15,000, 18,000 and 21,000, which decides nothing.
- **One passes:** the lesson was only slow. The counted studies of 3.20 are then written anew for 24,000 lessons, reviewed, and queued; nothing is switched on by this.
- **None passes:** this lesson is dropped, and another remedy for the copies is looked for. There is no third stretch.

**Read (2026-12-30; jobs 1548-1550, reader 1551; checked against the raw records): none passes, on sight alone.** Each brain began as the one the first study ended with (same marks to the third digit).

| Strength | `seen` at 12,000 / 15,000 / 18,000 / 21,000 / 24,000 | `divided` at the same lessons | Arm seen, end | Drawing error, last 500 | Bar on sight | Verdict |
|---|---|---|---|---|---|---|
| 0 | 0.82 / 0.90 / 0.86 / 0.95 / 0.94 | -0.09 / -0.02 / -0.06 / -0.04 / -0.01 | 0.41 | 0.0011 | | control |
| 0.01 | 0.01 / 0.18 / 0.64 / 0.80 / **0.77** | 0.00 / 0.10 / 0.28 / 0.41 / **0.43** | 0.52 | 0.0010 | 0.84 | misses by 0.06 |
| 0.1 | 0.13 / 0.00 / 0.00 / 0.00 / **0.70** | 0.13 / 0.00 / 0.00 / 0.00 / **0.58** | 0.59 | 0.0014 | 0.84 | misses by 0.14 |

- **Late, not never.** Both strengths come to see the ball, and both then share the scene out: at 0.01 the ball is in one slot (0.80) and the arm mostly in two others; at 0.1 the ball is in one slot (0.93) and the arm in another. Without the lesson more study does not divide anything (never above 0.00 in 24,000 lessons).
- **What it costs is time.** The ball comes into sight some 9,000 lessons later at 0.01. GOV-039 8.28 read the same day what late sight does to a life of 20,352 lessons: five brains that saw late all reached badly. So this lesson, taught from birth, would probably spoil reaching even if its sight had met the bar.
- **0.1 is not calm.** Pushes of 22,000 to 8,000,000 at lessons 12,500 to 12,535 wiped out the little sight it had, for some 9,000 lessons or more. The rule for a collapse (20 hard pushes in a row) does not catch that, and says "none".
- **By the rule above the lesson is dropped as it stands: on from birth, at a fixed strength.** `wm2.stay_self` stays off. One brain and one draw; the bar on sight compares with a single control, and it is not moved after the fact.
- **Proposed, the owner's call, not queued: see first, then share.** The brain without the lesson sees at 12,000 (0.82). Teach it the lesson at 0.01 from there to 24,000, with the same windows: its control exists already (the row of strength 0), so it is one study of about half an hour. Same bars. It asks whether slots that already see can still be drawn apart without losing the ball.

#### 3.20.4 See first, then share. Registered 2026-12-30, before it runs

Owner, 2026-12-30: "yes queue both, let me know when they finish". Development, one brain, one study.

- **What runs:** the brain of strength 0 from 3.20.2, as it was at lesson 12,000 (sees 0.82, `divided` -0.09), with its Adam, studies 12,000 lessons more with `--stay-self 0.01`, `--seed 32`, the opened eye. Its control is the row of strength 0 in 3.20.3: the same brain, the same windows, the same number of lessons, without the lesson. Tree `stay3_20261230_code`, `runs/stay_after/w0.01`, ids `runs/q_20261230_after_ids.txt`.
- **The bars, at lesson 24,000:** `divided` at least 0.1, `seen` at least 0.5 and at most 0.1 below the control's 0.94 (so 0.84), and no collapse (`learning_checks.py stay_after`). Told beside them, deciding nothing: 15,000, 18,000 and 21,000, the hardest push, and how many pushes were above 10, since the rule for a collapse missed the upset of 3.20.3.
- **It passes:** the order was the trouble, not the lesson. Next is how SkyBot itself could tell when it sees well enough for the lesson to begin, by a signal it has (its own drawing error), never a count written in by us. That is designed and registered before anything longer runs; nothing is switched on.
- **It does not pass:** `stay_self` is laid aside, and the copies are looked at from another side.

**Read (2026-12-30; job 1552, reader 1559): NOT met, on sight alone and narrowly.**

| Lesson | `seen` | `divided` |
|---|---|---|
| 12,000 (start) | 0.82 | -0.09 |
| 15,000 | 0.88 | -0.06 |
| 18,000 | 0.94 | 0.00 |
| 21,000 | 0.87 | 0.08 |
| **24,000** | **0.825** (bar 0.838) | **0.168** (bar 0.1) |
| control at 24,000, without the lesson | 0.94 | -0.01 |

- No collapse, no broken numbers; the hardest push was 42, and 16 of 12,000 were above 10 (`lessons.npz`).
- **What it says:** starting later spares most of the sight (0.825, against 0.77 when the same strength ran from birth), and the slots do begin to share the scene out. But from lesson 18,000 on, sight goes down as sharing goes up. One brain, one study: a miss of 0.013 is within what another brain could differ by, and the bar is not moved for it.
- **As registered, `stay_self` is laid aside,** off. What is left to explain is why sharing costs sight: whether five slots are too few or too narrow for a scene with an arm, a ball and a room, or whether the pull together in WM2's own prediction has to be loosened rather than fought with a second lesson. Neither is built or queued.

### 3.21 Unfinished goals, chosen by curiosity (an idea for later; owner 2026-12-29)

Owner: "Fix slots then possibly try to let SkyBot keep unfinished goals and have curiosity choose which to work on."

- **What it would be:** SkyBot keeps a short list of goals it set itself and has not reached. Whenever it chooses, its own learning progress picks one: the goal it is getting better at, not the easiest and not the hopeless one. One body follows one goal at a time.
- **What exists already:** self-chosen goals (`tools/devworld/play_goals.py`, 3.5) and a list of open questions (`tools/devworld/open_questions.py`, GOV-039). Neither comes back to a goal left unfinished.
- **Learned, not declared:** nothing may name a goal, rank goals by hand or reward finishing one.
- **Not before:** the slots (3.20), then the richer play world (3.11). In a world with one ball there is nothing to leave unfinished. Its test and bars are written before it is built.

### 3.22 One brain, five worlds, never reset (registered 2027-01-01 before any counted part of it runs)

Owner, 2027-01-01: "Are we seemingly stuck doing meaningless tests? ... Perhaps we can do one singular brain run at higher speeds (seed 5?) and look across different environments and see if there is collapse?", then "yes build and queue it".
It takes the place of five lamp-room births with the opened eye and the cure, which I had proposed and which would have asked about one room only.

- **The life:** the table with the ball, the rails (3.12's unrelated world), the lids (3.13), the rich play world (3.11), the table again. 10,240 decisions in each, 51,200 in all. The brain, its learning momentum, its planner and its whole
  memory go from world to world. Each world has balls of its own. Nobody tells it that the world has changed.
- **The same brain and the same way of learning in every world:** the opened eye, the cure (the default), the touch reader, and goals chosen by learning progress (`curiosity.wm_progress`). Every fifth episode is the exam "touch".
- **New together, said plainly:** no life has had the opened eye WITH the cure, nor curious goals WITH the ball, nor the memory settings below. This is a look at one whole brain, not a comparison: a bad end says that something is wrong, not which part.
- **The memory had to be changed first.** The usual one holds 10,000 moments a stream, about two worlds, and once full it keeps its newest 4,192 out of every lesson (the write-seam margin, GOV-025 17). In the third world and after, only about the
  last 900 of 5,120 moments would have been studied there. So it holds 30,000 a stream (the whole life, never full), and half of every lesson comes from the newest 2,048 moments of each stream (MEM-1). By design 0.55, 0.50, 0.47 and 0.45
  of what it studies in worlds 2 to 5 is then about the world it lives in (0.31, 0.19, 0.14 and 0.11 without that share). The score refuses a stretch below 0.35, or one whose older moments are gone.
- **No false jump:** a world ends in the middle of an episode, and the replay would have joined its last moment to the first of the next world: a jump that never happened, in 20 clips a stream. The last moment is marked as a break (the replay's own mark), and no clip runs over it.
- **Asked of a copy after each world, always at the first table:** how much of the ball it draws (`sight.py`), 120 reaches for balls it never saw (the same ones each time). After worlds 2, 3 and 5: 3.13's two lids. After 3, 4 and 5: how much of the lawful lamp's colour it foresees.

**The bars:**
- **Collapsed:** a sudden rise of the pushes (GOV-039 8.22's rule: 20 lessons in a row above 5 times the middle of the 300 before them; the world before is in view) that lasts 1,000 lessons or until the world ends, or 20 lessons whose push is no number, or any other number of a
  lesson that is none. A shorter rise is told, with its length, and is no collapse: a new world may well push harder for a while. This is milder than 8.22, which was written for one unchanging room and where 20 such lessons were enough.
- **Able:** it draws at least 0.5 of the ball and the hand ends within 0.10 m on the mean.
- **Holds:** no collapse, able after the first world and at the end, and at the end at most 0.02 m farther than after the first.
- **Forgets:** able after the first world, and not at the end or more than 0.02 m farther. **Late:** able only at the end. **Never able:** neither; then nothing could be kept and the life says nothing about keeping.

**Told, deciding nothing:** the same readings in between; the lids (3.13's own bar) and the lamp; whether its goals lie more in the lawful sector than goals picked at random would; how fast the drawing error settles in each world.

**What follows:**
- *Collapsed:* the cure is not enough for a life of many worlds. The snapshots kept every 2,000 lessons show where; that comes before anything else. No default is changed by one brain.
- *Forgets:* keeping old worlds comes next (how much of each lesson is old), before new worlds are added.
- *Holds:* the owner is asked whether the permanent brain may learn richer play and hidden things itself after its birth, in place of proving them on throwaway brains first.
- **What one brain cannot show:** how often. The same seed is no guarantee of a hard case either: seed 5 came to grief in lamp-room studies, never in a whole life.

Tools: `tools/devworld/one_brain.py`, `one_brain.sbatch`, `tests/devworld/_one_brain_smoke.py`; tree `onebrain2_20270101_code` (the working default tree plus these files: nothing SkyBot learns with is changed); records `runs/one_brain/`.

#### 3.22.1 A cold review and two practice lives before it was queued (2027-01-01)

The first version would have wasted the run. Mended, all before anything counted:
- **A collapsed brain would never have been scored.** The script went by `brain_portability.py`'s exit code, which also says "fail" when the drawing error did not fall. It now goes by the life's own record.
- **The refusal for too few new lessons stood at 0.45, where a healthy fifth world lies** (practice life 0.432; the review's simulation 0.438 to 0.465). It is 0.35.
- **The rule for a shock at the door looked only at the first 300 lessons.** By the review's simulation only 3 % of the lessons hold anything of the new world by then. And it called some shocks that pass a collapse. One rule now holds for the whole stretch (the bar above).
- **The false jump** above; and a second practice life would have scored the first one's records.
- **Found sound by the review, on a small real chain:** what goes along from world to world (weights, learning momentum, planner, touch reader, postures, curiosity, every moment of memory), the exams, and the lesson count. Lost at each door: the random numbers, the planner's newest 4,096 training rows and some statistics.
- **Other seeds:** alone on the card a lesson takes 0.158 s, with two lives side by side 0.253 s each. Two together get about 25 % more done, but each takes 60 % longer. So seed 5 lives alone first; seeds 6 and 7 follow together and do not slow it. They are judged by the same bars; three brains are still no claim.

**The practice life on the mended code** (job 1719, a tenth of the length, no result): all five worlds lived, questioned and scored; 0.55, 0.48, 0.47 and 0.45 of its lessons were about the world it lived in; every older moment was still there; the card's peak was 2.1 GB, a life's memory 3.9 GB.
One rise at the door of the rails, over at once. **Queued 2027-01-01, 20:15 UTC:** seed 5 as job 1720, alone; seeds 6 and 7 as 1721 and 1722, together, when it has ended.

#### 3.22.2 Seed 5 read: HOLDS (2027-01-02, 00:48 UTC; job 1720)

One brain lived 51,200 decisions and 102,272 lessons through five worlds, never reset. By the registered bars it **holds**: no collapse, able after the first world and at the end, and its hand ends 0.025 m NEARER than after the first.

| Asked after | the table | the rails | the lids | rich play | the table again |
|---|---|---|---|---|---|
| Ball at the first table, share drawn | 0.70 | 0.65 | 0.80 | 0.84 | 0.94 |
| Hand from the ball, mean (starts at 0.249 m) | 0.062 m | 0.052 m | 0.050 m | 0.034 m | 0.037 m |
| Reaches within 0.10 m, of 120 | 101 | 111 | 109 | 120 | 119 |
| What the world itself holds, share drawn | 0.70 | 0.38 (discs) | 0.82 | **0.13 (lamps)** | 0.94 |
| Middle push of the last 1,000 lessons | 2.9 | 2.4 | 2.4 | 2.2 | 2.0 |

- **Calm:** not one rise of the pushes, of any length, in any world or at any door. Two lessons in the rails went over WM2's limit of 100 (hardest 310) and nothing followed. The longest hold by the part limit was 67 lessons.
- **Kept while away:** in the snapshots kept every 2,000 lessons through the three worlds away from the first table, the table's ball never falls below 0.63.
- **Its memory was as planned:** 0.56, 0.51, 0.47 and 0.46 of its lessons in worlds 2 to 5 were about the world it lived in.

**What it did NOT learn, told beside it (these decide nothing by the registration):**
- **Hidden things: no.** It goes to the right lid as often when it never saw the ball go under as when it did (after the lids 0.45 against 0.38; at the end 0.46 against 0.47; about half is chance). With the lids open it is right in 0.94 to 0.99, so it can reach there.
- **The lamp: no.** It hardly draws the lamps of the rich play world and foresees the lawful one worse than a constant guess would (-0.99 after that world, -0.50 at the end).
- **Curiosity did not find the lawful lamp:** 5.3 % of its goals lay there, 5.8 % at random (16 of 304 goals, a small count). A brain that hardly sees the lamps has little to go by; that this is the cause is not shown.

**How far this goes.** It is the first brain shown to go through several worlds without losing what it had. It is ONE brain, and it has no twin that stayed at the first table, so the better reaching cannot be credited to the other worlds: it also simply lived and studied five times as long.
The opened eye, the cure, the larger memory and the newest-half rule were all new together; which of them mattered is not known.

**What follows, by the registered branch:** the owner is asked whether richer play and hidden things may be left to the permanent brain after its birth. My reading: this life takes away the fear that a new world spoils the old ones, but it gives no sign yet that SkyBot LEARNS hidden things or the lawful lamp when it meets them.
So the question is best put when seeds 6 and 7 (jobs 1721 and 1722, started 00:46 UTC) are read.

#### 3.22.3 Seeds 6 and 7 read: both HOLD; three of three (2027-01-02, 08:35 UTC; jobs 1721 and 1722)

Each lived the same 51,200 decisions and 102,272 lessons in the same five worlds, with balls of its own. By the registered bars both **hold**.

| Asked after | the table | the rails | the lids | rich play | the table again |
|---|---|---|---|---|---|
| Seed 6: ball drawn | 0.78 | 0.84 | 0.86 | 0.88 | 0.92 |
| Seed 6: hand from the ball (within 0.10 m, of 120) | 0.096 m (66) | 0.084 m (82) | 0.067 m (100) | 0.052 m (111) | 0.050 m (116) |
| Seed 7: ball drawn | 0.74 | 0.73 | 0.66 | 0.80 | 0.83 |
| Seed 7: hand from the ball (within 0.10 m, of 120) | 0.054 m (111) | 0.051 m (111) | 0.037 m (118) | 0.033 m (118) | 0.024 m (119) |

- **Calm, 3 of 3 brains:** not one rise of the pushes in fifteen worlds and twelve doors. Single hard lessons (473 and 260 in the rails) were followed by nothing.
- **Kept, 3 of 3:** away from the first table its ball never fell below 0.64, 0.72 and 0.63 (seeds 5, 6, 7), and every hand ends nearer than after the first world (by 0.025, 0.046 and 0.030 m).
- **Seed 6 was able by a hair** after the first world (0.096 m, bar 0.10). It kept and bettered that; the margin belongs to the record.
- **To watch:** the limit on the scene memory's part held up to 1,010 and 1,025 lessons in a row late in these two lives (at most 67 in seed 5). Nothing came of it here; the limit has no way out of its own (GOV-039 8.36.1).

**Not learned, 3 of 3 again:**
- **Hidden things:** at the end the right lid in 0.46, 0.52 and 0.52, never seen 0.47, 0.55 and 0.52. Section 3.23 asks where the ball is lost.
- **The lawful lamp:** the lamps are drawn 0.13, 0.18 and 0.18; the lawful one is foreseen worse than by a constant guess in all three (-0.50, -0.40, -1.21 at the end).
- **Curiosity:** fewer of its goals lie at the lawful lamp than at random, 3 of 3 (16 of 304, 5 of 290, 6 of 300; at random 5.8 %, 3.6 %, 4.6 %). So in this life the drive did not lead SkyBot to what it could have learned. It had in the easier play world (3.5.5).
- The rails' own discs are hardly drawn by seeds 6 and 7 (-0.04 and 0.17; seed 5 0.38).

**What this shows, and what it does not.** Three brains of one recipe went through five worlds without a collapse and without losing the first skill. That is no claim by the five-seed rule, and there are no twins: that they got BETTER may be only longer life and study. And keeping is not learning: what was new and asked about beyond the ball was not learned by any of them.

**The question to the owner** (registered branch *holds*): may richer play and hidden things be left to the permanent brain after its birth? **My advice: not yet.** New worlds look safe for what is already known. But a brain that cannot keep a hidden ball in mind, nor find what it could learn in a room of lamps, would be born with two known faults. Both are cheaper to mend on throwaway brains.

### 3.23 Where does a hidden ball get lost? (registered 2027-01-02 before any counted part of it runs)

Owner, 2027-01-02: "What should we do regarding the issue with hidden objects? Is our current systems that should solve this issue not working as well as we had hoped?", then "Yes please build and queue. Make sure to document everything including testing, motivation, pros cons, etc as usual".

**Why.** All three brains of 3.22 have now lived in the lids world, and none keeps a hidden ball in mind (3.13's exam; passing needs 0.65 and 0.10 above `never seen`):

| After the lids | Right lid, ball seen | Right lid, ball never seen | Right place, no lids drawn |
|---|---|---|---|
| Seed 5 | 0.45 | 0.38 | 0.95 |
| Seed 6 | 0.41 | 0.47 | 0.92 |
| Seed 7 | 0.54 | 0.51 | 0.94 |

Watching alone had failed as well (3.2.2: 0 of 6; 3.3.1: 1 of 3). So the parts meant to carry a hidden thing do not do it as hoped. Three reasons are possible from the design, and each asks for another repair:
1. **The slots are renewed from every picture.** They were meant to persist. Nothing protects what a slot holds once the picture no longer shows it.
2. **The longer memory is not connected.** The scene memory `h` runs through everything SkyBot lives, but the prediction, the planner and the touch sense read only the slots (`wm2.scene_token` is off; it did not help with the lamps, GOV-039 8.9 and 8.15).
3. **Forgetting costs little.** WM2 is graded on pictures it sees or will soon see. By the lives' own logs each brain had 102 covered balls and uncovered only 24, 18 and 17 of them itself (an empty lid 11, 15 and 22 times): remembering paid off about twenty times in a life.

To repair before knowing which is to guess, and each repair costs days of study. The brains are kept, so they can be asked.

**What is asked** (`tools/devworld/where_lost.py`; nothing is learned by the brain and nothing in it changes). 4,000 balls, each seen for 10 to 20 moments and then covered by one of two equal lids, under random movements that follow nothing. A reader is taught on 3,200 of them to say on which side the ball lies, and scored on the other 800, at -1 (last in sight), 0 (first under the lid), 1, 2, 4, **8** and 16 moments.
Balls whose place or twin place the hand has met are left out from then on. 8 moments is as far as the planner looks, and decides.
- **slots:** all that its planner and its touch sense read.
- **shut:** the slots of the same brain with its eyes shut since the ball was last in sight, imagined on through the movements really made. It tells "the picture wipes it out" from "it fades by itself".
- **scene:** the scene memory `h`.
- **touch:** no reader is taught. The brain's own touch sense is asked about the planner's own look ahead to either lid.
- **picture:** that one picture alone. From 0 on it must be at chance, or the lids give the answer away.
- **Beside it, the same balls and movements** with the ball of glass (`unseen`: luck) and with no lid drawn (`open`: what the tool finds when nothing is hidden).

**The bars, at 8 moments:** *there* = right in at least 0.65 and at least 0.10 above `unseen`. A brain is **void** if the picture alone says more than 0.60 from 0 on, a glass ball is known above 0.60, the slots do not hold a ball in sight (0.85, at -1 and with no lids), or fewer than 200 balls are left. The answer is what at least 2 of the 3 brains say after the lids; otherwise there is no common answer and each is told.

| The brain's answer | What it means | What is proposed next (each a registration of its own) |
|---|---|---|
| *scene only* | `h` still knows, the slots do not | let the prediction and the touch sense read the scene memory |
| *wiped by looking* | eyes shut it lasts, eyes open it goes, and `h` has not kept it | lessons with something hidden for a few moments (`wm2.occlusion_p`, built, off), and peekaboo: very short hides first, longer ones as it succeeds; if that is not enough, a slot that learns when NOT to follow the picture |
| *not carried* | it goes even with the eyes shut | the same lessons and peekaboo first: nothing has taught it to carry anything |
| *kept, not used* | the slots know, the touch sense does not take it up | more practice with covered balls for the touch sense; no change to WM2 |
| *used* | the touch sense knows too | the fault is in the exam or the planner: look there first |

**Expected, written down before:** *wiped by looking*. SkyBot reaches a ball in sight by imagining 8 moments on, so its slots must last about that long with the eyes shut. If `scene` still knows as well, the answer is *scene only*, the cheapest repair.

**For and against**
- **For:** no study, under an hour of the card, kept brains, and every outcome but *no common answer* picks one repair. It also asks the same brains before the lids and at the end of the life (told, deciding nothing).
- **Against:** it finds the place, not the cause in full, and repairs nothing. A "no" means "not by these readers, taught on this many balls": something kept in a form they cannot read would be missed. A "there" does not prove that the brain could use it. The movements are random, not SkyBot's own. Three brains of one recipe (opened eye, cure).
- **Whatever is repaired stays learned, not declared:** no rule "things go on existing" is built in, and no one tells SkyBot where the ball is. Peekaboo arranges the world, it pays nothing.
- **Not before the birth is settled by it:** until a throwaway brain passes 3.13's exam, my advice is not to leave hidden things to the permanent brain.

#### 3.23.1 Amended after a cold review and a small practice run, before any counted part (2027-01-02)

**What was known by then, said plainly:** a practice run (job 1723) on a brain outside this test (seed 21 of GOV-039 8.40, which never saw a lid), 50 balls: eyes shut it knew the side for all 16 moments, eyes open it faded from 1.00 to 0.54 by 8, and the scene memory faded with it (0.66). So 3.23's expectation was written before that, this amendment after it.

**The review found no leak and no moment out of place, and these faults; all are mended:**

| Fault | What it would have done | Now |
|---|---|---|
| The whole sensor vector was kept (5,170 numbers; WM2 reads 50) | the job killed for memory, and the pool waiting for a dead worker for days | 64 numbers; a dead worker ends the job |
| The answer was read at 8 moments, but the exam is decided sooner: a hand meets a lid after 3 (the middle one; 90 % by 6) | "WM2 lost it", where it still knew when it was asked | **why the exam fails is read at 2; how long it lasts at 8** |
| The touch measure compared balls with each other, the planner compares left and right for ONE ball | a brain that always likes the left called "used" | the share of balls whose own side wins; a liking for one side is told apart |
| The touch sense was blamed without asking whether the look ahead lost the ball, or the lids did | the wrong repair | two readings more: `ahead`, and `touch_shut` (the same touch sense, the same ball, only the lids not looked at) |
| The readers minded in which slot the ball is | a false "not there" (0.82 for 0.96 on made-up slots) | a reader of the touch sense's own make beside them |
| A newborn's slots also keep with the eyes shut (the design starts that way) | "it learned to keep it" | a newborn is asked too, and told beside them |
| Old and practice records could be scored | a mixture as a result | refused |

Also new: with the lids down, all that SkyBot gets is compared between ball and glass ball. The pictures are the same but for the card's rounding.
- **Found by a full-size practice (job 1724), which stopped there:** nine of the 50 body numbers, those worked out from the picture, differ by up to 0.00014 between ball and glass ball (0.00003 between two runs of the very same moments). Too small to matter to WM2, most likely, but not proved.
  So a reader is given the body numbers alone as well (`body`); above 0.60 from 0 on the brain is void, as for `picture`.

**The bars now.** *There* and *void* as in 3.23 (void also when the touch sense fails on a ball in sight, or a glass ball wins). "Partly" = at least 0.05 above `unseen` and above luck, but short of *there*: told, picks nothing. One brain's answer, read at 2 moments, the first line that fits:

| Answer | When | Proposed next |
|---|---|---|
| *aims right* | `touch` is there | the exam or the planner: look there |
| *looking spoils it* | `touch_shut` is there | WM2 must learn not to let the lids wipe the ball out: lessons with something hidden for a few moments, and peekaboo. If the scene memory knows more at 8 (there, and at least 0.10 above the slots): connect it first |
| *the touch sense does not take it up* | `ahead` is there | practice with covered balls for the touch sense |
| *lost in the look ahead* | `slots` is there | lessons that look ahead over hidden things |
| *already lost* | none of these | as *looking spoils it*; a slot that learns when not to follow the picture is next in line |

Two of three brains decide, as before. Tests `tests/devworld/_where_lost_smoke.py`: six made-up brains, each with one of these faults, and each gets its own answer.

#### 3.23.2 The first counted run stopped itself before any brain was asked (job 1727, 2027-01-02)

- **The practice is whole** (job 1726, seed 21, no result of this test): every line runs, memory 2.6 GB. The older brain's own answer was *looking spoils it*; its newborn was void, as a newborn should be.
- **What stopped the counted run:** the check that a ball and a glass ball give SkyBot the same body numbers under a lid. It refused any difference above 0.001, a bar I had taken from one practice.
- **The cause is rounding, not a leak.** Two runs of the very same life (seed 7) also differ by up to 0.0022, once in about 2,200 moments, and in none of the other five pairs. Ball against glass ball gave no moment above 0.001 in 12,249 (seeds 5 to 7, two sets of balls).
- **Mended:** refused when more than 2 in 1,000 moments differ by more than 0.001. A leak would be there nearly always; the test plants one of 0.0022 in every moment and it is caught, and one single jump is not. The reader that gets only the body numbers still voids a brain above 0.60. Nothing else changed; no brain had been asked. Tree `where4_20270102_code`.

#### 3.23.3 Read (job 1746, 2027-01-02): looking spoils it, and the scene memory still knows

**The registered answer: *looking spoils it*, in 3 of 3 brains after the lids, and the scene memory knows more in 3 of 3.** The same answer before the lids and at the end of the life (9 of 9 readings). No brain is void; glass balls, the picture alone and the body numbers alone are at chance. In 54,641 moments under a lid none differed between ball and glass ball by more than the card's rounding.

After the lids, the share of 800 fresh balls put on the right side (chance is 0.50):

| | Seed 5 | Seed 6 | Seed 7 | What it says |
|---|---|---|---|---|
| Touch sense, 1 moment before the lid | 0.97 | 0.93 | 0.98 | it knows a ball in sight |
| **Touch sense, 2 moments after** | **0.51** | **0.49** | **0.50** | gone, as the exam found |
| The same with its eyes shut | 0.97 | 0.92 | 0.98 | the lids' picture does it, not time |
| Slots at 2, then 8, then 16 | 0.97, 0.63, 0.58 | 1.00, 0.62, 0.48 | 0.99, 0.82, 0.77 | the place is still in them at first, then fades |
| Slots with the eyes shut, at 16 | 1.00 | 1.00 | 1.00 | nothing fades by itself |
| **Scene memory at 8, then 16** | **1.00, 1.00** | **1.00, 0.99** | **1.00, 0.95** | it still knows, long after |

**What it means**
- **SkyBot does remember where the ball went. The part that acts cannot get at it.** The planner and the touch sense read only the slots.
- **Two things go wrong one after the other.** At once, a covered ball no longer looks like a ball to the touch sense, though the place can still be read from the slots. Then, within about 8 looks, the slots themselves let it go.
- **The expectation of 3.23** (*wiped by looking*) holds; that the scene memory keeps it this well was not expected, and it is the cheaper repair of the two.
- **It was learned, not built in:** a newborn's scene memory knows nothing of it (0.52 at 2). That a newborn's slots keep it a while (the eyes shut too) is the design, so the slots' part is no merit of learning.
- **The scene memory was there before the lids, and is a little weaker at the end of the life** (at 8: 0.68 / 0.95 / 0.98).
  Seed 5 no longer passes *knows more* there: a repair resting on it must ask whether the scene memory lasts.

**Limits.** Read by a reader taught on 3,200 balls: the place is in there, which does not prove SkyBot can use it. Random movements, two lids, one ball, three brains of one recipe.

**Next, as registered: connect it first.** The prediction and the touch sense get to read the scene memory, default off, tried on copies of these kept brains before any new life. Lessons with hidden things and peekaboo are next in line.

### 3.24 The lawful lamp of the rich play world: too little study, or stuck? (registered 2027-01-02 before any counted part of it runs)

Owner, 2027-01-02: "yes fix both first ... We need to fix the issues at hand including the hidden objects issue and verifying rich play by seeing SkyBot can learn rich environments ... Fix both and queue more runs." So rich play and hidden things stay before the birth.

**Why.** None of the three brains of 3.22 learned the one lamp that can be learned there, nor aimed at it. Curiosity pays for getting better at foreseeing, so it cannot point at a thing that never gets better. **Whether WM2 can learn the lamp at all comes before how SkyBot finds it.**
From the lives' own logs there was little to learn from: the hand was where the lawful lamp is lit in 863, 399 and 279 of 10,200 moments (seeds 5, 6, 7), and under random movements the lawful lamp is lit about four times less often than in the easier room (3.11), where play brains did learn it (3.19: 0.84 to 0.88).

**What is done** (`tools/devworld/rich_study.py`, `study_on.py --newest 5120`): a copy of each brain, as it was 480 lessons before it left that room, studies 20,000 lessons more on the moments it lived there and on nothing else. No new moment comes in, and the brains of 3.22 stay as they are.
Every 2,500 lessons it is asked, on 240 episodes of random movements it never lived: how much of a lit lamp's colour it draws while it looks (`now`), and how much of it 4 moments on with no picture (`ahead`). The noisy lamp is asked beside it. Also its sight of the lamps and of the first table's ball.

**The bars, at the end:** *foresees* = at least 0.5 of the lawful lamp's colour. *Draws* = at least 0.5 `now`. **Void** if the noisy lamp is ever foreseen above 0.3 (then the exam gives it away) or the study is cut short. Two of three brains decide.

| Answer | What it means | What is proposed next |
|---|---|---|
| *too little study* | what it lived was enough, the lessons were not | a longer stay in each new room, or more lessons a moment there; then the whole question again in a life, with curious goals against random ones (3.11) |
| *sees it, does not foresee it* | the eye has it, the prediction does not | more moments at the lamp first (a longer life in that room); then the prediction |
| *does not see it* | rare, small things get hardly any say in the drawing lesson | a lesson in which rare things count; `look_harder` was tried for blind brains and did not help them (3.15), so this needs its own design |
| *knew it already* | the new exam, longer than 3.22's, disagrees with the old one | look at the exam first |

**For and against**
- **For:** kept brains, no new life, about an hour of study a brain, and it tells "cannot" from "had no time", which ask for opposite repairs.
- **Against:** it studies one room only, which no life does, so passing shows that it CAN be learned, not that a life would learn it. It will forget something of the older rooms meanwhile (the ball is asked, and told). It says nothing yet about curiosity. A newborn on the same moments would tell whether age is the trouble; that is asked only if the lamp is not learned.

#### 3.24.1 Read (jobs 1728-1730, 2027-01-02): it does not see the lawful lamp, 3 of 3

| At the end of 20,000 more lessons | Seed 5 | Seed 6 | Seed 7 |
|---|---|---|---|
| Lawful lamp drawn while it looks (bar 0.5): before, then at the end | -0.74, 0.40 | -0.12, 0.48 | -0.81, 0.12 |
| The best of the nine readings | 0.55 (lesson 32,500) | 0.52 (37,500) | 0.12 |
| Lawful lamp foreseen 4 moments on (bar 0.5) | -0.36 | 0.03 | -0.08 |
| Noisy lamp drawn | 0.82 | 0.39 | 0.27 |
| Moments the hand spent at the lawful lamp in the life | 863 | 399 | 279 |

- **The registered answer: *does not see it*, 3 of 3.** No record is void (the noisy lamp is never foreseen), no study collapsed (hardest push 14).
- **It is not a flat "cannot".** All three drew it better than when they left the room, two of them near the bar, and then they stopped or slipped back. Foreseeing it stayed out of reach.
- **Curiosity was not at fault here:** it pays for getting better at foreseeing, and nothing got better.
- **What this does not tell:** whether a brain fails to draw even the moments it studied, or draws those and nothing new. These ask for different repairs, and the table of 3.24 took the first for granted. Hence 3.24.2.

#### 3.24.2 Rare, or too few? (registered 2027-01-02 after 3.24.1 was read and before this is run; post hoc)

**What is done** (`rich_study.py lived`): the same kept snapshots, at lessons 20,000, 30,000 and 40,000, are asked the same two questions on the very moments they studied (204 whole episodes each) beside the fresh ones. Nothing is learned. Also written down: that each lamp is lit where the room says so, and dark where it says so.

| The last snapshot, lawful lamp drawn while it looks | Answer | Proposed next |
|---|---|---|
| below 0.5 on what it studied | *no say*: rare, small things lose out in the drawing lesson | a lesson in which what is told badly counts for more, designed anew |
| at least 0.8 on what it studied, below 0.5 on fresh ones | *too few moments*: it learned them by heart | more different moments at the lamp: a longer stay, or goals that lead there |
| anything else | *between* | both, the cheaper first: a longer stay |

**Amended before any brain was asked (job 1747 stopped at its own test):** which lamp burns is read from the picture, not from the joints. The joints are a split second ahead of the lamps, which gave the wrong word in 8 of 150 moments, all where two sectors meet. Read from the picture it is the room's own word in every moment tested.

Two of three decide. **Against:** the moments it lived were moved through otherwise than the fresh ones (its own goals, not babbling), so part of a gap can be that. No default and no life depends on it; it only picks which repair is designed.

#### 3.24.3 Read (job 1758, 2027-01-02): it can be learned, and mostly was learned by heart

| After 20,000 more lessons, the lawful lamp | Seed 5 | Seed 6 | Seed 7 |
|---|---|---|---|
| Drawn while it looks: moments it studied, then fresh ones | 0.85, 0.40 | 0.76, 0.48 | 0.50, 0.12 |
| **Foreseen 4 moments on: moments it studied, then fresh ones** | **0.74, -0.36** | **0.64, 0.03** | **0.45, -0.08** |
| Noisy lamp foreseen on moments it studied | -0.05 | 0.03 | 0.03 |
| Moments at the lawful lamp it had to learn from | 879 | 401 | 317 |
| The registered answer | *too few moments* | *between* | *between* |

- **The answer as registered: *between*, 2 of 3. So: both repairs, the cheaper one first, a longer stay.** The lamps read from the picture agree with the room in 99.98 % of moments or more.
- **Read beside the bars, deciding nothing:** in every brain what it studied is far ahead of what is new, and it *foresees* the lawful lamp there while the noisy one stays at nothing. So the prediction can hold the rule; what it lacks is enough different moments to find the rule rather than the instances.
  The brain with most moments at the lamp does best on them, the one with fewest does worst (three brains only).
- **Two jobs stopped before this one** (1747: the lamps read from the joints, 3.24.2; 1748: a slip in a name, after the asking and before the writing). No bar was moved.
- **Left open:** SkyBot moved otherwise in its life than in the fresh episodes, which may be part of the gap.

#### 3.24.4 A longer stay (registered 2027-01-02 before any run of it)

**What is done** (`longer_stay.sbatch`): the three brains of 3.22 go on living in the rich play world from the moment they would have left it, three stays more of 10,240 decisions each, with new episodes. Nothing is changed in the brain: the same drive, the same settings, no reward. Only the memory is larger (36,000 moments a stream), so that it holds the whole life. Copies; the lives of 3.22 stay as they are.
After each stay, on the 240 fresh episodes of 3.24.1: the lawful lamp drawn and foreseen, and where its own goals lay, beside goals picked at random from the postures it came with.

| At the end of the fourth stay | Answer | Proposed next |
|---|---|---|
| the lawful lamp foreseen on fresh episodes, at least 0.5 | *learned*: a rich world can be learned, it takes longer | the length of a stay becomes a rule of the crib plan: a brain leaves a room when it stops getting better there, learned from its own progress; then 3.11's question, curious goals against random ones |
| drawn at least 0.5, not foreseen | *sees it, does not foresee it* | the prediction |
| neither | *not learned* | the lesson in which rare things count |

**Void:** the noisy lamp foreseen above 0.3, or the lamp foreseen at 0.5 already before the longer stay. Two of three brains decide. **Told beside it, deciding nothing:** whether its goals lie at the lawful lamp more than random ones, now that there is progress to be made there.

**Expected:** better in all three, *learned* in the brain that spends most time at the lamp, not surely in two.

**For and against**
- **For:** it is the question itself, asked of a life and not of a study: can SkyBot learn a rich world? No new part, no default.
- **Against:** about four hours a brain. The hand, not chance, decides how much it meets the lamp, so a brain that stays away proves little about learning. More lessons come with more moments; that lessons alone are not enough is 3.24.1's finding. What becomes of the older worlds meanwhile is not asked here.

#### 3.24.5 Amended after a cold review, before any longer stay was lived (2027-01-02)

The reviewer lived the whole chain in small on a copy: the same brain does go on (its momentum, its memory, its planner), in new episodes, with the settings of 3.22's fourth world. The scoring was at fault, and the faults were mine:

| Fault | Mended |
|---|---|
| A brain that collapsed on the way would have been called *not learned*, although 3.15's rule voids it | void on a collapse (the rule of the five worlds, `one_brain.fell`), on a lesson or an answer that is no number; refused without the eye, the cure or new lessons |
| *Not learned* could come from too few moments at the lamp, the very thing being asked. At the pace of 3.24.1 (863, 399 and 279 a stay) four stays give about 3,450, 1,600 and 1,100 | **at least 1,800 moments at the lawful lamp in all**, twice those seed 5 learned by heart (3.24.3: 879). Below that, and not learned: *still too few moments*. Next is then what leads it there (its goals), not the lesson |
| Random goals were drawn from postures its own earlier goals had led it to, so a brain that steers would hide itself; and any difference, however small, counted | a second comparison, with the postures it brought into the room; more than two standard errors. Still told, deciding nothing |
| One reading near a bar may wobble | the last four snapshots are told beside it. The bar reads the end, as before |

**Seed 5 first, alone.** It meets the lamp most. If the lamp foreseen ends at 0.25 or more in it, seeds 6 and 7 follow, and two of three decide *learned*. If not, they do not: with a half and a third of its moments they could add nothing to a *no*, and eight hours are saved. A *no* from one brain is then the working answer, not a finding about SkyBot in general.
Tree `stay2_20270102_code`; ids `runs/q_20270102_stay_ids.txt`.

### 3.25 The opened eye is the default (owner, 2027-01-02: "please keep the opened eye on by default")

`world_model.wm2.open_eye: true` in `configs/universal.yaml`, from tree `eye3_20270102_code` on. What it does: 3.17. Without it some newborns are blind for life (seed 22 in both arms of GOV-039 8.40.2).

| For | Against, known when it was turned on |
|---|---|
| 5 of 5 lives end seeing, against 3 of 5 without (3.18.1) | its slots are nearer to copies of one another in 5 of 5 pairs (3.18.2); the scene is shared out in 0 of 5 (3.20.1). Keeping a hidden ball in mind may need separate slots |
| three lives through five worlds had it, with the cure: no collapse, nothing lost (3.22) | alone, without the cure, it did not keep seed 5 from collapsing in the lamp room (GOV-039 8.29.1); with the cure the lamp room has not been asked |
| `basic` passes with it alone (+77.6, 3.18.1) | `basic` with eye AND cure had not been run together: queued as the check of this tree |

- **Old brains are safe.** A brain wakes only with the eye it was saved with (3.18.1); a closed-eye brain now needs `open_eye: false` said out loud, and is refused otherwise.
- **Comparisons:** `posctl.sbatch OPEN=0` and `reach_seen_young.sbatch` without `OPEN=1` say "closed" themselves, so older arms mean what they meant. The bench tools still start without it.
- **It now counts as a default** for [GOV-041](gov-041-consciousness-indicator-baselines.md) rule 1. AE-2 is not marked off by that: the five brains that showed it were born without the cure, so the final design is asked again (GOV-040 section 8, item 8).
- **Tests:** `_composed_defaults_smoke` (every game and body world carries it; "closed" reaches the brain), `_open_eye_smoke`, `_resume_smoke`. `_whole_default_smoke` failed first: it replaced the whole `wm2` block and so asked a brain to wake with the other eye, and was refused, as it should be. The test was mended.

#### 3.25.1 The basic game with eye and cure together: seed 1 FAILS (job 1735, 2027-01-02)

Last tenth -81.7 (1,680 episodes, 32,755 decisions; the script's bar is -50, and a healthy learner ends near +77). First tenth -141.7: it got a little better and stayed on a mediocre way of playing.

- **What it may be.** The shape is the plateau GOV-036 7.1 and GOV-037 5.6 know: 3 of 20 WM2 brains (seeds 4, 10, 17) ended at -100 to -142 with neither the eye nor the cure. Or the two together do harm: each alone passed on this very seed (+77.6 and +77.6). **One seed cannot tell these apart.**
- **Registered before any more is read: four fresh seeds, 2 to 5**, same tree, same budget (jobs 1759, 1760, 1764, 1765; the first had begun some minutes before this was written, nothing of it was looked at).
  A seed passes at +50 in its last tenth.

| Of the four | Reading | What follows |
|---|---|---|
| 3 or 4 pass | the known plateau: about one brain in six | the defaults stand, `eye3_20270102_code` becomes the working default tree |
| 2 or fewer | the pair does harm where a policy learns | the seeds that failed again with the eye closed, and without the cure, before any game is played on this tree; the owner is told |

  A healthy design passes this rule 9 times in 10; one that fails every second time, 3 times in 10.
- **What does not wait for it:** everything in SkyBot's body. There the planner acts, and no policy learns. Until it is read, no game run is started on a tree from `eye3_20270102_code` on.

### 3.26 A life longer than its memory (registered 2027-01-02 before any counted part runs; GOV-040 section 8, item 10)

**Why.** In 3.22 the memory held every moment of the life to its end, so old worlds were studied again in every world that followed. "Nothing was lost" was shown for that case only. The permanent brain will outlive any memory.

**One difference.** The brains of 3.22 (seeds 5, 6, 7) go on from the end of their first world into the same four worlds, with the same seeds. Only the memory is smaller: 3,000 moments a stream, not 30,000 (`one_brain.sbatch MEMORY=3000 FROM=runs/one_brain`). The lives of 3.22 are the other arm.
- **What that means:** a world is 5,120 moments a stream. After three fifths of each stay nothing older than that stay is left, and about 8,000 lessons follow without it.
- **Two settings go with a memory that is full,** and change nothing in one that is not: the blind zone for the newest moments is 256, not 4,096 (with 4,096 a memory of 3,000 would give no lessons at all), and the guard against clips that join newest and oldest moments is on (GOV-025 sections 17 and 18).

**Asked** after every world, in the first table world, as in 3.22. *Able* = at least 0.5 of the ball drawn and the hand at most 0.10 m away. **A brain outlasts its memory** when it is able after EVERY later world, never more than 0.02 m farther than after the first, and does not collapse. **Passes** with at least 2 of 3.
- The other arm passes this rule 3 of 3 on its records, so the rule can be met.
- **Refused by the score:** a memory that still held an older world at the end of a stay.
- After the rails is the hardest question: that world has no ball. The lids world has the same ball, so what is asked after it is partly fresh.

**Expected:** not met. Networks that stop studying old things usually lose them.

| If | Then |
|---|---|
| it passes | the size of the memory is no danger at this scale; asked once more in a longer life (item 13) |
| it fails | a small, even sample of a whole life is kept for good and studied beside the new. A first form exists (`world_model.lifelong_memory`, GOV-025), and the diary holds the moments (GOV-039) |

**Against:** 3,000 moments is a tiny memory; the real one will be far larger and its life far longer. This asks what happens when a world is gone from memory, not how long that takes.

#### 3.26.1 Amended after a cold review, before any life of it was lived (2027-01-02)

| Found | What it would have done | Now |
|---|---|---|
| The harness counted new moments by the memory's position. A memory of 3,000 that takes in 5,120 turns more than once, and 880 of the new moments were told as old ones | **every healthy life refused** by the score after hours of living, and the share of new lessons told as 0.47 for 0.73 | it counts moments added (`ReplayMix`); tested on a real memory that turns more than twice. No other record is touched: no earlier memory turned over within one stretch |
| The practice lived too little to fill its memory | a practice that could only fail, and showed nothing | a practice with a small memory (1,000) lives 2,560 decisions a world |

**Said more exactly than in 3.26:**
- The blind zone is 352 moments, not 256. So the first 704 decisions of each stay have no lesson about the new world.
- The last lesson with something older comes after 2,780 to 2,880 of the 5,120 moments; about 9,000 lessons follow.
- About 0.73 of the lessons are about the present world, against 0.55 to 0.46 in the lives of 3.22. That belongs to a smaller memory and cannot be taken out of it.
- **The play world has the same ball too.** So the cleanest question is the one after the rails; what is asked after the lids and the play world is partly fresh.
- Seed 6 starts at 0.096 m against a bar of 0.10, so chance alone can fail it. Then it rests on seeds 5 and 7.
- A count of `older == 0` at the end of every later stay is now proved by the harness, not typed in.

#### 3.26.2 The first practice stopped itself (job 1736, 2027-01-02); no counted life had begun

It lived 5,120 decisions in its first world where its own check expected 2,560: I had taken moments of one stream for decisions of both. The check was right, the script wrong. Now 2,560 (1,280 a stream, so a memory of 1,000 turns over once in every world) with a quarter of the lessons, or the practice alone would take an hour and a half. Counted lives are not touched.

### 3.27 New worlds, with the brains of today (amends 3.12 before any counted run of it; 2027-01-02)

3.12's question, bars, worlds and three ways of growing up stand. Changed, because its brains are older than today's design:
- **`KIND=five`:** all three ways learn as the brains of 3.22 did (opened eye, cure, half of each lesson new, goals by learning progress). `raised` = those brains after their first world. The brains from elsewhere are raised now, in the rails world.
- **A gate first.** In 3.22 two of three brains did not see the discs of the rails world (0.38, -0.04, 0.17; blind is below 0.25), and a blind brain voids its seed (3.10.5). So three brains are raised there from birth, and the 27 lives are queued only if all three see. Otherwise `elsewhere` needs another world, and that is designed first.

#### 3.27.1 Amended by the same review, before any run

- **The raised brains would have met their own first balls again:** the changed world used the same seed as their first world. Now seed + 11,000 and + 12,000, the same for all three ways.
- **A false jump between the two stretches** is marked, as in 3.22 (`one_brain.py door`).
- `LIMIT=100 RECORD=true`, as the brains of 3.22.
- **Opened eye by default, elsewhere:** `hidden.sbatch` now wakes a brain with the eye it was saved with. `play_life`, `reach_seen`, `reach_imagine`, `film_reach` and `lb1_diary` now give the opened eye when they say nothing: all arms of a new wave match, but they no longer repeat an old closed-eye life. `posctl.sbatch SAFE=0 OPEN=0` is the plain brain of before 2027; `SAFE=0` alone is a pair that was never tested.

#### 3.27.2 The practices read (jobs 1737, 1738, 2027-01-02)

- **`grow` runs to its end.**
- **`raised` was thrown out although it had lived all its moments.** The script took over the harness's own verdict, which asks whether the brain drew better at the end of a stretch than at its start. A brain that knows such a world already has nothing to gain there (0.0036, then 0.0038).
  In the counted lives this would have thrown out experienced brains **for having the experience**. Now a stretch counts when it ran to its end, studied, and stayed in finite numbers.
- **Older runs of 3.12's script:** only practices, none counted.

#### 3.27.3 The gate, read (jobs 1751-1753, 2027-01-02): open, 3 of 3 see

Three brains born in the rails world and raised there for 10,240 decisions see its discs: drawn **0.52 / 0.34 / 0.61** (seeds 5, 6, 7; blind is below 0.25). The brains of 3.22, which came to that world from the table, saw them at 0.38, -0.04 and 0.17.
The 27 lives are queued as registered (jobs 1768 to 1794, tree `eye4_20270102_code`; ids `runs/q_20270102_newworld_ids.txt`), one change after another: ball, table, arm.
**They stop early** if two changes have been scored and neither is helped: the bar of two of three can then no longer be reached.

### 3.28 What would let SkyBot use what it remembers? (registered 2027-01-02 before any run of it)

Owner, 2027-01-02: "yes fix both first ... including the hidden objects issue". 3.23.3 names the first repair: connect the scene memory, which still knows where the ball is when the slots do not.

**Connecting it is probably not enough, and this was seen from the code before anything was run.** A lid lifts in the very moment the hand arrives. So whenever SkyBot feels a hidden ball, the ball is in sight again, and a touch sense taught on those moments can learn all of it from the slots. Nothing in its lessons ever asks for memory.
What the planner asks it about is another thing: what WM2 *imagines* 5 to 8 moments on, in which the ball is still gone. So two things are changed, each alone and both:

| | Taught on the moment of the touch (today) | Taught on what was imagined 5 to 8 moments before, and then felt or not |
|---|---|---|
| **Reads the slots** (today) | `seen_slots` | `ahead_slots` |
| **Reads the slots and the scene memory** | `seen_scene` | `ahead_scene` |

Each with two amounts of life: `own`, every ball still in that brain's memory after the lids world; and `many`, 3,200 balls more, all covered, under random movements that follow nothing. `many` asks whether it can work at all, `own` whether SkyBot's own life was enough.

**It stays learned, not declared.** The only thing it is taught is whether its own hand then felt something. Nobody tells it where the ball is, that it goes on existing, or which lid to lift.

**What is done** (`tools/devworld/use_memory.py`): copies of the three kept brains after the lids world. WM2 stands still (checked to the bit), a fresh touch sense is taught for 4,000 lessons, and it takes 3.13's hidden-ball exam on 240 balls of its own. The brain's own touch sense (`lived`) sits the same exam.

**The bars, those of 3.13:** the right lid in at least 0.65 and at least 0.10 above `never seen`, a lid chosen in at least half; and a ball in sight still found in at least 0.85. An arm works when it passes in 2 of 3 brains. The answer is the first line that fits:

| What works, with `many` | Answer | Proposed next |
|---|---|---|
| `seen_slots` | only more practice | more covered balls in a life; nothing built |
| `ahead_slots` | only the look ahead | that lesson built into the life, default off |
| `seen_scene` | only the memory | the connection built, default off |
| `ahead_scene` alone | both | both built, default off |
| none | not by the touch sense | WM2 must keep the ball in the slots: lessons with something hidden (`wm2.occlusion_p`), then peekaboo |

If the same arm works with `own` as well, a life like 3.22's is enough; if not, the lids world needs more covered balls or a longer stay. What is built is then lived by throwaway brains from birth, beside twins without it: only that decides.

**Expected:** *both*, and `own` not enough (18 to 24 balls uncovered in a life).

**For and against**
- **For:** no new life; under two hours of the card; it separates wiring, teaching and practice, each of which would otherwise cost days of lives to try.
- **Against:** WM2 stands still here, and in a life it keeps changing. `many` is far more than a life gives. One reader an arm. It tests two lids on one table, not hidden things in general. Three brains of one recipe.

#### 3.28.1 Amended after a cold review, before any counted run (2027-01-02)

A practice had run (job 1757: a few balls, 40 lessons an arm, never a result). Then a reviewer who did not know what I expected read the code. Four faults that could have changed the answer, all mine:

| Fault | What it would have done | Mended |
|---|---|---|
| **The touch sense was taught with its own answer.** The scene memory is told the body's numbers, one of which is what the hand feels now. On newborn WM2 and 300 balls, `seen_scene` told a touch 0.978 of the time at the touch itself, and 0.542 about what was imagined, where that number is never given | `seen_scene` could not have passed, whatever the memory holds, and *both* would partly have been decided by the fault | while it is taught, that number is hidden from the scene memory over the whole walk, in every arm. A test holds the first form beside it and sees the answer there |
| **`own` was mostly not about balls.** The memory after the lids also holds the rails, where the same sense tells that two discs stand level: 27 to 48 % of the moments there, 5 to 12 % in the other two worlds | *own life is not enough* might have meant *drowned in discs* | the rails are left out of `own` |
| **Asked only at once.** Just after the lids are down the slots still hold the place (3.23.3: 0.97 to 1.00 two moments later, 0.62 to 0.82 after eight) | `ahead_slots` might have passed and the memory been left unconnected, for a ball hidden only a moment | asked twice, at once and 8 moments later; an arm works only if it passes the same bars **both** times |
| **"None" had one meaning only** | a badly taught touch sense would have sent us to repair WM2 | *not by the touch sense* now needs that `many/ahead_scene` still finds a ball in sight (0.85 right, a lid chosen in half) in 2 of 3 brains. Otherwise: *no answer, taught too badly* |

Also: a lid must be chosen in at least half of the cases in sight as well; `many` is 3,200 *other* balls, not added to `own`; 160 exam balls a case, not 240, for the second asking; two brains at a time.
**Told beside it, deciding nothing:** the `many/ahead_scene` touch sense sits the exam once more with *another ball's* scene memory handed to it. If its memory did the work, it is then at luck.
In the exam itself SkyBot feels its hand as always. Tree `memory2_20270102_code`; practice 1762, counted 1763.

#### 3.28.2 Registered 2027-01-02, with two of three brains of 1763 read: missing from what it imagines, or too few moments that could teach it?

**Why.** In brains 5 and 6 no arm finds a covered ball (the right lid 0.41 to 0.59 at once, chance 0.50), and a ball in sight is found in 0.93 to 0.98 by every touch sense taught on `many`. So 1763's answer will be *not by the touch sense*, whatever brain 7 says, and the registered next step is to change what WM2 studies.
That answer has a hole. Counted on the same records: of the 192,000 imagined moments `many/ahead_scene` was taught on, **only 2,939 (1.5 %) ask which lid** (from a start with the lids down and none met yet, the hand then comes to one of the two places), from 733 of the 3,200 balls. All the others can be told from the hand's place alone. So it is not shown whether the ball is missing from what WM2 imagines, or was there and hardly ever asked for. The two need different repairs, and the first is the dearer one.

**What is done** (`tools/devworld/tell_lids.py`, `use_memory.sbatch TOOL=tell_lids FRESH=3200`): the same copies of the three kept brains, WM2 still, new movements; 3,200 balls to teach and 3,200 others to score on. First, from outside: is the ball's side still in the scene memory, or in the slots, 8 imagined moments on? Then the touch sense of `many/ahead_scene`, taught on the same moments drawn four ways:

| Drawn | What a lesson is made of |
|---|---|
| `plain` | any moment as likely as another (1763's own) |
| `long` | the same, five times as many lessons |
| `surprised` | half from the moments it is most wrong about just then. Its own doing: nobody tells it which those are |
| `telling` | half from the telling moments. The evaluator picks them: only to learn whether it CAN be taught, never to be built |

**Scored** on the other balls' telling moments: how often one with a touch is put above one without (0.50 is luck), beside the same with glass balls. Only a way that reaches 0.65 sits 3.28's exam, with 3.28's bars, at once and 8 moments later, on balls of its own.

**The answer is the first line that fits; it needs 2 of 3 brains:**

| What is found | Answer | Next |
|---|---|---|
| a glass ball is told above 0.60 | void | find the leak |
| the side is read right in less than 0.85 in both the scene memory and the slots, 8 moments on | lost in the look ahead | as 3.28 says: WM2 must carry it (lessons with something hidden) |
| `long` passes the exam | more lessons | more of them, default off |
| `surprised` passes | its own surprises | the touch sense learns most from what surprised it, default off |
| only `telling` passes | too few telling moments | more lids in a life, and a learned way to find such moments |
| one reaches 0.65 and none passes the exam | told, and not used by the planner | the planner |
| none reaches 0.65 | there, and not learned | as 3.28 says |

**Expected:** the side is still there, and `surprised` is enough. **Against:** WM2 stands still; 3,200 balls are far more than a life gives; one touch sense a way; the 0.65 that earns an exam is a screen and proves nothing by itself.

##### Amended after a cold review, before any run of it (2027-01-02)

A reviewer who was not told what I expected found four answers that could have come out for another reason than the one they name, all mine:

| Fault | What it would have done | Mended |
|---|---|---|
| **"There, and not learned" also meant "learned by heart".** `telling` would have gone over some 2,900 moments of 733 balls 175 times each. On made-up data: 1.00 on those balls, 0.63 on others, and 0.97 with four times the balls | the very hole this test is to close: WM2 changed for want of balls | taught on **12,800 new balls**, and the score on the taught balls is told too: 0.90 or more there and no pass on others = *learned by heart* |
| **"Not used by the planner" was the catch-all.** A perfect planner with a rank of 0.65 passes the exam one time in four, with 0.80 nearly always; a lost sight of the open ball, and a pass of `plain` alone, landed there too | the planner blamed for weak knowledge | the planner is blamed only from 0.80 on and with a ball in sight still found; the others have lines of their own |
| **"Lost in the look ahead" went before a passed exam** | a working way thrown away at 0.84 | a passed exam goes before everything but a known glass ball |
| **The side was read at any covered moment, not where the touch sense is scored** | a side lost only as the imagined hand arrives would have looked *there* | read on other balls' telling moments, and the hand's side too |

**The lines as they now stand, the first that fits, 2 of 3 brains:** a glass ball told above 0.60: *void*. The exam passed by `plain`: *more balls*; by `long`: *more lessons*; by `surprised`: *its own surprises*; by `telling` alone: *too rarely asked*.
The ball's side, or the hand's, below 0.85 in both: *lost in the look ahead*. Best rank 0.80 or more: *told, and not used by the planner* (or *taught too badly*, if a ball in sight is lost). `telling` 0.90 or more on its own balls: *learned by heart*. Best rank 0.65 to 0.80: *told too weakly*. Else *there, and not learned*.

**Told beside it:** what `surprised` reaches with 200, 800 and 3,200 balls, of which about a quarter give a telling moment. A life in the lids world has far fewer, so this says how much practice a repair would need.
No ball here was in 1763: other numbers, other movements.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-047](../assurance/ass-047-what-can-change-the-policy.md): What can change SkyBot's policy or rewards: the list before the permanent brain is born
<!-- backlinks:end -->
