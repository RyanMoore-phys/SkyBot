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
