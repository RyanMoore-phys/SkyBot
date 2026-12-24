# A reference learner on every rung: verifying the foundation against a known-good PPO

> **Document control:** [GOV-034](../README.md#governance) · Governance / plan · **State:** Adopted 2026-12-06; the reference PPO built and its contracts pass locally; rung R0 VALIDATED 2026-12-06 (section 8); MiniGrid and Crafter installed on `main` 2026-12-06 (section 6) · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-12-06. **Authority:** the owner, 2026-12-06: "add a single-file PPO reference to the plan. Use benchmarks
using a known cheap model for caparison to make sure our learning is one the right track not broken (doesn't
necessarily need to beat model, because thats not the goal of the project right now). Keep on verifying the foundation".

## 1. Why

One run of a known-good learner (Stable-Baselines3 PPO on the forced-visible maze, ASS-043 6.6.1) found what months of
internal tests had not: the maze was fine and SkyBot's learner broke it ([RES-019](../research/res-019-ppo-code-audit-2026-12.md) F-1).
This plan makes that check standing practice. Every rung of the bottom-up ladder
([ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md)) gets a cheap reference run, so a gap between
SkyBot and the reference is treated as a suspected bug until it is explained.

**Benchmark brains are separate (ADR-015 item 6).** Every benchmark run here (the maze, ViZDoom, MiniGrid, Crafter) trains
a fresh, throwaway brain to verify the LEARNER. MiniGrid's and Crafter's views show the agent from outside. SkyBot's
developmental brain sees first person only until it passes the mirror and mark tests (GOV-035 D4b), and never sees
these benchmarks before then.

**The reference is a comparison, not a target.** SkyBot need not beat it; the project's goal is a learner that keeps
learning, not a high score. What the reference answers is: **is SkyBot learning, and holding what it learns, where a
plain correct learner does?**

## 2. The reference learners

- **R-PPO, `tools/reftest/ppo_ref.py` (new).** A single-file PPO in CleanRL's layout, every line of the learner readable
  in one file, with SB3's reference recipe (ASS-037 section 3):
  - NatureCNN, orthogonal init, 4 stacked frames, 8 environments, 128-step rollouts;
  - 4 epochs of 4 minibatches, Adam lr 2.5e-4 eps 1e-5, clip 0.1, entropy 0.01, value 0.5;
  - gamma 0.99, GAE 0.95, gradient norm 0.5, per-minibatch advantage normalisation, rewards scaled by the return's
    running SD;
  - a time-out bootstrapped with V(s), unlike SkyBot (RES-019 F-7); no logit cap, no KL stop.

  Contracts `tests/audits/_ppo_ref_smoke.py`:
  - GAE against a hand-worked example (falsifier: ignoring episode ends);
  - learning rate 0 leaves the weights bit-identical with KL 0;
  - it learns a colour-to-action task (+0.98 against -0.03 with learning off).

  All pass locally.
- **SB3** (`sb3_reference.py`, `sb3_maze.py`): already run on `basic`, `defend_the_center`, `health_gathering` and the
  maze. Used to VALIDATE R-PPO (rung R0), then as a second opinion where it already has runs.
- **Later, not built: an in-loop reference update** (`policy.trainer: reference`, RES-019 section 5 item 2). It takes
  SkyBot's own rollouts and replaces only the update. Only if a rung shows a gap that R-PPO beside the loop cannot localise.

## 3. The rungs

Cheap benchmarks that are installed now; each uses the same env code for SkyBot and the reference.

| Rung | Task | What it checks | Reference | Status |
|---|---|---|---|---|
| R0 | R-PPO on the maze and `basic` against SB3 | the reference itself is correct | SB3 | registered, queued |
| R1 | forced-visible maze | learns AND holds a one-step visual choice | R-PPO, SB3 (3 of 3) | RES-019 T-1 to T-6 running |
| R2 | ViZDoom `basic` | learns a simple pixel task | R-PPO, SB3 (+80 at 300k) | SkyBot `hybrid` +72 to +78 (ASS-037 3.6) |
| R3 | `defend_the_center`, `health_gathering` | longer credit, survival | SB3 (1M) | to run on the fixed learner |
| R4 | hidden-cue maze | memory (a reference with 4 frames cannot hold a 5-step cue) | R-PPO as the floor | after R1 holds |
| R5 | a sequence: `basic` -> `defend_the_center` -> `basic` | retention and plasticity (the project's goal) | R-PPO trained the same way | after R2-R3 |

**Cheap standard benchmarks, installed 2026-12-06 (owner: "yes install MiniGrid and Crafter"; section 6):**
- MiniGrid (DoorKey, Memory): cheap, pixel-capable, published baselines. Planned as R2b (DoorKey-5x5) and R4b (MemoryS7).
- Crafter: an open-ended survival benchmark with a published PPO baseline. Planned as R6.

They make SkyBot's results comparable with the literature, not only with our own reference.

**Adapters, built 2026-12-06** (owner: "Meanwhile build the MiniGrid and Crafter adapters"): `tools/reftest/bench_envs.py`
registers three gymnasium pixel envs, used unchanged by SkyBot (game YAML `gym_id: "bench_envs:<id>"`, `death: info`)
and by R-PPO (`--env gym:<id>`):
- `Bench-MiniGrid-DoorKey-5x5-v0` and `Bench-MiniGrid-MemoryS7-v0`: the standard first-person view, 56 x 56, 7 actions.
  The full-grid render would show the Memory cue at every step.
- `Bench-Crafter-v0`: 64 x 64, 17 actions. Crafter's single `done` is split as SkyBot labels deaths: death (discount
  0) terminates with `died` True; the length limit truncates. The achievements unlocked arrive at the episode's end.

Contracts `tests/audits/_bench_envs_smoke.py` A-E pass on `main`:
- shapes and render;
- MiniGrid success, Crafter death, both time limits;
- seeding;
- R-PPO's `gym:` branch.

Each rung still gets its own registered reading before it runs.
`configs/minigrid_doorkey.yaml` and `configs/crafter.yaml` already exist.

## 4. Reading rules

**R0, registered before any run** (`tools/reftest/ppo_ref_check.py`, contracts `tests/audits/_ppo_ref_check_smoke.py`).
R-PPO is VALIDATED if both hold:
- **maze:** the last tenth is above +0.5 in at least 2 of 3 seeds (32,768 junction decisions; SB3 met it 3 of 3);
- **basic:** the mean of episodes ending in decisions 90,000-100,000 is above +50 in at least 2 of 3 seeds. SB3 was
  +66 / +68 already at 30,000-60,000; `basic`'s best is about +95.

Descriptive: the maze learning point (SB3: trials 6,144-7,168) and SB3's mean in the same window. A local pre-flight
(not evidence) learned the maze by about trial 6,500 and held it at 1.00.

**Every later rung: SkyBot is ON TRACK when, at the same decision budget and in at least 2 of 3 seeds:**
1. **it learns:** its last tenth reaches at least half of the reference's first-to-last gain;
2. **it holds:** once learned, no later 512-episode block falls back below the halfway mark (the break M-1 showed);
3. **it is not slower by more than 4 times** to reach the halfway mark. This is reported, not required, while sample
   efficiency is not the goal.

A rung where SkyBot fails (1) or (2) but the reference passes is a **suspected defect**: investigate the learner (as
RES-019) before any feature work on that rung. A rung where both fail is a task or harness problem.

## 5. Order and cost

1. **RES-019 T-2 to T-6 first** (the owner's priority; jobs 537-542).
2. **R0:** 6 CPU runs (maze about 4 min, `basic` 100k about 12 min each), queued behind T-6, about 40 minutes.
3. **The RES-019 fix:** R1 with whichever arm holds, then R2 (regression) with the same arm beside R-PPO.
4. **R3 to R5** in order, each only after the rung below is on track (ADR-010).

## 6. Install record (2026-12-06; owner: "yes install MiniGrid and Crafter")

**Where.**
- Installed with `pip --no-deps --no-index --target` into a separate folder, NOT into any environment: on `main` at
  `/workspace/experiments/reftest_20261123/pylib_bench`, mirrored to `/srv/openmc/skybot/reftest_20261123/pylib_bench`.
- A job uses them only when it puts that folder on `PYTHONPATH` (the way SB3's `pylib` is used). The environment every
  running job uses (`venv_mc`, Python 3.10) is unchanged: gymnasium 1.3.0, numpy 2.2.6, checked after the install.

**What.**
- Four packages, downloaded from PyPI by `pip download` into `wheels_bench_20261206/` beside the folder. SHA-256 of
  each file:
  - `minigrid-3.1.0-py3-none-any.whl` `e8365f99d9369dd854bee08cef6352841b66ca16e2bf0eaa6218f02bcfb1c457`;
  - `crafter-1.8.3.tar.gz` `efd72a7e0b8945cfd00eca6c8caf99f746be5f69072853a2f173fa1f85b4088d`. A source package: its `setup.py` was read before the build (a plain
    setuptools declaration);
  - `opensimplex-0.4.5.1-py3-none-any.whl` `876514ffafd647d3149d662701e42f687560f01fbdd18a731ea8a35b476d3109`;
  - `ruamel_yaml-0.19.1-py3-none-any.whl` `27592957fedf6e0b62f281e96effd28043345e0e66001f97683aa9a40c667c93`.
- The newest MiniGrid (3.2-3.3) needs Python 3.11, so pip chose 3.1.0.
- The dependencies pip also fetched were NOT installed: gymnasium 1.4.0, numpy, pillow, pygame-ce, imageio,
  cloudpickle and others. The environment already holds compatible versions.

**Check on `main`, from pixels:**
- `MiniGrid-DoorKey-5x5-v0`: 40 x 40 x 3 frames, 7 actions;
- `MiniGrid-MemoryS7-v0`: 56 x 56 x 3, 7 actions;
- `crafter.Env(size=(64, 64))`: 64 x 64 x 3, 17 actions, 22 achievements.

All step and reset under random play.

## 7. A developmental track: worlds built around how infants learn (2026-12-06; now the project's DEFINED PATH: [ADR-015](../decisions/adr-015-human-artificial-intelligence-developmental-path.md), stages and build plan in [GOV-035](gov-035-developmental-curriculum.md), which supersedes this section's ordering)

**The owner's question** (2026-12-06): "Is it possiblility to build out some new environments that are tailored to how
humans initially learn? Such as teaching a AI to walk in a 3d world that completely follows all known physics. Or perhaps
learning to understand to push, pull, etc in a fully realistic, low resolution world ... It is fine if worlds like this
exist so as long as they greatly match the goal of this project and my high standards for the best possible human-like
learning."

**Fit.** These worlds fit SkyBot's principles better than games do:
- Infants learn with no score, from vision, touch, proprioception and balance, driven by curiosity: "learned, not
  declared", own-body senses only.
- What they learn first (object permanence, solidity, support, containment, contact causality, then reaching,
  crawling, walking) is exactly what a world model should come to predict.

**Limits to state plainly:**
- No simulator follows "all known physics". The usable ones (MuJoCo, PyBullet, ThreeDWorld) model rigid bodies,
  contact, friction and gravity: the physics infants learn first, approximated well enough for locomotion and
  manipulation research.
- Walking from pixels needs continuous joint control and millions of steps. SkyBot's action space is discrete
  controller slots, and its continuous PPO path is untested on the working learner.

**What exists to build on** (all to be checked before use; installing any is the owner's call):
- **MuJoCo** (open source, pip), the standard physics engine for bodies and contact.
- **MIMo** (a multimodal infant model on MuJoCo, published 2023): an infant-sized body with vision, touch over the skin,
  proprioception and a vestibular sense. Tasks include self-touch, reaching and standing.
- **ThreeDWorld** and its **Physion** benchmark: intuitive-physics prediction of support, collision, rolling and
  containment, measured the way infant studies are.
- **MiniWorld**: cheap low-resolution 3D rooms.

**Proposed rungs.** Each comes only after the rung below is on track; the first reuses the world model and needs no
working policy:
- **D0, violation-of-expectation probes (the world model alone).** Show the RSSM short clips from a low-resolution
  MuJoCo playroom: a ball rolls behind a screen and reappears, or does not; a block rests on a table or floats. Measure
  its surprise (prediction error) on impossible against possible events, as infant studies do (looking time). Cheap,
  offline, and a direct test of "learned, not declared" physics knowledge. A world model trained on the playroom should
  be more surprised by the impossible events than an untrained one; a random-frame model gives the floor.
- **D1, a playroom with a simple hand (discrete pushes, pulls, grasps)** at 64 x 64, a few objects of realistic mass and
  friction, no reward, intrinsic drives only. Measured by D0's probes before and after play, and by what the hand learns
  to do (contingency: moving the hand moves what it touches).
- **D2, an infant body (MIMo-style): reaching and self-touch.** Continuous control, proprioception and touch.
- **D3, posture and locomotion (sitting, crawling, walking).** The most expensive; only after D2.

**Reference on every rung (section 1).**
- D1 to D3 get a curiosity-driven reference learner beside SkyBot, for example PPO with a standard intrinsic reward
  such as RND.
- D0 gets an untrained and a frame-predicting baseline.

**Order.** After R1-R3 are on track. D0 could run earlier, because it tests the world model, which already trains, not
the policy. It is the owner's call to start it, and to approve installing MuJoCo.

## 8. R0 result: the reference is validated (2026-12-06; jobs 545-547, `runs/ppo_ref_dispatch/r0.json`)

Pre-flight passed on `main`; six CPU runs on `main`: maze about 150 s, `basic` 100k about 480 s each.

**Registered reading: VALIDATED** (maze 3 of 3, `basic` 3 of 3).

| Task | R-PPO, seeds 1-3 | SB3, seeds 1-3 (retained runs) |
|---|---|---|
| maze, last tenth | +1.00, +1.00, +1.00 | +1.00, +1.00, +1.00 |
| maze, first 512-trial block above +0.9 | trial 6,144 / 8,192 / 6,144 | 7,168 / 6,144 / 6,656 |
| maze, later blocks below +0.5 | 0 / 0 / 0 | 0 / 0 / 0 |
| `basic`, mean return 90k-100k | +76.1, +80.1, +80.2 | +80.1, +79.9, +80.3 |

R-PPO reproduces SB3 on both tasks: the same learning point and no breaks on the maze, and the same level on `basic`.
The largest minibatch KL in any update was 0.02 to 0.10. It is now the comparison on every rung (section 4).

### 8.1 Validated again after the time-out fix (2026-12-24; owner: "Rerun the standard learner's basic game")

Maze +1.00 in 3 of 3, `basic` +80.3 / +80.2 / +80.0 at 90k-100k (job 1043). These replace the numbers above for `basic`; the maze runs are identical to them. Details: ASS-013 51.5.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-016](../decisions/adr-016-no-llm-written-weights-in-skybot.md): No weights written by a language model in a SkyBot brain
- [GOV-036](gov-036-working-memory-plan.md): Working memory: a policy LSTM trained by reward, from reference to default
<!-- backlinks:end -->
