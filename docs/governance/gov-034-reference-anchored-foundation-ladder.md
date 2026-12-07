# A reference learner on every rung: verifying the foundation against a known-good PPO

> **Document control:** [GOV-034](../README.md#governance) · Governance / plan · **State:** Adopted 2026-12-06; the reference PPO built and its contracts pass locally; rung R0 (does it reproduce SB3?) registered and queued behind the RES-019 tests; MiniGrid and Crafter installed on `main` 2026-12-06 (section 6) · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-12-06. **Authority:** the owner, 2026-12-06: "add a single-file PPO reference to the plan. Use benchmarks
using a known cheap model for caparison to make sure our learning is one the right track not broken (doesn't
necessarily need to beat model, because thats not the goal of the project right now). Keep on verifying the foundation".

## 1. Why

One run of a known-good learner (Stable-Baselines3 PPO on the forced-visible maze, ASS-043 6.6.1) found what months of
internal tests had not: the maze was fine and SkyBot's learner broke it ([RES-019](../research/res-019-ppo-code-audit-2026-12.md) F-1).
This plan makes that check standing practice. Every rung of the bottom-up ladder
([ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md)) gets a cheap reference run, so a gap between
SkyBot and the reference is treated as a suspected bug until it is explained.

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

They make SkyBot's results comparable with the literature, not only with our own reference. Each rung needs a thin env
adapter (Crafter uses the old 4-value gym step API) and its own registered reading before it runs.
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
