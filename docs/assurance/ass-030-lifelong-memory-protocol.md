# Lifelong memory: test protocol and predictions

> **Document control:** [ASS-030](../README.md#assurance-and-evidence) · Assurance / pre-registered protocol · **State:** Pre-registered 2026-11-04 before any `main` run; local contract results in section 3; `main` stages `port_20261104_*` queued · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-04. **What is tested:** the lifelong memory of [GOV-022](../governance/gov-022-lifelong-memory-plan.md) (`world_model.lifelong_memory`, default off), and whether it reduces the forgetting measured in [ASS-029](ass-029-brain-portability-across-environments.md). **Why:** [RES-016](../research/res-016-forgetting-and-lifelong-memory.md). Results are appended at the end, never edited into this protocol.

## 1. Two kinds of test

1. **Contracts** (section 3) show that each part does what it says: deterministic, local, fast. A contract that passes proves the mechanism, not that it helps learning.
2. **The forgetting arms on `main`** (sections 4 and 5) ask whether the memory helps the world model keep earlier games. These runs are development evidence ([ASS-007](ass-007-adaptability-evaluation-protocol.md) section 14.1), three seeds an arm. They license a five-seed run or close the question. **They make no behaviour claim.**

## 2. The measure

The harness is `tools/brain_portability.py tour --matrix`: six games played in turn (CartPole, CliffWalking, FrozenLake, Acrobot, Taxi, MountainCar, with bright and dark pictures alternating), each for one leg of 512 decisions, from pixels, through the real trainer.

After every leg the world model is scored on fixed held-out sequences of every game. Two errors are taken:
- **reconstruction**, the decoder's loss;
- **dynamics**, the unclamped KL(posterior || prior) per step.

The latent archive trains the dynamics only, so only the second can show its effect.

For each game:
- **retention = (start − end) / (start − learned)**, where:
  - start is the error before its own leg;
  - learned is the error right after that leg;
  - end is the error after the whole tour.
- So 1 means nothing was forgotten, and 0 means the game is back where it started.
- The **mean retention** of a tour averages the games whose own leg improved them, except the last game.

**The ring is made small enough to overflow** (`PORT_RING` 1,000 rows per stream, about two legs), as `main`'s ring overflows within the hour. The store's budget (0.4 MB) holds about 40 % of a tour's chunks, so the retention policy decides what stays.

## 3. Local contract results (2026-11-04, development machine, CPU; recorded in ASS-013 section 9)

**`tests/world_model/_lifelong_memory_smoke.py`: 26 contracts, ALL PASS, 23 s.**

| Contract | Part | Result |
|---|---|---|
| A | 1 | Random frames and every column round-trip bit-exact. 64 real CartPole frames compress 95 x, CliffWalking 52 x, both lossless. |
| B | 1 | A reopened store has the same chunks, clock and scores. With no index, a half-written file and a deleted file, it rebuilds from the 5 remaining headers, removes the half-written file, and never reuses an id. |
| C | 1 | 80 chunks into 0.2 MB: 73 kept, 197,957 bytes. |
| D | 3, 2 | FIFO (the control) keeps nothing old: oldest birth 365 of 400. Reservoir: 0.50 of residents from the first half of the life, oldest birth 2. Spaced: keeps the first half (oldest birth 7) and holds 0.44 of residents in the newest 10 %, against 0.14 for reservoir. |
| E | 4 | Half of all offers are copies: copies make up 0.58 of residents without informative retention and 0.03 with it. Unlearnable noise: 0.25 of residents, from half the offers. The guard: with equal content, the first-half share is 0.36 with and 0.36 without. Among copies, the unique chunks' first-half share is 0.60, a residual skew inside the pre-set tolerance. |
| F | 2 | A restart ends a chunk and the short remainder is dropped. 2 of 8 batch rows are replaced by store windows, bit-exact. The ring's 6 rows and their weights are untouched, and the store's rows have weight 1. Nothing is mixed below `min_chunks`. |
| G | guard | A writer taking 0.5 s per chunk: 4 of 6 chunks are dropped and counted, and the acting thread spent 0.00 s waiting. |
| H | guard | A "low" disk refuses and counts; writing resumes once space returns. |
| I | 5 | On a real tiny world model with FiLM on, as live: evicted chunks wait for encoding, and their codes (uint8, 40 x 4) equal the model's own posterior argmax. The teacher-forced recursion reproduces `observe_sequence`'s hidden state exactly. 40 rehearsal steps lower the dynamics loss from 6.04 to 4.47 and move no encoder or decoder weight. An entry from before a total code drift weighs 0 and is retired. A growth retires every older entry. |
| J | default off | A buffer with no memory has no tap. `attach_lifelong` feeds every add, and attaching `None` detaches it. |

**`tests/world_model/_lifelong_memory_loop_smoke.py`** (the real trainer, CartPole then FrozenLake): see the Results.

**Existing suites touched by the change, all pass:** `_config_keys_smoke`, `_replay_sampling_smoke`, `_replay_save_memory_smoke`, `_growth_smoke`, `_campaign_smoke`, `_brain_portability_smoke`.

## 4. Arms on `main` (`port_20261104_forget`; three seeds each)

| Arm | Ring | Memory |
|---|---|---|
| `ring` | 1,000 rows per stream (overflows) | off |
| `ring_full` | 20,000 rows per stream (never fills: the VM's condition) | off |
| `lm_fifo` | 1,000 | store 0.4 MB, FIFO (the control) |
| `lm_reservoir` | 1,000 | store 0.4 MB, reservoir |
| `lm_spaced` | 1,000 | store 0.4 MB, spaced (unit 4) |
| `lm_informative` | 1,000 | store 0.4 MB, reservoir + informative |
| `lm_latent` | 1,000 | store 0.4 MB, reservoir + latent archive |
| `lm_all` | 1,000 | store 1 GB (holds everything), reservoir |

Every memory arm draws 25 % of each world-model batch from the store. The `port_20261104_replicate` stage repeats ASS-029 on `main` alongside, with more seeds, the matrix and the corrected G-1 check.

## 5. Predictions (pre-registered 2026-11-04, before any `main` run)

| ID | Prediction | Pass rule |
|---|---|---|
| F-P1 | The problem: an overflowing ring forgets more than a full one. | `ring` mean retention (reconstruction) below `ring_full` in at least 2 of 3 seeds. |
| F-P2 | The store fixes it. | `lm_reservoir` mean retention above `ring` in 3 of 3 seeds. |
| F-P3 | What is kept matters. | `lm_reservoir` above `lm_fifo` in at least 2 of 3 seeds. |
| F-P4 | A bigger store is at least as good. | `lm_all` median retention at least `lm_reservoir`'s − 0.05. |
| F-P5 | Spaced lies between FIFO and reservoir. | Descriptive. |
| F-P6 | Informative retention does not cost retention. | Descriptive: median within 0.1 of `lm_reservoir`'s. |
| F-P7 | The archive, on the dynamics error. | Descriptive. **Expected small or none**: the loop suite showed codes drifting fast in a young model (12.5 % agreement within one leg), so most entries are retired. |
| F-P8 | New games stay learnable. | Legs learning in every memory arm at least `ring`'s count − 1 (of 18). |
| F-P9 | Cost. | Median seconds per leg in every memory arm at most 1.15 x `ring`'s. |

**Reading rules.**
- Three seeds are development evidence.
- A pass on F-P2 licenses a five-seed run of the same arms on `main`, and later a live A/B on Doom with the memory on. It changes no default.
- A failure is recorded with its cause before anything is changed.
- **Gym only.** These games have no sound, no body sense and short horizons, so a result here does not carry to Doom without its own run.

## 6. Related records

[GOV-022](../governance/gov-022-lifelong-memory-plan.md), [RES-016](../research/res-016-forgetting-and-lifelong-memory.md), [ASS-029](ass-029-brain-portability-across-environments.md), [ASS-013](ass-013-unattended-test-campaign.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md).

## Results

Results are appended below; the predictions above are not edited.

### Result 1 (2026-11-04, development machine, CPU): the memory in the real trainer

**`tests/world_model/_lifelong_memory_loop_smoke.py`: ALL PASS, 7 contracts.** It took 43 minutes on a machine running seven other trainers. The run, a CartPole leg then a relaunch into FrozenLake, with reservoir, informative retention, the latent archive and a budget small enough to evict:

| Contract | Result |
|---|---|
| A | The composed universal config builds no memory, attaches no tap and writes no memory directory. |
| B | Every transition the ring received reached the memory (386 rows). |
| B | 9 chunks were written at 857 bytes per frame against 12,288 raw (14 x), and 56 world-model batch rows were drawn from the store in 28 batches. |
| B | 3 chunks were evicted and consolidated into codes, with 4 rehearsal steps on them. |
| B | The brain stayed finite, and the per-block report line was logged. |
| C | After the relaunch into FrozenLake, the memory reopened with all 6 of CartPole's resident chunks and its reservoir clock intact. |
| C | While FrozenLake was played, 6 CartPole chunks were drawn into world-model batches (10 drawn in all). |

- **The first run of this suite failed on test sizing.** The 1.2 MB budget never filled, so nothing was evicted. It was rerun at 0.2 MB (GOV-022 section 4).
- **What that first run showed.** Probe-code agreement between the first and last snapshot of one leg was 0.125: a young model's codes drift fast (F-P7).
- **The pre-flight on `main` passes** (ASS-013 section 19). The suite runs again there, in `port_20261104_tests`, and passed: `done (rc=0)`.
- **The run above was on the defective body** (ASS-029 Result 3, addendum): the trainer was stepping `_run_episode_parallel`.
- **Rerun on the fixed code, which steps `_collect_segment`: ALL PASS, 7 contracts, in 78 s.**
  - 384 rows reached the memory, and 9 chunks were written at 864 B per frame.
  - 16 batch rows came from the store: fewer, since the world model now trains on its cadence only.
  - 3 chunks were evicted, consolidated and rehearsed.
  - After the relaunch, all 6 CartPole chunks were resident, and 5 were drawn while FrozenLake was played.
  - The memory works in both bodies, because its tap is in `ReplayBuffer.add`.
- **Which `main` waves measure the intended agent.** `port_20261104_forget` runs on the defective body. The waves that do are `port_20261104_*_v2` (staged, not activated).
