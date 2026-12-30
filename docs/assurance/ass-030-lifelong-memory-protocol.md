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

### Result 2 (2026-11-05, `main`, read 08:30 UTC): the eight arms on the defective body

**What ran.** `port_20261104_forget`, 24 tours (8 arms x 3 seeds), 2026-11-05 04:36 to 08:27 UTC (3 h 51 min against an estimate of 1.5 h). Every job left a result. Order CartPole, CliffWalking, FrozenLake, Acrobot, Taxi, MountainCar. **It ran the snapshot with the stepping-body defect** (ASS-029 Result 3, addendum), so the world model trained one block per episode: 118,784 frames per FrozenLake leg and 49,152 per CartPole leg against 4,096 to 8,192 for the others (29 to 34 x spread in every arm). **These are measurements of that body, and development evidence.**

**The predictions, scored as written** (section 5; the harness's mean retention, reconstruction):

| ID | Rule | Measured | Verdict |
|---|---|---|---|
| F-P1 | `ring` below `ring_full` in >= 2 of 3 seeds | ring 0.766, 1.999, 0.951; ring_full 0.885, 0.927, 0.967: 2 of 3 | met as written |
| F-P2 | `lm_reservoir` above `ring` in 3 of 3 | reservoir 0.932, 0.896, −0.807: 1 of 3 | **not met** |
| F-P3 | `lm_reservoir` above `lm_fifo` in >= 2 of 3 | fifo 0.992, 0.954, −1.222: 1 of 3 | **not met** |
| F-P4 | `lm_all` median >= `lm_reservoir`'s − 0.05 | 1.053 against 0.846 | met |
| F-P5 | spaced between FIFO and reservoir (descriptive) | medians: spaced 0.986, FIFO 0.954, reservoir 0.896 | spaced is highest of the three |
| F-P6 | informative within 0.1 of reservoir (descriptive) | 1.146 against 0.896 | higher, not within |
| F-P7 | archive on the dynamics error (descriptive; expected small or none) | latent 6.78, 1.11, 1.43; reservoir 2.00, 0.93, 1.01 | unreadable (below) |
| F-P8 | memory arms' legs learning >= `ring`'s − 1 | ring 16/18; every memory arm 17 or 18/18 | met |
| F-P9 | memory arms' seconds per leg <= 1.15 x `ring`'s (130.9 s) | 89.9 to 126.2 s | met |

**Why the scored measure cannot decide F-P1 to F-P3.** Every negative or above-1.5 value above comes from one game whose own leg barely improved it, so the ratio divides by almost nothing (the same failure as ASS-029 Result 4, R4-2). The verdicts stand as scored. They are not evidence about the memory.

**Robust re-read** (`tools/portability_report.py` as fixed on 2026-11-05: retention only where a leg improved its game by >= 10 % of its start, never the last game; end / learned per game; medians over games and seeds):

| Arm | Reconstruction retention (games scored) | End / learned | CartPole end / learned | FrozenLake end / learned |
|---|---|---|---|---|
| `ring` | 0.973 (12/15) | 1.64 | 2.80 | 0.99 |
| `ring_full` | 0.976 (15/15) | 1.17 | 2.85 | 1.04 |
| `lm_fifo` | 0.985 (14/15) | 2.89 | 2.89 | 12.65 |
| `lm_reservoir` | 0.990 (15/15) | 1.32 | 2.99 | 1.33 |
| `lm_spaced` | 0.989 (15/15) | 1.40 | 2.63 | 7.38 |
| `lm_informative` | 0.992 (15/15) | 1.38 | 2.71 | 2.62 |
| `lm_latent` | 0.993 (15/15) | 2.10 | 2.37 | 4.82 |
| `lm_all` | 0.991 (15/15) | 1.47 | 2.78 | 2.14 |

- **CartPole ends 2.4 to 3.0 times worse than after its own leg in every arm, including `ring_full` and `lm_all`, which keep every CartPole frame.** In this regime, losing the data is not what makes the brain forget, so keeping it cannot help: the arms cannot be told apart on CartPole.
- The overflowing `ring` is the only arm where 2 of 18 legs did not learn, and the only arm with fewer than 15 games scored; that is the one sign, in the expected direction, of the problem F-P1 names.
- The FrozenLake column swings from 0.99 to 12.65 between arms on one or two seeds each (FIFO's 12.65 is the seed whose mean read −1.222).
- **No arm is better than another on this evidence.** Three seeds on a 30 x training imbalance cannot separate them.

**What follows.**
- The same eight arms run again from the fixed snapshot as `port_20261104_forget_v2`, now queued (ASS-013 section 19, revision 7c), and its report uses the robust measures.
- **Prediction for `_v2`, added 2026-11-05 before it ran (section 5 is not edited):** if the per-episode overtraining drove the uniform CartPole loss, CartPole's end / learned falls below 2.0 in `ring_full` and `lm_all`. If it stays near 2.8 there, the forgetting is interference that keeping the data does not prevent, and the memory's mixing share (25 %) is the next thing to examine, at the owner's instruction.

### Result 3 (2026-11-05, `main`): `forget_v2` measured nothing

`port_20261104_forget_v2` (the fixed body) finished 24 of 24 tours, after an out-of-memory kill restarted it once. **No leg trained the world model**: each leg queued one background block at its 250th loop iteration and ended before the trainer published (cause and record: [ASS-029](ass-029-brain-portability-across-environments.md) Result 5). Every retention figure of this wave therefore compares a model with itself, and none is read. The predictions of section 5 and of Result 2 stay open for the corrected waves.

The fix, its tests and the re-queued waves are in ASS-029 Result 5. `port_20261104_forget_v4` repeats the eight arms with every leg trained (about 7 synchronous blocks a leg). Result 2's `_v2` prediction applies to it unchanged.

### Result 4 (2026-11-07, `main`, revision 7d, read and audited 01:00 UTC): `forget_v4`, the eight arms trained

24 tours, 0 missing, 0 untrained legs (18/18 per arm), frames within 1.14 x, seconds per leg 232.6-243.6 (F-P9 met). Audited read-only by the results-auditor; every number recomputed from the `result.json` files.

| prediction | measured | verdict |
|---|---|---|
| F-P1 `ring` < `ring_full`, 2 of 3 seeds | 1 of 3 | not met |
| F-P2 reservoir > ring, 3 of 3 | 0 of 3 | not met |
| F-P3 reservoir > fifo, 2 of 3 | 3 of 3 | met |
| F-P4 `lm_all` >= reservoir - 0.05 | 1.010 vs 0.989 | met |
| F-P8 memory arms' learning legs >= ring - 1 | 18/18 everywhere | met |
| F-P9 seconds per leg <= 1.15 x ring | 232.6-243.6 against 238.3 | met |
| Result 2's CartPole end / learned < 2.0 in `ring_full` and `lm_all` | 2.62, 3.11, 2.72 and 2.16, 2.14, 2.83 | not met |

- **F-P1 to F-P3 are decided by tiny denominators** (as in Result 2): ring seed 1's 2.964 is FrozenLake 0.0670 -> 0.0625 -> 0.0159. They say nothing about memory.
- **The dynamics measure cannot separate the arms.** After its own leg, CartPole's dynamics term is 0.012-0.067 nats (a latent carrying almost nothing), so end / learned reads 4.8 to 437; CliffWalking's rose during its own leg in 23 of 24 tours, so only 6-8 of 15 games are scored. `lm_latent` runs on a different scale (7-13 nats against 0.2-5), so its low 0.75 is not better retention. **No claim about forgetting the dynamics is possible with this measure;** a non-collapsing one (open-loop prediction error with z-info per leg) is needed first.
- **Reconstruction: one separation, CliffWalking only (development evidence, 3 seeds, post hoc).** Its end / learned is 3.75, 8.35, 22.68 in `ring` (its frames leave the ring) against 0.52, 0.23, 0.29 in `ring_full`, 1.14, 0.93, 0.89 in `lm_reservoir` and 0.89, 1.11, 2.11 in `lm_all` (no overlap; at best p = 0.05 one-sided, no A/A for the measure). CartPole is lost 2.1-3.5 x in every arm, frames kept or not.
- **An unexpected finding: kept frames go with learning the NEW game.** FrozenLake (third, after CliffWalking) reaches 0.009-0.026 in every memory arm and stalls at 0.040-0.072 in `ring` and `ring_full` (18 legs against 6, no overlap). Why mixing in old data would help a new game is open. GOV-024 adds a `memory` arm to the `pk` wave to test it (P-PK-4).
- **Confound found:** the "small" ring holds about 3.9 legs, not two, and the small store 7-12 of 48 chunks (15-25 %), not about 40 %. By the end only CartPole and CliffWalking have left the ring, which fits where the separation shows.

**Scored as written: the memory's parts show no benefit by the F-P measures.** The next measurement that would decide the CliffWalking separation is five seeds of `ring` against `ring_full` and `lm_reservoir`, with a pre-registered per-game reconstruction end / learned and an A/A pair (not queued).

### Result 5 (2026-11-07, `main`, GOV-025 step 1, read 20:40 UTC; development evidence, not yet audited): why a new game is learned slowly

Stage `mem_20261107_replaymix_wave` (five seeds; full reading in [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) section 10).
- **The old replay, not the weights.** After a three-game tour, the held-out game ends 10 to 15 x worse WITH the old games' replay (FrozenLake 0.058 against 0.0037 without; CliffWalking 0.0063 against 0.00056); a toured brain without it learns as well as a fresh one. Claim rule met in every seed.
- **The price is real.** Without the old replay the old games end about 8 x above what they had learned (1.2 with it).
- **Two mechanisms.** CliffWalking: its rows are 18 % of each batch (proportion). FrozenLake: 0.7 %, because its episodes are shorter than the 32-step training window and `ReplayBuffer._scan_valid_starts` refuses any window with an episode end before its last step, so with any long-episode data present its rows are almost never usable (0 and 14 of 224 windows after a tour). With no usable window at all, the sampler falls back to every start, which is how a brain without old replay learns FrozenLake.
- **This likely answers Result 4's open question (a code reading, untested).** The memory's store samples a window at a random offset inside a stored chunk (`LifelongMemory.sample_windows`) with NO episode-end filter, so the memory arms put FrozenLake's frames back into training through the store, across resets, which the ring refuses. That would explain why kept frames "went with" learning FrozenLake in `forget_v4`, and why P-PK-4 (the `memory` arm learns the fourth game better) pointed the other way from the 2 x 2. It also means the store trains through episode ends, which the ring's rule exists to prevent. GOV-025 proposes doing this deliberately and correctly, with the recurrent state reset at the boundary (MEM-1b, owner decision M5).
- **Next:** MEM-1, a guaranteed share for the newest rows, is queued as GOV-025 step 2 (revision 15, ASS-013 section 25), predicted to help CliffWalking and not FrozenLake.

### Result 6 (2026-11-08, `main`, GOV-025 step 2, read and audited): MEM-1, the new-data share

Stages `mem_20261107b_newshare_wave` (10 of 10 jobs) and `_report`. The full reading and audit are in [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) section 14.
- **CliffWalking: MEM-1 works.** A 50 % share over the newest 256 rows cuts the new game's end error from 0.0069 to 0.0028 (5 of 5 seeds beyond the floor, a claim). The 25 % share also claims.
- **The gap is not closed.** The share closes 35 to 48 % of the log gap to a brain with no old replay, against the 50 % predicted. The owner judged this enough for now.
- **The old games pay a little.** Old games end 1.0 to 1.33 x the control's end / learned, within the 1.5 x limit.
- **FrozenLake: no gain, as predicted.** Its windows are unusable, so the share draws only the previous game's newest rows. The falsifier fails as written (FrozenLake's noise; draws taken from the old game's tail), but the window-rule reading stands.
- **Candidate gate open.** A live A/B of MEM-1 is the owner's decision.

### Result 7 (2026-11-08, `main`, GOV-025 step 3, read and audited): MEM-1b, windows across episode ends

Stages `mem_20261108_xep_wave` (10 of 10 jobs) and `_report`. Full reading in [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) section 16.
- **FrozenLake: a large claim.** MEM-1b alone cuts the new game's end error from 0.059 to 0.0076 (5 of 5 seeds; about 6.4 x). With MEM-1's 50 % share it falls to 0.0049 (about 10 x). It closes 61 to 77 % of the gap to a brain with no old replay.
- **No price.** The old games end 0.90 x what they had learned, against the control's 0.94.
- **The gain is real, not a scoring convention:** it holds read without the reset, and the reset alone changes nothing.
- **CliffWalking:** within the falsifier's band, but about 15 % worse with MEM-1b alone (old games' short windows become usable too, which dilutes the new game). It is 2.2 x better with the pair.
- **Candidate gate open.**

### Result 8 (2026-11-09, `main`, GOV-025 section 15, read and audited): MEM-1 live, no claim

Stages `mem_20261108b_live` (20 of 20 runs, rc 0) and `_report`. Full reading in [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) section 21.
- **No claim for either arm** on the held-out maps' fresh error: MEM-1 2 of 5 seeds beyond the floor (mean -0.016 log), MEM-1 + MEM-1b 2 of 5 (+0.009). The A/A twin scores the same 2 of 5: the favourable seeds are the control's own spread.
- **The instrument worked:** MEM-1 drew its full share and MEM-1b crossed episode ends in every seed; cost 1 to 2 % acting time.
- **Resolution:** effects above about 15 % are unlikely; the gym harness's CliffWalking gain does not carry to live Doom at this measure.
- **Open:** whether the write-seam margin hides it (P-ML-4's reason, untested; the seam A/B bears on it). The pair ran one segment fewer in 4 seeds (stop timing), and one replay copy ran beside a live seed (a deviation, no verdict affected).

### Result 9 (2026-11-10, `main`, GOV-028 transfer A/B, read and audited 2026-11-11): MEM-1 + MEM-1b from a simple world to Doom, no claim

Read from `stages/xfer_20261109_report/report.json` on `main` (ended 2026-11-10 18:22 UTC); audited 2026-11-11 against GOV-028 section 2 as written.

- **P-XF-1 (primary, early readings 1 to 4): NOT met.** Log ratio control / MEM per seed -0.054, +0.111, -0.222, -0.027, -0.152 (positive = MEM better); mean -0.069; 1 of 5 beyond the floor 0.090.
- **P-XF-2 (late readings 6 to 8): NOT met.** -0.174, +0.050, -0.099, -0.182, -0.033; mean -0.088; 0 of 5 beyond 0.073.
- **The A/A twin scored as an arm reads the same:** early +0.091, +0.125, -0.245, -0.148, -0.043 (mean -0.044); late -0.161, +0.079, -0.260, -0.147, -0.060 (mean -0.110). MEM is inside the spread of an identical arm: **no effect detected, in either direction**. It is NOT evidence that MEM hurts.
- **Instruments held:** P-XF-3 (MEM-1 drew all it asked; MEM-1b's windows crossed episode ends, about 30 % of them), P-XF-4 (the replay fix in 4 of 5 seeds of each arm), P-XF-5 (the brain moved whole), P-XF-6 (cost 1.04 to 1.06 x), P-XF-7 (the simple world was learned). P-XF-8, my expectation that the early readings would claim, was wrong.
- **Sensitivity:** the A/A SD of the log ratio is 0.157 (early) and 0.127 (late); at 5 seeds the claim rule's 80 % MDE is about 2.7 A/A SD, so only effects above about 50 % (early) and 40 % (late) could have shown. Every run had 8 or 9 readings.
- **Confounded (owner D-1, 2026-11-11):** ASS-033 A-01 and A-02 both favour the MEM arm, so the true difference is at most what was read; the "no claim" stands. Re-run only if the offline bench (GOV-029 OB) says the confound matters.
- **Why, as a hypothesis (not tested):** (1) the source scenarios are the same engine and look like Doom, so old replay is not wrong data for Doom, unlike the gym games (Results 5 and 6); (2) every arm's error falls to its floor within the first readings, so there is little slow adaptation to speed up; (3) Doom lives are long next to a 32-step window, so MEM-1b has less to add than on FrozenLake; (4) one `fresh=` reading is one window per stream, so the test is coarse.

### Result 10 (2026-11-11, `main`, GOV-028 replay A/B `seam_20261109_ab`, read 2026-11-11): the replay fix, no claim; confounded

Read from `stages/seam_20261109_report/report.md` (ended 16:35 UTC). Late target error median: control 0.00803, A/A twin 0.00823, fix (margin 256 + tail guard) 0.00707 (about 12 % lower), tail guard alone 0.00793.

- **P-SF-1 NOT met:** 3 of 5 seeds beyond the floor, 4 needed. **P-TG-1 NOT met:** 2 of 5. **P-SF-5** (my expectation that P-SF-1 claims) wrong.
- **Instruments, cost, safety met:** P-SF-2, P-SF-3 (1.00 to 1.02 x), P-SF-4, P-TG-2, P-TG-3.
- **Confounded (owner D-1):** ASS-033 A-02 applies in the fix's favour (the smaller margin brings the trained windows nearer the one `fresh=` scores), so the 12 % is an upper bound. No promotion; a re-run only if the offline bench says the confound matters. The continuous run that would have consumed this result is paused (ASS-013 section 36).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-033](ass-033-audit-of-recent-work-2026-11-09.md): Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals
- [ASS-034](ass-034-affective-learning-evaluation-protocol.md): Evaluation protocol for affective memory and learning
- [ASS-035](ass-035-lifelong-fixes-protocol.md): Protocol and predictions for the lifelong-learning fixes
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ASS-040](ass-040-learned-replay-mix-screen.md): Learned replay mix (IMP-50, smallest version): build, pre-flight and screen
- [GOV-028](../governance/gov-028-simple-to-doom-transfer-and-replay-fix.md): Simple world to Doom: MEM-1 transfer A/B, the replay fix, and MEM-1 on in the continuous run
- [GOV-029](../governance/gov-029-implementation-plan-from-ass-033.md): Implementation plan from the ASS-033 audit
- [GOV-033](../governance/gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
- [GOV-039](../governance/gov-039-looking-back-plan.md): Looking back: how SkyBot learns causes that are further away than its lesson
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
