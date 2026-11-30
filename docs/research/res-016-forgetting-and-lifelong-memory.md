# Forgetting, the FrozenLake leg, G-1 and the lifelong memory: investigation

> **Document control:** [RES-016](../README.md#research) · Research / investigation and options · **State:** Investigated 2026-11-04 with local diagnostics (development evidence, not program evidence); the five memory options are built behind default-off switches ([GOV-022](../governance/gov-022-lifelong-memory-plan.md)); the other options in section 5 are proposed only · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-04. **Owner instructions:**
- "Investigate all of the findings even on the right games, focus mainly on the failed ones though. Is okay that the brain forgets, but as long as we mitigate this as much as possible, that would be best. Please investigate potential solutiosn to this problem ... Please investigate g-1. Run local tests for these issues to identify the issue then report back."
- On the replay: "make the replay buffer much much longer and much less prone to loss over time. Continiously running agents that are always learning and improving is the best possible outcome."

**The findings it follows:** [ASS-029](../assurance/ass-029-brain-portability-across-environments.md), Results 1 and 2. **Results of this investigation:** ASS-029 Result 3. **The memory built from it:** [GOV-022](../governance/gov-022-lifelong-memory-plan.md), tested under [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md).

**Basis codes, as in RES-012.** **M-local** measured locally, on the development machine, CPU. **M-VM** measured on the rented VM of ASS-029. **C** read in the code. **L** published elsewhere. **H** hypothesis.

## 1. Answer in brief

| Finding | What it turned out to be | Basis |
|---|---|---|
| **G-1** | **Not a loss.** By design, a growth with `expand_optim` keeps the policy's Adam moments at the old width and widens them at the first resume (`world_model/growth_optim.py`). The harness compared that resume with the stored, old-width form. Locally, the resumed moments equal the designed widening exactly, the re-save equals it, and the next move is bit-exact. **P5 re-read: pass.** | M-local, C |
| **The stepping body (found while investigating P4)** | **A code defect.** The loop reused the name `self._lifelong`, the lifelong-mode flag, for the IMP-40 novelty object and set it to `None`. So every run with IMP-40 off ran the **episodic** body, with an extra world-model block per episode. That held for all the ASS-029 runs, and on `main` for snapshot revisions 3 to 7 when IMP-40 was off. It explains the leg overruns, the game-dependent training (5 to 12 x more in short-episode games) and the slow FrozenLake legs. **Fixed** locally, as `self._lifelong_novelty` (section 3.5). | M-local, C |
| **FrozenLake leg (P4)** | **Not a broken game.** It is a confounded measurement on the defective body. Its error sits at a "generic picture" level (~0.06) that any game teaches, and with the replay carried it barely improved. With no replay carried, the same leg trained 98,304 frames and reached 0.0016. The replay's share of old games dilutes a new game's training (section 3.3). | M-local, M-VM, C |
| **P6 FrozenLake** | **Corrected reading.** The toured brain starts far better (0.067 against 0.78), but at the end of the leg the fresh brain is far better (0.0011 against 0.065). The leg's mean favours the toured brain; its end does not. Training budgets differed (above). | M-VM |
| **Forgetting (P4)** | Real, and **far worse than the VM tours showed**. After one CliffWalking leg, CartPole's error rose from 0.006 to 0.19 to 0.35 (33 to 60 times). The VM's 1.9 to 3.5 times came with every game still in a replay that never filled, and with two white-background games between. Carrying the replay roughly halves it; nothing else here protects it. | M-local |
| **The ring on `main`** | **About 45 minutes per stream.** 5.5 GB of 49 KB frames is about 14,000 per stream at 5.4 decisions per second, overwritten oldest-first. On `main` an old game leaves the replay entirely within the hour. | C |

## 2. The replay today (C)

- **One RAM ring per stream** (`world_model/replay_buffer.py`), FIFO, with a shared memory budget (`buffer_growth.hard_max_gb` 5.5 in `configs/universal.yaml`).
- **Frames are 128 x 128 x 3 bytes**, 49 KB raw. At 5.5 GB over 8 streams that is about 14,000 rows per stream, which at 5.4 decisions per second is about 43 minutes.
- **The world model samples it uniformly**, or with PER (`prioritized_replay.enabled: true` in the base config, alpha 0.6).
  - PER scores a sequence only when it is trained on. So an old, well-learned game keeps its stale low score while the model forgets it, and PER cannot see the forgetting.
- **The replay is saved and resumed with the brain** (`buffer_persist`). In the VM tours, every game was still in it.

## 3. Local diagnostics (2026-11-04, CPU; ASS-013 section 9)

### 3.1 G-1 (`g1_check.py`, 6 min)

1. A CartPole leg of 532 decisions, then growth tiny to small with `expand_optim=True`. Growth is exact (largest difference 9.5e-7). The policy's Adam state stays at the old width on disk, and a sidecar records the dimensions.
2. Resuming in Acrobot consumed the sidecar (policy restored `full`). All 42 Adam tensors of the live optimiser equal `expand_adam_state(stored)` exactly. The 6 widened ones are the latent-reading first layers: `actor.shared.0`, `critic.net.0` and `conditioner.gate_net.0` (512 x 1083 to 512 x 1659, and 98 x 610 to 98 x 1186).
3. Saving again writes exactly the widened state. A further move into Taxi differs in nothing.
4. **Side findings, not defects of the memory:**
   - **The knowledge conditioner's gate (`conditioner.gate_net`) never received a gradient in these gym games.** Its Adam moments are exactly zero after a leg; the gym games give it no knowledge input. Whether it learns in Doom is not checked here.
   - **After a growth, Adam moves the output along the duplicated h path k = 2 times as far per step.** Each copy's update equals the old column's. This is inherent to Adam on duplicated units; widening the moments does not cause it. It is a learning-dynamics effect, not a loss.

### 3.2 What each game looks like to the brain (`game_probe.py`, random play, 600 steps)

| Game | Episodes | Mean length | ms / step | Share of pixels changed per step | Frame mean |
|---|---|---|---|---|---|
| CartPole | 30 | 20 | 3.6 | 0.17 % | 0.99 |
| Acrobot | 1 | 500 | 3.9 | 2.1 % | 0.99 |
| MountainCar | 1 | 500 | 5.5 | 0.24 % | 0.99 |
| FrozenLake | 65 | 9 | 1.7 | 1.4 % | 0.88 |
| CliffWalking | 3 | 200 | 3.5 | 0.41 % | 0.44 |
| Taxi | 3 | 200 | 12.5 | 0.33 % | 0.43 |

- ASS-029 said "the six share a white background". **That is wrong for CliffWalking and Taxi**, which are dark (frame mean 0.43 to 0.44).
- A leg ends at an episode boundary after its decision budget, so its length depends on the game: 512 to 586 decisions for CartPole and FrozenLake, 800 for CliffWalking and Taxi, and 1,000 for Acrobot and MountainCar (VM records).

### 3.3 Forgetting, three configurations (`tour_diag.py`, CartPole → CliffWalking → FrozenLake, one seed each)

| Arm | CartPole after its leg | CartPole after CliffWalking | After FrozenLake |
|---|---|---|---|
| base (replay carried, PER on: the VM's setup) | 0.0059 | 0.192 | see ASS-029 Result 3 |
| PER off | 0.0057 | 0.276 | |
| replay not carried | 0.0056 | 0.355 | CartPole 0.061, CliffWalking 0.253; FrozenLake learned 0.268 → 0.0016 (98,304 frames trained, 78 min) |

- **One dark game undoes most of CartPole.** Its error goes from 0.006 to 0.19 to 0.35. Fresh, it was 1.14, so 69 to 83 % of what was learned is kept, but the error grows 33 to 60 times.
- **Carrying the replay roughly halves the loss of CartPole.** PER on helps a little more than PER off, in this one seed.
- **On the defective body (section 3.5), a FrozenLake leg with no carried replay trained 12 x the frames of a CliffWalking leg and learned FrozenLake almost fully.** The game is learnable. The VM's toured legs, with every old game in the replay, did not get there. With the stall at the generic level, this points to the replay's old games diluting the new one, on top of the defect's game-dependent training. It is one seed, on the defective body, and the corrected runs are `port_20261104_*_v2`.
- **Training on FrozenLake partly restores CartPole** (0.355 to 0.061): both are bright pictures.
- **CartPole alone teaches the "generic picture".** After the CartPole leg, FrozenLake's error is already 0.069 (from 0.94 fresh): the level at which every toured FrozenLake leg stalled on the VM.

### 3.4 Training per leg (C, M-local)

- The trainer runs one world-model block every 250 loop iterations, and an iteration steps both streams.
- **So a 512-decision leg gets one or two blocks: 16 or 32 gradient steps of 8 sequences.** Measured: 8,192 frames trained in the CliffWalking leg, which is 2 blocks.
- **A fresh brain's first leg trained 40,960 to 57,344 frames**, 5 to 7 times more, and a FrozenLake leg 98,304. **The cause is section 3.5's defect.** On the episodic body, `run()` trains one block per episode on top of the cadence, so short-episode games (CartPole, about 20 steps; FrozenLake, about 9) train far more, and their legs are slow.
- Every "toured versus fresh" comparison inherits this difference.

### 3.5 The stepping-body defect (C, M-local)

- **How it arose.**
  - `self._lifelong = bool(lifelong.enabled)` is set early in `__init__`. `run()` reads it to choose `_collect_segment`, the lifelong body SkyBot runs, over `_run_episode_parallel`, the episodic one.
  - RES-015 IMP-39 to IMP-42 (2026-11-02) added `self._lifelong = None` later in `__init__`, as the slot for the lifetime-novelty object.
- **Measured before the fix.** Config `lifelong.enabled: true`, `ai._lifelong = None`. `run()` stepped `_run_episode_parallel` twice and `_collect_segment` never.
- **Where it ran.**
  - On `main`, snapshots `pol_20261102_code_v3` to `_v6` and `port_20261104_code` carry the defect; revisions 1 and 2 do not.
  - So it affects the `novelty` stage's `nov_life` and `nov_persist` arms (ASS-027, note of 2026-11-04), every ASS-029 run, and `port_20261104_replicate` and `_forget`.
- **The fix and its test.** The object is renamed `self._lifelong_novelty`. `tests/loop/_lifelong_body_smoke.py` checks the source, both bodies with IMP-40 off and on, and a falsifier. It passes, as do the novelty, portability, memory, resume, policy-features and onboarding suites.
- **What it costs.** On the fixed code, the real-trainer memory suite takes 78 s, against 43 min on the defective body on the same loaded machine.
- **Side effect, MineRL only.** The streams beyond the first, and every rebuilt stream, were built with `lifelong=None` (the MineRL adapter reads it). MineRL is not in use.

### 3.6 On `main`, 2026-11-05 (M-host, the episodic body)

The defect of section 3.5 is visible in the `main` waves' own numbers: one world-model block of 2,048 frames per episode, so FrozenLake legs trained 133,120 frames (65 episodes) and Acrobot legs 4,096, a 32 x spread, and FrozenLake legs took two thirds of the wave's time. Two observations matter for section 4 (ASS-029 Result 4, ASS-030 Result 2):
- **Keeping the data did not stop CartPole being forgotten.** CartPole ends 2.4 to 3.0 times worse than after its own leg in every forgetting arm, including the two that keep every CartPole frame (`ring_full`, `lm_all`). On this body, forgetting is not loss of data.
- **A toured brain stalls on FrozenLake** at about 0.06 after the classic-control games while a fresh brain reaches 0.001, and a toured brain ends worse than a fresh one on four of six unseen games despite starting better. Proposed reading (H): a loss of plasticity. Not tested; the corrected `_v2` waves (queued 2026-11-05) repeat both orders at equal budgets first.

## 4. Why the brain forgets here (H, on the evidence above)

1. **Too few gradient steps to rehearse.** With 32 steps a leg and a quarter of each batch from any one game at best, an old game gets a handful of updates while a new one moves the shared weights.
2. **The replay forgets on `main`** (section 2). In the tests it did not: the 20,000-row ring never filled.
3. **PER cannot see forgetting.** An old game's priorities are stale, so they are not raised as the error grows.
4. **One encoder and decoder for very different pictures.** A dark game moves the decoder's whole palette.

## 5. Options

Five are built ([GOV-022](../governance/gov-022-lifelong-memory-plan.md)). The rest are proposed only and wait for the owner.

| Option | Addresses | Status | Notes |
|---|---|---|---|
| 1. Compressed disk store | 2 | **Built (LM-1)** | Lossless delta + zlib. 14 to 95 x on gym frames. `main` has 137 GB free. |
| 2. Tiers and a batch share from the store | 1, 2 | **Built (LM-2)** | 25 % of every batch from the lifetime store. CLEAR (Rolnick et al. 2019) mixes new and replayed experience half and half (L). |
| 3. Reservoir retention | 2 | **Built (LM-3)** | Every moment of the life equally likely to be kept (Vitter 1985). Reported strong for continual learning with world models (Kessler et al. 2023, L). |
| 4. Informative retention | 2 | **Built (LM-4)** | Repeats refused at the door; same-age eviction by uniqueness x surprise, with a noise guard. |
| 5. Latent archive | 2 | **Built (LM-5)** | Codes are about 300 x smaller than compressed pixels. It rehearses the dynamics only, and codes drift: a young model's codes changed 87.5 % within one short leg. |
| Refresh stale PER priorities | 3 | Proposed | Re-score a random slice of old sequences every block. |
| World-model weight regularisation (online EWC, SI, MAS) | 1, 4 | Proposed | EWC exists for the policy only (`policy/consolidation.py`). |
| Distillation from a slow copy (complementary learning systems) | 1, 4 | Proposed | An EMA world model as a teacher on replayed data (McClelland et al. 1995; Kumaran et al. 2016). |
| A sleep phase | 1 | Proposed | Offline rehearsal from the store at intervals, triggered by the brain's own surprise, not by a game label. |
| Growth on a forgetting signal | 4 | Proposed | Growth is exact (P5). The autoscaler already measures fresh-data loss. |
| More training per leg in tests | 1 (test sizing) | Proposed | `train_iters` 16 per block is test sizing; live is 384. |

## 6. What this does not show

- Gym games played from pixels are not Doom. Everything here is development evidence, one seed per local arm.
- The world model's error is a learning signal, not behaviour.
- The policy's forgetting is not measured.

## 7. Related records

[ASS-029](../assurance/ass-029-brain-portability-across-environments.md), [GOV-022](../governance/gov-022-lifelong-memory-plan.md), [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md), [RES-004](res-004-rssm-size-experiment.md), [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md), [ASS-013](../assurance/ass-013-unattended-test-campaign.md).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md): Learning forever: the six gaps, plan and record
- [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md): Human-like long-term memory: consolidation, protection and skills, plan
- [RES-018](res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
