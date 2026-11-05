# Brain portability across environments: protocol

> **Document control:** [ASS-029](../README.md#assurance-and-evidence) · Assurance / pre-registered protocol · **State:** Protocol pre-registered 2026-11-04 before any run; Amendments 1 to 3; **Results 1 to 3 appended (P1, P2, P3 pass with `loop.portable_brain`; P3 fails by default; P4 and P5 fail as pre-registered; Result 3: G-1 is a harness reading and P5 passes re-read, FrozenLake is under-training, forgetting is far worse than the VM showed; P6 descriptive); repeated on `main` as `port_20261104_*`** · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-04. **Owner instruction (verbatim):** "For the priority of tests, I want you to focus on immutibility of shifting the "brain" across multiple environments. Please focus of small gym environemnts (your choice). I want to prove with tests and docs that the brain of this operation can be scaled vertically across any environment which is one part of the mainy goals of skybot."

**Standards it does not replace:** [ASS-007](ass-007-adaptability-evaluation-protocol.md) for adaptability claims, and the five-seed rule of `CLAUDE.md` section 0 for any behaviour claim. Results are appended under the Results heading at the end, never edited into this protocol. Evaluator values grade and never enter the brain's input, loss or reward ([ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md)).

## 1. Purpose and the claim

The purpose is to show, with tests that can fail, that one SkyBot brain can be carried unchanged from one game to another, keep learning there, and be made larger without losing what it holds. This is one of the program's main goals ([GOV-008](../governance/gov-008-human-like-learning-motivation.md); one shared brain, [ADR-001](../decisions/adr-001-shared-universal-brain.md)).

### 1.1 Working definitions

These definitions were chosen by the agent to make the instruction testable. They are open to the owner, who may change them before or after a result; a change is recorded as a dated amendment.

| Term | Working definition |
|---|---|
| **The brain** | Every learned component the trainer saves: the world model, the policy (feature layers, action head, critic and optimiser state), curiosity, familiarity, the knowledge graph, the replay buffer and the skill bank. |
| **Shifting across environments** | The same saved brain is loaded, unchanged, by a trainer playing a different game, and keeps learning there. |
| **Immutability** | The shift itself changes nothing. Every tensor loads bit-identical, no component is refused or silently re-initialised, and the learning code and configuration are identical in every game. Only the game interface differs. |
| **Scaled vertically** | The same brain grows to a larger size function-preservingly (`world_model/growth.py`, stage D of [RES-004](../research/res-004-rssm-size-experiment.md)), and the grown brain shifts across the same games. |

### 1.2 What these tests can and cannot prove

- **The mechanical invariants (P1, P2, P3, P5) are deterministic.** For the games tested they are proved or disproved outright: a tensor is equal bit for bit or it is not.
- **"Any environment" is not proved for every possible game.** It is supported by construction and by the tested sample. By construction: every game is presented to the brain as a 3 x S x S picture and a 48-slot button pad ([ARC-004](../architecture/arc-004-universal-games.md) section 3), and a new game is added with files only, with no change to the learning code (WP-16 of GOV-008; [ARC-005](../architecture/arc-005-game-onboarding-standard.md)). The sample is the six games of section 3. A game that cannot be presented through that contract is outside the claim.
- **Continuity (P4) is a learning-signal check, not a behaviour claim.** It shows the brain stays finite and keeps learning in each game.
- **Behavioural transfer (P6) is descriptive.** A behaviour claim needs five seeds of one hour, each positive. The one-hour seed rule cannot be met in a three-hour window, so P6 is reported as description unless all five seeds are positive, and even then it is development evidence ([ASS-007](ass-007-adaptability-evaluation-protocol.md) section 14.1).

## 2. Where it runs

The runs take place on a rented virtual machine provided by the owner for at most three hours on 2026-11-04: one MIG slice (1g.24gb) of an NVIDIA RTX PRO 6000 Blackwell, 256 CPU cores, 1.5 TB RAM, Python 3.12 and torch 2.8.0+cu128.

**This is an owner-authorised exception** to the rule that evidence comes from `main` only (`CLAUDE.md` section 0). It covers these tests and nothing else. The machine's address, port and login are not recorded in this repository. Code and results are pulled back to the development machine afterwards, and nothing is left on the VM. The torch build and Python version differ from `main`; a result that depends on them is read with that in mind.

## 3. Environments

Six small gymnasium games, chosen by the agent because they are cheap, fast and differ in their pictures, action counts and dynamics:

| Game | gym id | Native actions |
|---|---|---|
| CartPole | `CartPole-v1` | 2 |
| Acrobot | `Acrobot-v1` | 3 |
| MountainCar | `MountainCar-v0` | 3 |
| FrozenLake | `FrozenLake-v1` | 4 |
| CliffWalking | `CliffWalking-v1` | 4 |
| Taxi | `Taxi-v4` | 6 |

All six are played from the **rendered picture only**, through one new game interface, `developmental_ai/environments/gym_pixels.py` (`GymPixelsAdapter`, a subclass of `GameAdapterTemplate`), and six game files in `configs/games/gym/`.

- **Buttons.** Slot 0 keeps the input already held (CartPole has no idle input, so "press nothing new" is the closest a player has). Slots 1 to n press the game's native actions. The remaining slots of the 48 run slot 0 and are masked.
- **No reward.** The template pays 0.0. The brain learns from its own intrinsic signals only.
- **No body sense.** A gym game's state vector is engine state, so it is never fed; the body-sense input stays the template's neutral zeros.
- **Evaluator only.** The game's return and episode length go on the evaluator (RED) channel and are used for analysis only.
- **Files-only onboarding.** No learning module is edited to add these games. The game files live outside `configs/games/`, so they are not offered for real runs.

## 4. Tests and pass rules

Pre-registered on 2026-11-04, before any run.

| Test | Question | Pass rule |
|---|---|---|
| **P1** One learning process | Does the composed run config differ between games only in the game interface? | Zero differing learning keys across all 15 pairs of games. |
| **P2** One brain shape | Is every saved component the same shape in every game? | Identical signatures (names, shapes, dtypes) across all six games, at sizes tiny and small. |
| **P3** Lossless shift | Does moving the brain to another game change any part of it? | 30 of 30 ordered pairs lossless, and the falsifier caught. |
| **P4** Continuity across a tour | Does one brain stay healthy and keep learning as it tours every game? | Every leg finite and learning, in every seed. |
| **P5** Vertical scale | Does a grown brain keep its outputs and still shift? | Outputs reproduced within 1e-4, and the grown brain passes P3 and continues the tour in every game. |
| **P6** Transfer | Does a brain that toured five games learn the sixth faster than a fresh brain? | Descriptive unless all five seeds are positive. |

**P1, one learning process.** For each game the run config is composed as at a real launch. For each of the 15 pairs, the two configs are compared key by key. The only keys allowed to differ are game-interface keys: the streams' game block and env name, and the games list. Every learning block (world model, policy, curiosity, infra, loop) must be identical.

**P2, one brain shape.** A brain is built in each game and saved. For each saved component, the list of parameter names, shapes and dtypes is taken as its signature. The signatures must be identical across all six games, at size tiny and at size small.

**P3, lossless shift (immutability).** For every ordered pair (A, B) of the six games, 30 pairs: a trainer trains in A and saves. A new trainer playing B resumes every component. Before any step, every tensor must equal the saved one bit for bit, no component may be refused or re-initialised, and saving again with no step must reproduce identical tensors. **Falsifier:** a checkpoint with one tensor deliberately changed must be detected as different. If the falsifier is not caught, P3 has not been tested and does not pass.

**P4, continuity across a tour.** One brain plays all six games in turn and returns to the first, in several seeds. For each leg: no non-finite value appears, z-info stays above 1 nat, and the world model's loss on fresh frames of the current game falls during the leg. On return to the first game, its fresh-frame loss is reported against the value before it left (the forgetting ratio). The forgetting ratio is descriptive and has no pass threshold.

**P5, vertical scale.** Part way through the tour the brain is grown from tiny to small with `world_model/growth.py`. The grown brain must reproduce the tiny brain's outputs on the same inputs with a maximum absolute difference below 1e-4. The grown brain must then pass P3 and continue the tour in every game.

**P6, transfer (descriptive unless 5/5).** For a held-out game, a brain that toured the other five is compared with a fresh brain, at the same number of steps. Measures: the world model's loss on the held-out game's fresh frames over the first steps (area under the curve, lower is better) and the evaluator's return. Reported per seed. No claim follows unless all five seeds are positive.

## 5. Limits

- Six small games are a sample, not every game. Games with sound, long horizons or a real-time clock are not in it.
- The gym games pay no reward to the brain and give it no body sense, so they exercise the picture path and the button pad, not the sound or body-sense paths.
- The VM is not `main`; torch and Python differ, and timing figures do not carry over.
- P4 and P6 runs are short. They show learning signals, not skill.

## 6. Related records

[ARC-004](../architecture/arc-004-universal-games.md), [ARC-005](../architecture/arc-005-game-onboarding-standard.md), [ADR-001](../decisions/adr-001-shared-universal-brain.md), [ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md), [GOV-008](../governance/gov-008-human-like-learning-motivation.md), [RES-004](../research/res-004-rssm-size-experiment.md).

## Amendment 1 (2026-11-04, 08:15 UTC, before any wave 2 result was read)

Pre-flight on the development machine and a first wave on the VM found two defects in the code under test and several in the harness. The run plan changed as below. The pass rules of section 4 are not changed.

**Findings in the code under test (cause recorded before the fix):**

- **F-1. A game added by the onboarding template could not start the real trainer.** `DevelopmentalAI.__init__` read `self._proprio_source.PROPRIO_KEYS` bare in two log lines, and `GameAdapterTemplate` defines no `PROPRIO_KEYS`. So every WP-16 game, the synthetic one included, stopped at construction with `AttributeError`. The onboarding suite never built the trainer, so it never saw this. **Fix:** both lines now read it with `getattr(..., "PROPRIO_KEYS", ())`, as a third site already did. This is a log line only; no learning value changes.
- **F-2. By default the brain does not move whole, and the reason is not the move.** Resuming and saving again with no step changes three groups of parts:
  1. **Reset at every relaunch, in the same game too.** The world model's reward head is dropped, and the curiosity model (`curiosity.pt` and its sidecars) and the dream actor are refused by name. The design (2026-08) dropped every part fitted to a reward economy, because the economy might have changed since the save.
  2. **Reset at a change of game only.** The policy's action head, critic and optimiser state fall back to a fresh start, because the reward fingerprint includes the games list (`universal.games`).

  P1 shows the reward function itself is identical in every game. Everything that models the world survives a move bit for bit: encoder, dynamics, decoder, the policy's feature layers, familiarity, glue layer, knowledge graph and replay.

  **Fix, a default-off switch, `loop.portable_brain`.** The reward fingerprint leaves out the games list. When the stored fingerprint equals today's, the world model keeps its reward head, and two new gated resume components, `curiosity_full` and `dream_actor_full`, restore the curiosity model and the dream actor. A changed fingerprint drops them exactly as before. With the switch off, behaviour is unchanged.

**Findings in the harness (`tools/brain_portability.py`), fixed before wave 2:**

- The trainer's config is a tracked wrapper, so its `log_dir` cannot be redirected after construction. The first re-save check silently wrote over the original. The reference is now set aside first.
- The world model's loss is a dict, not a tuple.
- Stepping segments by hand never trained the world model, so each leg now calls the real `run()`.
- `grow_brain.py` keeps the encoder width, so the harness reads the scale file it writes.
- `config.device: cpu` does not keep the trainer off the GPU, so CPU jobs run with `CUDA_VISIBLE_DEVICES=""`.

**Changes to the run plan:**

1. **Two arms.** The default code is one arm, and P3, P4 and P5 run in both. The other arm is `loop.portable_brain` with `curiosity_full` and `dream_actor_full` resumed.
2. **Six same-game pairs added to P3** as controls, so a relaunch effect is told apart from a game change.
3. **Test sizing, the same in every arm** (one 512-decision leg takes about 5 minutes on one CPU process):
   - segments of 128 decisions, 2 streams, 2 segments per leg (P3's second leg the same);
   - 16 world-model steps per training call, against the live 384, which is sized for a GPU;
   - 64-pixel pictures.
4. **The fresh-frame loss is taken before and after each leg**, not as a curve.
5. **z-info is not measured.** P4 is judged on finiteness and on that loss.
6. **P6 runs three seeds per held-out game, in the portable arm only.** It is descriptive by section 1.2 in any case.
7. **P3's leg A starts from a fresh brain**, so the shifted brain has trained for one leg only. P4's tour carries a brain through six legs.
8. Each job's pickled side files are compared by their decoded content, not their bytes.

## Amendment 2 (2026-11-04, 08:25 UTC, before any wave 3 result was read)

- **Section 2's machine figures were the host's, not this container's.**
  - What the jobs actually get: a 47 GB memory cap (`memory.max`), 6.8 CPU cores (`cpu.max` 680000/100000) and the one MIG GPU slice.
  - The 256 cores and 1.5 TB that section 2 reports are what `nproc` and `free` printed inside the container. They describe the machine, not the jobs.
- **Wave 2 died for lack of memory.** It ran 111 jobs at once, at about 1.6 GB each. 113 processes were killed by the container's OOM killer (`memory.events oom_kill 113`), and no result came from that wave. Its directory is kept as `w2_oom_killed`.
- **P1 and P2 come from wave 1, and they are valid.** The `shapes` job only composes configs and builds and saves untrained brains, and the harness defects fixed since then are not on that path. The default-off switch added after it does not change a default build.
- **Wave 3 is sized to the container.**
  - 50 jobs, 14 at a time, alternating between the GPU slice and the CPU, one thread each.
  - **P3:** all 36 ordered pairs in the portable arm (the 30 cross-game pairs plus the 6 same-game ones). In the default arm, the 6 same-game controls and a ring of 6 cross-game pairs.
  - **P4 and P5:** one growth tour per arm, seed 1. One seed is below the "several seeds" of section 4, so P4 is reported for that seed only.
  - **P6 is not run.** There is no time for it in this window.
  - P3's second leg is one segment.
- **Clocks reset per process.** `ProbeSetProgress.load_state_dict` restarts its step clock by design at every load (the 2026-10-05 latch fix, `CLAUDE.md` section 4.1). That covers eight named keys of `progress_probes.pkl` (`_step`, `_last_eval_step`, `_last_success_step`, `_last_version`, `last_event`, `last_error`, `_rate`, `last_progress`). They are excused by name and reported with each result. Any other difference still fails P3. The new regression suite found this first.

## Amendment 3 (2026-11-04, 08:33 UTC, after wave 3's first growth tour; before wave 4)

**What the first growth tour showed** (portable arm, seed 1):
- The growth reproduced the brain's outputs: the largest difference was 1.9e-6, against a limit of 1e-4.
- Resuming the grown brain in the next game then changed two things, and neither is a lost learned weight:
  1. **The optimiser's state.** `grow_brain.py` sets the optimiser's state aside and does not grow it, which is its default (`expand_optim=False`). So a fresh `policy_optim.pt` appears.
  2. **The probe's last-event record** (`progress_probes.pkl` `.state.last_event.*`, eleven entries). It is one of the reset-on-load fields of Amendment 2, but it is a nested object, so the exact-key excuse did not match it.

**Harness change, from wave 3's later jobs onward:**
- The last-event record is excused by its prefix, and reported.
- In the portable arm only, the growth step passes the tool's own `expand_optim=True`. The default arm keeps the tool's default.

**What it does not change.** The 25 jobs finished before the change are unaffected: no earlier shift had either difference. The first growth tour's own P5 result was computed with the old excuse list. It is reported as computed, with this reading beside it.

## Results

Results are appended below as they arrive; predictions above are not edited.

### Result 1 (2026-11-04, waves 1 and 3, read 08:52 UTC): P1, P2 and P3

**P1, one learning process: PASS.** All six games were composed as at a real launch and compared key by key across all 15 pairs. 849 keys were compared, and none outside the game interface differs (wave 1 `shapes`).

**P2, one brain shape: PASS.**
- One brain was built and saved in each game.
- **Tiny:** all six give the same 207 named entries in 24 files, with the same names, shapes and dtypes.
- **Small:** also 207 entries in 24 files, the same in all six.

**P3, lossless shift: PASS in the portable arm; FAIL in the default arm, as F-2 predicted.** Each job:
- trains a brain for one leg in game A, through the real `run()`, and saves it;
- has a new trainer playing B resume it and save it again before any step;
- compares every learned entry of the two saves;
- then trains one more leg in B.

| arm | pairs | lossless | falsifier caught | learned entries per brain | brain finite in both legs |
|---|---|---|---|---|---|
| portable (`loop.portable_brain`, `curiosity_full`, `dream_actor_full`) | 30 cross-game + 6 same-game | **36 of 36** | 36 of 36 | 793 to 1,292 | 36 of 36 |
| default | 6 cross-game (a ring) + 6 same-game | 0 of 12 | 12 of 12 | 829 to 1,289 | 12 of 12 |

**What changes in the default arm, the same in every pair of its kind:**
- **Same game (6 of 6):** `world_model.pt` (the reward head only), `curiosity.pt`, `curiosity_visits.pkl`, `dream_actor.pt`, and `progress_probes.pkl` beyond its process clocks.
- **Cross game (6 of 6):** all of those, plus `policy.pt` and `policy_optim.pt`.

That is F-2 exactly. Nothing that models the world changed in any pair, in either arm.

**The falsifier.** In every job, one world-model weight moved by 1e-6 was found, and only that one. So a difference of one weight in about a thousand entries would have failed P3.

**Excused, by name.** The probe's process clocks of Amendment 2 differed in the portable arm and are listed in each job's `excused_clocks`. Nothing else was excused.

**What this proves, and what it does not.**
- **Proved, for these six games, with the portable switch on:** moving the brain from any of them to any other, or relaunching it in the same one, changes nothing it has learned. It then keeps learning there without a non-finite value.
- **Shown to fail, with the switch off (today's default):** the reward-fitted parts are reset at every relaunch, and the policy's head and critic at every change of game.
- **Not proved:** that the same holds for every possible game. Section 1.2 applies.
- **Not shown:** that a moved brain plays better.

**P4, continuity (seed 1, portable arm, from the growth tour).**
- All 6 legs were finite and learning: the fresh-frame loss at the end of each leg over its start was 0.005 (cartpole), 0.64, 0.68, 0.98, 0.06 and 0.44.
- **Forgetting.** On returning to the first game, its loss was **3.5 times** the value when it left. The brain forgets the first game while learning five others; nothing here protects against that.

**P5, vertical scale (seed 1, portable arm): growth exact, P5 as computed FAIL; see Amendment 3.**
- The tiny-to-small growth reproduced the outputs: the largest difference was 1.9e-6.
- The grown brain kept learning in all three later games.
- Its resume in the next game differed in the optimiser's state, which the growth tool does not carry by default, and in the probe's last-event record. Neither is a learned weight.
- Wave 4 repeats the growth with the optimiser's state carried.

### Result 2 (2026-11-04, waves 3 and 4, read 09:05 UTC): P4, P5 and P6

Wave 4 was stopped at 09:02 UTC, when the owner closed the VM. By then it had finished two tours, two growth tours and two transfers; the rest are not run. Everything finished was pulled first. Raw results are in `experiments/portability_20261104/raw/`.

**P4, continuity: the brain stays finite everywhere; "every leg learning" holds in 2 of 5 tours, and FrozenLake is the leg that fails.**

| tour | arm | legs learning | the leg that did not | forgetting ratio on return to CartPole |
|---|---|---|---|---|
| growth, seed 1 | portable | 6 of 6 | none | 3.5 |
| growth, seed 2 | portable | 6 of 6 | none | 2.9 |
| plain, seed 2 | portable | 5 of 6 | FrozenLake (loss 0.062 to 0.067) | 3.1 |
| growth, seed 1 | default | 5 of 6 | FrozenLake (0.063 to 0.066) | 1.9 |
| growth, seed 2 | default | 5 of 6 | FrozenLake (0.065 to 0.067) | 2.7 |

- In every other leg of every tour, the fresh-frame loss fell, by 2 to 99 %.
- FrozenLake's loss starts near 0.06 and barely moves in one 512-decision leg, in both arms. Even in the tours where its leg passed, it fell only from 0.061 to 0.060 (seed 1) and from 0.062 to 0.020 (seed 2).
- **Every return finds the first game forgotten**, by a factor of 1.9 to 3.5. Learning five other games costs the first. Nothing in the brain protects against that today, and this test does not try to.
- **P4 as pre-registered: FAIL**, on FrozenLake.

**P5, vertical scale: growth exact in 4 of 4; the grown brain resumes whole except some optimiser state. P5 as pre-registered: FAIL.**
- Every growth from tiny to small reproduced the brain's outputs: the largest difference was 1.9e-6, against the limit of 1e-4.
- After the growth, the brain kept learning in every later game except FrozenLake, as in P4.
- **Portable arm, optimiser grown (wave 4, seed 2).** Everything resumed bit for bit except six optimiser entries: the Adam moments (`exp_avg`, `exp_avg_sq`) of three tensors in `policy_optim.pt`, presumably the grown input layers. No weight differed. **Finding G-1, cause not yet found:** the moments of those three grown tensors do not survive the resume after a growth.
- **Default arm.** After a growth the resume shows the F-2 pattern, plus the curiosity visit counts.

**P6, transfer (descriptive; one seed, two held-out games).** A brain that toured the other five games against a fresh brain, on the held-out game's fresh frames:

| held-out game | loss at the start: toured / fresh | mean loss over the leg: toured / fresh |
|---|---|---|
| Acrobot | 0.084 / 0.942 | 0.053 / 0.613 (11.5 x lower) |
| FrozenLake | 0.067 / 0.782 | 0.066 / 0.392 (5.9 x lower) |

- The toured brain's world model predicts a game it has never seen far better from its first frame.
- This is development evidence for one seed. It is not a behaviour claim, and returns were not compared.
- The six classic games share a white background with simple shapes, so part of the head start may be "this kind of picture" rather than "how worlds work".

**Reading all results together.**
- **Proved, for these six games:**
  - one learning process (P1);
  - one brain shape (P2);
  - with `loop.portable_brain`, every learned entry carried bit for bit by any move between them (P3, 36 of 36);
  - growth to a larger size that keeps the brain's outputs (P5, 4 of 4).
- **Today's default does not carry the brain whole.** Reward-fitted parts are reset at every relaunch, and the policy's head and critic at every change of game (F-2).
- **Learning continues after every move,** except FrozenLake's leg in three of five tours.
- **The brain forgets the first game** by a factor of 2 to 3.5.
- **A toured brain starts a new game with a far better world model** (P6, descriptive).

**Open.** G-1. Whether to make `loop.portable_brain` the default is the owner's decision. Turning it on also keeps a policy across games whose reward is unchanged, and that is the point of it. Forgetting is not addressed. P6 needs five seeds of one hour.

### Result 3 (2026-11-04, local follow-up diagnostics, read 19:30 UTC): G-1, FrozenLake, forgetting, P6 re-read

Owner: "Investigate all of the findings even on the right games, focus mainly on the failed ones though ... Please investigate g-1. Run local tests for these issues to identify the issue." The diagnostics ran on the development machine, CPU (ASS-013 section 9). They are development evidence; details are in [RES-016](../research/res-016-forgetting-and-lifelong-memory.md). The pre-registered rules above are not changed; this result re-reads two of them.

**G-1: not a loss; a harness reading.**
- A growth made with `expand_optim` keeps the policy's Adam moments at the old width on disk and widens them at the first resume, by design (`world_model/growth_optim.py`).
- The harness compared that resume with the stored, old-width form, so the six widened entries showed as different.
- Locally:
  - all 42 resumed Adam tensors equal the designed widening of the stored state exactly;
  - the re-save writes exactly that;
  - a further move into another game differs in nothing.
- The six entries are the moments of the three first layers that read the latent: `actor.shared.0`, `critic.net.0` and `conditioner.gate_net.0`.
- **P5 re-read: the portable growth tour passes**, with the widened entries compared against their designed widening instead of their stored form.
  - The harness now does exactly that (`resave_check(..., grown=...)`, field `widened_by_design`).
  - P5 as computed in Result 2 stays as computed.
- Side findings:
  - The knowledge conditioner's gate received no gradient in these gym games: its moments are exactly zero.
  - After a growth, Adam's next step moves the output twice as far along the duplicated h path. This is inherent to Adam on copied units.

**The FrozenLake leg (P4): too little training per leg, not a broken game.**
- A toured leg trains the world model for one or two blocks, 16 to 32 gradient steps: one block per 250 loop iterations, and an iteration steps both streams.
- FrozenLake's leg is the shortest. Its episodes end at a hole after about 9 steps, and a leg ends at an episode boundary.
- The ~0.06 at which toured FrozenLake legs stall is a "generic picture" level that CartPole alone teaches: 0.069 after one CartPole leg, from 0.94 fresh.
- A fresh brain's first leg trained 5 to 7 times more frames (40,960 to 57,344 against 8,192). The cause is not found.
- A toured FrozenLake leg also ran far slower than a fresh one: 180 s against 63 s on the VM, and over 40 minutes locally. Profiled; see RES-016.

**P6 FrozenLake re-read.**
- The toured brain starts far better: 0.067 against 0.78.
- At the end of the leg the fresh brain is far better: 0.0011 against 0.065.
- The mean over the leg favoured the toured brain. Its training budget was smaller (above), so this comparison is confounded either way.
- Acrobot's head start holds at both ends: 0.084 against 0.94 at the start, 0.023 against 0.285 at the end.
- **Section 3's statement that "the six classic games share a white background" is wrong** for CliffWalking and Taxi, which are dark (frame mean 0.43 to 0.44).

**Forgetting (P4): far worse than the VM tours showed, and the replay helps.** CartPole's error after a CliffWalking leg, one seed each:

| Configuration | CartPole error after its own leg | after a CliffWalking leg |
|---|---|---|
| replay carried, PER on (the VM's setup) | 0.0059 | 0.19 |
| PER off | 0.0057 | 0.28 |
| replay not carried | 0.0056 | 0.35 |

- One dark game multiplies CartPole's error 33 to 60 times.
- The VM tours' 1.9 to 3.5 times came with every game still in a replay that never filled, and with two white games between the first game and its return.
- On `main` the replay is a ring of about 45 minutes per stream, overwritten oldest-first (RES-016 section 2). An old game is gone from it within the hour.

**What follows.**
- The owner asked for the replay to be made much longer and less lossy. The five options are built behind default-off switches ([GOV-022](../governance/gov-022-lifelong-memory-plan.md)).
- Their contracts pass locally ([ASS-030](ass-030-lifelong-memory-protocol.md) section 3).
- This protocol is repeated on `main` with more seeds, the forgetting matrix and the corrected G-1 check, beside the memory's forgetting arms (`port_20261104_*`, ASS-013 section 19).

**Addendum to Result 3 (2026-11-04, 20:30 UTC): the stepping-body defect, found while explaining the training per leg** (RES-016 section 3.5).
- **The defect.** The loop reused the name `self._lifelong`, the lifelong-mode flag, for the IMP-40 novelty object and set it to `None`.
- **Its effect.** Every run with IMP-40 off, **including every run in Results 1 and 2 above**, ran the episodic body (`_run_episode_parallel`). It also trained one extra world-model block per episode on the acting thread.
- **What it explains:**
  - a leg overruns its decision budget to an episode end (1,000 decisions for Acrobot);
  - short-episode games train 5 to 12 times more (CartPole, FrozenLake), and that, not the cadence, is the "fresh first leg" difference;
  - toured FrozenLake legs are slow.
- **What stands.** The mechanical results do not depend on the body: P1, P2, P3, the growth's exactness in P5, and G-1's reading. P4's learning flags, the forgetting ratios and P6 do depend on it, and are measurements of the episodic body.
- **Fixed locally** (`self._lifelong_novelty`; `tests/loop/_lifelong_body_smoke.py`, with a falsifier).
- **On `main`.** The queued `port_20261104_replicate` and `_forget` run from a snapshot that still has the defect. The corrected waves are staged as `port_20261104_*_v2` from `port_20261104_code_v2`, and wait for the owner (ASS-013 section 19).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-013](ass-013-unattended-test-campaign.md): Unattended test campaign
<!-- backlinks:end -->
