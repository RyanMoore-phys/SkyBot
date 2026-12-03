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

### Result 4 (2026-11-05, `main`, read 08:30 UTC): the replication on `main`, and what is wrong with it

**What ran.** `port_20261104_replicate`, 87 jobs, four at a time on CPU, 2026-11-04 20:01 to 2026-11-05 04:36 UTC (8 h 35 min against an estimate of 2.5 h). Every job left a result file. The report `port_20261104_report` read them at 08:27. **This wave ran the snapshot with the stepping-body defect (Result 3, addendum), so it measures the episodic body.** The mechanical checks below do not depend on the body; the learning numbers do.

**Mechanical checks: they hold on `main`.**

| Check | Portable arm (`loop.portable_brain` on) | Default arm |
|---|---|---|
| P1 one learning process | PASS: 879 config keys compared, 0 differ | (same run) |
| P2 one brain shape | PASS at tiny and at small: 236 entries, 24 files each | (same run) |
| P3 lossless shift | **30/30 cross-game, 6/6 same-game**; falsifier caught 36/36 | 0/6 and 0/6, as F-2 predicts; falsifier 12/12 |
| P3, files that differ | none | world model, curiosity, dream actor and probes at every relaunch; the policy and its optimiser too when the game changes |
| P5 growth | **5/5**, max difference 1.4e-6 to 1.9e-6; 6 Adam entries widened by design in each, nothing else | 0/5: the same reset parts as P3 differ after the growth (F-2, not a growth defect) |

The 23 jobs that exited with code 1 all left a result. 12 are default-arm shifts, which fail P3 by design. 8 are tours whose P4 failed (3 portable, 5 default), in every one because a FrozenLake leg did not improve (below). The last 3 are default-arm growth tours that failed only P5, by design.

**Learning numbers: read against the training budget.** The report's per-leg table shows the defect directly. In the episodic body the world model trains one block of 2,048 frames per EPISODE, so a leg's training follows its number of episodes, not its experience:

| Game (leg position in the tour) | Steps per leg | World-model frames per leg (median) | Seconds per leg | Legs that improved |
|---|---|---|---|---|
| CartPole (1) | 524 | 49,152 (24 blocks) | 567 | 20/20 |
| Acrobot (2) | 1,000 | 4,096 | 94 | 20/20 |
| MountainCar (3) | 1,000 | 4,096 | 94 | 20/20 |
| FrozenLake (4) | 518 | 133,120 (65 blocks) | 1,442 | **12/20** |
| CliffWalking (5) | 800 | 8,192 | 127 | 20/20 |
| Taxi (6) | 800 | 8,192 | 137 | 20/20 |

518 FrozenLake steps at about 8 steps per random episode is 65 episodes: 65 blocks, exactly. CartPole's 524 steps at about 22 per episode is 24. So FrozenLake got 32 times the training of Acrobot, and the FrozenLake legs alone took two thirds of the wave's time.

**P4 (the brain keeps learning in each game): 3/5 and 4/5 tours in the portable arm, 2/5 and 3/5 in the default arm.** Every failed leg is FrozenLake in fourth position.
- **The FrozenLake plateau.** A brain that has played CartPole, Acrobot and MountainCar reaches FrozenLake at an error of about 0.064 and stays there (median 0.058 after the leg, 0.014 at best), despite 133,120 frames of training. A fresh brain reaches 0.001 on the same held-out frames (P6 below).
- In the forgetting wave's order (ASS-030; FrozenLake third, after CliffWalking) FrozenLake starts at 0.16 and learns to 0.0125, in 24 of 24 legs.
- Result 3 measured the same ~0.06 level after one CartPole leg alone, a "generic white picture" level. **Reading (H, not yet tested):** after the classic-control games the decoder sits in a basin that predicts a near-generic FrozenLake frame, and more training of the same kind does not leave it; a loss of plasticity rather than too little training. Whether it survives the fixed body is the first question for `port_20261104_replicate_v2`, which repeats this order.

**Forgetting (the tour's own measure).** The harness's `mean_retention`, (start − end) / (start − learned) averaged over games, is **not read**: a game that barely improved sets a seed's mean (dynamics retention 5.88 for Acrobot on a gain of 0.21; −83.9 for CliffWalking on 0.30). The fixed report (below) scores retention only where a leg improved its game by at least 10 % of its start, never the tour's last game, and adds end / learned per game:

| Arm | Reconstruction retention, median (games scored) | End / learned, median | CartPole end / learned | FrozenLake end / learned |
|---|---|---|---|---|
| tour, portable | 0.997 (23/25) | 1.04 | 2.32 | 2.87 |
| tourgrow, portable | 0.995 (23/25) | 1.08 | 2.86 | 1.08 |
| tour, default | 0.995 (21/25) | 1.07 | 2.26 | 1.51 |
| tourgrow, default | 0.996 (23/25) | 1.01 | 2.78 | 3.73 |

- Retention near 1 says each game ends far below where it started; end / learned says how much of the leg's own gain was given back. CartPole, the first game, ends 2.3 to 2.9 times worse than right after its leg in every arm.
- The dynamics error is too noisy at this size to read: fewer than 15 of 25 games qualify, and its end / learned medians run from 2.4 to 6.5.

**P6 (transfer to an unseen game), three seeds per game.** The toured brain starts better on every game in every seed (learning-curve mean 3/3 everywhere; ratio 0.02 to 0.32). At the end of the leg it is better on Acrobot and MountainCar (3/3; end ratio 0.03 to 0.05) and worse on the other four (0/3; CartPole 2.2 x, CliffWalking 1.9 x, Taxi 1.3 x, FrozenLake 62 x). On CartPole the toured brain trained more frames than the fresh one (110,592 against 49,152) and still ended worse. Together with the FrozenLake plateau this reads as the same loss of plasticity (H, untested), but on this body every comparison is also a budget comparison, so no transfer claim is made.

**Issues found and what was done.**

| # | Issue | Cause | Fix |
|---|---|---|---|
| R4-1 | 32 x more world-model training on short-episode games; FrozenLake legs 15 x slower | the episodic body (Result 3, addendum) | Fixed in the code on 2026-11-04. The `_v2` waves, from the fixed snapshot, are now queued and run next (ASS-013 section 19, revision 7c). |
| R4-2 | `mean_retention` explodes on small gains; `retention_by_game` read the last game as 1.0 | the measure, not the brain | `tools/portability_report.py` adds the robust measures beside the old ones (kept as computed); contracts `tests/environments/_portability_report_smoke.py`. Queued on `main` as `port_20261104_rereport_v1` (the v1 waves) and used by `port_20261104_report_v2`. |
| R4-3 | The report hid the training budget | the report | The same tool adds frames and seconds per leg by game and their spread (29 to 36 x in every arm). |
| R4-4 | The wave's estimates were 3.4 and 2.6 times too low | sized from the VM, where a leg took about 5 minutes | The `_v2` estimates are the measured 8.6 h and 3.9 h, an upper bound. The board's forecast from the wave's progress takes over once jobs finish (ASS-013 section 20.2). |
| R4-5 | FrozenLake plateau after the classic-control games | open (H: loss of plasticity) | Not changed. The `_v2` replicate repeats the order on the fixed body; a pre-registered prediction is below. |

**Predictions for `port_20261104_*_v2` (written 2026-11-05, before any `_v2` job ran).**
- **V2-P1.** World-model frames per leg differ by at most 2 x across the six games (they differed by 32 x). A wider spread means the body is still not uniform.
- **V2-P2.** P1, P2, P3 (portable 36/36, falsifier 36/36) and P5 (5/5) pass again.
- **V2-P3.** If R4-5 was overtraining by the per-episode blocks, FrozenLake legs improve in at least 18 of 20 tours. If they still stall near 0.06 in fourth position, the plateau is a property of the brain, and a plasticity diagnostic is proposed to the owner before anything is changed.
- **V2-P4.** Descriptive: P6's end-of-leg comparison, now at equal budgets.

### Result 5 (2026-11-05, `main`, read 19:30 UTC): the `_v2` waves trained nothing, a test-sizing defect of mine

**What ran** (revision 7c, the fixed lifelong body): `port_20261104_tests_v2` passed (14:35 to 14:37). `port_20261104_replicate_v2` ran 14:37 to 15:27 and ended `failed`: 86 of 87 results. `port_20261104_forget_v2` ran 15:27 to 16:31 and finished with 24 of 24 after one restart. `port_20261104_report_v2` did not run (it waits for `replicate_v2`); the same report was run on copies of the result files.

**Failure 1: the out-of-memory killer, twice.**
- 14:44: it killed `portable/transfer_mountaincar_s2` (rc −9, no result). The scheduler's unit failed with `oom-kill` and systemd restarted it at 14:45; the running wave was reattached. That one missing result is the only reason `replicate_v2` is `failed`.
- 15:58: it killed `lm_all/tour_s1`; the unit failed again and restarted at 15:59, and `forget_v2` re-entered and ran all 24 jobs again (the first pass had finished 23).
- **Cause:** four jobs at once on the lifelong body. The unit peaked at 14.1 GB of memory plus 3.8 GB of swap on the 16 GB host. The v1 waves (episodic body) ran four at once without this.

**Failure 2: no leg trained the world model.** In every leg of every tour, transfer and arm, the held-out error after the leg equals the error before it to every printed digit (CartPole 1.1385 → 1.1385, Taxi 0.2688 → 0.2688). P4 reads 0 of 5 in every tour arm, every game "not learning"; P6 reads nothing. V2-P1 (frames within 2 x across games) is met at exactly 256 frames per leg in every game, which is the defect, not the prediction.

**Cause, read from the code and the numbers:**
- The waves shorten a leg to 128 decisions x 2 segments = 256 loop iterations (`tools/portability_wave.py` `BASE`), sized at revision 7 for the episodic body, which trained once per episode on the acting thread.
- The lifelong body trains the world model every `lifelong.wm_train_every` = 250 loop iterations, on the background trainer (`async_wm.enabled: true`, `inference_copy: true`). The trainer trains its own copy and publishes into the acting model every 4 gradient steps and at the end of a block.
- So each leg queues ONE block at iteration 250, the leg ends 6 iterations later, and the harness measures and saves the acting model before the trainer has published anything. The 256 "frames trained" were counted by the trainer, on a copy nobody measured; the next leg resumed the unchanged checkpoint.
- **Whose:** mine. The wave sizing was never revisited when the body was fixed, and the harness had no check that a leg changed anything.

**What still holds on the lifelong body:** P1 (879 keys, 0 differ), P2 (tiny and small), P3 portable 30/30 + 6/6 lossless with the falsifier caught 36/36, P3 default 0/12 as F-2 predicts, P5 portable 5/5. These checks do not depend on training.

**Not read:** the robust forgetting and transfer numbers of these waves. Every leg is untrained, so there is nothing to read.

**The fix (revision 7d, 2026-11-05).** Owner: "yes, go ahead with 7d. Report, Explain, Adjust, Fix, Document, Apply, Test."
- **Reproduced first.** Locally, with the wave's exact settings, a CartPole → Acrobot tour gave CartPole 1.1385265588760376 → the same value and Acrobot 1.1242088079452515 → the same value: the numbers seen on `main`.
- **Harness** (`tools/brain_portability.py`):
  - `PORT_WM_EVERY` sets `lifelong.wm_train_every`;
  - `PORT_ASYNC_WM=0` trains on the acting thread, the lifelong body's synchronous trainer, which is a path of the real loop, so every leg gets the same number of blocks and the measurement sees them;
  - `settle_wm()` waits for a background trainer to publish before a leg is measured. It is a guard on a stuck trainer, not a time limit: on expiry the leg is measured and marked `wm_settled: false`;
  - every leg records `trained` (its error moved at all), and P4 records `untrained_legs`.
- **Waves** (`tools/portability_wave.py`): training every 32 loop iterations, synchronous, about 7 blocks of 16 steps a leg, the same in every game and arm. Three jobs at a time (`PAR_V4`).
- **Report** (`tools/portability_report.py`): an arm with any leg whose error did not move is marked INVALID for P4, forgetting and transfer, in the data and the markdown. Read on the `_v2` results: 30/30 legs untrained in every tour arm and 34/34 in P6, all INVALID. On the v1 results: 0 untrained, valid.
- **Contracts** (`tests/environments/_portability_report_smoke.py`, 7, ALL PASS): F (the untrained check) and G (`trained()`, `settle_wm()` against a queued, a running and a stuck trainer, and the wave sizing). Neither function existed before, so G fails on the old harness.
- **Tested.**
  - Locally, a CartPole → Acrobot → FrozenLake tour with the fix: every leg trained (CartPole 1.1385 → 0.0056, Acrobot 0.0233 → 0.0121, FrozenLake 0.0638 → 0.0451), at 28,672 to 32,768 frames a leg (1.14 x spread, from 32 x), 1.26 GB peak.
  - On `main`, at `nice -n 19` beside `understand_first`: both suites ALL PASS (`_brain_portability_smoke` 14 contracts in 15 s), and a CartPole → Acrobot tour trained (1.1385 → 0.0053, 0.0231 → 0.0123) at 157 and 178 s a leg, 2.0 GB peak.
- **Applied:** `port_20261104_tests_v4`, `_replicate_v4` (6.0 h), `_forget_v4` (2.5 h) and `_report_v4`, queued after `pol_20261102_understand_first` (ASS-013 section 19, revision 7d).

**Predictions for `_v4` (written 2026-11-05, before it ran).** V2-P1 to V2-P4 of Result 4 carry over unchanged, with one addition:
- **V4-P0.** The report marks no arm INVALID: every leg's error moves. If any leg is untrained, nothing else in that arm is read.

### Result 6 (2026-11-07, `main`, revision 7d, read and audited 01:00 UTC): the trained re-run

`replicate_v4` (87 jobs, 0 missing) and its report, from snapshot `port_20261104_code_v4` (the corrected body, synchronous training every 32 iterations). Audited read-only by the results-auditor against the predictions as written; every number recomputed from the `result.json` files.

- **Valid this time.** 0 untrained legs in any arm (0/30 per tour arm, 0/36 in P6); frames per leg within 1.14 x; no restart, no lost job. The 22 `rc=1` jobs are explained: F-2 by design (12 default shifts, 5 default growth tours) and P4 failures.
- **Met:** V4-P0, V2-P1, V2-P2 (P1 879 keys, 0 differing; P2 tiny and small; P3 portable 30/30 + 6/6, falsifier 36/36; P5 portable 5/5, max 1.9e-6, 6 Adam entries widened by design).
- **V2-P3 met as written but hollow:** 18/20 FrozenLake legs "improve" by the harness flag, which counts any decrease; only 10/20 improve by 10 % or more and the median end is 0.062. **The FrozenLake plateau replicates on the fixed body.**
- **P4 not met** (portable tour 4/5, growth tour 3/5): MountainCar in 3 of the 4 seed-4 tours (a seed effect), FrozenLake in two.
- **P6: a toured brain ends WORSE than a fresh one in 18 of 18 runs**, by game: Acrobot 1.05-1.20 x, MountainCar 1.38-1.92, CartPole 2.0-2.7, Taxi 3.3-3.8, CliffWalking 3.9-10.8, FrozenLake 14-66, although the toured brain trained more frames. This reverses Result 4's Acrobot and MountainCar readings. The "toured better AUC 18/18" is nearly automatic (a 2-point curve against a fresh brain starting high) and is not evidence of transfer.
- **Not readable here:** loss of plasticity (no plasticity readings in this snapshot; GOV-024's `pk` stages carry them) and anything on the dynamics measure (ASS-030 Result 4).

What it means: moving the brain is lossless, and every leg learns something, but **a brain that has toured learns a new game worse than a fresh one** at this budget. That is the lifelong-learning gap GOV-024 is aimed at.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-013](ass-013-unattended-test-campaign.md): Unattended test campaign
- [ASS-035](ass-035-lifelong-fixes-protocol.md): Protocol and predictions for the lifelong-learning fixes
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md): Learning forever: the six gaps, plan and record
- [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md): Human-like long-term memory: consolidation, protection and skills, plan
- [GOV-028](../governance/gov-028-simple-to-doom-transfer-and-replay-fix.md): Simple world to Doom: MEM-1 transfer A/B, the replay fix, and MEM-1 on in the continuous run
- [GOV-033](../governance/gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
- [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md): PPO investigation and the policy-learning improvement register
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
