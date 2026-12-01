# Learned replay mix (IMP-50, smallest version): build, pre-flight and screen

> **Document control:** [ASS-040](../README.md#assurance) · Assurance / protocol · **State:** Protocol and result, 2026-11-30; screen and falsifier read: no claim for the learned mix (futility stop); switch stays default off · **Custodian:** Repository maintainer · Revision history: Git.

**Authority.** The owner, 2026-11-30:
- "go with the small IMP-50, build it";
- the draft it answers proposed a smaller first step than [GOV-033](../governance/gov-033-training-memory-plan.md) section 3's order (IMP-52 and IMP-53 first).

**Noted with the owner before the build:**
- This is a world-model (replay) test. The standing rule says "policy-side gaps before more replay experiments".
- GOV-033 makes no behavioural prediction for it, and none is made here.

## 1. What was built (one difference, default off)

**The switch.** `world_model.replay_mix: {mode: fixed | bandit | bandit_shuffled, levels: [0.0, 0.25, 0.5, 0.75], explore: 0.1, min_share: 0.05, window_rows: 256}`.
- `fixed`, the shipped default, builds nothing.
- The module is `developmental_ai/world_model/replay_mix.py`.

**The bandit.**
- Before each world-model block, the trainer picks MEM-1's new-data share ([GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) section 11) from `levels`.
- Every level is played once first, in a seeded random order. After that the pick is a softmax over each level's mean credited gain, mixed with `explore`, and floored at `min_share` by water-filling.
- The gain of a block is log(held-out loss before / after), on ONE window read before the block and scored again after it.
- `bandit_shuffled` credits each gain to a random level. It is the falsifier, GOV-033 P-TM-6.

**The outcome window must be untrainable.**
- Bandit modes refuse to start unless `world_model.heldout_reserve` is an integer ([GOV-029](../governance/gov-029-implementation-plan-from-ass-033.md) IP-2).
- The leg result records the reserve's leak counter (`heldout_reserve.in_reserve`).

**Wiring.**
- In the loop (`developmental_loop.py`), the bandit is built after the reserve, chosen and credited in `_train_world_model`, and counted in a `replay/mix:` report line.
- `_mix_heldout_window` and `_mix_heldout_loss` do the reading.
- Both sampling paths read the share it sets; the `BackgroundSampler`'s copy is updated before each block.
- Neither stepping body is touched.

**Harness** (`tools/brain_portability.py`):
- a per-arm `world_model` overlay (`ARM_SPECS[arm]["wm"]`, applied only to held-out legs);
- the arms `mixr_*` and the command `mixbandit`;
- `mix_bandit` and `heldout_reserve` in each leg result.

**Not reward.** Nothing enters the policy's income.

**Code tree.** `mix_20261130_code` = `dl_20261129_code` + these files. `diff -rq` against the parent shows only them.

## 2. Screen design

**Harness.** MEM-1's held-out experiment: a tour of CartPole, Acrobot and MountainCar, then held-out CliffWalking from each arm. One job is one seed, with one shared tour. The wave is `tools/reftest/mix_wave.sbatch` (cluster copy `rw/`).

**Sizing.**
- As the MEM-1 wave: 128-decision segments, 2 per leg, synchronous.
- **One deviation, in every arm:** 4 world-model iterations every 8 steps instead of 16 every 32.
  - The training per leg is the same, in 4 x as many blocks.
  - At 16/32 a held-out leg has about 8 blocks, and a 4-level bandit spends 4 of them on its first round.

**Nodes.** `main` only (its GPU; never mixed with CPU nodes), 3 at a time.

| Arm | Role |
|---|---|
| `mixr_full` | control |
| `mixr_full_aa` | A/A twin (leg seed + 1000), measured in the same job |
| `mixr_nds50_w256` | MEM-1 hand-set at 50 %, the known positive (ASS-030 Result 6: 5 of 5, about 2.9 x) |
| `mixr_bandit` | IMP-50 |

All four arms set `heldout_reserve: 0`, so the reserve is not a difference.

**Measure.** log(end error of the control / end error of the arm) on the held-out game. It is the MEM-1 report's measure (`tools/newshare_report.py`), and positive means better. Scored by `tools/reftest/mix_check.py score`.

**Order:**
1. Suites (pre-flight on `main`).
2. Dry run (`mix_check.py dry` must pass: every arm moved, the bandit played at least 2 blocks and at least 2 levels and credited at least 1, MEM-1 drew rows, and the reserve leak is at most 1 % of windows).
3. Positive control `posctl.sbatch` on `mix_20261130_code`.
4. Screen, seeds 1 to 3.
5. Seeds 4 and 5, plus the `bandit_shuffled` falsifier, only if P-IM-2 leans favourably.

## 3. Predictions (written 2026-11-30, before any result)

- **P-IM-0 (instrument).** In every seed the bandit uses at least 2 levels, and MEM-1 draws at least 80 % of what it asks.
- **P-IM-1 (gate).** `mixr_nds50_w256` beats the control in 3 of 3 seeds beyond the A/A spread (max |log(aa / control)|). If not, stop: the tree or the harness is broken, and nothing is read.
- **P-IM-2 (the question).** The bandit ends below the control in at least 2 of 3 seeds.
  - If so: seeds 4 and 5 run with the shuffled falsifier.
  - Then the claim rule applies: 4 of 5 beyond the t-adjusted A/A floor, with a positive mean (ASS-007 Amendment 10).
  - Otherwise: futility stop.
- **P-IM-3 (how much).** The bandit's end error is within 1.5 x of the hand-set 50 % in at least 2 of 3 seeds. Low-to-moderate confidence.
- **P-IM-4 (price).** The old games' mean end / learned is at most 1.5 x the control's in every seed.
- **Risk.** If a block's gain is mostly noise, the mix wanders, P-IM-2 fails, and the shuffled falsifier would match it. That would argue for IMP-52 before any further IMP-50 work.

## 4. Pre-flight record

**The cold review** (a fresh code reviewer, change-preflight section 7), before any run. Findings, recorded before the fixes:
- **Bug:** the probability floor did not hold after renormalisation (0.0491 against 0.05; contract C would fail). Fixed by water-filling.
- **Risk:** with the async trainer, the before and after readings could score different windows. Fixed: one window per block.
- **Risk:** the first round in a fixed order gave level 0.0 the early, fastest-falling loss. Fixed: a seeded random order.
- **Risk:** the replay's "every start" fallback can train on the held-out window. The leak is now recorded and refused by the dry-run check.
- **Nits:**
  - The window length now uses the training default.
  - Contract F reads only the source text, so G now asserts the exact refusal message.
  - D's threshold is now "at least 2 x any other level".
- Not fixed, recorded: a block stopped early leaves prefetched batches at the previous level (only on a stop request).

**Pre-flight 1** (`/workspace/experiments/mix_preflight_tree_v1`, 20:10 to 20:12 UTC):
- `_replay_mix_smoke` FAILED contract C (0.0491), exactly as the review predicted.
- The other three suites passed (`_new_data_share_smoke`, `_heldout_reserve_smoke`, `_brain_portability_smoke`).
- In this run, contract G on `main` (a real leg) played 10 blocks and all 4 levels, and MEM-1 drew 50 of the 68 rows it asked for.

**Pre-flight 2** (tree v2, fixes in, 20:13 to 20:15 UTC): 4 of 4 suites passed.
- Contract G's tiny leg starts from an empty brain. There the leak counter read `in_reserve` 49 of 256 windows, so the fallback does fire in small buffers.
- The screen's legs start from a full toured replay, and the dry-run check decides.

**Defect of the R-3 lint, recorded.** Rule `pruned` matched `math.log(` as a log file in `mix_check.py`. The pattern was narrowed, and contract I gained a case and its falsifier. `_stage_lint_smoke` passed on `main` (tree `r3_preflight_tree_v2`).

**Dry run and positive control.** Slurm jobs 325 (dry, seed 1) and 326 (`posctl` on `mix_20261130_code`). Results are appended below.

## 5. Results

**Dry run (job 325, seed 1, one segment per leg): `mix_check.py dry` PASS.**
- The bandit played 16 blocks and all 4 levels, and credited every block.
- The reserve leak was **0 of 513 windows** (186 starts refused), so the fallback did not fire from a toured replay.
- MEM-1 drew rows in both share arms.
- Peak RSS was 3.67 GB.
- Its end errors come from a one-segment leg and are not read.

**Positive control (job 326, `posctl` on `mix_20261130_code`): PASS.**
- First tenth -125.57, last tenth +52.17, identical to job 304 on the parent tree. With the switch off, the new tree behaves as the parent did.
- Peak RSS was 4.10 GB, inside the 4,300 MB request but within 5 % of it.

**Screen.** Job 327, seeds 1 to 3, all three at once on `main`, 20:33 to 20:43 UTC (about 10 min).
- All three runs exited with rc 0, with peak RSS 3.65 to 3.68 GB.
- Each bandit played 32 blocks, all 4 levels, and skipped none.

Per seed, log(end error of the control / end error of the arm) on CliffWalking (positive = better than the control):

| Seed | A/A twin | MEM-1 50 % | Bandit | Bandit against MEM-1 50 % (log ratio of end errors) | Old games, bandit / control |
|---|---|---|---|---|---|
| 1 | -0.18 | +0.58 | +0.59 | -0.01 | 1.37 |
| 2 | -0.56 | +0.77 | +0.31 | +0.47 | 1.05 |
| 3 | +0.12 | +0.94 | +0.69 | +0.25 | 1.15 |

**Predictions, scored as written:**
- **P-IM-0 met.** The bandit used 4 levels in every seed, and MEM-1 drew 100 % of what it asked.
- **P-IM-1 met.** MEM-1 at 50 % beats the control beyond the A/A spread (0.56) in 3 of 3 seeds. Seed 1 is only just beyond it.
- **P-IM-2 leans favourably.** The bandit ends below the control in 3 of 3 seeds, 2 of them beyond the A/A spread.
- **P-IM-3 met.** The bandit is within 1.5 x of MEM-1 50 % in 2 of 3 seeds (0.99, 1.60 and 1.28 x).
- **P-IM-4 met.** The price is 1.05 to 1.37 x.

**Read with care, written before the falsifier ran.** In 32 blocks the bandit barely concentrated.
- Its final probabilities are at most 0.37.
- The share it actually played averaged 0.41, 0.48 and 0.34 by seed. A uniform random choice among the levels averages 0.375.
- So its gain may be "any MEM-1 share helps", not "the record picked the right share".
- The A/A spread from 3 seeds is wide (0.56).
- By the screen rule the bandit earns seeds 4 and 5 and the shuffled falsifier.
- Job 330 runs seeds 1 to 5 with the `mixr_bandit_shuffled` arm, in its own folders (`runs/mixf_*`).
- **If the shuffled bandit matches the bandit, the claim is "a share helps", which MEM-1 already showed, and IMP-50 adds nothing.**

**Falsifier wave (job 330, seeds 1 to 5, all five arms, `runs/mixf_*`, 20:44 to about 21:05 UTC).**
- 5 of 5 exited with rc 0, with peak RSS 3.63 to 3.75 GB.
- The scorer's first read failed: my own pipe fed the jobs' `rc=` lines into the JSON reader. It was read again directly, and no data was affected.

| Seed | A/A | MEM-1 50 % | Bandit | Shuffled bandit | Bandit against shuffled |
|---|---|---|---|---|---|
| 1 | +0.66 | +1.16 | +1.25 | +0.65 | +0.60 |
| 2 | +0.19 | +0.81 | +0.80 | +0.08 | +0.72 |
| 3 | -0.20 | +0.45 | +0.54 | +0.54 | -0.00 |
| 4 | +0.17 | +1.10 | +0.73 | +0.70 | +0.03 |
| 5 | -0.24 | +0.95 | +0.71 | +0.69 | +0.02 |

**Claim rule** (`power_plan.kofn_verdict`, `floor_rule="t"`, family 2):
- The A/A SD is pooled over all 8 A/A readings of this tree (3 in the screen, 5 here): SD 0.37, df 7, floor 0.24.

| Comparison | Seeds beyond the floor | Mean | Claim |
|---|---|---|---|
| Bandit against the control (screen seeds 1 to 3, plus seeds 4 and 5) | 5 of 5 | +0.61 | CLAIM |
| Bandit against the control (this wave, seeds 1 to 5) | 5 of 5 | +0.80 | CLAIM |
| **Shuffled bandit against the control** | 4 of 5 | +0.53 | **CLAIM** |
| **Bandit against the shuffled bandit (P-TM-6)** | 2 of 5 | +0.27 | **no claim** |

**Verdict.**
- **The falsifier meets P-IM-2 itself, so the gain is from mixing, not from the record.**
  - A bandit whose credit is random beats the control as well as the learning bandit does in 3 of 5 seeds.
  - The learning bandit is ahead of it only in seeds 1 and 2.
  - The bandit is no better than MEM-1 hand-set at 50 %: bandit against MEM-1 50 % is -0.08, +0.01, -0.09, +0.37, +0.24.
- **What holds is MEM-1's own effect** (a share of the newest rows helps a new game). The learned choice of the share adds nothing measurable.
- **IMP-50 stops here (futility).** The switch stays in the code, default off.
- The pre-registered risk came true: one block's held-out gain on one window is too noisy to steer a 4-level choice in 32 blocks.
  - Final probabilities never rose above 0.42.
  - By GOV-033 and section 3 of this protocol, any further IMP-50 work needs IMP-52 (a better outcome signal) first. That is the owner's call.

**Two further readings, recorded:**
- **The same seed does not repeat on this GPU.** Seed 1's A/A read -0.18 in the screen and +0.66 here. Its bandit read +0.59 and +1.25. The trees, seeds and arms were identical; only the job differed.
  - The GPU path is not deterministic (CLAUDE.md's "a CPU tour is deterministic" holds only on CPU).
  - Seeds therefore count as independent draws, and a rerun is not a check.
- P-IM-1 as written for 5 seeds: MEM-1 at 50 % is beyond this wave's A/A spread (0.66) in 4 of 5 (seed 3: +0.45). The tree is not broken: it is beyond the pooled floor (0.24) in 5 of 5.

**Recheck and two corrections (2026-11-30, after the read).** A second pass recomputed every figure from the raw `result.json` of `runs/mix_*` and `runs/mixf_*`. Nothing was re-run, and nothing above is edited.
- **Confirmed.** Every table entry matches the raw files. The claim-rule verdicts are the same with family 2 or 3.
- **Correction 1, a sign.** The screen table's column "Bandit against MEM-1 50 %" and the five readings in the verdict are log(bandit end error / MEM-1 50 % end error), as `mix_check.py` writes them (`bandit_over_nds50_log`). There, positive means the bandit is WORSE, the opposite of this document's "positive = better".
  - In this document's convention the readings are: screen +0.01, -0.47, -0.25; falsifier wave +0.08, -0.01, +0.09, -0.37, -0.24.
  - The bandit is ahead of MEM-1 50 % beyond the floor (0.24) in 0 of 5 seeds; it is behind by 0.37 and 0.24 in seeds 4 and 5.
  - The verdict ("no better than MEM-1 hand-set") stands. P-IM-3 was scored on the ratio itself and is unaffected.
- **Correction 2, "the GPU path is not deterministic" is broader than the evidence.**
  - The positive control on the same GPU repeats exactly: jobs 304 and 326 are identical episode by episode on each stream (582 episodes; only the order in which the two streams' lines were written differs).
  - Here, same-seed runs already differ at the end of the first tour leg (seed 1, CartPole: 0.00602 against 0.00585) from an identical start (1.1385).
  - Both harnesses report the same non-deterministic CUDA operation (`grid_sampler_2d_backward_cuda`, the world model's flow residual; the loop sets `use_deterministic_algorithms(True, warn_only=True)`). A likely reading, not tested: the control's discrete outcomes absorb last-bit differences, while this harness's continuous world-model error amplifies them.
  - So what is shown is that THIS harness's measure does not repeat per seed; the cause is not established. The working rule stands: seeds are independent draws, and a rerun is not a check.
  - How sensitive the measure is: those differences alone moved seed 1's control end error from 0.0075 to 0.0130 (log 0.55). That sensitivity is much of the A/A SD of 0.37.

## 6. Related records

[GOV-033](../governance/gov-033-training-memory-plan.md) (the design) · [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) (MEM-1, the harness) · [ASS-030](ass-030-lifelong-memory-protocol.md) (MEM-1's result) · [ASS-039](ass-039-progress-and-error-review-2026-11.md) (the positive control, three at a time) · [ASS-007](ass-007-adaptability-evaluation-protocol.md) (claim rule).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-041](ass-041-latent-memory-cue-tmaze.md): Does the world model's latent give the policy memory? The cue T-maze screen
<!-- backlinks:end -->
