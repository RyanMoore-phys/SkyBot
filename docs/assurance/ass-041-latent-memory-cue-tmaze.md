# Does the world model's latent give the policy memory? The cue T-maze screen

> **Document control:** [ASS-041](../README.md#assurance) · Assurance / protocol · **State:** Protocol and result, 2026-12-01; screen read: P-M3 not met (no memory from the latent at 4,096 decisions) · **Custodian:** Repository maintainer · Revision history: Git.

**Authority.** The owner, 2026-11-30:
- "go with the behaviour question, draft the screen";
- then "approve the T-maze design, build it and the follow through with everything else".

**The question.** [ASS-037](ass-037-default-path-audit-and-reference-test.md) 3.6 showed that `policy.arch: hybrid` (its own CNN beside the detached world-model latent [h, z]) learns ViZDoom `basic`, and that `hybrid` with `latent: false` ties it exactly. Whether the latent ADDS memory is untested.
- The policy's CNN sees ONE frame (`in_channels=3`, no frame stack).
- So h, the world model's recurrent state, is the only memory the policy can have.
- No existing map can answer this:
  - `basic` and `defend_the_center` show everything on screen;
  - `my_way_home` is out of reach within the budget;
  - the minimal worlds keep every object visible.

## 1. What was built (tools only; nothing in `developmental_ai/` changes)

**`tools/reftest/cue_tmaze_env.py`, a gymnasium env.** It is registered as `cue_tmaze_env:CueTMaze-{hidden,visible}-v0` and run through the positive control's harness (`RefGymAdapter`, `probe.py tour`). Nothing live imports it.
- **Grid.** 10 x 10 cells of 8 pixels; a corridor x = 5, y = 2..6; an arm y = 1, x = 2..8.
- **Start and ends.** The agent starts at (5, 6). The ends are LEFT (2, 1) and RIGHT (8, 1), drawn alike.
- **Cue.** The bottom wall row is RED or BLUE on the reset frame only (`hidden`), or the whole episode (`visible`). RED means LEFT.
- **Score.** +1 for the right end, -1 for the wrong end; either ends the episode, and the reached end is drawn green or red on the last frame. A timeout (60 steps) scores 0.
- No deaths. The cue is never in `info` before the episode ends.

**Suite `tests/environments/_cue_tmaze_smoke.py` (A to F):**
- **A.** A remembering agent scores +1 always.
- **B.** A current-frame agent scores about 0 on `hidden` (falsifier: +1 on `visible`).
- **C.** Junction frames are pixel-identical for red and blue on `hidden`, and differ only in the cue rows on `visible`.
- **D.** The episode-end rules hold.
- **E.** A random policy scores about 0, and reaches an end in 15 to 35 % of episodes.
- **F.** The scorer's signs are right on a planted case, and the swap reverses them.

**Also built:**
- the wave `tools/reftest/cue_wave.sbatch` (cluster copy `rw/`; modes calib, dry, full);
- the reader, check and scorer `tools/reftest/cue_check.py`. Every comparison key there is "positive = better", the owner's ASS-040 recheck lesson.

**Code tree.** `cue_20261130_code` = `mix_20261130_code` + these files (and `mix_check.py` with its signed key). `diff -rq` against the parent shows only them.

**One change from the approved draft, made before any run.**
- The draft's maze (a 7-step corridor, 4-step arms, 40-step timeout) let a random policy reach an end in only 1.4 % of episodes (simulated; 2 % measured by contract E). PPO would see almost no reward early.
- The maze was shortened to a 5-step corridor and 3-step arms with a 60-step timeout. A random policy now reaches an end in 23 %.
- The cue now shows on the reset frame only, so at least 4 frames without the cue come before the junction (the draft said 5). That is still more than the single frame the policy's CNN sees.

## 2. Arms (all `hybrid`, the score paid as a diagnostic reward, ADR-011)

| Arm | Cue | Latent | Seeds |
|---|---|---|---|
| `vis_lat` | visible | on | 1-3 |
| `vis_nolat` | visible | off | 1-3 |
| `hid_lat` | hidden | on | 1-3 |
| `hid_nolat` | hidden | off | 1-3 |
| `hid_lat_aa` | hidden | on | 1001-1003 (the A/A twin) |

- This harness repeats exactly per seed (jobs 304 and 326), so the twin uses other seeds.
- The memory effect is the INTERACTION: (`hid_lat` - `hid_nolat`) - (`vis_lat` - `vis_nolat`).

**Measure.** The mean episode score of the last tenth of episodes (+1 / -1 / 0). Also recorded: the goal rate, and the correct rate among reached ends.

## 3. Order and budget

1. Suite pre-flight on `main`.
2. Dry run (4 segments of every arm, seed 1). `cue_check.py dry` must pass:
   - at least 10 episodes per arm, and at least 95 % of the budget reached;
   - both ends reached;
   - the run log's `latent=` matches each arm;
   - the twin is not a copy.
3. Positive control `posctl.sbatch` on `cue_20261130_code`.
4. **Calibration:** `vis_lat` seed 1 at 16,384 decisions. **Screen budget** = the first eighth of the run at which the last-tenth score passes +0.5, times 2 (the hidden cue is harder), capped at 16,384. If it never passes +0.5, the screen runs at 16,384 and P-M1 decides.
5. **Screen:** 15 runs on `main` only, 3 at a time.
6. Seeds 4 and 5 only if P-M3 leans favourably.

## 4. Predictions (written 2026-12-01, before any result)

- **P-M0 (environment).** Contracts A to F pass. Met in pre-flight; see section 5.
- **P-M1 (learnable).** `vis_lat` and `vis_nolat` both reach a last-tenth score above +0.5 in at least 2 of 3 seeds. If not, stop: the task is too hard for this learner at this budget, and it says nothing about memory.
- **P-M2 (memory is needed).** `hid_nolat`'s last tenth stays within +/-0.3 of 0 in at least 2 of 3 seeds. If it scores higher, the env leaks the cue: stop and fix the env.
- **P-M3 (the question).** `hid_lat` ends above `hid_nolat` by more than the A/A spread (max |`hid_lat_aa` - `hid_lat`|) in at least 2 of 3 seeds, with its own last tenth above +0.3.
  - Low-to-moderate confidence: the world model is trained to predict frames and reward, so it carries the cue only if the outcome frame and its reward head make that pay.
- **P-M4 (not just more features).** The interaction is positive in at least 2 of 3 seeds.
- **If P-M3 fails:** does h HOLD the cue (a linear probe from h at the junction to the cue colour), or hold it while the policy ignores it? That probe is built only if needed.

## 5. Pre-flight record

- **Local** (the env suite only, pure Python, no training): A to F pass after the resize.
  - Before the resize, contract E read a 2 % goal rate, which is what prompted the change.
  - My first test edit did not apply (a match string had two spaces where the file had one), so that run used the old 7-step plan. It was found and applied, and the suite was rerun.
- **Lint** (`stage_lint.py` against a `mix_20261130_code` parent copy) passes.
  - The `keys` rule flagged five keys that `cue_check.py` builds itself (its seed table, its result dict). They are marked `# lint: key-ok`, the rule's documented escape.
- **Pre-flight on `main`** (`/workspace/experiments/cue_preflight_tree_v1`, 2026-12-01 06:16 UTC): `_cue_tmaze_smoke` ALL PASS in 2 s.
- **Cluster jobs:** 335 (dry, 5 arms), 336 (positive control), 337 (calibration, after the dry run passes).

## 6. Results

**Dry run (job 335, the 5 arms at seed 1, 1,024 decisions each): `cue_check.py dry` PASS.**
- Every arm's run log shows the latent setting it needs.
- Outcomes -1, 0 and +1 were all seen.
- The A/A twin is not a copy.
- Peak RSS was 3.52 to 3.54 GB.

**Positive control (job 336, `posctl` on `cue_20261130_code`): PASS.**
- First tenth -125.57, last tenth +52.17, identical to jobs 304 and 326.
- Peak RSS was 4.14 GB.

**Calibration (job 337, `vis_lat` seed 1, 16,384 decisions, 1,452 episodes).** Last-tenth score at each eighth of the run:

| Decisions | 2,047 | 4,095 | 6,143 | 8,191 | 10,238 | 12,286 | 14,334 | 16,382 |
|---|---|---|---|---|---|---|---|---|
| Last tenth | +0.63 | +1.00 | +0.78 | +0.90 | +0.86 | +0.86 | +1.00 | +1.00 |
| Goal rate | 0.63 | 1.00 | 0.93 | 0.97 | 1.00 | 0.99 | 1.00 | 1.00 |

- The score first passes +0.5 at 2,047 decisions. By the rule of section 3 (x 2, cap 16,384), the **screen budget is 4,096 decisions (16 segments)**.
- **Stated now, before the screen's results:** this is short. If P-M3 fails at 4,096, a longer budget is a separate, new question, not a rescue of this screen.
- **Memory.** Peak RSS was **4.97 GB** under a 4,300 MB request: Slurm does not enforce `--mem`.
  - At 4,096 decisions, the expected peak is about 3.8 GB (3.5 GB at 1,024, 4.1 GB at 8,192), so 3 at a time fits.
  - The positive control (4.14 GB) goes back to 5,000 MB (CLAUDE.md section 1).

**Screen.** Job 342, 15 runs at 4,096 decisions, 3 at a time on `main`, queued 06:59 UTC.
- 15 of 15 exited with rc 0, reaching 4,044 to 4,096 decisions (146 to 282 episodes).
- The highest peak RSS was 4.07 GB.
- Scored by `cue_check.py score`; every comparison is positive = better.

Last-tenth score (+1 right end, -1 wrong end, 0 timeout), with the last tenth's goal rate in brackets:

| Arm | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| `vis_lat` | +1.00 (1.00) | +1.00 (1.00) | -0.13 (0.13) |
| `vis_nolat` | +0.82 (0.89) | +0.81 (1.00) | +0.58 (0.90) |
| `hid_lat` | 0.00 (0.00) | -0.07 (0.07) | 0.00 (0.00) |
| `hid_nolat` | -0.22 (0.44) | 0.00 (0.27) | -0.06 (0.29) |
| `hid_lat_aa` (seeds 1001-1003) | -0.25 (0.75) | 0.00 (0.00) | 0.00 (0.00) |

**Predictions, scored as written:**
- **P-M1 met.** Both visible arms are above +0.5 in at least 2 of 3 seeds. `vis_lat` seed 3 did not learn (-0.13, 13 % goals), although the calibration seed learned at this budget.
- **P-M2 met.** `hid_nolat` stays within +/-0.3 of 0 (-0.22, 0.00, -0.06). The env does not leak the cue.
- **P-M3 NOT met.** `hid_lat` against `hid_nolat`: +0.22, -0.07, +0.06, against an A/A spread of 0.25. `hid_lat`'s own last tenth is 0.00, -0.07, 0.00, never above +0.3.
  - **At 4,096 decisions the latent gives the policy no usable memory of the cue.**
- **P-M4 is "met" by the scorer (interaction +0.04, -0.26, +0.77), but it is moot.**
  - Its positive seed 3 comes from `vis_lat` seed 3 failing, not from any hidden-cue gain.
  - With P-M3 failed, there is no memory effect for P-M4 to qualify.

**An observation, not explained.** With the cue hidden, the latent arms stopped going to either end: their last-tenth goal rate is 0 % in 4 of 6 runs (including the A/A twin), against 27 to 44 % for `hid_nolat`.
- A guess scores 0 on average, and so does a timeout.
- Why the latent arms settled on timeouts while the no-latent arm kept guessing is not established. It is recorded as seen.

**What this does and does not show:**
- **Shown, at this budget:** a policy that reads the world model's latent does not use it to remember a cue it saw 4 or more frames earlier.
- **Not shown:**
  - whether h HOLDS the cue (the world model may carry it while the policy cannot use it, or may not carry it at all);
  - whether a longer budget changes this. As written in section 6 before the screen, a longer budget is a new question.
- **Next, per section 4:** the linear probe from h to the cue.
  - The screen's runs did not keep their brains (the job's work folder is deleted), so the probe needs new runs that save them.
  - It is the owner's decision.

## 7. Related records

[ASS-037](ass-037-default-path-audit-and-reference-test.md) (hybrid; section 3.6) · [ASS-039](ass-039-progress-and-error-review-2026-11.md) (positive control, three at a time) · [ASS-040](ass-040-learned-replay-mix-screen.md) (the sign lesson, repeatability) · [ASS-007](ass-007-adaptability-evaluation-protocol.md) (claim rule).
