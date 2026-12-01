# Does the world model's latent give the policy memory? The cue T-maze screen

> **Document control:** [ASS-041](../README.md#assurance) · Assurance / protocol · **State:** Protocol, 2026-12-01; built, pre-flight passed; dry run, control and calibration running · **Custodian:** Repository maintainer · Revision history: Git.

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

(none yet)

## 7. Related records

[ASS-037](ass-037-default-path-audit-and-reference-test.md) (hybrid; section 3.6) · [ASS-039](ass-039-progress-and-error-review-2026-11.md) (positive control, three at a time) · [ASS-040](ass-040-learned-replay-mix-screen.md) (the sign lesson, repeatability) · [ASS-007](ass-007-adaptability-evaluation-protocol.md) (claim rule).
