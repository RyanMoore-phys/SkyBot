# Does the world model's latent give the policy memory? The cue T-maze screen

> **Document control:** [ASS-041](../README.md#assurance) · Assurance / protocol · **State:** Protocol and result, 2026-12-01; screen read: P-M3 not met (no memory from the latent at 4,096 decisions); section 8.2: at 16,384 neither the score (P-M5) nor h (P-M6) shows the cue, and in 8 of 9 brains the cue never reaches h even when visible · **Custodian:** Repository maintainer · Revision history: Git.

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

## 8. The h-probe and the 16,384-decision wave (owner 2026-12-01: "go ahead with the 16k wave and the probe")

Written before any run of this section. One wave answers two questions: does a longer budget change P-M3, and does h hold the cue?

**Wave** (`cue_wave.sbatch MODE=keep`, tree `cue_20261201_code` = `cue_20261130_code` + `tools/reftest/cue_hprobe.py`, evaluation only):
- the hidden-cue arms only: `hid_lat`, `hid_nolat`, `hid_lat_aa` (seed + 1000), 3 seeds each, 16,384 decisions, into `runs/cuek_*`;
- each run keeps its trained brain (`tour/brain`, replay dropped);
- `main` only, 2 at a time (peaks reach ~5 GB at this length; `--mem=6000`).

**Probe** (`tools/reftest/cue_hprobe.py`; `MODE=probe`):
- loads the kept brain through the run's own harness, then walks the shortest path to the junction (5 "up" moves, the same for both cues) 400 times;
- at each delay d = 0..5 fits a linear probe (L2 logistic regression, 5-fold cross-validated) to the cue from the encoder's output, the posterior logits and h;
- h_d is computed before frame d is seen, so h_1 is the first h that can hold the cue, and h_5 (the junction) holds it only by memory;
- chance is measured, not assumed: the 95th percentile of the h probe on 20 label shuffles (`h_floor`);
- the same architecture untrained is probed as a reference (`hprobe_untrained.json`).

**Instrument checks** (each must hold, or the probe's reading of that brain is void):
- the encoder reads the cue on the cue frame: `enc_acc` at d = 0 >= 0.9;
- all 400 walks reach the junction with the episode still open;
- the brain was restored (`world_model` in `restored`);
- contract G (planted data: 0.882 when one unit of 64 carries the cue; 0.470 against a 0.559 floor when none does);
- **h takes up frame content at all** (added 2026-12-01 after the dry run, before any wave brain was probed).
  - The dry brain (4 segments) read the cue perfectly in the posterior at d = 0, yet h_1 was at chance. If h ignores the frame altogether, "h does not hold the cue" says nothing about memory.
  - So every kept `hid_lat` brain is also probed on the VISIBLE maze (`PROBE_VAR=visible`, `hprobe_visible.json`), where the cue is on every frame.
  - There `h_acc` at d = 5 must reach 0.9. A brain that fails this has an h that does not carry what the frame shows, and its hidden-maze reading is void as a memory test (it is then a finding about h itself).

Local pre-flight, untrained brain, 200 walks:
- `enc_acc` 1.0 at d = 0, chance (0.455) from d = 1, so the frames do not leak the cue;
- `h_acc` at chance at every delay.

The first local run's check read h and the sampled z at d = 0. It failed by design (h_0 comes before the frame; z is a sample), so the check was moved to the encoder before any wave.

**Predictions:**
- **P-M5 (longer budget).** P-M3's rule at 16,384 decisions. Low confidence: section 6 saw no lean at 4,096.
- **P-M6 (does h hold the cue at the junction).** In the `hid_lat` brains, `h_acc` at d = 5 exceeds `h_floor` by 0.10 in at least 2 of 3 seeds. Moderate-to-low confidence: only the reached end's colour, 6+ frames later, rewards carrying it.
- **Reading:**
  - **P-M6 met and P-M5 not:** the world model carries the cue and the policy does not use it. The next work is policy-side (how the hybrid policy reads the latent).
  - **P-M6 not met:** the world model does not carry the cue that far. Look at the decay: `h_acc` at d = 1 says whether it ever enters h. The next work is the world model's objective, not the policy.
- `hid_nolat` brains are probed too. Their world model trains the same way, so this checks whether the policy's use of the latent changes what h holds.

### 8.1 Dry run and the probe's instrument (2026-12-01; jobs 365, 366, 368)

**Dry run** (`hid_lat` seed 1, 4 segments = 1,024 decisions, `runs/cuekdry_hid_lat_s1`):
- Peak 3.5 GB; kept brain 82 MB.
- The world model and policy were restored by the probe; all 400 walks reached the junction.
- `enc_acc` was 1.0 at d = 0 and chance after it, both hidden and visible as designed.

**`h_acc` was at chance at every delay, even on the VISIBLE maze** (d = 5: 0.48 against a 0.553 floor), although the posterior logits read the cue at 1.0 there.
- So the h-takes-up-frame-content control (section 8) fails on a 1,024-decision brain.

**Why, measured on an untrained brain** (local, 2,000 visible-maze walks, nearest-centroid and logistic probes):
- the posterior's probabilities differ by at most 0.003 between red and blue (read perfectly by a probe, since they are deterministic);
- the z the GRU receives is a sample from them, and z is at chance (0.49 / 0.52), so h is at chance too (0.51 / 0.53);
- the probe has power here; the cue is lost at the stochastic sample.

**What this means for the wave:** h can carry the cue only if training sharpens the posterior on the 8-pixel cue row. The visible-maze control on each 16,384-decision brain is the test of that. A brain that fails it is read as "the cue never reaches h", not as "h forgets".

**Positive control** `posctl` on `cue_20261201_code`: job 367. **Wave:** keep 369, probe 370, visible probe 371 (`aftercorr`, each probe after its own run).

### 8.2 Result (2026-12-01; jobs 367, 369, 370, 371)

All 27 jobs ended `rc=0`. The positive control 367 passed (-125.57 -> +52.17, an exact repeat of the earlier controls). Peaks
4.92-5.00 GB per run at 16,384 decisions. Every probe's instrument checks held: `enc_acc` 1.0 at d = 0, 400 of 400 walks at
the junction, 5 components restored in each trained brain.

**P-M5 (longer budget): not met.** `cue_check.py score runs --prefix cuek` (last tenth; `_better` = first arm higher):

| seed | `hid_lat` | `hid_nolat` | `hid_lat_aa` | lat - nolat | A/A - lat |
|---|---|---|---|---|---|
| 1 | +0.160 (goal 0.88, right 0.59) | -0.014 (0.81, 0.49) | +0.078 (0.83, 0.55) | +0.174 | -0.082 |
| 2 | 0.000 (goal 0.00) | +0.062 (0.65, 0.55) | +0.016 (0.46, 0.52) | -0.062 | +0.016 |
| 3 | 0.000 (goal 0.00) | 0.000 (0.22, 0.50) | 0.000 (goal 0.00) | 0.000 | 0.000 |

- A/A spread 0.082. One seed beats it (+0.174), and its score (+0.16) is under P-M3's 0.3 bar: 0 of 3 qualify.
- Three of nine runs (two `hid_lat`) ended reaching no end at all in their last tenth (every episode a timeout, score 0). With
  the cue unread, both ends pay 0 on average, so a timeout costs nothing: avoiding the ends is as good as guessing.

**P-M6 (does h hold the cue at the junction): not met.** `h_acc` at d = 5 against `h_floor`, hidden maze: `hid_lat` 0.50/0.51,
0.50/0.54, 0.49/0.58; `hid_nolat` 0.51/0.52, 0.53/0.54, 0.46/0.49; A/A 0.47/0.54, 0.50/0.53, 0.46/0.52. No h at any delay
d = 1..5 in any of the nine brains reads the cue above its floor; the untrained references read the same.

**The visible-maze control (h takes up frame content): met in 1 of 9 brains.**
- `hid_lat` seed 2: `h_acc` 0.52 at d = 1, then 0.92, 0.92, 0.98, 1.00 at d = 2..5 (floors 0.53-0.56). Its h does carry a cue
  that stays on screen, from the second frame on.
- The other eight: chance at every delay (d = 5: 0.46-0.53), although their posterior logits read the cue at 1.00 at every d.
- So for eight brains the hidden-maze null is void as a memory test (section 8 rule): it says the cue never reaches h at all.
  For the one brain where it can be read (`hid_lat` s2), a cue shown for one frame does not reach h (d = 1: 0.52; d = 5: 0.50),
  while the same cue shown on every frame does by d = 2.

**Reading** (section 8's rules): P-M6 not met, so the next work is the world model's objective, not the policy.
- The dry run's diagnosis holds after 16x the training: the posterior keeps the cue in its probabilities but not sharply enough
  to survive the categorical sample, so z, and through it h, see the cue at chance in 8 of 9 brains. The cue is 8 pixels of a
  frame the world model is trained to reconstruct; nothing in its loss rewards sharpening on so small a region, and in the
  hidden maze the cue is also unpredictable from the past, which the KL term penalises encoding.
- This is a finding about the RSSM at this scale, not about memory: h cannot remember what it never receives.
- Not tested here, and not claimed: whether h would hold a one-frame cue that DID reach z; whether a longer budget would sharpen
  the posterior (16x did not, in 8 of 9).

**Follow-up:** the screen this recommends is [ASS-042](ass-042-posterior-probabilities-screen.md) (owner 2026-12-01: "go ahead with the posterior-probabilities screen").

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-043](ass-043-forced-walk-memory-screen.md): Can the policy use a cue after five forced moves?
- [ADR-017](../decisions/adr-017-world-model-rebuild.md): A new world model for SkyBot: objects, abstract prediction, learned from its own experience
- [GOV-037](../governance/gov-037-world-model-rebuild-plan.md): WM2: rebuilding SkyBot's world model after the infant mind
<!-- backlinks:end -->
