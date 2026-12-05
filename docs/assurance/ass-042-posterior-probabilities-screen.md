# Does the cue reach h if the GRU is given the posterior's probabilities? The feed_probs screen

> **Document control:** [ASS-042](../README.md#assurance) · Assurance / protocol · **State:** Protocol and result, 2026-12-02; P-F3 not met in either arm (1 of 3 seeds each learns the hidden maze, the first that ever did); `replace` puts the cue in h in every brain; section 7, the own-path probe of all 12 kept brains (read 2026-12-03): P-T1 holds, `add` seed 3 writes the cue into its own actions and h integrates them; P-T0 fails for `replace` seed 2, so P-T2 is not read · **Custodian:** Repository maintainer · Revision history: Git.

**Authority.** The owner, 2026-12-01: "go ahead with the posterior-probabilities screen". This answers the recommendation in [ASS-041](ass-041-latent-memory-cue-tmaze.md) section 8.2.

**Why.** ASS-041 8.2 measured where the T-maze cue is lost:
- the world model's posterior keeps it in its probabilities (a probe reads them at 1.00);
- but the probabilities differ between red and blue by about 0.003, so the categorical SAMPLE z, which is all the GRU receives, carries the cue at chance;
- so h never holds it, even with the cue on every frame, in 8 of 9 brains trained for 16,384 decisions.

h is the only memory the `hybrid` policy can have. Until a cue reaches h, the policy's use of memory cannot be tested.

## 1. What was built (default off; one switch)

`world_model.feed_probs`: `off` (default) | `add` | `replace` (`developmental_ai/world_model/rssm.py`, `RSSM.enable_feed_probs`).
- Each step's categorical probabilities are carried as state key `zp`: the posterior's in `observe_step`, the prior's in `imagine_step`.
- **`add`** (the design the owner approved): the next h gets the probabilities AS WELL AS the sample. A new linear map of `zp` is added after `gru_input_proj`'s linear layer, before its LayerNorm.
- **`replace`**: the GRU input is built from `zp` where it was built from z. The sample still goes to the decoder, the KL, the policy and every other reader of z.
- A state without `zp` (one built from h and z only, such as a dream start) falls back to z, a one-hot, which is a valid distribution. This is counted.
- `zp` is zeroed on every row whose z is all zeros, so any episode reset, wherever it happens, also clears it.
- Off: no module, no key, every line as before (contract A, bit for bit).
- Effect counter: `feed_probs_stats` (`observe_fed`, `observe_fallback`, `imagine_fed`, `imagine_fallback`), written into each leg's `result.json` by `tools/brain_portability.py`.

**Why two modes.** The approved design was `add`. Its planted contract failed on the first local run, 2026-12-01:
- two inputs whose posterior probabilities differ by at most 0.0047, with sampling on as in the trainer;
- under `add`, a linear probe read the cue from h_1 at 0.487, against 0.497 with the switch off;
- the sample's noise swamps the side input at initialisation, so `add` can carry a faint cue only if training amplifies its weights.

`replace` read 1.000 on the same data. The owner was asked which arms to run and declined to choose, so both are screened: `add` as approved, and `replace` as the version that surely gets the cue into h. The suite asserts `replace` and only measures `add` (contract C).

**Tests:** `tests/world_model/_feed_probs_smoke.py`, contracts A to F.
- A: off is bit-identical.
- B: `zp` is the probabilities, and every shared weight starts identical.
- C: the incident, planted, with an off falsifier.
- D: resets and fallbacks.
- E: config, refusals, optimizer.
- F: the scorer's signs, planted both ways.
- G: dream starts carry `zp` (added after the cold review, below).

**Wave:** `tools/reftest/cue_wave.sbatch` with `FEED=add|replace` on tree `fp_20261201_code`. **Check and scorer:** `tools/reftest/fp_check.py`.

## 2. Arms and budget

- `hid_lat_fpadd` and `hid_lat_fpreplace`: the hidden-cue T-maze, `hybrid` with the latent on, 3 seeds each, 16,384 decisions (the ASS-041 section 8 wave's length), brains kept, `main` only, 2 at a time (`--mem=6000`).
- **Control:** the ASS-041 section 8 `hid_lat` runs (`runs/cuek_hid_lat_s1..3`), the same harness and length with the switch off.
  - Contract A shows the off path is unchanged.
  - The positive control on the new tree must repeat the earlier controls exactly (-125.57 -> +52.17) before the control is reused.
- **Floor:** that wave's A/A spread, max |`hid_lat_aa` - `hid_lat`| = 0.082.
- **Probes**, per kept brain: the hidden maze (`hprobe.json`, plus the same architecture untrained) and the visible maze (`hprobe_visible.json`), as in ASS-041 section 8.

## 3. Order

1. Local pre-flight: the new suite, plus the world-model, unit, growth and cue suites (section 5).
2. Pre-flight on `main` of the new suite.
3. Dry run: 4 segments of each arm, seed 1, kept and probed. `fp_check.py dry` must pass:
   - 95 % of the budget reached;
   - `feed_probs.mode` matches the arm, `observe_fed` > 0, and observe fallbacks are at most 5 %;
   - `latent=True`;
   - both probes pass their instrument checks.
4. Positive control `posctl.sbatch` on `fp_20261201_code`. It must repeat -125.57 -> +52.17.
5. Screen (6 runs), then the probes chained per run.
6. Seeds 4 and 5 only for an arm that meets P-F3.

## 4. Predictions (written 2026-12-01, before any run)

Each prediction is read per arm.
- **P-F0 (instrument).** Contracts A to F pass; dry check passes.
- **P-F1 (the cue reaches h).** On the visible maze, `h_acc` at d = 5 >= 0.9 in at least 2 of 3 seeds.
  - `replace`: high confidence (the planted read 1.000, and the cue is on every frame).
  - `add`: low.
- **P-F2 (h holds a one-frame cue).** On the hidden maze, `h_acc` at d = 5 exceeds `h_floor` by 0.10 in at least 2 of 3 seeds.
  - `replace`: moderate. The path is deterministic, but the GRU may wash out a signal 5 frames old.
  - `add`: low.
  - The untrained reading is reported beside it. Under `replace`, an untrained GRU may echo the cue too, so P-F2 says h HOLDS the cue, not that it LEARNED to.
- **P-F3 (the question: does the policy use it).** The arm's last-tenth score beats the control's by more than the A/A spread (0.082) in at least 2 of 3 seeds, with its own last tenth above +0.3. Low confidence, because the `hybrid` policy reads a detached latent and must learn from one sparse outcome per episode.
- **Reading:**
  - **P-F2 met, P-F3 not:** the cue is in h and the policy does not use it. The next work is policy-side: how `hybrid` reads the latent.
  - **P-F1 met, P-F2 not:** the cue enters h and fades within 5 frames. The next work is the world model's objective for remembering, not seeing.
  - **P-F1 not met under `replace`:** the probabilities carry no usable cue after training (the posterior collapsed further). Look at the posterior, not the GRU.
  - **P-F3 met:** seeds 4 and 5, then the claim rule (ASS-007). No default changes without the owner.

## 5. Pre-flight record

- **Local (2026-12-01, CPU, repo venv):** `_feed_probs_smoke` ALL PASS:
  - C: `replace` 1.000, falsifier off 0.497, `add` measured 0.487;
  - F: planted +0.6 / swapped -0.6.
  - The first run failed C under `add` only (section 1).
- **Regression suites, local, all ALL PASS:** `_wm_objective_smoke`, `_posterior_collapse_smoke`, `_growth_smoke`, `test_world_model_unit`, `_cue_tmaze_smoke`.
- **Stage lint** against parent copies (= git `HEAD`, checked byte for byte): PASS.
  - The `keys` rule first flagged keys produced by `cue_hprobe.py` and `cue_check.py`, which were not in the lint's parent folder. Adding them cleared those.
  - `fp_check`'s own keys carry `# lint: key-ok`.
- **Cold review** (a fresh reviewer read the diff without my conclusion): the off path is bit-identical, and there are no crashes on states with or without `zp`.
  - **Fixed (medium):** in `replace`, every dream started from a state without `zp`, so its first imagined step was fed the one-hot sample while training fed probabilities. `observe_sequence` now returns `zp` when on, and the loop's two dream-start sites slice it (contract G).
  - **Left as counted fallback:** the other imagine entry points (planning, prospection, anchored cycle, latent target, standby). The dry check prints `imagine_fallback` beside `imagine_fed`, so its share is read, not assumed.
  - **Out of scope (low):** a real-time standby handoff rewrites h and z but not `zp`. This wave is synchronous; recorded for any later real-time use.

- **Dry run** (jobs 396-401, 4 segments, seed 1, kept and probed): `fp_check.py dry` FPDRY PASS.
  - Peaks were 3.53 GB (`add`) and 3.54 GB (`replace`).
  - Both modes: `observe_fed` 18,367 with 0 fallbacks; `imagine_fed` 11,094 with 1,230 fallbacks (10 % of imagine calls start from a state without `zp`, the counted entry points of section 5).
  - Probes at 1,024 decisions:
    - `add`: h at chance at every delay, on both the hidden and the visible maze. This is what contract C predicted for an untrained side input.
    - `replace`: h reads the cue at 1.00 from d = 1 to d = 5 on the hidden maze, and untrained too. The one-frame cue now reaches h and stays there through the junction. The posterior logits also read it at 1.00 at every delay, since they are computed from h.
- **Positive control** on `fp_20261201_code` (job 402): PASS, -125.57 -> +52.17, an exact repeat. So the switched-off path is unchanged on the GPU, and the ASS-041 section 8 runs stand as the control.
- **Screen:** keep 403 (`add`) and 406 (`replace`); probes 404/413; visible probes 405/414.

## 6. Results

### 6.1 Screen (2026-12-02; jobs 403-406, 413, 414)

All 18 jobs ended `rc=0`; peaks 4.41-5.01 GB. Every probe passed its instrument checks.
Scored with `fp_check.py score runs`. Last-tenth score; positive differences mean the arm beat the control (`_better`). The control is ASS-041 section 8's `hid_lat` (+0.16, 0.00, 0.00); the A/A spread is 0.082.

| seed | `add` last (goal rate) | `add` - control | `replace` last (goal rate) | `replace` - control |
|---|---|---|---|---|
| 1 | -0.091 (0.24) | -0.251 | 0.000 (0.51) | -0.160 |
| 2 | 0.000 (0.00) | 0.000 | **+0.782** (0.94) | **+0.782** |
| 3 | **+0.707** (1.00) | **+0.707** | -0.068 (0.39) | -0.068 |

- **P-F3 (the policy uses it): not met in either arm** (1 of 3 seeds each beyond the spread; the rule needs 2).
- These are the first hidden-maze runs to learn the task. Before this screen, 0 of 9 runs passed +0.16 (ASS-041 section 8), and 0 of 9 at 4,096 decisions (ASS-041 section 6). Here, one seed in each arm ends above +0.7, with a goal rate of 0.94 to 1.00.
  - That is 2 of 6 against 0 of 9. It is not a claim (the screen's rule is per arm), but it is not nothing.

**Probes** (`h_acc` at the junction, d = 5, against its floor; the walk is the fixed 5-up path):
- **`replace`:** P-F1 met (visible 0.998, 1.000, 1.000) and P-F2 met (hidden 0.998, 1.000, 1.000 against floors 0.54-0.58).
  - The untrained reading is also 1.00 in all three: the deterministic path carries the cue by construction. h HOLDS it; whether the model LEARNED anything is not shown.
  - So in every `replace` brain the cue sits in h at the junction. One seed in three uses it.
- **`add`:** P-F1 not met (visible 0.48, 0.815, 0.98: 1 of 3 at 0.9) and P-F2 not met (hidden 0.48, 0.53, 0.55, all under their floors).
  - Seed 2's h reads the cue at d = 1 (1.00) and loses it by d = 5. So training did amplify the side input in some brains, but not enough to hold the cue to the junction.

**The open puzzle: `add` seed 3.** It scores +0.707 and reaches an end in every last-tenth episode, yet its h at the junction does not hold the cue on the fixed walk (0.545).
- The `hybrid` policy reads only the current frame (its own CNN) and the latent [h, z], so its memory must pass through the latent.
- Its last-tenth episodes take 9 to 20 steps (the shortest is 8). That fits a policy that writes the cue into h through its own actions (a cue-dependent detour or wall bump), which h integrates and a fixed-walk probe never sees.
- Not tested; recorded as a hypothesis. It would also explain why `replace` seed 2 takes 14 to 24 steps.

**Reading** (section 4's rules), per arm:
- **`replace`:** P-F2 met and P-F3 not. The cue is in h and the policy mostly does not use it, so the next work is policy-side.
- **`add`:** P-F1 not met. The side input is not reliably amplified.
- Under the testing-economy rule, neither arm leans favourably (2 of 3 needed), so there are no seeds 4 and 5. Futility stop as a screen.
- The two learning seeds are the most informative runs this program has, and they point at a measurement gap: h should be probed along the agent's OWN trajectories, not a fixed walk.

## 7. Own-path probe: where do the learning brains keep the cue? (owner 2026-12-03: "keep working on adjustments right now and do a and b")

**Question.** Section 6.1 left a puzzle: `add` seed 3 scores +0.707 although its h holds no cue on the fixed 5-up walk. Does a brain that learns the hidden maze write the cue into its own path (a cue-dependent action that h then integrates), or keep it in h some other way that the fixed walk cannot see?

**What was built** (evaluation only; nothing trains, and nothing in `developmental_ai/` imports it):
- **`tools/reftest/cue_otprobe.py`.** It resumes a kept brain exactly as `cue_hprobe.py` does (same harness, the run's own overlay, the replay dropped), then lets it PLAY 400 hidden-maze episodes. Each decision is made as the live stepping body makes it:
  - `ai._acting_latent(state)`;
  - then `option_executor.act(...)` when the brain has an option executor. On this harness the policy head has 72 outputs against 48 primitive actions, so calling `select_action` alone would act outside the game (found in the local pre-flight: action 69 against a width of 48);
  - otherwise `policy.select_action`.
- **At the first arrival at the junction** (5, 1), before the choice there, it keeps h, z and `zp` (when `feed_probs` is on) and the actions taken so far.
- **Readings** (the cue truth is the maze's own `cue`; the outcome is the maze's own `outcome`, because the adapter reports a timeout as terminated):
  - the brain's play: score, share of episodes reaching an end, share of ends that are right;
  - `act_acc`: a linear probe of the cue from the action history before the junction (counts per action, prefix length, first action), against its label-shuffle floor;
  - `h_acc`, `z_acc`, `zp_acc`: the same probe on the latent at the first arrival, each against its floor;
  - `first_action`: P(first action | cue);
  - `matched`: the h probe restricted to the most common action prefix, when both cues have at least 20 episodes on it. There the actions are identical, so only memory proper can carry the cue.
- **Instrument checks:** the world model AND the policy were restored, and at least 100 episodes reached the junction.
- **Contract H** in `tests/environments/_cue_tmaze_smoke.py` tests the analysis on planted play. The cue in the first move reads 1.00 from the actions while h reads chance; the falsifier (moves that ignore the cue) reads the actions at chance.
- **Tree `ot_20261203_code`** = `fp_20261201_code` + the tool + the suite. No learning code differs, so the parent's positive control (job 402) stands; this is not a training wave.
- **Wave:** `rw/cue_wave.sbatch` `MODE=otprobe` (the old copy is kept as `rw/cue_wave.sbatch.20261203`).

**Brains (12, all kept):**
- the control `hid_lat`, seeds 1-3, and its A/A twin `hid_lat_aa`, seeds 1001-1003;
- `hid_lat_fpadd`, seeds 1-3;
- `hid_lat_fpreplace`, seeds 1-3.

**Order:**
1. A dry probe on a COPY of `add` seed 3's run (`runs/cuekotdry_hid_lat_fpadd_s3`, 150 episodes). It must pass both instrument checks and P-T0.
2. Then all 12, on `main`.

**Predictions (written 2026-12-03, before any probe ran):**
- **P-T0, instrument:** the probe plays each brain as it was trained. For the two learning brains, its play score is within 0.2 of the run's last tenth: `add` s3 +0.707, `replace` s2 +0.782. If not, nothing else is read.
- **P-T1, the hypothesis for `add` seed 3:** the cue is in its actions before the junction (`act_acc` > `act_floor` + 0.10) AND in its h at the first arrival on its own path (`h_acc` > `h_floor` + 0.10).
  - Falsifier: `act_acc` within 0.10 of its floor. The cue is then not written through behaviour, and the memory is elsewhere.
- **P-T2, `replace` seed 2:** h holds the cue at the first arrival (`h_acc` > `h_floor` + 0.10; expected near 1.00, by construction, section 6.1). Its actions do NOT carry it (`act_acc` within 0.10 of its floor): it learns through memory, not through behaviour.
- **P-T3, descriptive:** the 10 brains that did not learn play near their last tenth (within 0.2), and their ends are right about half the time.

**How the reading is used:**
- **If P-T1 holds,** the first hidden-maze learner solved it by writing the cue into its own path. That is memory through behaviour, which a fixed-walk probe cannot see, so the fixed walk under-reads what a brain carries.
- **If P-T1 fails and P-T2 holds,** the two learners used different routes, and the next question is the policy's use of an h that already holds the cue (section 6.1, `replace`).

### 7.1 Pre-flight record

- **Local (Mac, CPU, untrained brains through the same harness).**
  - First run: `select_action` returned action 69 against an action width of 48, because the policy head includes option columns. The probe now decides through the option executor, as the loop does.
  - Second run: a timeout was counted as a wrong end, because the adapter reports it as terminated. The outcome is now read from the maze's own record.
  - After both fixes: an untrained brain reaches an end in 20 % of episodes, as contract E expects of a random player.
- **Pre-flight on `main`** (`scripts/preflight_main.sh`, tree `/workspace/experiments/ot_preflight_tree_v1`): `_cue_tmaze_smoke` (A to H), `_feed_probs_smoke` and `_dtc_aa_check_smoke`, 3 of 3 pass.
- **Dry probe 1 (job 421, the copy of `add` seed 3, 150 episodes): FAILED. Recorded before the fix.**
  - **Instrument check:** it read `restored` for `"policy"`, but the resume record names it `"policy_full"`. That was a defect of the check; the policy was restored.
  - **P-T0 fails, and the cause is the probe, not the brain.**
    - The play score was +0.087 against the run's last tenth of +0.707, and the first actions spread over slots 0 to 46 of 48.
    - The live loop installs each game's controller mask into the option executor when it builds its streams (`_install_stream_masks`), so training decisions stay on the game's 6 mapped slots. The probe never builds streams, so it acted unmasked: most moves became no-ops at the adapter, and the play was not the brain's.
    - Its other readings are not read.
  - **Fix:**
    - the probe installs the env's own `action_mask` into the executor before playing, and refuses to run without one;
    - the instrument check accepts `policy_full`;
    - each result records `mask_slots`.
  - Staged as tree `ot_20261203_code_v2` (only `cue_otprobe.py` differs from `ot_20261203_code`). Dry probe 2 repeats on the same copy before any full probe.
- **Dry probe 2 (job 425, the same copy, 150 episodes, tree `_v2`): instrument checks PASS (`mask_slots` 6, the policy restored), but P-T0 FAILS. Recorded before the fix.**
  - The play score was -0.007 against the run's last tenth of +0.707: ends were reached in 94 % of episodes but were right in only 49.6 %.
  - **Cause:** the probe still did not act as the loop acts. The policy reads a 473-wide body sense, which the loop assembles every step:
    - the env's own vector, which is neutral zeros on gym games;
    - plus loop-side senses (optic flow and others) from per-step loop state (`_augment_proprio`, `_flow_now`).
    - The world model also reads a one-step memory of the body sense (`_wm_proprio_prev`).
    - The probe passed no body sense and kept none of that state. Re-implementing the stepping body piece by piece is the wrong design: each missing piece found so far (option columns, the controller mask, the body sense) changed the play.
  - **Not read:** its other readings, including the cue-dependent first move it showed. On blue the first move was up in 97.5 % of episodes, on red a no-op in 37 %, and `act_acc` was 0.72 against a floor of 0.567. These are not readings of the brain as trained.
  - **Design change (before any full probe):** version 3 lets the brain play inside the REAL loop.
    - It calls `ai.run(...)`, the same call `brain_portability.leg` makes, and only reads through two hooks: one on the loop's `_acting_latent` records each stream's h, z and `zp` and the maze position at every decision; one on the maze's own `step` records the native action and the outcome.
    - Every piece of loop state is then the real one, by construction.
    - The cost: the brain keeps learning while it plays (PPO between segments, the world model every 32 decisions, as in training), exactly as it did in the last tenth it is compared with. Section 7's "nothing trains" no longer holds for this probe. The kept brain itself is untouched; the probe plays a scratch copy.
    - The wave passes the training run's own settings (`PORT_TRAIN_ITERS=16`, `PORT_WM_EVERY=32`, `PORT_ASYNC_WM=0`).
    - Episode actions are recorded as the maze's native actions (0 to 4), so `act_acc` reads the moves the maze received.
  - **Version 3, local (Mac, CPU, untrained brains, 512 decisions):** runs in the loop.
    - The loop installed the 6-slot mask on both streams itself, and episodes from both streams were recorded (8 and 10).
    - `zp` is kept under `replace`.
    - A random player reaches the junction a few times in 512 decisions, so the full probe plays 6,144 decisions (12 segments of 256 on 2 streams). Trained brains take 10 to 30 steps per episode, so that is several hundred episodes.
  - **Tree `ot_20261203_code_v3`** = `_v2` + version 3 of the tool. `rw/cue_wave.sbatch` passes `DECS` and the training settings; the previous copy is kept as `rw/cue_wave.sbatch.20261203b`.
  - **Dry probe 3** plays the same copy for 2,048 decisions, before any full probe. P-T0 is read against the run's last tenth as before.
- **Dry probe 3 (job 428, version 3, tree `_v3`, 2,048 decisions): P-T0 PASSES.**
  - The play score was +0.739 against the run's last tenth of +0.707. 87 % of ends were right, and the mask was installed on both streams. Peak 3.41 GB.
  - Its `instrument_ok` reads false only because 88 episodes reached the junction against the full probe's minimum of 100. That is the dry run's size, as designed.
  - Its other readings are a dry run's and not the result.
  - The full probe of all 12 brains followed (jobs 429, 430, 433, 434; 6,144 decisions each; 3 at a time on `main`).

### 7.2 Result (read 2026-12-03; jobs 429, 430, 433, 434; scored by `cue_otprobe.py --score`)

**Validity.**
- All 12 probes ran. Six exited `rc=1` because their instrument check failed on junction arrivals (5 to 82 against the minimum of 100): `hid_lat` s2, s3, `hid_lat_aa` s1003, `add` s1, s2 and `replace` s1. These brains reach an end in 0 to 52 % of episodes. Their probe readings are not read; their play scores are (P-T3).
- Both learners passed their instrument checks.
- In the table, "act" and "h" are the cue probes from the action history and from h at the first arrival, each with its floor.

| Brain | Training last tenth | Probe play | Ends right | Junction arrivals | act (floor) | h (floor) | z (floor) | zp (floor) |
|---|---|---|---|---|---|---|---|---|
| `add` s3 | +0.707 | +0.675 | 86 % | 230 | **0.939** (0.535) | **0.939** (0.552) | 0.535 (0.535) | 0.557 (0.579) |
| `replace` s2 | +0.782 | +0.552 | 78 % | 212 | 0.892 (0.544) | 0.830 (0.544) | 0.462 (0.524) | 0.524 (0.553) |
| `hid_lat` s1 (control) | +0.16 | +0.158 | 60 % | 163 | 0.656 (0.579) | 0.779 (0.546) | 0.540 (0.540) | - |
| `hid_lat_aa` s1001 | +0.078 | -0.072 | 45 % | 122 | 0.549 (0.598) | 0.590 (0.560) | 0.549 (0.549) | - |
| `hid_lat_aa` s1002 | +0.016 | +0.100 | 56 % | 146 | 0.445 (0.576) | 0.514 (0.599) | 0.527 (0.527) | - |
| `replace` s3 | -0.068 | -0.008 | 49 % | 107 | 0.495 (0.600) | 0.570 (0.562) | 0.486 (0.536) | 0.589 (0.554) |

**Predictions:**
- **P-T0 holds for `add` seed 3** (+0.675 against +0.707).
- **P-T0 fails for `replace` seed 2** (+0.552 against +0.782, a difference of 0.23 against the limit of 0.2), so **P-T2 is not read**, as the rule says.
  - The brain keeps learning while it plays (section 7.1), which may account for part of the gap; that is not tested.
  - Its readings are recorded as description only: actions 0.892 and h 0.830, both far above their floors, on the same pattern as `add` seed 3.
- **P-T1 holds.** `add` seed 3 writes the cue into its own path, and its h carries it to the junction:
  - **First moves:** on blue, up in 86 % of episodes. On red, a no-op (49 %) or a step down into the wall (50 %). Each is a move that costs a step and changes nothing on screen.
  - **Path length:** red episodes reach the junction later (18.1 against 11.2 steps).
  - **Probes:** the action history reads the cue at 0.939, and so does h at the first arrival. z and `zp` there read chance: the frame and the posterior hold no cue, and h holds it through the action history it integrated.
  - **No matched test:** no action prefix is shared by both cues often enough (the most common, five ups, occurs on blue only: 28 against 0). The two cues take different paths by construction, so h's reading cannot be split from the actions'.
- **P-T3 holds:** all 10 other brains play within 0.2 of their last tenth.

**Reading.**
- **How the first hidden-maze learner works.** It does not hold a one-frame cue in its latent. It reads the cue on the first frame (its own CNN sees it), turns it into an action that leaves the screen unchanged (a wait or a wall bump), and its h integrates that action. That is memory through behaviour: a self-made marker, like a person putting a finger on the page.
- **This answers section 6.1's puzzle.** The fixed-walk probe (five ups on both cues) removed exactly the marker this brain relies on, so it read chance.
- **The `replace` learner describes the same strategy,** although its h already held the cue on the fixed walk. It is not read, because P-T0 failed for it.
- **One control brain does it weakly.** The control `hid_lat` seed 1 (+0.16) shows a weak form of the same pattern: h 0.779 against a floor of 0.546, actions 0.656 against 0.579.
- **What this means for the program:**
  - The world model's latent is not yet a memory of what was SEEN. The learners found a workaround that the latent can carry: what was DONE.
  - A future memory test must stop actions from carrying the cue, for example with a delay in which every action is forced, or a cue shown away from the agent's control. Otherwise it measures this workaround. That design is the owner's call.
  - Section 6.1's futility stop stands: the screen's rule is unchanged by this probe.

### 7.3 What this means in plain terms, and the next actions (owner 2026-12-04: "can you please record these results in the docs as well as the actions to take next")

**In plain terms.**
- **The task:** the maze shows a red or blue strip on the first frame only. The agent then walks up a corridor of identical frames to a junction, where red means left and blue means right.
- **What was hoped:** the world model's running memory (h) would store the colour.
- **What the learners did instead:** they make a marker with their own body. On red they waste the first move (a wait or a bump into the wall), on blue they go up at once, and h remembers the move, not the colour. It is like holding up two fingers to remember the digit 2.
- **Why the earlier probe missed it:** the fixed-walk probe forced the same moves on both colours, which deleted the marker, so it read nothing.
- **Is anything broken? No.**
  - **The learner learns.** The trick is genuine, learned behaviour; nothing scripted it.
  - **The world model still does not keep a briefly seen cue on its own.** That is the same finding as ASS-041 8.2, not a new failure. The agent works around it.
  - **The two failed dry probes (section 7.1) were defects of the probe tool,** caught by P-T0 before anything was read. They are not defects of SkyBot.

**Next actions, in order (proposed; each is the owner's call):**
1. **M-1, a memory test the workaround cannot pass.**
   - Add a variant of the cue T-maze, behind its own variant name (the `hidden` and `visible` variants are untouched): during the delay the maze IGNORES the agent's moves and walks it up the corridor itself, and the agent chooses only at the junction. Then no action before the junction can depend on the cue, so only a remembered cue can score.
   - Contracts: a remembering oracle scores +1; a current-frame agent scores about 0; the junction frames are identical for both colours; the agent's moves during the delay change nothing.
   - Pre-register, dry run, then a 3-seed screen: `hid_lat` (`feed_probs` off) against `hid_lat_fpreplace`, with the A/A twin.
   - `replace` already puts the cue in h on a fixed walk (section 6.1), so this is the decisive question: can the policy USE an h that holds the cue when the body cannot carry it?
2. **M-2, only if M-1's `replace` arm fails although h holds the cue:** the next work is policy-side (how the policy reads h), not the world model.
3. **M-3, only if M-1's `replace` arm learns:** the world model's objective (ASS-041 8.2: small, unpredictable cues) is the route to a memory of what was SEEN, and `feed_probs: replace` is its first candidate for the claim rule (five seeds).
- **Not proposed:** more work on `replace` seed 2's probe (it failed P-T0 by 0.03 beyond the limit), or on the `add` arm (it does not hold the cue in h).

### 7.4 Verification and standby repair, 2026-12-04

Slurm array 441 re-scored the retained runs. For `add` seed 3, play was +0.675 against +0.707 in training, and both the action and h probes read the colour at 0.939. For `replace` seed 2 the play check failed again, leaving P-T2 unread. All ten other brains played within 0.2 of their training last tenth. Job 450 repeated the own-path score after adding regression cases for missing probes and the two-sided P-T2 tolerance. Array 446 passed the full unit tier and the updated posterior and Doom scorer suites. The local portability suite passed all 14 contracts with an explicit CPU device.

The real-time standby actor now receives the posterior probabilities with h and z, uses them in the held-action lookahead, and hands back the updated probabilities. The standby regression exercises this with real-time credit on and off. The section 7 runs used synchronous stepping. M-1 still needs a control that forces the action represented in the learner's history during the delay. Ignoring moves only inside the maze would still let a cue-dependent policy choice enter h.

### 7.5 Review before the forced-walk screen

Cold review found that the older fixed-walk probe parser lacks the alternate-output option, the own-path descriptive score accepts a failed restore, and ten episode rows alone cannot establish a complete training run. M-1 will use a matched immutable script and probe, with per-stream coverage and completed-tour checks. The existing results are from retained runs; these findings limit reuse of the older scorers on partial runs.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-043](ass-043-forced-walk-memory-screen.md): Can the policy use a cue after five forced moves?
<!-- backlinks:end -->
