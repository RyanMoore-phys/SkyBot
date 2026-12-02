# Does the cue reach h if the GRU is given the posterior's probabilities? The feed_probs screen

> **Document control:** [ASS-042](../README.md#assurance) · Assurance / protocol · **State:** Protocol, 2026-12-01; predictions written before any run · **Custodian:** Repository maintainer · Revision history: Git.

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

## 6. Results

(appended when read)
