# Reward repair: quick A/B protocol

> **Document control:** [ASS-038](../README.md#assurance) · Assurance / protocol · **State:** Protocol and results: the quick A/B read 2026-11-29 (4.2, 4.3), the `defend_the_center` screen read 2026-11-30 (4.5: no reward variant beats the default; emotion pay worse); section 4.6, the A/A floor on that map, pre-registered 2026-12-03 · **Custodian:** Repository maintainer · Revision history: Git.

**Owner instructions (2026-11-27):**
- "Fixing the known defects should come first so they don't mess with results from any runs."
- "Follow through with this control progress for Q3, please make sure these tests are quick, changes are flexible, direct, and solid. Make sure the docs have all of this information, and place the tests on the homelab."
- For the main reward signal: "do both" (E3B-style novelty AND emotion as reward, as A/B arms).
- "Don't run any local tests (use the homelab)."

## 1. Why

- **The default reward pays random play as much as good play.** The cold audit ([ASS-037](ass-037-default-path-audit-and-reference-test.md) section 2) found three causes:
  - AU-01: episodic novelty, 85 % of pay, sits at its ceiling under random play.
  - AU-02: the imagination bonus, 13 %, reads the policy's indecision.
  - AU-06: rare learning-progress spikes inflate the advantage scale.
- **The audit also found defects in what dreams, life value and fear learn from.** The continue head never sees a death (AU-03) and the terminal and reward strata are never drawn (AU-04). Smaller items: rewinds pay being stuck (AU-05), and two shaping terms carry the CLAUDE.md 4.3 discount hazard.
- **The reward test needs a learner that can learn.** ASS-037 sections 3.2 to 3.5: only the `conv` policy, which trains its own CNN, learns `basic` when paid. Every earlier reading of "the agent earns what random earns" used the latent-reading policy, which cannot learn even a clean reward. So the reward is tested here with the `conv` policy.
- **The reward catalogue.** The pay terms and their shares are in [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 3.7. The emotion program, with the owner's Q-3 answer that SkyBot's own emotion becomes its reward, is in [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md) and [ADR-012](../decisions/adr-012-affective-memory-principles.md) clause 16.

## 2. What is built (default OFF; off = byte-identical behaviour)

Every term is universal: no per-game branch and no engine read. Each sits in its own module, configured by one block in `configs/universal.yaml`, so an arm is one overlay. Each prints a cumulative effect line every segment.

| Package | Switch (block) | Module | Effect line |
|---|---|---|---|
| RF-0: seven defect fixes ([ASS-037](ass-037-default-path-audit-and-reference-test.md) 2.4) | `reward_fixes.rf0` (or each fix alone) | `core/reward_fixes.py` and the fixed modules | `rf0/<fix>:` |
| RW-E3B: elliptical episodic bonus | `curiosity.e3b` (`enabled`, `mode: replace` or `add`) | `curiosity/e3b.py` | `rw/e3b:` mean bonus, paid sum, income share, inverse-dynamics loss |
| RW-EMO: emotion as pay | `affect.pay` (`enabled`, per-channel `weights`, `allow_unvalidated`) | `affect/pay.py` | `rw/affect_pay:` per channel: steps, sum, income share |
| RW-CTRL: progress in control | `curiosity.control_progress` (`enabled`, `shift`) | `curiosity/control_progress.py` | `rw/control_progress:` see below |

All three terms run in one loop helper, `_reward_terms_step`, called once in each stepping body (grep count 2) right after the appraisal. Each term's per-life state resets at every life boundary (death, reset, rewind, rebuild), after that step is paid. A term is added to the reward fingerprint only while it is on, so an existing brain's fingerprint is unchanged.

### 2.1 RW-E3B (Henaff et al. 2022)

- **The bonus:** b_t = lambda · phi_tᵀ C⁻¹ phi_t, in (0, 1].
  - C = lambda·I + the sum of phi·phiᵀ over this life, kept per stream, with its inverse updated by Sherman-Morrison rank-1 steps.
  - phi is a small MLP on the agent's own frozen view key (the same input episodic novelty reads). It is trained online by inverse dynamics only (predict the executed action from phi(o_t) and phi(o_{t+1})), so it keeps what the action changes.
- **No running-mean division.** The lambda factor is a fixed change of units: a new direction at the start of a life pays 1, and a repeated view pays 1, then lambda/(1+lambda), then lambda/(2+lambda), and so on.
- **Modes.** `replace` (the arm's setting) pays E3B instead of episodic novelty; episodic still computes its bonus unpaid, so the appraisal's N is unchanged. `add` pays both.

### 2.2 RW-EMO (ADR-012 clause 16, GOV-030 step 2.5 AF-06r)

**Pay rule:** pay = Σ weight × appraisal channel. A channel pays only after it passes its validation on known truth, read against [ASS-034](ass-034-affective-learning-evaluation-protocol.md) Results 4 and 5:

- **C, consequence (change of log v): pays.**
  - Validated: P-AF07-4b met, and in hazard C falls before a death (AUROC 0.71).
  - It is a state difference already in plain form (log v′ − log v, CLAUDE.md 4.3): 0 while the predicted life holds, a refund on recovery.
  - It is the same quantity as life_value's pain, so an arm pays one or the other, never both. The `emo` arm pays C here, with `life_value.pain_weight` 0, and keeps life_value's fear.
- **S, surprise: does not pay.** It is high at deaths and when stuck (P-AF07-1 and P-AF07-2 met), so paying it would pay dying. It is unvalenced, and P-AF07-3 was not met.
- **K, control: does not pay.** No validation prediction was scored, and the owner ruled out a drive on the level of agency. Its approved form is RW-CTRL.
- **N, novelty: does not pay.** It is already paid as episodic novelty or E3B.
- **R, anticipation: does not pay.** It is measured only; its validation is open.

A nonzero weight on an unvalidated channel is refused at build time unless `allow_unvalidated: true` is set. Gate G2 as a whole is not met (ASS-034 Result 5: P-AF07-3 and the helplessness detector), so only C qualifies.

### 2.3 RW-CTRL: progress in control (owner approved Q3 in this form, 2026-11-27)

- **Influence** = KL(action-conditioned prior ‖ action-free prior), in the latent.
  - The action-conditioned prior is the one the world model computed this step.
  - The action-free prior is a small head (`ActionFreePrior`) trained online on the acting stream. It predicts that prior from the state before the step without the action, so the cost is one extra pass, not one per action. Its inputs and targets are detached, so nothing reaches the world model.
  - Object slots come later.
- **Pay** = for the learned kind of this step's latent change z_{t+1} − z_t, the rise of that kind's mean influence (the last `window` visits against the `window` before, 0 if it did not rise), with four adjustments:
  - divided by √(visits of that kind this life);
  - times exp(−S / mean S), the world model's own confidence (continuous, never a threshold);
  - capped per life at `budget`;
  - times `weight`.
- **Kinds** are online nearest-centroid clusters. A new kind is created beyond `spawn` × the running mean distance: learned, never declared.
- **Falsifier.** `shift: K` pays the same values K decisions late.
- **Counters** (`rw/control_progress:`): influence mean, paid sum and steps, cap hits, number of kinds, top-kind share, top-action share, income share, the action-free head's loss, and the action histogram. The histogram is by action id only (no game names); the turning share is read offline from the scenario's button list, as evaluation only.

**Mitigations, and their sources.** All approved by the owner on 2026-11-27.

| Mitigation | What it prevents | Source |
|---|---|---|
| Pay progress, not level | Paying a mastered or permanently controllable effect (a farm) | Oudeyer & Kaplan 2007; Colas et al. 2019 |
| Influence measured in the latent, against an action-free prior | Paying change the action did not cause (flicker, other agents) | Seitzer et al. 2021, causal influence detection; Mohamed & Rezende 2015 (empowerment) |
| Per-kind habituation, 1/√visits this life | Repeating one controllable effect (spinning in place) | Bellemare et al. 2016 (count-based bonuses) |
| Confidence weighting from the model's own surprise | Paying influence a bad model hallucinates | Sekar et al. 2020, Plan2Explore (disagreement as uncertainty) |
| Per-life cap | One kind or one life dominating the return | design rule, CLAUDE.md 9 (the scoreboard) |
| Action-free prior as one head | Cost: one pass instead of one per action | ADR-005 compute order |
| Added beside novelty and emotion, not replacing them | Losing the exploration signal while control is still unlearned | owner, 2026-11-27 |
| Pay only, never steering or masking an action | The ruled-out surprise × agency drive | owner, 2026-11-04 |
| A new kind reopens pay automatically | A guard becoming a latch (CLAUDE.md 4.1) | design rule |

E3B: Henaff, Raileanu, Jiang & Rocktäschel 2022, "Exploration via Elliptical Episodic Bonuses".

## 3. Suites (run on the cluster first; nothing was run locally)

- `tests/curiosity/_reward_fixes_rf0_smoke.py`, contracts A to H (RF-0).
- `tests/curiosity/_reward_terms_rw_smoke.py`, contracts A to D:
  - off is unchanged: fingerprint, intrinsic and body counts;
  - the E3B bonus falls for a repeated view and resets at a life boundary;
  - control progress pays 0 for a mastered effect and for flicker, pays a new kind, the shift falsifier holds, and confidence is continuous;
  - emotion pay refuses unvalidated channels and is a plain difference.

Both are CPU suites of about a minute. They are the first stage. No arm starts unless both pass, plus a 2-segment dry run per arm in which that arm's effect line is nonzero.

## 4. The quick A/B

- **Learner:** `policy.arch: conv`, the learner that can learn (ASS-037 3.2).
- **Harness:** the ASS-037 harness (`tools/brain_portability.py tour` with `tools/reftest/ref_gym_adapter.py`; 2 streams, 64×64, 256-decision segments, world model 16 iterations every 32 decisions), through `PORT_OVERLAY`.
- **Scenarios:** ViZDoom `my_way_home` (find a room: exploration) and `health_gathering` (pick up medikits to survive), through `tools/reftest/vizdoom_scenario_env.py`.
- **Score is evaluation only, never paid** (ADR-011): every arm has extrinsic weight 0 and intrinsic weight 0.7, and the game's native diagnostic weight is 0. Each episode's raw score is logged.
- **Size and placement:** 32,768 decisions, seeds 1 to 5, on the Slurm cluster. 8 arms × 2 scenarios × 5 seeds = 80 runs.

**Overlays** (`PORT_OVERLAY` JSON). Let COMMON = `{"policy": {"arch": "conv", "intrinsic_reward_weight": 0.7, "extrinsic_reward_weight": 0.0}}`; each arm below is deep-merged on COMMON.

| Arm | Overlay | Seeds |
|---|---|---|
| `base` | `{}` | 1-5 |
| `rf0` | `{"reward_fixes": {"rf0": true}}` | 1-5 |
| `rf0_aa` | `{"reward_fixes": {"rf0": true}}` | 1001-1005 |
| `e3b` | `{"reward_fixes": {"rf0": true}, "curiosity": {"e3b": {"enabled": true, "mode": "replace"}}}` | 1-5 |
| `emo` | `{"reward_fixes": {"rf0": true}, "affect": {"appraisal": true, "pay": {"enabled": true, "weights": {"C": 0.5}}}, "life_value": {"enabled": true, "pain_weight": 0.0, "fear_weight": 0.1, "warmup": 1024}}` | 1-5 |
| `both` | the union of `e3b` and `emo` | 1-5 |
| `ctrl` | `{"reward_fixes": {"rf0": true}, "curiosity": {"control_progress": {"enabled": true}}}` | 1-5 |
| `ctrl_shift` | `{"reward_fixes": {"rf0": true}, "curiosity": {"control_progress": {"enabled": true, "shift": 64}}}` | 1-5 |

**Measure.** Per run, the mean raw episode score over the last tenth of episodes minus the first tenth (ASS-037's reading). Comparisons are paired by seed.

**Claim rule.** [ASS-007](ass-007-adaptability-evaluation-protocol.md) Amendment 10: at least 4 of 5 seeds favourable beyond the t-adjusted floor computed from the pooled A/A SD (`rf0` against `rf0_aa`), with a positive mean, at alpha 0.05 split over the stage's registered comparisons (P-RW-1 to P-RW-5, two scenarios each: 10). Null and negative results are recorded as they fall.

**Validity, per arm:** every run's effect line is nonzero for its own term, and its world model trained.

**Predictions** (written before any run, with falsifiers):

- **P-RW-1, `rf0` against `base`:** no claim either way on either scenario. The fixes remove defects; they add no task signal. Falsifier: `base` beats `rf0` by the claim rule, meaning a fix harms learning and is investigated before any other arm is read.
- **P-RW-2, `e3b` against `rf0`, `my_way_home`:** claim (E3B finds the goal room more often). Falsifier: no claim, meaning the novelty form is not the gap.
- **P-RW-3, `emo` against `rf0`, `health_gathering`:** claim (longer lives score higher). Falsifier: no claim.
- **P-RW-4, `both` against the better of `e3b` and `emo` per scenario:** not worse by the claim rule.
- **P-RW-5, `ctrl` against `ctrl_shift`:** `ctrl` wins by the claim rule on at least one scenario. If not, any `ctrl` effect is extra pay, not control timing, and RW-CTRL is not promoted whatever it does against `rf0`.
- **P-RW-6, turning must not dominate:** in no arm does one action exceed 60 % of the last tenth's actions (the action histogram), and in `ctrl` the top kind of effect is under 80 % of visits. Falsifier: a farm of one controllable effect.
- **P-RW-7, A/A:** `rf0_aa` against `rf0`: no claim (instrument check).
- **P-RW-8, mechanism:** in `e3b`, the mean bonus falls within lives (below 0.5 of a fresh direction). In `ctrl`, the number of kinds grows during the run, and influence rises in at least one kind. Read descriptively.

**Status:** built, untested; suites first on the cluster. No default is changed. RW-CTRL and RW-EMO pay only in their arms, until an A/B and the owner decide otherwise.

### 4.1 Execution record (owner 2026-11-27: "place the tests on the homelab"; priority above every other queued test)

- **Code tree:** `/srv/openmc/skybot/code/rw_20261127_code` = `af16_20261118_code` plus the local working tree's `developmental_ai`, `configs`, `tools`, `tests` and `scripts` of 2026-11-27 (it therefore also carries other programs' unstaged, default-off work; every arm shares the tree, so it cannot bias one arm against another). Wave script and arms: `/srv/openmc/skybot/reftest_20261123/rw/` (`rw_wave.sbatch`, `arms.txt`; `MODE=dry` = 4 segments). `tools/brain_portability.py` gained `PORT_LOG_LEVEL` (default WARNING, unchanged) so the effect counters reach `run.log`; `tools/reftest/vizdoom_scenario_env.py` gained `my_way_home`.
- **Priority:** pending reference jobs 113 and 117 were lowered (`nice` 10000; `scontrol top` is not permitted to users) so this work runs first.
- **Pre-flight 1 (Slurm jobs 120, 122), FAILED; causes recorded before the fixes:**
  - Suites: `_reward_terms_rw_smoke`, `_gui_farm_smoke`, `_cross_episode_smoke`, `_posterior_collapse_smoke` PASS. `_reward_fixes_rf0_smoke` failed at import (a test defect: it imported `ActorCritic`, which does not exist; the PPO class is `StandaloneActorCritic`). `_no_engine_reward_smoke` failed with `'SimpleNamespace' object has no attribute '_rf'` (a fragility in RF-0: the episodic-novelty build site called the loop method `self._rf`, which a caller that builds it without the loop object lacks; it now reads the switch from the config through `reward_fixes.resolve`).
  - Dry run: all 10 jobs refused at start, "controller needs slot 0 plus N native actions" (a defect of my wave script: the native actions include the no-op, so the controller needs one more entry per scenario).
- **Pre-flight 2 (Slurm jobs 140 suites, 141 dry run):** queued 2026-11-27 with the three fixes; the full wave (8 arms x 2 scenarios x 5 seeds, 80 jobs) is submitted only if every suite passes and each arm's own counter shows its effect in the dry run.
  - Result: all six suites PASS (`_reward_fixes_rf0_smoke`, `_reward_terms_rw_smoke`, `_no_engine_reward_smoke`, `_gui_farm_smoke`, `_cross_episode_smoke`, `_posterior_collapse_smoke`); all 10 dry runs completed. **But no effect counter reached the logs** (a defect of the instrument, mine): the harness drives `run()` with its progress printer off, and that printer is where the RF-0 and RW counters print. Fixed in `tools/brain_portability.py`: each leg's result now carries `effect_counters`, read at the leg's end (measurement only).
- **Pre-flight 3 (Slurm job 151, dry run), PASSED, 2026-11-27.** Each arm's own switch shows its effect: `e3b` scored 2,048 steps, income share 1.00 under `replace`; `ctrl` influence 0.28 to 0.52, paid on 276 to 598 steps; `ctrl_shift` pays the same total (the cap binds) at the wrong moments; `emo` pays channel C on 1,792 steps; RF-0's novelty scale, outcome bonus and terminal training act (114 to 248 terminal windows drawn and trained). **Watch-points, recorded before the A/B:**
  1. `emo` pays very little: its income share is -0.4 to -1.1 % in the dry run, so the arm may differ from `rf0` only slightly. Its share is read per seed before any verdict is read.
  2. `ctrl` found only one kind of effect (`kinds=1`) in 4 segments, so per-kind habituation was not yet acting. P-RW-8 reads whether kinds grow.
  3. The L3 gate paid 0 in every arm.
  4. The matched imagination baseline never matched (`baselines_matched=0`).
  5. No rewinds and no persistence pay exist in these scenarios, so those two fixes are idle here.
- **Full wave: Slurm job 161, 80 jobs, submitted 2026-11-27, ahead of every other queued test.** Runs land in `runs/rw_<arm>_<scenario>_s<seed>`, and each result carries its `effect_counters`.
- **Design change, 2026-11-27, before any wave result was read: `health_gathering` replaced by `basic`.** ASS-037 section 3.4 showed that even the score-paid `conv` learner does not learn `health_gathering` in 32,768 decisions (all 3 seeds fall), so no arm could show an effect there. `basic` is learnable at this budget (paid `conv` +73 to +75; the default intrinsic reward +15 and +60 in 2 of 3 seeds). The 40 `health_gathering` jobs of 161 were cancelled (the few that had started were deleted unread), and the same indices were resubmitted on `basic` as Slurm job 172. The predictions in section 4 apply unchanged, with `basic` read in place of `health_gathering`.

### 4.2 Result (read 2026-11-29; 80 runs, Slurm jobs 161 and 172; scored by `rw/score.py` with `kofn_verdict`, t floor, family 10, A/A SD per scenario, df 4)

One run (`rf0_aa`, `basic`, seed 1004) segfaulted in ViZDoom's shutdown after all 128 segments: its episode log is complete and is scored; its effect counters are lost.

**Gain in score** (mean of the last tenth of episodes minus the first tenth), per seed 1 to 5:

| Arm | `my_way_home` | `basic` | `basic` last tenth |
|---|---|---|---|
| `base` (no fixes) | -0.10, +0.24, +0.09, +0.18, +0.00 | +182, +240, +177, +209, +173 | +74 |
| `rf0` | +0.09, -0.00, -0.26, +0.28, +0.43 | +228, +210, +197, +274, +223 | +71 |
| `rf0_aa` | -0.19, +0.00, -0.25, +0.00, -0.17 | +262, +198, +275, +177, +162 | +75 |
| `e3b` | +0.00, +0.08, +0.17, +0.01, +0.00 | +169, +195, +143, +85, +85 | +73 |
| `emo` | -0.09, -0.09, -0.00, +0.28, +0.09 | -120, -141, -132, -115, -120 | **-287** |
| `both` | +0.01, -0.01, -0.00, +0.08, +0.00 | -139, -144, -82, -111, -98 | **-281** |
| `ctrl` | +0.09, -0.09, +0.17, +0.09, +0.00 | +245, +232, +229, +257, +198 | +75 |
| `ctrl_shift` | +0.07, +0.08, +0.00, +0.27, +0.01 | +215, +208, +225, +281, +228 | +72 |

(The paid `conv` learner of ASS-037 section 3.2 ends `basic` at +73 to +75.)

**Scored predictions.**
- **P-RW-1 MET** (no claim either way on either scenario; on `basic`, `rf0` was ahead of `base` in 4 of 5 seeds, mean +30, all within the A/A floor of 95). The fixes do not harm learning.
- **P-RW-2 NOT MET.** `e3b` did not beat `rf0` on `my_way_home` (no arm learns that map at this budget: gains of about ±0.3 against a goal worth +1). On `basic` it is lower in all 5 seeds (mean -91, within the floor).
- **P-RW-3 NOT MET**, and `emo` is harmful: it unlearns `basic` in every seed (-352 against `rf0`). `health_gathering` was dropped (section 4.1), so the prediction was read on `basic`.
- **P-RW-4 NOT MET.** `e3b` beats `both` by the claim rule on `basic` (5 of 5 beyond the floor, mean +250): adding emotion pay destroys the learning.
- **P-RW-5 NOT MET.** `ctrl` does not beat `ctrl_shift` on either map (mean +0.9 on `basic`). Any `ctrl` effect is extra pay, not control timing, so RW-CTRL is not promoted. It also does not beat `rf0` (mean +6).
- **P-RW-6 MET.** No farm: the top action is 16 to 29 % of actions in every `ctrl` and `ctrl_shift` run.
- **P-RW-7 MET** (the A/A twin shows no claim).
- **P-RW-8, read descriptively.**
  - `e3b` carries all novelty pay (income share 0.997 to 1.0).
  - `ctrl` pays 23 to 36 % of income on `basic` but finds only ONE kind of effect in every `basic` run, so per-kind habituation never acted there. On `my_way_home` it finds 1 to 32 kinds, at 1 % of income.

**Findings.**
1. **Life value counts every episode end as a death (a defect, the cause of `emo`'s collapse).** In `basic` an episode ends when the agent KILLS the monster, and life value recorded 133 to 300 "deaths" per run. Channel C (the fall in predicted life) is therefore paid NEGATIVELY at each success, and the learner unlearns killing. The same rule would charge a level EXIT in Doom as a death. Life value must learn from the game's own end-of-life signal (the player died), not from every terminal. The fix is not built; it is a precondition for any emotion-as-reward test. Also, death prediction was at chance in `basic` (AUC 0.35 to 0.60), as expected when the "deaths" are kills. The `loss: nan` in the final summaries is the known empty-window reading after a reset (ASS-035), not a divergence: during the runs the loss was 0.46 to 0.54.
2. **The test maps limit what this A/B can show.** `my_way_home` is out of reach for every reward at 32,768 decisions, so it separates nothing. `basic` is learned by the default intrinsic reward with or without the fixes (to +71 to +75, the paid level). A kill ends a `basic` episode, and a fresh life resets episodic novelty, so the intrinsic reward plausibly pays ending episodes, which `basic` happens to reward (untested). A reward that teaches a task needs a map where success does not end the episode.
3. **No new term earned a place.**
   - E3B is no better than the fixed default (lower on `basic`).
   - Control progress is no better than its time-shifted twin, and its habituation was inert on `basic` (one kind).
   - Emotion pay is blocked by finding 1.

**What stands.** RF-0 is safe (P-RW-1), and the reward pipeline with the fixes works when the learner can learn. Nothing is promoted, and no default is changed.

### 4.3 Correction and the death-label defect (2026-11-29)

Owner, 2026-11-29: "yes, fix the death label". Built locally, compiled only; nothing run, staged or promoted. The suite runs on the homelab first.

**Correction to 4.2 finding 1.** "Every episode end" is corrected to "every TERMINATED episode (time-limit cut-offs excluded)". A truncation was always a break, never a death.

**Cause: two code sites.**
1. `developmental_ai/environments/gym_pixels.py` `_engine_advance` emitted the event "died" for every terminated gym episode ("life_end" only for a truncation). The reference ViZDoom env (`tools/reftest/vizdoom_scenario_env.py`) reports a kill in `basic` and the goal in `my_way_home` as terminations, so both became deaths.
2. `developmental_ai/core/developmental_loop.py` `_life_events` treats a finished episode as a death when the game reports no `world.died` flag (`d = bool(w.get("died")) if "died" in w else not rst`). This fallback did not cause this incident (the template always sets the flag from the events), but it makes any game without a death signal count every end as a death.

Life value (`core/life_value.py`) and its pain and fear, appraisal channel C, `affect.pay`, the event records' labels and the fast learner's values all read these deaths.

**Measured evidence (the 4.2 runs).**
- In `basic`, life value recorded 133 to 300 "deaths" per run, each one a kill (the player cannot die in `basic`).
- In `emo`, the mean episode length rose from about 45 to 74 decisions. That is the timeout: the arm stopped killing, as a negative C at each kill teaches.
- In `my_way_home`, the 6 to 15 "deaths" per run were goal reaches.
- Death prediction was at chance in `basic` (AUC 0.35 to 0.60), as expected when the "deaths" are kills.

**The fix.** The game interface reports the game's own death signal; nothing declares a meaning.
1. `tools/reftest/vizdoom_scenario_env.py` puts ViZDoom's own `is_player_dead()` in `info["died"]` on every finished step. A kill, the goal and a timeout are not deaths.
2. `gym_pixels.py` reads a per-game `game.death` setting:
   - `terminal`: every termination is a death.
   - `info`: the env's own `info["died"]`. A termination without the key counts as a death, with one warning.
   - `never`: no termination is a death.
   - `{reward_below: X}`: a termination whose step reward is below X is a death.
   
   A termination that is not a death emits "exit", which `_life_events` reads as a break. Absent, the setting means `terminal` (byte-identical to the old rule), except that an env whose finished step carries `info["died"]` is read by it. `RefGymAdapter` uses `info` unless the game YAML sets another value.
3. The gym games (`configs/games/gym/`; each YAML states its reason in a comment):

   | Game | `game.death` | Why |
   |---|---|---|
   | CartPole | `terminal` | it terminates only on failure |
   | Acrobot | `never` | it terminates only at the goal |
   | MountainCar | `never` | it terminates only at the goal |
   | CliffWalking | `never` | a cliff step costs -100 and returns to the start without terminating |
   | Taxi | `never` | it terminates only on a drop-off |
   | FrozenLake | `{reward_below: 0.5}` | hole 0, goal 1 |

   This changes those games' death labels; that is the fix.
4. New switch `life_value.death_without_flag: death|break` (default `death`, today's rule; read by the loop even with life value off). `break` makes a finished episode with no death flag at all a break, for a game with no death signal. A flag, when present, is always read as it is.

Suite: `tests/environments/_death_label_smoke.py`, contracts 1 to 10. The default-unchanged contract compares every event with the old rule. The falsifier shows that the old rule counts a success as a death. The real ViZDoom check runs only where `vizdoom` imports. The minimal worlds stay unchanged.

**Which earlier results are contaminated.** These are readings of deaths, life value, pain, fear, channel C or the fast learner taken on gym or reference games whose success ends the episode.
- **This A/B:** every `emo` and `both` run on both scenarios: Slurm jobs 161 (`my_way_home`) and 172 (`basic`), plus the `emo` dry run of job 151.
  - P-RW-3 and P-RW-4 (4.2) are void as tests of emotion pay. They measure the defect, not the signal.
  - P-RW-1, P-RW-2, P-RW-5 to P-RW-7 and the `e3b`, `ctrl`, `ctrl_shift`, `rf0` and `base` arms do not read life value and stand.
- **`fl3b_20261117_wave` (GOV-032 FL-3b, ASS-036 Amendment 2): labels only.** Its gym tour (cartpole, cliffwalking, frozenlake, acrobot, taxi, mountaincar, cartpole, cliffwalking) ran the appraisal and its event records. Goal ends in every game but CartPole were tagged "died" in the appraisal dump and in the records.
  - Life value was off, so channel C and pain were absent.
  - Records are written on surprise spikes and a boundary ends a stream's moments whether it is a death or a break, so the anchors, the rehearsal and the scored forgetting measure do not depend on the label.
  - Any death count read from that dump is wrong. No result of that wave is recorded.
- **Not affected (verified from `tools/portability_wave.py`):** GOV-031 fix 6 (`lf_20261117_emotion_wave`, `lf_20261119_emotion_wave`) ran in the minimal `hazard` world, so its claim (ASS-035 Result 2) stands. The following also ran only in the minimal worlds (hazard, gift, static, chaser, door and the Phase 1 to 3 worlds), whose deaths come from the world itself:
  - FL-1 (`fl_20261117_wave`), FL-3a (`fl3_20261117_wave`), FT (`ft_20261120_*`);
  - AF-16, AF-17 and AF-20 (`af16_`, `af17_`, `af20_20261118_wave`);
  - IMP-49 (`tagrpo`);
  - every ASS-034 stage.
  
  The ASS-035 lifelong wave (`lf_20261117_lifelong_wave`) ran the gym tour without life value or the appraisal. The IMP-44/45 runs on real Doom (`pol_20261102_pain`) used `vizdoom_env.py`'s own death flag.

**Next.** Emotion pay can be tested again only after this suite passes on the homelab.

### 4.4 Screen on `defend_the_center` (owner 2026-11-29: "yes, fix the death label and follow your order"; Slurm jobs 281 suites, 282 dry run; the screen follows)

**Why this map.** In `defend_the_center` a kill does NOT end the episode and a death does (ViZDoom's own `is_player_dead()`, reported now). So a reward that pays ending episodes is not rewarded for it, and life value has real deaths to learn from. `basic` could not separate reward terms (4.2 finding 2).

**Design.** This follows the testing economy (CLAUDE.md section 0, owner 2026-11-29):
- **Code tree:** `dl_20261129_code` = `hy_20261127_code` + the death-label fix.
- **Policy:** `policy.arch: hybrid` for every arm (ASS-037 3.6: the learner that learns).
- **Seeds and budget:** 3 seeds, 32,768 decisions.
- **Wave:** `rw/dtc_wave.sbatch`, arms in `rw/dtc_arms.txt`, 15 jobs, fast nodes only.
- **Order:** suites first, then a dry run that must pass.
- **Escalation:** seeds 4 and 5 run only for an arm that leans favourably in at least 2 of 3 seeds.

| Arm | Pay |
|---|---|
| `paid` | the score only (the ceiling) |
| `base` | default intrinsic reward (0.7), no fixes |
| `rf0` | default intrinsic reward + RF-0 |
| `emo` | `rf0` + emotion pay (channel C), the first test with correct death labels |
| `e3b` | `rf0` + E3B novelty |

**Measures.** Per run, first and last tenth of episodes:
- score (kills minus deaths);
- episode length (how long a life lasts);
- with `life_value`, deaths seen and death AUC.

**Predictions, written before any result:**
- **P-D1:** `paid` learns (last-tenth score above the first tenth in 3 of 3).
- **P-D2, "does the default reward pay dying?":** in `base`, lives get SHORTER from the first to the last tenth in at least 2 of 3 seeds. Falsifier: lives as long or longer.
- **P-D3:** `rf0` lives longer than `base` (last tenth) in at least 2 of 3.
- **P-D4, emotion:** `emo` lives longer than `rf0` in at least 2 of 3, and its life-value death AUC is above 0.6.
- **P-D5:** `e3b` scores higher than `rf0` in at least 2 of 3.

**Screen rule.** An arm that leans favourably in at least 2 of 3 gets seeds 4 and 5 and is then read by the claim rule. Otherwise it stops here (futility).

**Changes before any result (owner 2026-11-30: "Can you speed these up or decrease the run/seed count?"):**
- The budget is halved to **16,384 decisions** (`SEGS=64`; on `basic` learning showed within a third of 32,768).
- **`e3b` is dropped** (4.2: no better than `rf0`), leaving 4 arms x 3 seeds = **12 runs**, and P-D5 is withdrawn.
- The leftover maze run of job 241 (`hybrid_nolat`, `my_way_home`, seed 2; that map separates nothing) was cancelled.
- The full screen is submitted by `rw/dtc_go.sh` on `skybot` only if every dry-run arm passed (log `rw/dtc_go.log`).

**Pre-flight record:**
- Suite job 281: the death-label suite exited 1 with no captured cause and no recorded node; the other five passed.
- It passed all 10 contracts when run by hand from the shared tree, and again in job 286 on `main`, where all six passed. The suite job now records each suite's node and output.
- The cause of the single failure is unknown.

## 5. Related records

[ASS-037](ass-037-default-path-audit-and-reference-test.md) (the audit and RF-0) · [ASS-034](ass-034-affective-learning-evaluation-protocol.md) (channel validation) · [ASS-007](ass-007-adaptability-evaluation-protocol.md) (claim rule) · [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md) (AF-06r, Q-3) · [ADR-012](../decisions/adr-012-affective-memory-principles.md) (clause 16) · [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) (the learning-progress gate) · [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) (the reward catalogue).

**Re-routed 2026-11-30 (owner: "Please verify this before we queue large unnecessary run which simply just wastes time").** Read at 06:40 UTC: the screen's budget is right (the paid arm still climbs at 16,384 decisions: last tenth +2.7 and +4.1 against +0.5 to +1.3 for base; at 8,192 the gap is smaller), and arms must share one budget, so no run was shortened. But `skybot` runs these jobs about 6 to 7 x slower than `main` (`paid` seed 1: 6,120 decisions in 115 min, against 16,384 in about 35 min on `main`). That task (292_0) was cancelled and resubmitted on `main` (job 303, same seed, same tree); the pending tasks 292_9 to 11 and the positive control were set to exclude `skybot`. The control was halved to 8,192 decisions, the smallest budget at which working and broken learners separate (ASS-039 section 10). No result was read before the change.

### 4.5 Result of the `defend_the_center` screen (read 2026-11-30)

**Gate.** The positive control on the same tree passed first (job 304, `dl_20261129_code`, seed 1, 8,190 decisions, 582 episodes: first tenth -125.6, last tenth +52.2, threshold -50; 16.7 min on `main`). The screen was read only after that.

**Validity.** All 12 runs reached 16,319 to 16,376 of 16,384 decisions (336 to 396 episodes), and every leg passed. All 12 ran on `main`'s GPU: each `run.log` says `Using device: cuda`. Note that `result.json` says `"device": "cpu"`. That field reports `PORT_DEVICE`, which the loop does not honour (`developmental_loop.py` picks CUDA whenever one exists). Read the device from `run.log`, never from `result.json`.

Per run, first and last tenth of episodes (score = kills minus deaths; length = decisions per life):

| Run | Score, first | Score, last | Length, first | Length, last | Life-value death AUC (last / mean) | Deaths seen |
|---|---|---|---|---|---|---|
| paid s1 | -0.03 | 2.36 | 77.1 | 104.4 | | |
| paid s2 | 0.23 | 2.71 | 83.1 | 101.7 | | |
| paid s3 | 0.44 | 4.15 | 81.8 | 125.6 | | |
| base s1 | 0.13 | 0.49 | 80.6 | 86.2 | | |
| base s2 | 0.38 | 1.29 | 85.5 | 99.5 | | |
| base s3 | 0.86 | 0.54 | 90.0 | 87.9 | | |
| rf0 s1 | 0.19 | 1.33 | 79.5 | 96.0 | | |
| rf0 s2 | 0.72 | 1.64 | 85.9 | 101.5 | | |
| rf0 s3 | 0.59 | 0.51 | 85.5 | 85.8 | | |
| emo s1 | 0.44 | 0.81 | 83.4 | 89.8 | 0.96 / 0.89 | 363 |
| emo s2 | 0.32 | 0.59 | 81.5 | 89.0 | 0.94 / 0.80 | 374 |
| emo s3 | 0.16 | 0.03 | 79.6 | 81.4 | 0.94 / 0.91 | 375 |

**Predictions:**
- **P-D1, holds (3 of 3).** `paid` learns. Score rises by 2.4 to 3.7, and lives get 22 to 44 decisions longer. The learner and the map can show a reward effect.
- **P-D2, falsified (1 of 3).** In `base`, lives get LONGER in 2 of 3 seeds (+5.6, +14.0, -2.1). On this map the default reward does not measurably pay dying.
- **P-D3, leans favourably (2 of 3, weakly).** `rf0` lives longer than `base` in the last tenth: +9.8, +2.0, -2.1. Its score is higher in 2 of 3 (+0.84, +0.35, -0.03). The second seed's margin is small, and no A/A floor exists for this map yet.
- **P-D4, fails (0 of 3).** `emo` lives SHORTER than `rf0` in every seed (-6.3, -12.5, -4.4), and its score is lower in 3 of 3.
  - The life-value head does learn to predict death: AUC 0.94 to 0.96 at the end, well above 0.6.
  - So the instrument works, and with correct death labels the emotion pay (channel C at 0.5, fear 0.1) still makes behaviour worse.
  - Futility stop for `emo`: no seeds 4 and 5.

**Screen rule.** Only `rf0` leans favourably, so seeds 4 and 5 run for `rf0` and for `base` (its paired control). They are Slurm job 321 (`rw/dtc_s45_wave.sbatch`, a copy of `dtc_wave.sbatch` reading `rw/dtc_s45_arms.txt` with seed offset 3), on `main` only.
- If `rf0` then holds in at least 4 of 5, it needs an A/A twin (`rf0_aa`, seeds 1001 to 1005) for the t-adjusted floor before the claim rule can be read. That twin is not queued.
- If `rf0` does not hold, it stops for futility.

**Seeds 4 and 5 (job 321, read 2026-11-30).** All 4 runs used `cuda` and reached at least 16,313 decisions.

| Seed | `base` score, last tenth | `rf0` score, last tenth | `base` length, last tenth | `rf0` length, last tenth | Length, `rf0` minus `base` |
|---|---|---|---|---|---|
| 4 | 2.88 | 0.77 | 109.5 | 88.3 | -21.2 |
| 5 | 2.06 | 0.70 | 104.0 | 86.7 | -17.3 |

**Over 5 seeds, `rf0` against `base`:**
- Length: +9.8, +2.0, -2.1, -21.2, -17.3 (2 of 5, mean -5.8).
- Score: +0.84, +0.35, -0.03, -2.11, -1.36 (2 of 5, mean -0.46).
- **P-D3 does not hold. `rf0` stops for futility**, and no A/A twin is needed.

**Noise.** `base` seeds 4 and 5 reached a score of 2.1 to 2.9, close to the paid arm (2.4 to 4.2). Seeds 1 to 3 reached 0.5 to 1.3. Seed-to-seed spread on this map, at 16,384 decisions, is as large as the effects screened for. Any later reward screen here needs the A/A floor measured first, or a longer budget.

**Outcome of the screen:**
- No reward variant beats the default intrinsic reward on `defend_the_center`.
- The emotion pay is worse.
- The default reward does not pay dying.

### 4.6 The A/A floor on `defend_the_center` (owner 2026-12-03: "keep working on adjustments right now and do a and b")

**Why.** Section 4.5 found that `base` seeds alone spread as widely as the effects screened for: last-tenth score 0.49 to 2.88 and length 86 to 110 across five seeds. No reward screen on this map can be read by the claim rule until the map's A/A floor is measured ([ASS-007](ass-007-adaptability-evaluation-protocol.md) Amendment 10).

**Design.** One question, no new code in the learner:
- **Arm:** `base`'s A/A twin, the same arm at seeds 1001 to 1005 (seed + 1000, so the twin differs from its control only in the noise the floor measures). Paired with the five `base` runs of 4.5 (seeds 1 to 5, jobs 292 and 321).
- **Everything else is identical:**
  - the tree `dl_20261129_code`, whose positive control passed (job 304);
  - the overlay (`rw/dtc_s45_arms.txt` line 1, verbatim);
  - the budget (16,384 decisions);
  - the harness, and `main`'s GPU.
- **Wave:** `rw/dtc_aa_wave.sbatch` (tracked as `tools/reftest/dtc_aa_wave.sbatch`). It is a copy of `rw/dtc_s45_wave.sbatch` that differs only in the seed arithmetic, the job name, the log name, a saved `overlay.json` and a recorded peak RSS (diff checked on staging).
- **Scheduling:** 5 jobs at `--mem=5000`, so at most 2 at a time on `main` (about 35 min each, about 1.75 h in all).
- **No dry run.** No switch is new, the arm already ran five times on this tree and harness, and the only change is the seed.
- **Scorer:** `tools/reftest/dtc_aa_check.py` (contracts A to C in `tests/audits/_dtc_aa_check_smoke.py`). Its instrument check reproduces 4.5's published `base` values to their printed precision. On staging, the first version used a tolerance of 0.01 and failed 4 of 5 seeds on rounding alone (86.23 printed as 86.2), so the tolerance is now half a unit of the printed digit. With that, it reproduced all five.

**Measures.** Per run, the last-tenth score (kills minus deaths) and last-tenth length (decisions per life), as in 4.5. The A/A differences are twin minus base per seed (`twin_vs_base_better`), and their SD is the A/A SD. The floor is the t-adjusted floor (`power_plan.kofn_verdict`, `floor_rule="t"`, df 4, family 10 as in 4.2) times that SD.

**Predictions (written 2026-12-03, before any twin ran):**
- **P-AA1, instrument:** the claim rule applied to the A/A itself does not claim, for either measure.
- **P-AA2, sizing (a decision rule, not a hypothesis):**
  - If the length floor is above 10 decisions, or the score floor above 1.0, then 5 seeds at 16,384 decisions cannot resolve effects of the size 4.5 screened for. The paid ceiling's own gap over `base` is about +13 in length and +1.6 in score on the 4.5 means. The next reward screen here would then need a longer budget or more seeds (the owner's call).
  - If both floors are below, 16,384 decisions and 5 seeds are adequate for effects beyond them.
- **P-AA3, descriptive:** 4.5's `rf0` minus `base` differences, read against the new floor, do not claim (`rf0` already stopped for futility).

**Result (read 2026-12-03; job 422, scored by `dtc_aa_check.py`).**
- **Validity:** all 5 twins ended `rc=0` and passed, on `main`'s GPU (`Using device: cuda` in every `run.log`), with the same step count as `base` (32,768 across both streams). There were no hung steps, and peaks were 5.00 to 5.04 GB. The scorer's instrument check reproduced the five published `base` values first.

| Seed | `base` score, last tenth | twin score, last tenth | `base` length, last tenth | twin length, last tenth |
|---|---|---|---|---|
| 1 / 1001 | 0.49 | 1.57 | 86.2 | 102.9 |
| 2 / 1002 | 1.29 | 1.54 | 99.5 | 100.6 |
| 3 / 1003 | 0.54 | 1.39 | 87.9 | 98.9 |
| 4 / 1004 | 2.88 | 0.85 | 109.5 | 91.1 |
| 5 / 1005 | 2.06 | 1.65 | 104.0 | 103.4 |

- **A/A differences** (twin minus base, `twin_vs_base_better`):
  - length +16.65, +1.13, +10.95, -18.41, -0.65: SD 13.41, so the **floor is 17.97 decisions** (1.34 SD);
  - score +1.08, +0.25, +0.85, -2.03, -0.41: SD 1.25, so the **floor is 1.67**.
  - Across all 10 runs, the spread is 7.6 decisions in length and 0.72 in score.
- **P-AA1 holds.** The A/A does not claim (0 of 5 beyond the floor, for both measures).
- **P-AA2: both floors are above the decision rule's limits** (17.97 > 10 decisions; 1.67 > 1.0). At 16,384 decisions, five seeds cannot resolve effects of the size 4.5 screened for. Even the paid ceiling's mean gap over `base` (about +13 in length and +1.6 in score) is under these floors. The next reward screen on this map needs a longer budget or more seeds (the owner's call), and the budget should be one where the paid arm's gap clears the floor.
- **P-AA3 holds.** `rf0`'s differences from 4.5 have 0 of 5 beyond the floor in either measure: no claim, as its futility stop already said.
- **Also read: `base` seeds 4 and 5 were noise, not a better arm.** Their twins (1004, 1005) end at 0.85 and 1.65, against 2.88 and 2.06.

### 4.7 What this means in plain terms, and the next actions (owner 2026-12-04: "can you please record these results in the docs as well as the actions to take next")

**In plain terms.**
- **What was measured:** the same setup was rerun five times with different random seeds and compared with its original. Identical setups differed by up to 18 decisions of life length and about 2 points of score.
- **What that means:** at 16,384 decisions with 5 seeds, a change must beat that spread to count, and even paying the agent for the score directly does not.
- **Nothing tested here was shown wrong.** The test was too short and too noisy to judge reward changes.
- **How often a real effect would pass the claim rule** (computed with `tools/power_plan.py` from this A/A SD; a real effect as large as the paid arm's gap, about 1 A/A SD in length and 1.3 in score):

| Seeds | Length: chance a paid-sized effect passes | Score: chance a paid-sized effect passes |
|---|---|---|
| 5 | 6 % | 17 % |
| 8 | 29 % | 54 % |
| 10 | 36 % | 65 % |
| 15 | 61 % | 88 % |
| 20 | 77 % | not computed |

More seeds lower the floor, but the rule then requires more of them to clear it (7 of 8, 8 of 10), so seeds alone need about 15 to 20 per arm.

**Next actions, in order (proposed; each is the owner's call):**
1. **D-1, a sizing run before any further reward screen here.**
   - Run `paid` and `base` at 32,768 decisions, 3 seeds each, on the same tree and harness, on `main`. That is about 70 min per run, 2 at a time, about 3.5 h in all.
   - Read whether the paid arm's gap over `base` grows faster than the spread between seeds (4.5's paid curves were still climbing at 16,384).
   - If it does, measure the A/A floor at that budget (5 twins) and use that budget.
   - If it does not, this map cannot separate reward terms at an affordable cost. Choose another rung of the ladder for reward work, or accept 15 or more seeds per arm.
2. **D-2:** no reward screen on `defend_the_center` until D-1 is read. RF-0, E3B, control progress and emotion pay stay where 4.5 left them: no variant beats the default, and emotion pay is worse.

### 4.8 D-1 submission and evidence check, 2026-12-04

Slurm job 441 re-scored the archived A/A episodes on the CPU cluster. All five base readings reproduced the published values. The five-pair floors were 17.965 decisions and 1.674 score. The reporter now rejects a missing twin before computing either floor.

Sizing array 445 uses the original `dl_20261129_code` trainer and probe, the historical paid and base overlays, seeds 1–3, and 128 segments of 256 decisions per stream. Output goes under `runs/dtc32k_*`. It is pinned to `main` with two runs at a time. The scheduler reported an unexpected reboot and had the node DOWN at submission.

Report job 447 depends on all six tasks exiting successfully. It runs `dtc_aa_check.py RUNS_ROOT --sizing` and checks each tour's seed, game, stream count, budget and completion. For length and score separately, it compares the mean paired paid-minus-base gap at each budget with the pooled within-arm sample SD across the same three seeds. An increase in the gap measured in SDs favours measuring the longer-budget A/A floor. Mixed directions should be reported separately. This is a sizing comparison with three pairs.

### 4.9 Result of D-1 (read 2026-12-05; array 445, report 447)

**Validity.** All six runs (`paid` and `base`, seeds 1 to 3, 32,768 decisions per stream) ended `rc=0` and passed (610 to 755 episodes). Report 447 ran only after all six succeeded (its dependency), with output in `runs/verify_20261204_S47Uxa/final/dtc32k_447.json`.

| Measure | Budget | `paid` minus `base`, per seed | Mean gap | Pooled within-arm SD | Gap in SDs |
|---|---|---|---|---|---|
| Life length (last tenth) | 16,384 | +18.2, +2.2, +37.7 | +19.4 | 10.6 | 1.83 |
| Life length (last tenth) | 32,768 | +36.5, +10.9, +11.7 | +19.7 | 8.0 | **2.45** |
| Score (last tenth) | 16,384 | +1.9, +1.4, +3.6 | +2.3 | 0.74 | 3.11 |
| Score (last tenth) | 32,768 | +3.0, +0.3, +1.7 | +1.7 | 0.71 | **2.37** |

(The 16,384 rows use seeds 1 to 3 of section 4.5, so their means differ from 4.7's five-seed `base` figures.)

**Reading by the rule of section 4.8, measure by measure:**
- **Length: improved** (1.83 to 2.45 SDs). The rule favours measuring the A/A floor at 32,768 decisions (`dtc_aa_wave.sbatch MODE=floor32k`: `base` seeds 4 and 5 plus twins 1001 to 1005, 7 runs).
- **Score: not improved** (3.11 to 2.37 SDs).
- **Caveats, recorded beside the rule's outcome and not replacing it:**
  - The length gap itself did not grow (+19.4 to +19.7 decisions); the improvement comes from a smaller spread between seeds.
  - With three pairs, one seed carries much of it (+36.5 of the three gaps at 32,768).
  - Doubling the budget doubles the cost of every later screen on this map.
- **Decision, the owner's:**
  - **(a)** keep 16,384 decisions and treat `defend_the_center` as unable to separate reward terms at affordable cost;
  - **(b)** run `floor32k` (7 runs, about 8 h on `main`) and screen at 32,768 if its length floor is below the gaps seen here;
  - **(c)** move reward work to another rung.
- Until the owner decides, D-2 stands: no reward screen on this map.

### 4.10 Owner's decision on D-1 (2026-12-05: "go with (a)")

**(a): stay at 16,384 decisions and stop using `defend_the_center` for reward screens.** At an affordable budget its A/A floor (section 4.6) is wider than the reward effects being screened, and doubling the budget (section 4.9) did not grow the length gap and shrank the score gap. `floor32k` is not run for this purpose. D-2 becomes permanent for this map at this budget: no reward screen on `defend_the_center`. The section 4.5 reads stand as recorded. Where reward work goes next is a separate decision.

### 4.11 Where reward work goes next: a rung survey (proposed 2026-12-05; owner: "(c)")

**What a reward rung needs** (each from a measured failure above):
- **R1, the paid control learns it** within 16,384 decisions in at least 2 of 3 seeds (`health_gathering` and `my_way_home` failed: ASS-037 3.4, section 4.2).
- **R2, success does not end the episode** (`basic`: any reward that ends episodes learns it, section 4.2 finding 2).
- **R3, a real death signal**, so emotion pay can be read (section 4.3).
- **R4, the paid-minus-default gap is large against the spread between seeds** (`defend_the_center` failed, sections 4.6 and 4.9).
- **R5, the default reward does not already reach the paid level** (`basic` failed).

**Candidates.** Two installed ViZDoom scenarios have never been run here: `take_cover` (dodge fireballs; the score is time alive) and `defend_the_line` (kill an advancing line of monsters; kills do not end the episode). Both meet R2 and R3 by construction. R1, R4 and R5 are unknown. (`predict_position` and `rocket_basic` end the episode on success; `deadly_corridor` and `health_gathering_supreme` are harder than maps already out of reach.)

**Proposed survey (owner's call):** add both scenarios to `vizdoom_scenario_env.SCENARIOS` (the only code change), on a fresh immutable tree with its own positive control (R-1) and a dry run recording peak RSS. Then `paid` (score only) and `base` (default intrinsic, score never paid), `hybrid`, seeds 1 to 3, 16,384 decisions, on `main`: 12 runs, about 35 min each, 3 at a time, about 2.5 h. It runs after M-1a, which holds two slots on `main` now.

**Reading, registered before any run, per map, on the last-tenth score:**
- **The map passes** if `paid` is above `base` in 3 of 3 seeds (R1, R5), the paid arm's last tenth is above its first tenth in at least 2 of 3 (R1), and the mean gap is at least 3 pooled within-arm SDs (R4, the yardstick of section 4.9; `defend_the_center` read 3.11 on score but failed on its A/A floor, so passing here only earns an A/A floor wave).
- **If both pass:** the larger gap in SDs is measured first, with an A/A floor (5 `base` twins) before any reward screen.
- **If neither passes:** build a small pixel rung instead (like the cue maze: repeated pickups that do not end the episode, a hazard that kills, fixed episode length), designed for R1 to R5. That is a separate proposal.

#### 4.11.1 Built, reviewed and registered before the survey runs (owner 2026-12-05: "yes go ahead with both, M-1b first")

- **Tree** `rs_20261205_code` = `dl_20261129_code` (the `defend_the_center` tree) plus five files: `tools/reftest/vizdoom_scenario_env.py` (the two scenario names and the death fix below), `tools/reftest/rung_survey.sbatch` (a copy of `dtc_aa_wave.sbatch` with the scenario and controller width per index), `tools/reftest/rung_survey_check.py` (the reader of this rule), and their suites.
- **A death-label defect, caught by cold review before staging** (ASS-013 section 46). Neither scenario sets `episode_timeout`, and the env read a timeout of 0 as "every end is a timeout". Every death would have been a truncation, so R3 would have been silently false. Fixed: a timeout counts only when one is set. Contract 11 of `tests/environments/_death_label_smoke.py` needs a death in both maps to be a termination, and fails on the old rule. `defend_the_center` and `basic` read as before.
- **Changes from 4.11's plan, recorded before any run:**
  - **2 at a time, not 3.** Runs of this harness peak at about 5.0 GB (`dtc` 16k and 32k), so 3 would exceed `main`'s 12,952 MB. That is about 3.5 h, not 2.5 h.
  - **Completeness** is read from the tour's own step count (2 x 16,384), plus at least 20 episodes covering both streams. These maps have no timeout, so a long last life may span the end of the budget.
- **The 3-of-3 condition is implied by the 3-SD bar** with 3 seeds and this pooled SD: losing any seed caps the gap at 2.31 SDs (checked over 20,000 random draws in the reader's suite). Both stay in the rule as written. Zero spread with a positive gap counts as beyond 3 SDs.
- **Chain**, each step gated on the one before: an on-host pre-flight (both suites from the new tree on `main`), the positive control (`posctl`, R-1), 4 dry runs (seed 1, 4 segments) and their completeness read, then the 12 survey runs and the reading.

#### 4.11.2 Survey result (read 2026-12-06; jobs 472-477, tree `rs_20261205_code`)

**Chain:** every step completed:
- pre-flight on `main`: death-label contracts 1-11 and the reader suite, ALL PASS;
- `posctl` 473: PASS, -125.6 to +52.2;
- 4 dry runs, read complete;
- 12 survey runs: every tour passed at 2 x 16,384 decisions, peak RSS 4.83-4.93 GB, no pauses;
- reading 477: `runs/rs_20261205_dispatch/survey.json`.

**Registered reading (last-tenth score, 3 seeds):**

| Map | paid | base | paid - base | paid above base | paid rises | gap / pooled SD | Verdict |
|---|---|---|---|---|---|---|---|
| `take_cover` | 319.7, 485.1, 471.4 | 385.9, 457.1, 336.0 | -66.2, +28.0, +135.4 | 2 of 3 | 3 of 3 | 32.4 / 77.9 = 0.42 | fails |
| `defend_the_line` | 15.38, 15.19, 12.90 | 8.88, 10.48, 10.91 | +6.51, +4.71, +1.99 | 3 of 3 | 3 of 3 | 4.40 / 1.235 = 3.57 | **passes** |

By the rule, the next step is an **A/A floor wave on `defend_the_line`** (owner's call). `take_cover` is dropped; there `base` learns as well as `paid` (R5 fails).

**Independent audit (results-auditor, 2026-12-06).** It recomputed every number from `returns.jsonl` and every one matches. It added these qualifications:
- **Random-play episodes in every log.** Each `returns.jsonl` begins with the harness's held-out random-play episodes, written through the same game file: 3 in `defend_the_line`, 5 in `take_cover`, identical across runs. The reader counted them in the first tenth.
  - The last tenth, the gap and both verdicts are unchanged.
  - With trained episodes only, `take_cover`'s "paid rises" is 2 of 3, not 3 of 3; `defend_the_line` stays 3 of 3, at 3.53 SDs.
  - The `defend_the_center` harness writes the same log, so its first-tenth figures probably carry these episodes too. Not checked.
  - The reader's defect is recorded in ASS-013 section 47.
- **The pass is fragile.** With 3 seeds the pooled SD has 4 degrees of freedom, so the gap is anywhere from 1.2 to 6.0 SDs (95 %). Any one of these drops it below 3:
  - paid seed 3 lower by 0.52, which is 0.37 of that run's own standard error;
  - leaving out seed 1 (2.88) or seed 2 (2.65).
  
  On `defend_the_center` the same yardstick read 3.11 and then lost to its A/A floor (sections 4.6, 4.9).
- **The score mostly follows survival.** The score is kills minus 1. Score and length correlate at r = 0.87-0.92 within runs. `paid` lives 27 % longer, but kills only 12 % faster per decision. Length gives the same 3.52 SDs, so it is not independent support.
- **`base` learns too**, 3 of 3 seeds; it ends lower.
- **Death signal not measured here.** The runs carry no death-label counter (`effect_counters` empty). R3 holds by construction and by contract 11, not by measurement inside these runs. It must be counted in the loop before any emotion arm runs here. The A/A floor wave does not depend on it.

**What this licenses:** `defend_the_line` passes the survey screen and earns an A/A floor wave. It does not license a claim that `paid` separates from `base` (no floor exists for this map, 3 seeds, about 35-minute runs).

**Proposed wave (owner's call):** 5 `base` twins at 16,384 decisions, seeds 1001-1005, plus `base` seeds 4 and 5 so every twin pairs. The floor is t-adjusted (`kofn_verdict`, `floor_rule="t"`) on last-tenth score and length. If the floor is below the gap (about +4.4 score, +33 length), the map can carry a reward screen; if above, it goes the way of `defend_the_center`. Two small changes would go in first:
- the reader skips the held-out episodes;
- a counter of deaths read as terminations, for R3.

### 4.12 The A/A floor on `defend_the_line` (registered 2026-12-06 before any run; owner: "go ahead with both, the floor wave first")

**Question:** is the seed-to-seed noise of `base` on `defend_the_line` small enough for the survey's paid-minus-base gap to be read? The same question as 4.6, on the map that passed 4.11.2.

**Tree** `aa_20261206_code` = `rs_20261205_code` plus:
- **The death counter (R3 measured).** `tools/reftest/ref_gym_adapter.py` writes each episode's end event (`died` | `exit` | `life_end`, the event the loop is handed) into its `returns.jsonl` line. Telemetry only.
- **The reader.** `tools/reftest/rung_survey_check.py` drops the held-out episodes (ASS-013 section 47) and gains `neutral`, `floordry` and `floor` modes. Contracts G, H and I, each with a falsifier, are in `tests/audits/_rung_survey_check_smoke.py`.
- **The wave modes** in `tools/reftest/rung_survey.sbatch`.

**Chain, each step gated on the one before:**
1. Pre-flight suites on `main`.
2. **Neutrality.** Two CPU runs on `skybot` (base, seed 1, 2 segments), one from the old tree and one from the new. Their episodes and PPO updates must be identical, and only the new log may carry `end`. This shows the change is telemetry, so the new runs may pair with the survey's base seeds 1-3.
3. The positive control on the new tree (R-1).
4. One dry run (base, seed 4, 4 segments). It must hand the loop deaths, and only deaths.
5. **The wave:** 7 runs at 16,384 decisions, 2 at a time on `main`: base seeds 4 and 5 (prefix `rs`) and the twins at seeds 1001-1005 (prefix `rsaa`). About 2.2 h.
6. The reading.

**Registered reading** (`rung_survey_check.py RUNS_ROOT floor`):
- **Instrument check:** base seeds 1-3 reproduce the survey's last-tenth values to 0.0005.
- **Death counter:** every new run's ends are all `died`. These maps have no timeout, and a life cut by the budget is not logged.
- **Pairs:** twin(s + 1000) minus base(s), s = 1..5, last-tenth score and length.
- **Floor:** the A/A SD, and the t-adjusted floor (`kofn_verdict`, `floor_rule="t"`, df 4, family 10), exactly as 4.6.
- **P-AA1:** the A/A must not claim.
- **The map CAN carry a reward screen** if the score floor is below the survey's mean paid-minus-base gap on score. On trained episodes that gap is +4.46 (paid 15.50/15.25/12.90, base 8.88/10.48/10.91). Otherwise it cannot, and reward screening goes to a designed pixel rung (4.11). Length is descriptive.
- **Descriptive:** how many of the 3 survey gaps lie beyond the floor.

Either way, any reward screen there is a new proposal, the owner's call, at 5 seeds under the claim rule.

**Correction to 4.11.2.** It says the last tenth is unchanged by dropping the held-out episodes. That is true for `base` but not for `paid`: dropping 3 rows changes n = episodes // 10 in two paid runs, so paid's last tenth becomes 15.50/15.25/12.90 and the gap +4.46 (3.53 SDs). No verdict changes.

**Cold review before staging (2026-12-06).** It found no defect that would let either wave pass silently. Fixed before staging:
- **M-1d's effect rule** now counts a KL stop only on 512-row, minibatched, whole-rollout updates. Another row count changes the epoch length, so the old cadence could trip off a multiple of 16; falsifier: a stop at 17 on 520 rows.
- **The neutrality check** now:
  - ignores only the producers' wall-clock fields (`train_s`, `t`; checked against a retained probe row);
  - treats NaN as equal;
  - names the fields that differ;
  - requires trained episodes on both streams, so the held-out rows alone cannot pass it;
  - requires every `Using device:` line in both logs to read `cpu` (the tour's own `device` field reads `cpu` even on CUDA in these trees).
- **Contract H's** "only deaths" falsifier is isolated (one `exit`, one `life_end`, a missing field, each failing on its own).
- **Contract I** gained falsifiers for the update comparison, an `end` in the old log, a CUDA line and held-out-only logs.
- **The wave script** unsets an inherited `PORT_DEVICE` in GPU modes and logs the torch and ViZDoom versions.
- **Instrument check:** the reader reproduces the instrument values (base seeds 1-3) exactly on the retained runs.

#### 4.12.1 Result (read 2026-12-06; jobs 492-499, `runs/aa_20261206_dispatch/floor.json`)

**Gates.** Pre-flight on `main` ALL PASS. Neutrality (493-494): the old and new trees gave identical episodes and PPO
updates on the CPU; only the new log carries `end`, and every end is `died`. Positive control 495 PASS (-125.57 to
+52.17, as on the survey tree). Dry run 497: 16 episodes, all `died`, 3 held-out episodes dropped, peak 3.46 GB.

**Registered reading:**
- **Instrument check** passed: base seeds 1-3 reproduce the survey's values.
- **Death counter** passed: all 7 new runs ended every episode in `died` (221-255 episodes each). R3 is now measured:
  on this map the loop is handed deaths, and only deaths.
- **Pairs (twin minus base, seeds 1-5), last-tenth score:** -1.20, -4.57, +1.54, -1.30, +1.22 (mean -0.86).
  A/A SD 2.46; t-adjusted floor **3.29**. Length: -6.1, -37.2, +16.1, -4.3, +7.3; SD 20.2; floor 27.1.
- **P-AA1 met:** the A/A does not claim (0 of 5 pairs beyond the floor on either measure).
- **The map CAN carry a reward screen:** the score floor (3.29) is below the survey's mean paid-minus-base gap (+4.46).
  The length floor (27.1) is also below its gap (+33.5); descriptive only.
- **Descriptive:** 2 of the 3 survey gaps lie beyond the floor (+6.63 and +4.77; seed 3's +1.99 does not), on both measures.

**What this does and does not say.**
- The margin is modest: the mean gap is 1.36 times the floor, and one of the three survey seeds would not clear it.
  A 5-seed screen under the claim rule needs 4 of 5 paid-minus-base pairs beyond 3.29; the survey had 2 of 3, so a pass
  is plausible, not assured.
- `base` alone spreads widely: last tenths 8.26-10.91 over seeds 1-5, and the twins 5.91-12.46. Unlike
  `defend_the_center` (4.6: floor 1.67 against a gap of +1.6), the effect here is larger than that spread.
- Any reward screen on `defend_the_line` is a new proposal, the owner's call (5 seeds, the claim rule, this floor).

### 4.13 The 5-seed screen on `defend_the_line`: `paid` against `base` under the claim rule (registered 2026-12-06 before any run; owner: "go ahead with the 5-seed reward screen on defend_the_line")

**Question:** does `defend_the_line` separate a reward that pays the score (`paid`) from the default intrinsic reward
(`base`) under the claim rule? This is the map's own positive control: until it does, no other reward term can be
screened there.

**Runs.** The testing economy's step 2 (seeds 4 and 5 for an arm that leaned favourably).
- Already run: `paid` seeds 1-3 (survey, `rs_20261205_code`), `base` seeds 1-5 and the twins 1001-1005 (`aa_20261206_code`).
- New: `paid` seeds 4 and 5, 16,384 decisions, `aa_20261206_code` unchanged (its positive control passed as job 495), 2
  at once on `main`; wave `rung_survey.sbatch` `MODE=screen`, run from a reader directory beside the tree.
- The two trees differ only in telemetry (neutrality 493-494, read on `base`; `paid` differs only in two overlay weights).
- No dry run: no new switch, and the reader fails the reading if a run is incomplete or hands the loop anything but deaths.

**Registered reading** (`rung_survey_check.py RUNS_ROOT screen`; contracts J and J-falsifiers):
- **Instrument:** `base` and `paid` seeds 1-3 reproduce the survey's last tenths (to 0.0005), and the score floor
  recomputed from the retained runs equals 4.12.1's **3.292** (to 0.001).
- **Death counter:** both new runs end every episode in `died`.
- **CLAIM** (last-tenth score): `kofn_verdict(paid(s) - base(s), A/A SD, alpha 0.05, family 10, floor_rule "t", df 4)`:
  at least 4 of 5 pairs beyond 3.29 and a positive mean. Length under the same rule is descriptive.
- Seeds 1-3 give +6.63, +4.77, +1.99: **the claim needs both new seeds beyond the floor** (paid above about 12.4 and 11.6).
- **If it claims:** reward terms can be screened on this map against `base` (owner's call). **If not:** the map cannot
  separate even the paid score from `base` at claim strength, and reward screening goes to a designed pixel rung (4.11).

#### 4.13.1 Result (read 2026-12-06; jobs 513-515, `runs/screen_20261206_dispatch/screen.json`)

**Registered reading: NO CLAIM.**
- Instrument and death counter passed: `base` and `paid` seeds 1-3 reproduce the survey, the recomputed floor is 3.292,
  and both new runs ended every episode in `died` (215, 218).
- New `paid` last tenths: seed 4 13.00, seed 5 8.95 (`base` 9.13, 8.26).
- **Paid minus base, last-tenth score, seeds 1-5:** +6.63, +4.77, +1.99, +3.87, +0.69. Mean +3.59; **3 of 5 beyond
  the floor 3.29** (4 needed).
- Length (descriptive): +46.6, +40.9, +12.9, +18.8, -4.1; 2 of 5 beyond 27.1.

**What it says.**
- `paid` is above `base` in 5 of 5 seeds and the mean gap is positive. But two seeds' gaps are inside the noise that
  identical arms show, so under the claim rule `defend_the_line` does not separate paying the score from the default
  reward at 16,384 decisions. Per the registered branch, reward screening goes to a designed pixel rung (4.11), the
  owner's call.
- The survey's 3-seed pass (4.11.2) overstated the effect, as its audit warned (1.2-6.0 SD at 3 seeds). The two new
  seeds were the test, and one of them (+0.69) is about one quarter of the survey's mean gap.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-035](ass-035-lifelong-fixes-protocol.md): Protocol and predictions for the lifelong-learning fixes
- [ASS-036](ass-036-fast-learner-protocol.md): Protocol and predictions for the fast learner
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ASS-043](ass-043-forced-walk-memory-screen.md): Can the policy use a cue after five forced moves?
<!-- backlinks:end -->
