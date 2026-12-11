# SkyBot's PPO: code audit, defects and the tests that would confirm the fixes

> **Document control:** [RES-019](../README.md#research) · Research / code audit · **State:** Audit read 2026-12-06; one defect confirmed by a witness test (F-1), the others proposed for test; nothing changed in the learner · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-12-06. **Authority:** the owner, 2026-12-06: "Please look through SkyBot's PPO, if there is anything
clearly flawed please document and propose tests comparing different settings that may be flawed. If there doesn't
immediately appear like anything is flawed, perhaps we need to consider an alternative to SkyBot's PPO which might be a
better fit? Or perhaps do we need a rebuild."

**Why now.** On the forced-visible maze, SkyBot's policy learns the cue within a few hundred trials and then breaks in
8 of 9 seeds ([ASS-043](../assurance/ass-043-forced-walk-memory-screen.md) sections 6, 6.2, 6.5.1); Stable-Baselines3's
PPO learns the same task more slowly and holds it 3 of 3 with no break (ASS-043 6.6.1). The fault is in SkyBot's learner.
This audit reads the PPO (`developmental_ai/policy/actor_critic.py`, `StandaloneActorCritic`, about 1,700 lines) and the
loop code that feeds it. It corrects one line of [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md)
(F-8).

## 1. Verdict

**No rebuild.** The PPO itself is textbook and mostly correct: clipped objective, per-stream GAE with the right
bootstrap, log-probabilities stored at act time and recomputed on the same masked, bounded distribution, separate actor
and critic gradient clipping, a k3 KL estimate, symlog values decoded at one site. RES-015's reading of these parts
(section "What is not wrong") stands.

**One clear design defect (F-1), the confidence cap.** It explains the breaks quantitatively, and it runs in every game.
Most of the rest are settings far more aggressive than standard PPO (F-2), and a few smaller issues. An alternative
learner is not indicated until F-1 and F-2 are tested; if both fixes fail, section 5 says what to try next.

## 2. Findings, most severe first

### F-1 (defect, confirmed): the logit cap kills the gradient at saturation and makes breaks all-or-nothing

**Where:** `StandaloneActorCritic._bound_logits` (`policy.logit_range: 5.0`, `logit_bound_valid_only: true`,
`configs/minecraft_skybot.yaml` and `configs/universal.yaml`; every game).

**What it does.** When the spread of the valid logits exceeds the range R, it RESCALES them: `c * R / spread`. The
output is then independent of the spread, so:
- **Two valid actions** (the maze junction; any binary choice): the output is a constant (+-R/2) past the cap, so the
  row gives the network **zero gradient**, from the PPO term AND from the entropy bonus. Measured: gradient 6.3e-3 at a
  gap of 4.9, exactly 0 at 5.1, 8 and 40 (`tests/policy/_logit_cap_gradient_smoke.py`, contract A).
- **More valid actions** (the Doom maps): the gradient along the spread direction is zero, so the gap between the best
  and worst action can neither grow nor be pushed back by that row; the other directions keep a gradient (contract C).

**Why that breaks learning.** The code's own rationale says the cap keeps "the entropy gradient never vanishes and a
collapsed policy can always recover". For two actions the opposite holds. Once a state saturates, nothing in its own
rows holds its raw logits in place. But the shared conv encoder keeps moving: the critic's loss trains it every step,
other states' rows train it, and Adam's momentum carries on. The raw gap drifts with no restoring force; when its sign
changes, the choice flips WHOLE, from 0.993 to 0.007. That flip has KL 4.93 at R = 5 (contract B).

**Evidence that this is what happened.**
- Every M-1d single-step break had minibatch KL 4.27-5.45 (ASS-043 6.5.1), the size of a full flip at the cap.
- In M-1d's probe rows (`max_prob` is a mean over rows; 5 of 6 are forced rows at 1.0, so junction rows at the cap
  read (5 + 0.9933) / 6 = 0.9989): the junction rows sat at the cap in 44, 40 and 60 of 64 updates. **11 of the 12 flips
  (minibatch KL above 3) came in the update right after one at the cap.**
- SB3, which has no such cap, held the same task with no break in about 26,000 trials (ASS-043 6.6.1).

**Recommended action.** Replace the rescale with a cap that keeps a gradient, behind a default-off switch
(`policy.logit_bound_mode: rescale` (today) | `tanh`, where `tanh` = `R/2 * tanh(2c / R)` on the centred valid logits:
the same bound, smooth, with a gradient everywhere). Or remove the cap and keep only the entropy bonus, as SB3 does.
The tests (T-2, T-3) decide which; changing the default is the owner's call.

### F-2 (settings, strong suspect): updates far more aggressive than standard PPO

| Setting | SkyBot live | SB3 / CleanRL standard |
|---|---|---|
| Gradient steps per rollout sample | 64 steps over 512 rows (1 per 8 rows) | 16 over 1,024 (1 per 64) |
| Minibatch | 32 rows | 256 |
| Clip range | 0.2 | 0.1 (SB3 Atari) |
| Learning rate | 3e-4 | 2.5e-4 |
| `n_epochs` | 10 requested, 4 run (the 64-step cap) | 4 |
| Adam epsilon | 1e-8 (PyTorch default) | 1e-5 |

About 8 times more gradient steps per sample, on minibatches 8 times smaller and noisier. On a solved task the
normalised advantages are mostly noise, so the extra steps are noise steps; with F-1 they also push states toward the
cap faster. The KL guard (`target_kl` 0.05, actor frozen after the trip) is checked only after a step, so it cannot stop
the step that flips (ASS-043 6.5.1).

**Recommended action.** Test (T-1 is running; T-4 isolates the step count from the cap).

### F-3 (suspect): the world-model latent moves under the policy between updates

`policy.arch: hybrid` reads the world model's latent beside its own conv (`HybridEncoder`), detached. The world model
trains every 32 decisions, so the same state's latent changes between policy updates. A policy that relies on latent
features can change its choices with no policy update at all, and with F-1 a saturated row cannot correct it. The
whole-rollout KL check compares against STORED latents, so it never sees this drift.

**Recommended action.** Test T-5: `hybrid.latent: false` (an existing switch) on the forced-visible control.

### F-4 (minor): stored frames are rounded, acted frames are not

`store_transition` keeps pixel observations as uint8 (`round(obs * 255)`); `select_action` acts on full precision.
The first update step therefore starts with ratios slightly different from 1. Small (1/255 per pixel), and bounded by
the cap, but non-zero, and it adds noise to every first minibatch. **Action:** log the whole-rollout KL before the first
step (it should be about 0); if it is not negligible, act on the rounded frame too.

### F-5 (minor): the shared encoder's gradient is clipped with the actor's

The conv encoder serves the actor and the critic but sits in the ACTOR's clip group (`_clip_actor`), so a critic-loss
spike through the encoder uses the actor's norm budget. This is the effect the two-clip design (2026-09-01) was meant to
prevent. **Action:** none until T-1 to T-5 are read; then measure the encoder's share of the actor norm.

### F-6 (minor): initialisation

The action head uses PyTorch's default init. SB3 and CleanRL use orthogonal init with gain 0.01 on the action head, so
the first policy is near uniform. SkyBot starts with uneven logits. **Action:** low priority; test only if T-1 to T-5
leave a gap.

### F-7 (to verify): a time-truncation does not cut the advantage trace

In the live segment body (`_collect_segment`), the stored `done` is `terminated or restart`; a truncation "carries on
unbroken" by design (lifelong). For an env that resets itself after a truncation, the trace would then run from the old
episode's last state into the new episode's first. The maze and the Doom maps used so far have no truncation inside the
budget, so no result read so far is affected. **Action:** check which adapters reset on truncation; if any does, bootstrap
with V(s) and cut there instead.

### F-8 (documentation): two code comments state the opposite of what the code does

- The `_bound_logits` docstring and the startup log say the entropy gradient "never vanishes" and "a collapsed policy can
  always recover"; with two valid actions both are false (F-1).
- RES-015 (section "What is not wrong") lists "the mask-aware logit bound" as reading correctly; it does what it says,
  but what it says is the defect.

**Action:** correct both when F-1's fix lands (the witness test turns red in the same edit).

## 3. Tests: compare the suspect settings, one difference each

All on the forced-visible maze, exactly as ASS-043 6.7 (tree `m1_47f878f_code`, `hybrid` latent on, seeds 1-3,
16,384 decisions, `cue_wave.sbatch` with `FORCED_WALK=1`): a dry run whose check asks for the switch's effect, then 3
seeds; **holds = last tenth above +0.5 in at least 2 of 3** (ASS-043 6.1's bar). Baseline: M-1 / M-1a / M-1d, 1 of 9.

| Test | One difference from M-1 | What it isolates | Effect counter for the dry check | Cost |
|---|---|---|---|---|
| **T-1** (running, jobs 525-526) | all of SB3's settings, cap off | settings + cap together | overlay; entropy 0.01, 4 epochs, no KL stop, `max_prob` above the cap | config only |
| **T-2** | `logit_range: 0` only | F-1, by removing the cap | `max_prob` of junction rows above 0.9933 | config only |
| **T-3** | `logit_bound_mode: tanh` (new switch, default off) | F-1, a cap that keeps a gradient | gradient at saturation > 0 (contract); junction `max_prob` near but under the bound | small code change |
| **T-4** | `minibatch_size: 256`, `n_epochs: 4` only, cap on | F-2, update aggressiveness | steps per update 8 (probe `n_updates`) | config only |
| **T-5** | `hybrid.latent: false` only | F-3, latent drift | the overlay; the latent-free arm's input width | config only |

**Order.** Read T-1 first.
- **If T-1 holds:** run T-2 and T-4 together (two arms, one wave), to tell the cap from the step count.
- **If T-1 fails:** run T-5 next, then the forced-row question (T-6 below).

T-3 only after T-2 says the cap matters.

**T-6 (only if T-1 to T-5 all fail):** the forced rows. Rows with one valid action carry no policy gradient but still
set the advantage mean and SD. Test by normalising advantages over rows with at least 2 valid actions only (a new
default-off switch).

## 4. Verifying a fix before it becomes a default

1. **Unit:** the witness test turns red, and a new contract shows a gradient at saturation (the cap's two-action case).
   A falsifier shows the old rescale still fails it.
2. **The maze, 3 seeds:** the forced-visible control holds (2 of 3 above +0.5) with the fix as the only change from M-1.
3. **No regression where SkyBot already learns:** ViZDoom `basic` with `hybrid` (ASS-037 3.6: last tenth +72 to +78,
   3 of 3) and the positive control `rw/posctl.sbatch` (8,192 decisions) still pass.
4. **The claim rule:** 5 seeds, 4 of 5 beyond a calibrated A/A floor, positive mean (ASS-007), on the maze.
5. **Then the question the maze was built for:** the hidden-cue memory screen (ASS-043), which never ran because its
   control kept failing.
6. **Default change:** the owner's call, with the claim behind it.

## 5. If the fixes do not hold: alternatives, in order of cost

1. **Match SB3 further** inside SkyBot's loop: rollout size (1,024 rows), reward normalisation instead of symlog values,
   orthogonal init, Adam epsilon 1e-5. Each is a switch or a config value.
2. **A reference PPO inside the loop** (the reference BESIDE the loop is now [GOV-034](../governance/gov-034-reference-anchored-foundation-ladder.md)): a single-file, CleanRL-style update (about 150 lines) behind `policy.trainer:
   reference`. It takes the same rollout and replaces only the update, giving an in-loop control for every later change.
3. **A different policy learner** (for example V-trace / IMPALA-style off-policy correction, or a Dreamer-style actor
   trained in imagination: RES-015, ASS-037 3.5 (d)). Only if the in-loop reference PPO also fails, because the loop
   rather than the update would then be the suspect.

A full rebuild is not justified by anything found here: the loop, the GAE, the bookkeeping and the masking read correctly,
and the defect found is local to about 20 lines.

## 6. Investigation and run plan (2026-12-06; owner: "Please look into everything and see if you can determine the issue. F-1 to F-8. Do all of T-1 to T-6 in order of your recommended. Make sure to update the docs and please place these tests at high priority once the current test is done")

**What reading the code settled, before any run:**
- **F-1:** confirmed (section 2; witness test). The probe's `max_prob` is a mean over rows. On the forced maze, junction
  confidence = 6 x `max_prob` - 5 (the 5 forced rows sit at 1.0).
- **F-6:** confirmed by reading: `ActorNetwork` and `CriticNetwork` use PyTorch's default init. No test planned (low).
- **F-7: resolved, and not as suspected.** The game template (`game_template/adapter_template.py`) sets
  `terminated = bool(events)`, so a time-out (`life_end`) is stored as a TERMINAL. The advantage trace is cut with a zero
  bootstrap; nothing leaks into the next episode. The real issue is the opposite, smaller one: a time-out is treated as
  a true end (time-limit bias), so the critic learns that states near a time limit are worth nothing more. It cannot
  affect the forced maze (every trial ends at 6 steps). Fix when a map with a time limit is used: bootstrap on `life_end`.
- **F-8:** stands; correct with F-1's fix.

**What needs measurement, built into tree `rf_20261206_code`:** `m1_47f878f_code` plus `actor_critic.py` and
`developmental_loop.py` (51 lines added, 1 removed; the same patch applied to the repository). Three default-off switches:
- `policy.logit_bound_mode` (T-3);
- `policy.adv_norm_scope` (T-6);
- `policy.telemetry.ppo_extra`: F-4's whole-rollout KL before the first step (`kl_pre`), and F-5's encoder gradient
  split into its value and policy parts plus how often the actor clip binds.

Contracts `tests/policy/_res019_switches_smoke.py` A-D:
- tanh keeps a gradient where rescale has none;
- `valid` uses only multi-action rows and is bit-identical with no masks;
- the telemetry leaves weights and Adam state bit-identical;
- the defaults are unchanged.

All policy suites pass locally (`_options_smoke` needs `crafter`, absent on the Mac).

**Runs, in the recommended order, at high priority behind T-1** (one wave; `cue_wave.sbatch` `FORCED_WALK=1 TEL=1`,
`PFX=rf`, 2 at a time on `main`; jobs 529-542, `runs/rf_dispatch/`). The chain:
1. Pre-flight suites on `main`.
2. The positive control on the new tree (R-1).
3. One dry run per arm.
4. One effect check for all arms.
5. The arms, each 3 seeds at 16,384 decisions:
   - **T-2** `nocap`, **T-4** `mb256` (together);
   - then **T-5** `nolat`;
   - then **T-3** `tanh`;
   - then **T-6** `advvalid`.
6. The reading (`tools/reftest/rf_check.py`, contracts `tests/audits/_rf_check_smoke.py` A-D with falsifiers).

The owner asked for all of them, so the conditional order of section 3 is kept only as run order.
- **Telemetry in every arm.** It is on in every arm, so each also measures F-4 and F-5.
- **Baseline.** Measured as M-1/M-1a/M-1d (1 of 9, no telemetry).
- **Registered reading:** [ASS-043](../assurance/ass-043-forced-walk-memory-screen.md) 6.8.

## 7. Result: the cause (2026-12-06; ASS-043 6.7.1, 6.8.1 to 6.8.6)

**Every test on the forced-visible control:** three seeds each, "holds" = still choosing correctly at the end, last
tenth above +0.5.

| What changed | Holds |
|---|---|
| nothing (M-1, M-1a, M-1d) | 1 of 9 |
| T-2, the cap off | 0 of 3 |
| T-5, the world-model latent off | 1 of 3 |
| T-3, a gradient-keeping cap | 1 of 3 |
| T-6, advantage scale from multi-action rows | 0 of 3 |
| T-1, all of SB3's settings | 2 of 3 |
| **T-4, minibatch 256 and 4 epochs only** | **3 of 3** |

**The cause is F-2:** SkyBot's PPO takes about 8 times more gradient steps per sample than standard PPO, on minibatches
8 times smaller. Once a choice is nearly certain, those many noisy steps move the shared features under it until it flips.

**F-1** (the rescale cap) is real: a flip at the cap is all-or-nothing and the policy gets no gradient there. But it is
not the cause on its own.

**Measured along the way:**
- F-4 ruled out (`kl_pre` about 0);
- F-5: near-certain, the encoder is trained almost entirely by the critic;
- F-3 not the cause;
- F-7 a minor time-limit bias, not a leak.

**Proposed fix, the owner's call:** `policy.minibatch_size: 256` and `policy.n_epochs: 4` as the default. Before it
becomes the default it needs (section 4):
1. no regression on ViZDoom `basic` beside the reference PPO (GOV-034 R2);
2. the claim rule at 5 seeds on the maze;
3. the hidden-cue memory screen, which never ran because its control kept failing.

**Secondary fix, later and separately:** the gradient-keeping cap (`logit_bound_mode: tanh`), tested on top of the
calmer updates, so the policy is never gradient-dead at the bound.

## 8. The fix, and the check that learning works (registered 2026-12-07 before the run; owner: "Please fix SkyBot first. After you have fixed it, please confirm there are no more issues with the learning. Compare it at ViZDoom basic, double check its learning capabilities, as well as its other known abilities it should possess. Please try to do one run for this, check it across multiple envs, as well as the transition across multiple environments. Do this in as brief of a test as possible")

**The fix, now the default** (the owner's instruction above). In `configs/minecraft_skybot.yaml`:
- `policy.minibatch_size: 256` (was 32);
- `policy.n_epochs: 4` (was 10).

These are the T-4 settings that held the forced-visible control 3 of 3. A rollout smaller than 256 rows still takes the
full-batch path. The cap (F-1) is unchanged: it is a secondary fix, to be tested on top of this.

Tree `fx_20261207_code` = `rf_20261206_code` plus this config hunk only.

**The check: one run, one brain, three environments in a row** (`tools/reftest/fx_tour.sbatch`, reader
`tools/reftest/fx_check.py`, contracts `tests/audits/_fx_check_smoke.py` A-D with falsifiers). The legs are 8,192
decisions each, seed 1, about an hour:
1. the visible-cue maze;
2. ViZDoom `basic`;
3. the same maze again.

Before it, the new tree's positive control (fresh brain, `basic`, 8,192 decisions).

**Registered checks** (one seed: a check of the fix, not a claim):
- **C1, maze first visit:** learns AND keeps it. The last tenth is above +0.5, and once a tenth is above +0.5, no later
  tenth falls below it.
- **C2, `basic` after the maze:** learns a new game; the last tenth is above -50 (the positive control's bar).
- **C3, maze second visit:** relearns; the last tenth is above +0.5. The first tenth (what was kept across the switch)
  is reported.
- **C4:** the new tree's positive control passes.

**NO LEARNING ISSUE FOUND if C1 to C4 all hold.**

**Descriptive:**
- `basic` beside the validated reference PPO at the same budget (GOV-034 R0; its mean over decisions 7,372-8,192);
- `basic` beside the old default's positive control (+52.17 at 8,192).

### 8.1 Result: the check FAILS, C1 to C4 all false (read 2026-12-07; jobs 570-572, `runs/fx_dispatch/fx.json`)

| Check | Registered bar | Result |
|---|---|---|
| C1 maze, first visit | last tenth > +0.5 and kept | tenths 0.03 ... 0.51, 0.46, 0.43, **0.57**, **0.43**: rises, never holds above +0.5 |
| C2 `basic` after the maze | last tenth > -50 | **-127** (tenths -123 to -193, no trend) |
| C3 maze, second visit | last tenth > +0.5 | **0.44** (first tenth 0.11: little kept across `basic`) |
| C4 positive control (fresh brain, `basic`) | last tenth > -50 | **-94.1** (first tenth -120); the old default passed at +52.17 |

**No learning issue found: NOT shown.** Peak RSS 4.75 GB (tour).

**Descriptive: what failed is the budget, most likely, not a new break.**
- The validated reference PPO (SB3's recipe, the calm settings this fix moves toward) is ALSO below -50 on `basic` at
  8,192 decisions: -206, -150, -109 (seeds 1-3). It crosses -50 at about 24,576 decisions in 2 of 3 seeds (-0.8, -47.7;
  +50 and +38 by 32,768; +77 by 49,152) and seed 1 is still -104 at 49,152. SkyBot's fixed posctl (-94) sits inside the
  reference's range at 8,192.
- The fix cuts gradient steps per sample about 8x (F-2). It was chosen for stability; it buys that with speed. The
  old default learned `basic` by 8,192 because it was aggressive, and the same aggressiveness broke it on the maze.
- **Defect in the check, recorded:** the 8,192-decision legs and the -50 bar were sized to the OLD learner's speed,
  against the standing rule "budget sized to where learning shows". The reference curve above was on disk and should
  have set the budget. The check could not have passed a learner as calm as the reference.

**Not shown either way:** whether the fixed default holds the maze (no tenth stays above +0.5 long enough to test it).

**Next, the owner's call** (nothing queued):
- **(a) re-run the same check at a budget set by the reference** (legs and posctl at 32,768 decisions; bars unchanged),
  registered before the run; about 4x the time (roughly 4-5 hours for the tour on `main`);
- **(b) a middle setting** (for example minibatch 128 / 4 epochs) screened on the forced-visible maze AND `basic` at
  8,192, aiming for both speed and stability;
- **(c) revert the default** to minibatch 32 / 10 epochs until (a) or (b) is read. The posctl gate (R-1) fails on the
  new tree at 8,192 as it stands, so no wave should be read from `fx_20261207_code` until one of these is done.

### 8.2 The same check at 4x the budget (registered 2026-12-07 before the run; owner: "go ahead with (a), the 4x longer check")

Option (a) of 8.1: the SAME check, the same tree `fx_20261207_code`, the same seed 1 and the SAME bars (C1-C4 as in
section 8). Only the budget changes, set by the reference's measured curve (it learns `basic` by about 24,576-32,768
decisions in 2 of 3 seeds):
- **positive control:** fresh brain, `basic`, **32,768 decisions** (`posctl.sbatch`, `SEGS=128`; bar -50 unchanged).
  The 8,192 result is kept as `runs/posctl_fx_20261207_code_s1_8192`;
- **tour:** maze -> `basic` -> maze, **32,768 decisions per leg** (`fx_tour.sbatch`, `SEGS=128`,
  `OUTNAME=fx_tour32k_s1`; the 8,192 tour stays in `fx_tour_s1`);
- **reader:** `fx_check.py RUNS --tour fx_tour32k_s1 --posctl posctl_fx_20261207_code_s1 --decisions 32768` (contract E
  of `tests/audits/_fx_check_smoke.py`). The reference column moves to the last 10 % of the budget (29,490-32,768).

The posctl runs first and the tour after it, one at a time on `main`. The 8,192 peaks were 4.17 GB and 4.75 GB and
grow with run length, so running them side by side could overrun `main`'s 12,952 MB.

Queued 2026-12-07: jobs 575 posctl, 576 tour (after 575), 577 reading (`runs/fx32_dispatch/fx32.json`); reader and
tour script shipped to `runs/fx32_reader`.

**Reading, decided now:**
- **All four hold:** no learning issue found at this budget; the fix is slower than the old default, and its speed is
  read beside the reference.
- **C4 holds, C1 or C3 fails:** the fix learns `basic` but does not keep or relearn the maze; the next suspect is the
  maze leg's own budget, then the cap (F-1).
- **C4 fails:** the fixed default does not learn `basic` even where the reference does (2 of 3 by 32,768); a suspected
  defect (GOV-034 rule), and the default goes back to the owner.

### 8.3 Result: the check PASSES at 32,768, C1 to C4 all true (read 2026-12-07; jobs 575-577, `runs/fx32_dispatch/fx32.json`)

| Check | Registered bar | Result |
|---|---|---|
| C1 maze, first visit | last tenth > +0.5 and kept | tenths 0.34, 0.59, **0.995**, then 0.98-1.00 to the end: learned by the 3rd tenth, **kept** |
| C2 `basic` after the maze | last tenth > -50 | **+67.6** (crosses -50 in the 4th tenth, +43 to +68 from the 5th) |
| C3 maze, second visit | last tenth > +0.5 | **+0.976** (first tenth 0.36: part kept across `basic`; above +0.9 by the 5th tenth) |
| C4 positive control (fresh brain, `basic`) | last tenth > -50 | **+76.7** (first tenth -134) |

**No learning issue found at this budget.** One seed: a check of the fix, not a claim (the claim rule needs 5).

**Descriptive:**
- **Beside the reference** at the same budget (decisions 29,490-32,768): reference -132 / +48 / +36; SkyBot +68 after
  the maze and +77 fresh. The fixed SkyBot learns `basic` no later than the reference here.
- **Beside the old default:** the old settings reached +52 at 8,192 (faster), but broke the maze in 8 of 9 seeds. The
  fix trades speed for holding what it learns. The maze stays held for the last 8 tenths of the first visit and the
  last 4 of the second (no flip).
- **Across the switch:** the second maze starts at 0.36 against the first visit's 0.34. Little of the maze skill shows
  in the first tenth after `basic`, but it comes back about as fast as it was first learned. Retention across games is
  open, not shown (one seed; GOV-025's earlier finding was that old replay, not weights, slows a toured brain).
- Wall time: posctl 1.1 h, tour 3.2 h on `main`.

**Also changed, owner 2026-12-07:** CI's `_learning_rate_wave_smoke` contract 6 failed after the fix. It requires
`min_rows_per_update` (128) to be at least `minibatch_size` (256). The owner chose to raise the floor to 256; the escape
path (`max_env_steps_per_update: 8192`) is unchanged. It does not touch these runs: they always collect 512 rows. Trees
cut after this commit carry it; `fx_20261207_code` keeps 128.

**Next, the owner's call:** the 5-seed claim on the fixed default (the maze held AND `basic` learned, beside the
reference), and the hidden-cue memory screen on the working learner (ASS-041/043, never read on a learner that holds).

### 8.4 The 5-seed confirmation (registered 2026-12-07 before the run; owner: "go ahead with the 5-seed confirmation of the fix")

**Tree** `fx_20261207b_code` = `fx_20261207_code` + `min_rows_per_update: 256` (the current default; one hunk; it does
not bind in these runs, which collect 512 rows per update).

**Runs**, 32,768 decisions each, on `main`, 2 at a time (32,768-decision peaks 4.43 and 4.59 GB):
- the tree's positive control (`posctl.sbatch`, `SEGS=128`, seed 1);
- the tour of section 8.2 (maze -> `basic` -> maze), seeds **1 to 5**, `OUTNAME=fx5_tour_s<seed>`. Seed 1 runs again
  on the new tree: GPU runs do not repeat exactly (CLAUDE.md, IMP-50), so it is a fresh draw, not a rerun of 8.3.

**Reader** `tools/reftest/fx5_check.py` (contracts `tests/audits/_fx5_check_smoke.py` A-D with falsifiers). Per seed,
the SAME bars as section 8: C1 maze learned and kept, C2 `basic` after it above -50, C3 maze relearned. A seed passes
when all three hold.

**FIX CONFIRMED** if at least **4 of 5** seeds pass AND the positive control passes. Fixed bars play the floor's role:
the old default held the maze in 1 of 9 seeds (ASS-043).

**Descriptive:** per-seed tenths, what the second maze keeps in its first tenth, and the reference's `basic` at the
same budget.

**Next, by outcome:**
- **Confirmed:** the fixed default is the working learner for every rung (GOV-034). The hidden-cue memory screen comes
  next (owner's call).
- **3 of 5 or fewer:** name the failing check per seed. A C1 failure (a learned maze lost) is the flip coming back, and
  the cap (F-1, T-3) is then tested on top of the fix.

Queued 2026-12-07: job 578 posctl, 579-583 tours seeds 1-5, 584 reading (`runs/fx5_dispatch/fx5.json`); reader in
`runs/fx5_reader`. Expected about 9-10 hours.

### 8.5 Result: FIX CONFIRMED, 5 of 5 seeds pass (read 2026-12-08; jobs 578-584, `runs/fx5_dispatch/fx5.json`)

Every registered check holds. The positive control passes (last tenth **+76.72**, job 578). All 5 seeds pass C1, C2
and C3 (4 needed).

| Seed | Maze, last tenth (C1) | `basic` after the maze, last tenth (C2) | Maze again, last tenth (C3) | Maze again, first tenth |
|---|---|---|---|---|
| 1 | 0.995 | +73.2 | 0.970 | 0.496 |
| 2 | 0.977 | +57.0 | 0.991 | 0.623 |
| 3 | 0.977 | +75.1 | 0.979 | 0.529 |
| 4 | 1.000 | +73.1 | 0.973 | 0.010 |
| 5 | 0.989 | +69.4 | 0.991 | 0.304 |

**Descriptive** (no claim):
- The maze is learned by the 2nd or 3rd tenth in every seed and held after that. The worst later tenth is 0.856 (seed 4,
  tenth 7), and it recovers to 1.00. The old default held it in 1 of 9 seeds.
- `basic` is learned from the 3rd tenth (seeds 1, 3, 4) to the 7th (seeds 2, 5). The reference PPO at the same budget
  ends at -132.3, +47.7 and +36.2: SkyBot's fixed learner is at or above it on this rung.
- After `basic`, the second maze starts lower (0.01 to 0.62 in its first tenth) and is relearned within 1 to 3 tenths
  in every seed. How much of the first maze survives `basic` varies by seed (retention, not plasticity).

**Next** (registered branch): the fixed default is the working learner for every rung (GOV-034). The memory test (ASS-043
section 7, jobs 585-594) was queued behind this reading and runs now on the same tree.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-015](../decisions/adr-015-human-artificial-intelligence-developmental-path.md): Human Artificial Intelligence: SkyBot follows the path of human development
- [GOV-036](../governance/gov-036-working-memory-plan.md): Working memory: a policy LSTM trained by reward, from reference to default
<!-- backlinks:end -->
