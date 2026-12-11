# Can the policy use a cue after five forced moves?

> **Document control:** ASS-043 · Assurance / experiment protocol · **State:** Registered before training; 2026-12-05: the forced-visible positive control FAILED, interpretation stopped (section 6); M-1b and M-1c withdrawn before any run (6.3, 6.4); 2026-12-06: M-1d (KL check every step) FAILED its control, 1 of 3 (6.5.1); 2026-12-07: M-1 re-registered on the fixed learner (section 7) · **Custodian:** Repository maintainer · Revision history: Git.

## 1. Question and implementation plan

The hidden-maze learner in [ASS-042](ass-042-posterior-probabilities-screen.md) could store the cue through its first move. M-1 tests whether the hybrid policy can use the cue when both colours require the same five actions. Use a separately named diagnostic environment, a reference-harness-only decision mask, and the ordinary two-stream training loop. All option columns are unavailable throughout this variant. On steps zero through four only controller slot 2 (native up) is available. At the junction only slots 4 and 5 (left and right) are available; choosing one resolves the trial at that end. The control schedule depends only on trial phase. Colour is evaluator truth.

## 2. Pre-flight and instrumentation

- In both colours a remembering oracle must score +1, a current-frame policy must average within 0.15 of zero over 400 seeds, and junction pixels must match. A visible version supplies the current-frame positive control. Arbitrary proposed corridor moves must produce the same frames and position as five ups for a fixed seed.
- At the actual decision boundary, mask all primitive and option columns outside the phase's allowed set. In the real RSSM observe call verify the executed one-hot for each forced row against slot 2, and check every junction row against the selected left/right slot. Count both colours, each stream, each delay and each observed choice. A missing observation, an extra action, a missing colour or a prefix mismatch invalidates a run.
- Record dry runs at 1,024 decisions per stream for baseline, twin and replace. Require completed tours, per-stream coverage, both outcomes, correct feed mode and evidence that probabilities were used in replace. Before reading the screen require the independent 8,192-decision paid hybrid basic control and the forced-visible positive control. Obtain a cold review, use a fresh immutable tree on the cluster, and record each failure before repair in [ASS-013](ass-013-unattended-test-campaign.md).

## 3. Predictions and decision rule

Three seeds (1–3) for feed off and replace, and off twins 1001–1003. Use the same trainer, GPU and budget of 16,384 decisions per stream as the parent screen. The forced-visible control must score above +0.5 in its last tenth. Reuse the last-tenth episode return and A/A spread rule of ASS-042. Read all three pairs. A favourable seed has a replace-minus-off difference greater than the maximum absolute twin-minus-off gap and replace score above +0.3. Two or more favourable seeds warrant seeds 4 and 5 and their twins. Any claim uses the registered five-seed t-adjusted A/A floor. The three-seed result is a screen.

On kept replace brains run the fixed-walk h probe and its untrained control. Check world-model restoration for the trained reading, cue-frame encoder accuracy at least 0.9, and all 400 walks arriving at the identical junction. If behaviour fails the screen but h exceeds its shuffled floor by 0.10 in two of three brains, investigate how the policy reads h. If h also fails, diagnose cue encoding and recurrent retention before changing the policy. A failed instrument or positive control stops interpretation.

## 4. Related work

[ASS-041](ass-041-latent-memory-cue-tmaze.md) defines the original maze and [ASS-038](ass-038-reward-repair-quick-ab-protocol.md) records the independent Doom budget decision. Slurm array 445 resumed after checking the GPU, NFS, slurmd and gaming state. The two investigations use separate output directories.

## 5. Pre-flight record

Local single-segment plumbing tour observed controller and RSSM rows but failed the training check (one untrained leg). Cold review found the lifelong loop zeroes state on a normal terminal and does not ingest the next reset frame before the first action. A cue shown only on reset could be missed after every episode. Before training, move the hidden colour to the first forced step, verify its pixels at the RSSM encoder input, and read h at the live junction before the choice from the last 400 visits, against a shuffled-label floor. The remaining four prefix frames are neutral. Record the actual variant and per-phase coverage.

The corrected 128-decision-per-stream local tour passed the normal tour check and the new reader. Both colours reached the actual RSSM encoder, every forced action matched its native action and RSSM one-hot, and 42 six-step trials completed. Parent-based stage lint passed on seven files and the A/A seed check passed. The cue and scorer suites passed along with the parent posterior, world-model and campaign regressions.

### 5.1 Independent observations for the live h reading

Before staging the memory report, cold review found that all 21 pairs of terminal trials in the two-stream plumbing run shared a cue. Both streams reset on the same schedule with the same cue seed. Pooling paired rows across cross-validation folds would leak the other stream's cue label into training, and a row-wise shuffle would break the pairing. Retain the last 400 visits as evidence, and use the primary stream's 200 successive junctions for both the live accuracy and its shuffle floor. The native scores still describe actual play on both streams; the experimental replicate is the training seed. The optional confirmation reader also needs the parent tree's power-plan module directly; the parent lacks the later Doom scorer.

The first preflight copy stopped before suite launch: preserving NFS permissions on the local preflight filesystem returned “Operation not supported”. The immutable tree passed its seven-file parent diff. Verify the local copy by SHA-256 before launching the CPU suites. The authoritative final manifest digest starts with `67b43e70a963`; the legacy short receipt was written before manifest regeneration.

### 5.2 Host pre-flight and submission

All 1,212 manifest file hashes matched on the local preflight copy. Detached CPU suites passed on the GPU host: scorer (under one second), maze (8 s), posterior (3 s). Slurm jobs 453–456 run the three dry arms, their score and the trained/untrained replace probe. Jobs 457–459 check paid basic and the forced-visible positive control. Only after those succeed can jobs 460–462 run and score the hidden screen. Jobs 463–464 run the two fixed-walk probes per replace seed and read the primary stream's live memory. Failed dependencies cancel later stages. See the [submission receipt](../../experiments/forced_walk_20261204/queue_receipt_v1.json).

## 6. Result: the positive control failed (read 2026-12-05)

**What ran.** Dry runs and probes 453-456 passed, and the paid `basic` control 457 passed (`POSCTL PASS`, 8,190 decisions, 582 episodes). The forced-visible control (job 458, `vis_lat` seed 1, 16,384 decisions per stream, 5,460 episodes, `rc=0`, 2,129 s) completed and was scored by job 459 (`m1_47f878f_dispatch/visible.json`).

**Result.** Its last-tenth score was **+0.022** (first tenth +0.172). It reached an end in every last-tenth episode (goal rate 1.0) but chose the correct end 51.1 % of the time. The registered rule (section 3) needs more than +0.5. **The positive control failed, so by section 3 interpretation stops.** Jobs 460-464 (the hidden screen, its score and the memory probes) never ran: their dependencies failed, as designed. M-1 gives no answer about memory.

**What the run shows** (read from its retained `forced_actions.json` and `probe.jsonl`; descriptive, one seed):
- Over the whole run the choice ignores the cue. Red trials chose right (slot 5) in 726 of 1,341, blue in 758 of 1,389 (stream 0).
- The policy went deterministic early. Mean entropy fell from 0.088 at update 0 to 0.007 by update 6 and stayed there. After that, each 512-row update shows one side only (for example 84 left, 0 right; later 0 left, 84 right), with KL 0.000 and clip fraction 0.000.
- The critic reads the cue: explained variance 0.9 to 1.0 while the side is fixed. With the action fixed, the colour on screen predicts the outcome exactly, so the advantage is about zero and no gradient can turn the policy toward the cue. One disturbance (update 24: KL 0.25, KL stop, explained variance -0.005) flipped the fixed side without learning the cue.

**Likely cause, NOT established.** In this variant five of every six training rows are forced steps with one allowed action. The PPO loss masks invalid actions and averages entropy over all rows (`developmental_ai/policy/actor_critic.py`, the masked `Categorical` and `dist.entropy().mean()`), so each forced row adds zero entropy. The entropy bonus on the one real choice therefore acts at about a sixth of its usual strength. That dilution is certain from the code; that it CAUSED the collapse is a hypothesis. The free maze's visible control also lost one seed in three (ASS-041: `vis_lat` seed 3, -0.13), so seed luck is not excluded with one seed.

**Also seen.** Both streams drew the same cue sequence again (stream 0 and stream 1: 1,341 red each), as section 5.1 recorded for the plumbing run. Each seed is effectively one stream of independent trials.

**Next, each the owner's call:**
- **M-1a (cheapest, about 40 minutes):** run the forced-visible control on seeds 2 and 3 of the same tree. If either passes, the failure was seed luck and the screen can proceed under a 2-of-3 visible rule (a protocol amendment, recorded before the runs). If both fail, the failure is systematic.
- **M-1b (if systematic):** a universal, default-off policy switch that averages entropy only over rows with two or more allowed actions. Rows with one allowed action carry no decision in any game, so this is not game-specific. It needs its own pre-flight, dry run with an effect counter, and positive control before the visible control is rerun.

### 6.1 M-1a registered before the runs (owner 2026-12-05: "M-1 fixes + (c)")

The forced-visible control on seeds 2 and 3 (`cue_wave.sbatch` array indices 1 and 2, tree `m1_47f878f_code`, `FORCED_WALK=1`, `PFX=m1_47f878f`, `MODE=keep`, 64 segments, the same settings as job 458). The tree's positive control (job 457) already passed, so R-1 is met. Each seed is read with the unchanged `forced_check.read_run(..., visible=True)` at 16,384 decisions, against the same bar: last-tenth score above +0.5. This replaces the "if either passes" wording of section 6:
- **Both seeds pass** (2 of 3 with seed 1, ASS-041's P-M1 standard): seed 1 is read as a seed failure. The hidden screen may proceed under a 2-of-3 visible rule, recorded as an amendment before it runs, and is the owner's call.
- **One or neither passes:** the failure is treated as systematic. Next is M-1b, a universal default-off switch averaging entropy over rows with 2+ allowed actions, with its own pre-flight.
- **Descriptive, every seed:** the update at which the mean entropy first reaches 0.01 or below, and whether the choice depends on the cue (correct rate by colour).

### 6.2 M-1a result (read 2026-12-05; jobs 469, score 470)

**Both seeds fail the bar:** seed 2 last tenth -0.073 (first +0.711), seed 3 -0.095 (first +0.451); goal rate 1.0, correct 46 % and 45 %. By 6.1's rule (one or neither passes) the failure is **systematic**: M-1b is next.

**Correction to section 6.** Section 6 read seed 1 as never learning the cue. The update-by-update record shows otherwise, and the same pattern holds in all three seeds:
- **Learned fast:** by update 3 each seed scored +80 to +86 over about 84 choices with both sides used (seed 1 at update 3: +82, 41 left / 43 right). The visible task is learned; the learner is not the problem.
- **Then went deterministic while correct:** entropy fell to its floor 0.007 (max probability 0.999) at updates 3 to 7.
- **Then one large update broke it:** a KL of 0.38 to 0.65, past where the KL stop fires (seed 1 update 3 to 4, seed 2 about update 20, seed 3 updates 3 to 8), turned the cue-to-side mapping into one fixed side.
- **And it could not recover:** with no entropy left and a critic that predicts every outcome from the cue (explained variance about 1.0), the advantage is about zero, as section 6 described.

**What this changes for M-1b.** The diluted entropy bonus (section 6) remains the most direct suspect for the policy having no exploration left to recover with. The large KL updates are a second suspect for the collapse itself. M-1b tests the first and is read by one question: does the forced-visible control keep its early score to the last tenth (above +0.5 in 2 of 3 seeds)? If M-1b does not hold it, the update size is next (owner's call).

### 6.3 M-1b withdrawn before any run (2026-12-05; owner: "yes go ahead with both, M-1b first")

M-1b was built locally (a default-off `policy.entropy_over_choices`, its loop line, and a contract suite) and falsified before staging. Nothing ran on the cluster. The code was taken back out.

**Why the premise was wrong.** In a masked forced row the only allowed action has probability 1, so its policy-gradient term is exactly zero as well as its entropy. Forced rows therefore dilute the policy-gradient term and the entropy bonus by the same sixth. The bonus RELATIVE to learning was never weakened; sections 6 and 6.2 were wrong to call it "about a sixth of its usual strength". One Adam optimiser updates the actor, so the uniform sixfold scale largely cancels.

**What the switch actually was (measured locally, CPU, standalone policy, 8 actions, 5 forced rows to 1 two-way choice).** Switch on with bonus 0.03 gave bit-identical weights to switch off with bonus 0.18: the switch is a sixfold entropy coefficient on choices, and only in games with forced rows. From a sharpened choice (entropy 0.22), six paid updates left choice entropy at 0.13-0.17 (off), 0.11-0.18 (on) and 0.11-0.18 (off, 0.18) over 3 repeats each: no separable effect. Its counter and no-op contracts passed (120 of 720 rows; bit-identical when every row is a choice). The effect contract failed (+0.0118 against +0.0120 from an unsharpened start), which is what exposed the premise.

**The remaining suspect, read from the three runs' retained `probe.jsonl`.** PPO normalises the advantages to unit spread every update (`developmental_ai/policy/actor_critic.py`, `(advantages - mean) / (std + 1e-8)`). Two of the breaking updates came when the task was already solved and the raw advantages were nearly flat:
- seed 2, update 18: raw advantage SD 0.024, KL 0.75; update 19 KL 4.35 (85 of 86 choices one side after);
- seed 3, update 13: raw SD 0.074, KL 0.50.

Normalisation scales such leftover noise up to a full-size signal in a random direction. Not every break fits: seed 1 update 3 (raw SD 0.73, KL 0.63) and seed 3 update 3 (0.29, KL 0.66) broke with ordinary advantages. In every break the KL check tripped at its first reading (16 minibatch steps), after the damage. This is a suspect, not an established cause.

**Next, the owner's call (M-1c, proposed):** a universal default-off switch that stops normalisation from scaling advantages UP (divide by max(SD, a floor) rather than SD), tested first by a local contract that it removes the large-KL step on a solved, flat-advantage rollout. Then a visible control on 3 seeds. The hidden memory screen still waits on a passing visible control.

### 6.4 M-1c withdrawn before any run (2026-12-05/06; owner: "yes go ahead with M-1c")

M-1c was built locally: a default-off `policy.adv_std_floor`, so the critic's advantages are divided by max(SD, floor) rather than SD, plus its loop line, an effect counter `adv_floor_bound`, and a contract suite. Section 6.3 set the gate: a local contract must show it removes the large step on a solved, flat-advantage rollout before any cluster run. It did not pass, so nothing was staged and the code was taken back out. The diff, the suite and the scripts are kept outside the repository; this section records their numbers.

**Choosing the floor (from the three runs' `probe.jsonl`).** Leftover noise in solved segments had raw advantage SD 0.004-0.094. One wrong choice in 86 gave 0.19 or more, and learning segments 0.29-0.98. The floor was set at 0.2. Seed 2's break also fits the suspect. Its actor gradient was about 0.0003 through the solved stretch. At update 18, at raw SD 0.024, the gradient rose about 60x to 0.019 and the rollout KL reached 0.42.

**The suite.** These contracts passed:
- absent and 0.0 give bit-identical weights;
- with ordinary spreads (raw SD 0.86) on and off stay bit-identical over three updates, counter 0;
- a floor above the SD changes the weights, counter 1;
- the loop passes the key once.

**The effect gate failed three ways:**
1. **Fresh optimiser, two full-batch steps.** The floor gave KL 5.3e-3 against 1.0e-3 without it. Adam scales each step to the running gradient size, and with only six earlier steps the step is mostly momentum. The entropy bonus is not the cause: 0.0 and 0.01 gave the same numbers. This test was at the wrong shape (the change-preflight live-shape rule).
2. **Live PPO shape, seeds 0-4.** Settings: minibatch 32, 10 epochs, 64 steps, rollout KL check every 16 against 0.05, logit bound 5.0, entropy 0.03, learning rate 3e-4, 40 paid warm-up updates, then one flat batch (critic zeroed, reward noise 0.01).
   - The floor cut the two large damaging steps about 10x (correct-side probability loss 0.025 to 0.0024, 0.012 to 0.0015).
   - It gave a larger KL in two seeds (1.7x, 2.9x).
   - Without the floor, the KL was identical at noise 0.01 and 0.03, which confirms that normalisation makes the noise's scale irrelevant.
3. **Registered before seeds 5-9 were run:** pass if the largest correct-side loss with the floor is at most half the largest without it. Without the floor the largest loss was 0.0103 (seed 5); with it, 0.0065 (seed 9, where the floor doubled the loss from 0.0031). 0.0065 > 0.0052: **fail.** Over all ten seeds the floor reduced the loss in 7 and raised it in 3.

**Reading.** Normalisation does scale a flat batch up: that part of the suspect holds. But with Adam, dividing a batch's advantages by a larger number does not reliably shrink the step it takes. M-1c is not the fix as built.

**Limit of this test.** The local stand-in never reaches the live breaks' size. Its flat-batch KL stays at or below 0.04, against 0.4-4.4 live, so it does not rule the floor out at the live magnitude either.

**What is common to every break (sections 6.2, 6.3):**
- the policy sat at the logit bound (max probability 0.9989);
- the rollout KL check fired at its first reading, 16 minibatch steps in, after the damage.

**Next, the owner's call (M-1d, proposed):** the forced-visible control with the trust region checked more often. The existing `policy.kl_check_every` key goes in the arm's overlay (no code change, one difference), so a large step is stopped after a few minibatch steps rather than 16. It needs a positive control on its tree and is read by the same bar: last tenth above +0.5 in 2 of 3 seeds.

### 6.5 M-1d registered before any run (2026-12-06; owner: "go ahead with both, the floor wave first")

**One difference from M-1's forced-visible control:** `policy.kl_check_every: 1` in the arm's overlay, an existing key, with no code change.
- In M-1 the whole-rollout KL check ran every 32 minibatch steps or at each epoch end. An epoch here is 16 steps, so it fired at 16 in practice. Every break passed its first check already broken (0.38-4.35).
- Checked after every step, an update stops one step after the rollout KL first exceeds 0.05.
- 1 is the strongest form of the lever: if it does not hold the control, the cadence is not the fix.

**Setup:**
- Tree `m1_47f878f_code`, unchanged; its positive control passed as job 457.
- Wave script: the repository's `tools/reftest/cue_wave.sbatch` with the new `KLE` option. Its training path is identical to the tree's copy, and without `KLE` the overlay is byte-identical.
- Seeds 1-3, the same as M-1, at 16,384 decisions, `MODE=keep`, 2 at a time on `main`. Queued behind the `defend_the_line` floor wave (ASS-038 4.12).

**Effect check (dry, 4 segments, seed 1).** The overlay carries the key, and at least one KL stop fires at a step that is not a multiple of 16. Under M-1's cadence that cannot happen. Reader: `tools/reftest/m1d_check.py`, contracts in `tests/audits/_m1d_check_smoke.py`.

**Registered reading.** Each seed is read by the unchanged `forced_check.read_run(..., visible=True)`. **The control passes if its last-tenth score is above +0.5 in at least 2 of 3 seeds.**
- **If it passes:** the hidden-cue memory screen may follow, under 6.1's 2-of-3 visible rule (owner's call).
- **If it fails:** the KL check's cadence is not the fix, and the remaining lever named by the breaks is the logit bound's saturation (owner's call).
- **Descriptive, per seed:** updates with whole-rollout KL above 0.3, the largest minibatch KL, and KL stops off the 16-step cadence.

#### 6.5.1 M-1d result (read 2026-12-06; jobs 500-503, `runs/m1d_dispatch/score.json`)

**Effect (dry, 500-501): present.** The overlay carries `kl_check_every: 1`; all 4 updates stopped off the 16-step
cadence (at minibatch steps 47, 6, 4 and 7), all on 512-row whole-rollout updates. Peak 3.42 GB.

**Registered reading: the control FAILS, 1 of 3 seeds.**

| Seed | First tenth | Last tenth | Correct, last tenth | KL stops (off cadence) | Rollout KL > 0.3 | Largest minibatch KL |
|---|---|---|---|---|---|---|
| 1 | +0.22 | **+0.99** (pass) | 0.996 | 27 (26) | 0 | 5.45 |
| 2 | +0.39 | -0.07 | 0.463 | 32 (30) | 0 | 5.09 |
| 3 | +0.39 | +0.12 | 0.559 | 8 (7) | 2 (0.37, 0.34) | 4.27 |

Every run reached the goal on every last-tenth trial (rate 1.0); seeds 2 and 3 chose a side at about chance. No
`step hung` lines; peaks 4.31-4.91 GB. Per the registered rule, the KL check's cadence is not the fix, and the hidden
screen does not run.

**Descriptive (not registered; no claim):**
- Seed 1 is the first forced-visible run to hold the cue to the end (M-1 and M-1a: 0 of 6).
- The cadence did what it was built for on the WHOLE rollout: only 2 updates in 192 exceeded 0.3 (M-1's breaks were
  0.38-4.35). But single minibatch steps still reached KL 4-5 on their own 32 rows, in all three seeds, at entropies
  of about 0.01-0.02. A check that runs after a step cannot undo that step. Under a near-deterministic policy at the
  logit bound, one 32-row step can flip the minibatch's choices while moving the rollout average little.
- This points at the same remaining lever as 6.5's fail branch: the saturation at the logit bound, or the size of a
  single step there, not the check's cadence. Not established; any next step is the owner's call.

### 6.6 SB3 PPO on the forced-visible maze (registered 2026-12-06 before any run; owner: "go ahead with the SB3 PPO run on the maze")

**Question:** is the forced-visible control learnable AND holdable by a standard, known-good PPO? SkyBot's PPO held it in
1 of 9 seeds (M-1, M-1a, M-1d). If a standard PPO holds it, the breaks are in SkyBot's learner; if not, the task's setup
is the first suspect. Nothing in SkyBot changes.

**Setup.**
- **Learner:** `tools/reftest/sb3_maze.py`, with the PPO recipe of `tools/reftest/sb3_reference.py` unchanged
  (ASS-037's reference: NatureCNN, 4 stacked frames, 8 environments, n_steps 128, batch 256, 4 epochs, lr 2.5e-4,
  clip 0.1, entropy 0.01, reward normalisation, CPU).
- **Env:** `JunctionOnly` wraps `cue_tmaze_env`'s `forced_visible` variant and plays the five forced up-moves inside
  reset. The env already overrides any action there, and SkyBot's mask leaves only one choice. PPO chooses only between
  the two moves SkyBot's mask allows at the junction (left, right), on the same frames at 64 x 64, for the same +1/-1.
  No action-mask library is installed; this is the standard-library equivalent.
- **Difference from SkyBot's rollouts:** SB3 never sees the forced rows (SkyBot's rollouts are 5/6 forced rows with one
  allowed action).
- **Budget:** seeds 1-3, 32,768 junction decisions each (about 6 times SkyBot's 5,460 trials; 32 PPO updates). This
  gives the learner room to learn and then be tested on holding. `tools/reftest/sb3_maze.sbatch`, fast nodes only.
- **Reader:** `tools/reftest/sb3_maze_check.py`; contracts A (the wrapper, with the visible-cue falsifier) and B (the
  rule) in `tests/audits/_sb3_maze_smoke.py`.

**Registered reading.** Per seed, the mean return over the last tenth of trials. **Standard PPO HOLDS the control if
that is above +0.5 in at least 2 of 3 seeds** (6.1's bar).
- **Holds:** the breaks are in SkyBot's learner. The next step is to find which difference (settings, the hybrid
  network, the forced rows), the owner's call.
- **Does not hold:** the task's setup, not SkyBot's PPO, is the first suspect.
- **Descriptive:** the mean over trials 4,915-5,460 (SkyBot's matched last tenth), the first 512-trial block above
  +0.9, and how many later 512-trial blocks fall below +0.5.

#### 6.6.1 Result (read 2026-12-06; jobs 517-519, `runs/sb3maze_dispatch/score.json`)

Pre-flight 517 ALL PASS. SB3 2.9.2, torch 2.11, CPU on `main`; about 150 s and 0.95 GB per seed.

**Registered reading: standard PPO HOLDS the control, 3 of 3 seeds.**

| Seed | First tenth | Last tenth | Trials 4,915-5,460 (SkyBot's matched last tenth) | First 512-trial block above +0.9 | Later blocks below +0.5 |
|---|---|---|---|---|---|
| 1 | +0.01 | **+1.00** | +0.55 | trial 7,168 | 0 |
| 2 | +0.05 | **+1.00** | +0.72 | trial 6,144 | 0 |
| 3 | +0.04 | **+1.00** | +0.66 | trial 6,656 | 0 |

**What it says.** The forced-visible maze is learnable and holdable by a standard PPO: once learned, no seed broke in
about 26,000 more trials. Per the registered branch, **the breaks are in SkyBot's learner**, not the task.

**Descriptive.**
- SB3 learns more slowly than SkyBot did: SkyBot's runs had the cue by update 3 (a few hundred trials). SB3 needs about
  6,000-7,000 trials, yet it is still above +0.5 at SkyBot's matched budget in all 3 seeds.
- SkyBot learns fast and then breaks; SB3 learns slowly and holds. The differences that could explain it, none
  isolated: SkyBot's settings (entropy 0.03 against 0.01, minibatch 32 against 256, logit bound 5.0, target KL),
  its `hybrid` network, and its forced rows (5 of 6 rows in each batch, never seen by SB3). Which to isolate first is
  the owner's call.

### 6.7 SkyBot on the forced-visible maze with SB3's PPO settings (registered 2026-12-06 before any run; owner: "go ahead with SkyBot on the maze using SB3's settings")

**Question:** SB3's PPO holds this maze 3 of 3 (6.6.1); SkyBot's held it in 1 of 9. Are SkyBot's PPO settings the
cause?

**One difference from M-1's forced-visible control** (tree `m1_47f878f_code` unchanged, posctl 457; `hybrid`, latent on):
the arm's overlay sets SB3's values (`cue_wave.sbatch` option `PPO=sb3`; existing keys, no code change; the tree reads
all eight).

| Key | SkyBot live | SB3 (this arm) |
|---|---|---|
| `learning_rate` | 3e-4 | 2.5e-4 |
| `clip_range` | 0.2 | 0.1 |
| `n_epochs` | 10 (4 run: 64-step cap at minibatch 32) | 4 (8 steps per update) |
| `minibatch_size` | 32 | 256 |
| `entropy_coef` | 0.03 | 0.01 |
| `gamma` | 0.995 | 0.99 |
| `target_kl` | 0.05 | 0 (off) |
| `logit_range` | 5.0 | 0 (off) |

**Not matched**, so a fail here points at them (or at the network): the rollout (512 rows of 2 streams, against
SB3's 1,024 of 8 environments), symlog values against SB3's reward normalisation, and the forced rows (5 of 6 per batch).

**Chain:** pre-flight contracts on `main`; a dry run (seed 1, 4 segments) whose EFFECT check
(`tools/reftest/sb3ppo_check.py dry`) needs the overlay to carry all eight values and every update's probe row to show
entropy 0.01, 4 epochs requested, minibatched and no KL stop; then seeds 1-3 at 16,384 decisions, 2 at a time on `main`.
Contracts A-C (with falsifiers) in `tests/audits/_sb3ppo_check_smoke.py`.

**Registered reading** (`sb3ppo_check.py score`, each seed by the unchanged `forced_check.read_run(..., visible=True)`):
**SkyBot HOLDS the control with SB3's settings if its last tenth is above +0.5 in at least 2 of 3 seeds.**
- **Holds:** the settings are the cause; a next run splits them (owner's call).
- **Does not hold:** the settings are not enough; the network or the forced rows are next (owner's call).
- **Descriptive:** updates whose largest minibatch KL exceeds 1.0, the largest minibatch KL, the largest `max_prob`.


**Correction to the 6.7 dry-run report (2026-12-06).** The owner was told that T-1's dry run reached `max_prob` 0.9968,
"above the old cap". `max_prob` is a mean over all rows, 5 of 6 of them forced at 1.0, so the junction's own
confidence was 6 x 0.9968 - 5 = 0.981, BELOW the old cap (0.9933). The cap is off in T-1 regardless: `logit_range: 0`
makes `_bound_logits` return its input, and the overlay carries it. The effect check itself did not use `max_prob`, so
no gate changes. Readers since convert first (RES-019 section 6).

### 6.8 RES-019 T-2 to T-6 on the forced-visible control (registered 2026-12-06 before any run; owner: "Do all of T-1 to T-6 in order of your recommended ... please place these tests at high priority once the current test is done")

**Tree `rf_20261206_code`** (RES-019 section 6): `m1_47f878f_code` plus the default-off switches. Its positive control
must pass first.

**Arms.** Each is M-1's forced-visible control with ONE setting changed, plus `policy.telemetry.ppo_extra` (measurement
only, proven neutral on CPU, contract C), seeds 1-3, 16,384 decisions:

| Test | Arm (runs/rf_...) | The one setting |
|---|---|---|
| T-2 | `vis_lat_nocap` | `logit_range: 0` |
| T-4 | `vis_lat_mb256` | `minibatch_size: 256`, `n_epochs: 4` |
| T-5 | `vis_nolat` | `hybrid.latent: false` |
| T-3 | `vis_lat_tanh` | `logit_bound_mode: tanh` |
| T-6 | `vis_lat_advvalid` | `adv_norm_scope: valid` |

**Effect check** (dry, seed 1, 4 segments, `rf_check.py dry`): every arm's overlay carries its setting and the
telemetry, every update row carries `kl_pre`, and the switch acts on every update:
- `mb256`: 4 epochs, at most 8 steps;
- `nolat`: input width 729 against 1241;
- `tanh`: the mode is reported;
- `advvalid`: fewer rows than the rollout set the scale;
- `nocap`: the overlay only (the cap off has no counter; `logit_range: 0` returns the input).

**Registered reading** (`rf_check.py score`): **an arm HOLDS if its last tenth is above +0.5 in at least 2 of 3 seeds.**

**What each outcome would mean:**
- **T-2 holds:** the cap is a cause.
- **T-4 holds:** update aggressiveness is a cause.
- **T-5 holds:** latent drift is a cause.
- **T-3 holds:** a gradient-keeping cap is a fix that keeps a bound.
- **T-6 holds:** the forced rows' scale is a cause.
- **None holds:** the cause is in what no arm changes (rollout size, value scaling, the hybrid conv itself), and RES-019
  section 5 applies.

**Descriptive, every arm:**
- flips (minibatch KL above 3);
- updates with the junction at the old cap;
- the largest junction confidence;
- F-4 (`kl_pre` mean and max);
- F-5 (encoder gradient, value part over policy part; how often the actor clip binds).

#### 6.7.1 T-1 result: SkyBot with SB3's PPO settings (read 2026-12-06; jobs 522-526, `runs/m1s_dispatch/score.json`)

**Gates.** Pre-flight passed. The dry-run effect was present: all eight settings were in the overlay, and every update
ran with entropy 0.01, 4 epochs, minibatched, and no KL stop. (See the correction above: the dry run's `max_prob` did
not show the cap off; the overlay does.)

**Registered reading: HOLDS, 2 of 3 seeds.**

| Seed | First tenth | Last tenth | Correct, last tenth | Updates with minibatch KL > 1 | Largest minibatch KL |
|---|---|---|---|---|---|
| 1 | +0.47 | **+1.00** | 1.000 | 0 | 0.05 |
| 2 | +0.39 | **+0.92** | 0.958 | 0 | 0.22 |
| 3 | +0.42 | +0.33 | 0.665 | 1 | **17.25** |

Per the registered branch, **the settings are the cause** (with the cap, which this arm also removed). SkyBot's own
settings held 1 of 9 seeds on this control (M-1, M-1a, M-1d); these hold 2 of 3.

**Descriptive (no claim):**
- With no cap, the junction becomes near-certain: confidence 0.9998-1.0 from update 16 in all seeds, entropy down to
  0.0004.
- Seed 3 broke once, at update 45. The junction sat at 0.9998 before the step, a single minibatch step had KL 17.25
  (a flip between two near-certain choices), and it recovered only to 66 % correct.
- So removing the cap ends the dead-gradient flips of F-1 (RES-019), but a near-certain softmax has its own vanishing
  gradient, and a flip from there is larger.
- T-2 (cap off alone), T-4 (step count alone) and T-3 (a smooth cap) will separate the parts (6.8).

#### 6.8.1 T-2 to T-6 gates (read 2026-12-06; jobs 529-536)

**Gates, all passed:**
- **Pre-flight on `main`:** every suite passed (switch contracts A-D, the witness test, PPO fixes, the hybrid policy,
  the reader's contracts).
- **Positive control 530:** PASS, -125.57 to +52.17, the same numbers as the earlier trees. The default path is unchanged
  with the switches off.
- **Effect check 536:** present in all five arms.

**Descriptive** (4 updates per arm; no claim):
- **F-4: ruled out.** `kl_pre` is 0.8e-9 to 8e-9 in every arm, so the rounded stored frames do not move the first step.
- **F-5:** in the shared encoder, the value part of the gradient is 1.5 to 5.7 times the policy part. The actor clip binds
  on 2-14 % of steps. This is consistent with RES-019 F-1's mechanism: the critic keeps moving the features under rows
  the cap has frozen. Read again on the full runs.

#### 6.8.2 T-2 (`nocap`, the cap off alone) read as its seeds finished (2026-12-06; job 537)

Read with the reader's own functions (`forced_check.read_run`, `rf_check.stats`, `overlay_ok`, `acting`) under 6.8's
rule; the wave's `rf_check.py score` at job 542 repeats it with the other arms. Effect present in all three seeds.

**T-2 does NOT hold: 0 of 3.**

| Seed | First tenth | Last tenth | Correct | Flips (mb KL > 3) | Largest mb KL | Encoder grad, value / policy | Clip binds |
|---|---|---|---|---|---|---|---|
| 1 | +0.18 | -0.09 | 0.456 | 3 | 5.39 | 215 | 7 % |
| 2 | +0.50 | +0.21 | 0.606 | 6 | 13.78 | 73,081 | 7 % |
| 3 | +0.44 | -0.10 | 0.451 | 0 | 2.51 | 361,219 | 3 % |

**What it says:**
- Removing the cap alone does not hold the control: with SkyBot's other settings the junction goes fully certain
  (confidence 1.0) and still flips (KL up to 13.8).
- With T-1 (all of SB3's settings, 2 of 3), this points at the update settings (T-4 isolates the step count).
- **F-5, descriptive:** once the policy is near-certain, its gradient into the shared encoder vanishes while the critic's
  does not. Over a run the encoder is trained almost entirely by the value loss (value part 215 to 361,000 times the
  policy part). The critic then reshapes the features the actor reads, with nothing on the actor's side holding them.
  This is a mechanism for the flips with or without the cap.
- `kl_pre` is 0 to the reader's precision (F-4 ruled out, as in 6.8.1).

#### 6.8.3 T-4 (`mb256`: minibatch 256, 4 epochs, cap ON) read as its seeds finished (2026-12-06; job 538)

Read as 6.8.2 (the reader's own functions, 6.8's rule). Effect present in all three seeds (4 epochs, at most 8 steps).

**T-4 HOLDS: 3 of 3**, the first arm to hold in every seed.

| Seed | First tenth | Last tenth | Correct | Flips (mb KL > 3) | Largest mb KL | Updates with junction at the cap |
|---|---|---|---|---|---|---|
| 1 | +0.53 | **+0.99** | 0.996 | 0 | 0.61 | 58 |
| 2 | +0.48 | **+1.00** | 0.998 | 0 | 0.40 | 46 |
| 3 | +0.45 | **+0.98** | 0.989 | 0 | 0.09 | 56 |

**What it says:**
- With the cap still ON and the junction sitting at it in 46-58 of 64 updates, changing only the update size (8 steps of
  256 rows per update instead of 64 steps of 32) removes every flip.
- **The main cause of the breaks is the update aggressiveness (RES-019 F-2).** F-1's dead gradient at the cap is real,
  but it only breaks the choice when many small noisy steps move the shared features under it.
- **F-5, descriptive:** the encoder's gradient is still almost entirely the critic's (value part 2.9e7 to 8.0e7 times
  the policy part, the cap having zeroed the policy part). Yet nothing flips: 8 large-batch steps move the shared
  features far less than 64 noisy 32-row ones.
- SkyBot's own settings held 1 of 9 seeds (M-1, M-1a, M-1d); all of SB3's held 2 of 3 (T-1); the cap off alone 0 of 3
  (T-2); this one setting 3 of 3.

**Candidate fix, the owner's call:** `policy.minibatch_size: 256`, `policy.n_epochs: 4` as the default. Before that it
needs:
- the verification of RES-019 section 4: no regression on `basic` beside the reference, and the claim rule at 5 seeds;
- T-3 (a gradient-keeping cap), T-5 and T-6, still to read.

#### 6.8.4 T-5 (`nolat`: the world-model latent off, SkyBot's own PPO settings) read as its seeds finished (2026-12-06; job 539)

Read as 6.8.2. Effect present in all three seeds (input width 729).

**T-5 does NOT hold: 1 of 3.**

| Seed | First tenth | Last tenth | Correct | Flips (mb KL > 3) | Largest mb KL | Updates with junction at the cap |
|---|---|---|---|---|---|---|
| 1 | +0.48 | +0.25 | 0.625 | 3 | 5.21 | 54 |
| 2 | +0.69 | +0.08 | 0.542 | 3 | 5.33 | 60 |
| 3 | +0.50 | **+0.91** | 0.952 | 8 | 5.04 | 49 |

**What it says:**
- Removing the world-model latent does not stop the flips: full-size flips at the cap (KL about 5) occur in every seed.
  **F-3 (latent drift) is not the cause** of the breaks.
- Seed 3 held despite 8 flips, so it recovered each time.
- The picture so far: SkyBot's own settings 1 of 9; the cap off alone 0 of 3 (T-2); the latent off 1 of 3 (T-5); SB3's
  settings 2 of 3 (T-1); **minibatch 256 / 4 epochs alone 3 of 3 (T-4)**.
- T-3 (a gradient-keeping cap) and T-6 (advantage scale over multi-action rows) remain.

#### 6.8.5 T-3 (`tanh`: a cap that keeps a gradient, SkyBot's own PPO settings) read as its seeds finished (2026-12-06; job 540)

Read as 6.8.2. Effect present in all three seeds (the mode reported on every update).

**T-3 does NOT hold: 1 of 3.**

| Seed | First tenth | Last tenth | Correct | Flips (mb KL > 3) | Largest mb KL | Encoder grad, value / policy |
|---|---|---|---|---|---|---|
| 1 | +0.23 | +0.27 | 0.634 | 5 | 6.88 | 281 |
| 2 | +0.59 | **+1.00** | 0.998 | 4 | 4.51 | 21 |
| 3 | +0.44 | +0.37 | 0.683 | 10 | 5.05 | 14,662 |

**What it says:**
- The smooth cap works as designed: the policy keeps a gradient near the bound. Its share of the encoder's gradient
  is far larger than under the rescale cap (value/policy 21 to 14,662, against about 10^6 to 10^7 in T-4 and T-5).
- But with SkyBot's own update settings, full-size flips still happen and 2 of 3 seeds lose the choice.
- **RES-019 F-1 (the cap) is a real defect but not the main cause; F-2 (update aggressiveness) is**, as T-4 showed
  (3 of 3 with the cap unchanged).
- T-6 (advantage scale over multi-action rows) remains.

#### 6.8.6 T-6 (`advvalid`) and the wave's registered reading (2026-12-06; jobs 541, 542, `runs/rf_dispatch/score.json`)

The wave's own reader (`rf_check.py score`) confirms 6.8.2 to 6.8.5 exactly and adds T-6. Complete; every arm's effect was
present.

| Test | The one change | Holds | Last tenths | Correct, last tenth |
|---|---|---|---|---|
| T-2 | cap off | 0 of 3 | -0.09, +0.21, -0.10 | 0.46, 0.61, 0.45 |
| **T-4** | **minibatch 256, 4 epochs** | **3 of 3** | **+0.99, +1.00, +0.98** | **1.00, 1.00, 0.99** |
| T-5 | latent off | 1 of 3 | +0.25, +0.08, +0.91 | 0.63, 0.54, 0.95 |
| T-3 | smooth (tanh) cap | 1 of 3 | +0.27, +1.00, +0.37 | 0.63, 1.00, 0.68 |
| T-6 | advantage scale from multi-action rows | 0 of 3 | -0.02, -0.07, +0.10 | 0.49, 0.47, 0.55 |

**Conclusion (RES-019 section 7):**
- The breaks come from the update's aggressiveness (F-2): 64 steps of 32 rows per update.
- With 8 steps of 256 rows, the control holds in every seed, cap and all. No other single change does.
- The cap (F-1) is a real defect that makes the flips all-or-nothing, but removing or smoothing it alone does not hold the
  control. Neither does removing the latent (F-3) or rescaling the advantages over the forced rows.

## 7. M-1 on the fixed learner (registered 2026-12-07 before any run; owner: "ok, queue the memory test after the confirmation")

**Why now.** M-1's hidden screen never ran: the learner could not hold the forced-visible control (section 6). The
RES-019 fix (minibatch 256, 4 epochs; now the default) held that control 3 of 3 (6.8.3) and passed the tour check (RES-019
8.3). The question of section 1 can now be asked: can the policy use a cue it saw five forced moves earlier?

**What changes from section 3: only the tree.** `fx_20261207b_code` is the fixed default and the floor of 256. Nothing
else changes: the maze, the arms, the seeds, the 16,384 decisions per stream, the reader (`tools/reftest/forced_check.py`,
from the tree) and its rules. The output prefix is new, `m1fx` (the dry run uses `m1fxdry`).

**Chain**, queued behind the 5-seed confirmation's reading (job 584); each step gated as in section 5.2:
1. **Dry run,** 1,024 decisions per stream: `hid_lat`, its twin and `hid_lat_fpreplace`, seed 1, then the `dry` reading.
2. **Forced-visible positive control** (`vis_lat` seed 1, 16,384) and its `visible` reading. It must score above +0.5 in
   its last tenth, or interpretation stops, as in section 3.
3. **Hidden screen:** `hid_lat` (feed off) seeds 1-3, twins 1001-1003, `hid_lat_fpreplace` seeds 1-3. Then the
   `screen` reading.
4. **Fixed-walk h probes** on the kept `replace` brains (trained and untrained), then the `memory` reading.

**Registered reading** (unchanged from section 3):
- a favourable seed has replace minus off greater than the largest absolute twin-minus-off gap, AND replace above +0.3;
- two or more favourable seeds of 3 warrant seeds 4 and 5;
- any claim uses the five-seed t-adjusted A/A floor;
- the h probe rules are those of section 3.

**Also reported, descriptive** (recorded now so it is not chosen afterwards): whether the default arm (`hid_lat`, feed
off) itself scores above +0.5 in its last tenth. ASS-041/042 found the categorical sample loses the cue before h. If off
learns the hidden maze on the fixed learner anyway, that finding was confounded by the unstable learner.

**If the 5-seed confirmation is NOT confirmed,** steps 2 to 4 are held before they start, and the owner decides.

**Queued 2026-12-07** (`tools/reftest/m1fx_queue.sh`; `runs/m1fx_dispatch/jobs.txt`):

| Step | Jobs |
|---|---|
| Dry runs | 585, 586 |
| Dry reading | 587 |
| Visible control | 588 |
| Visible reading | 589 |
| Hidden screen | 590 (feed off and its twins), 591 (`replace`) |
| Screen reading | 592 |
| Probes | 593 |
| Memory reading | 594 |

All wait for job 584. Each later step needs the one before it to pass, so a failed dry run or visible control cancels
the rest.

### 7.1 Requeue after a queue defect (2026-12-08; design unchanged)

**What went wrong:** the chain stalled after its dry runs.
- Every reading job `cd`s into the tree and then wrote to a RELATIVE dispatch path.
- The dry reading (job 587) could not create its file, so the visible control (588) could never start. The defect is
  recorded in ASS-013 section 9.
- The dry runs themselves (585, 586) were complete and valid.

**Dry reading, run by hand:** same command, absolute path, on `main`. It PASSES: every audit holds, the `replace` arm
fed probabilities, and the outcomes are reachable. Descriptive only, 1,024 decisions: last tenth base +0.18, twin
-0.12, replace +0.24.

**The fix was tested at the job's own shape.** A Slurm job (603) ran the corrected reader from the job's working
directory, and its output is byte-identical to the by-hand reading.

**Requeue:** jobs 588-594 were cancelled before they started. Steps 2 to 4 were requeued by
`tools/reftest/m1fx_requeue.sh`. They are the same commands as `m1fx_queue.sh`, now fixed, apart from the first step's
dependency.

| Step | Jobs |
|---|---|
| Visible control | 604 |
| Visible reading | 605 |
| Hidden screen | 606 (feed off and its twins), 607 (`replace`) |
| Screen reading | 608 |
| Probes | 609 |
| Memory reading | 610 |

### 7.2 Result: the visible control PASSES; the hidden screen finds NO memory use, 0 of 3; the cue IS in h (read 2026-12-08; jobs 604-610, `runs/m1fx_dispatch`)

**Visible control (step 2): PASSES**, for the first time.
- Last tenth **+0.993** (bar +0.5): goal reached 100 %, correct side 99.6 %. The first tenth was +0.53.
- The old default failed this control in 3 of 3 seeds, and M-1d in 2 of 3 (sections 6 to 6.5.1).
- The fixed learner learns the forced maze and holds it.

**Hidden screen (step 3): 0 favourable seeds of 3. Futility stop**: no seeds 4 and 5, no claim. Last tenths:

| Seed | Feed off (`hid_lat`) | Twin (seed + 1000) | `replace` |
|---|---|---|---|
| 1 | -0.062 | -0.022 | -0.055 |
| 2 | -0.066 | +0.062 | +0.044 |
| 3 | +0.022 | -0.062 | +0.011 |

Spread (largest twin-minus-off gap): 0.128. No arm is above +0.3, so every arm plays at chance.

**Registered descriptive check:** the default arm (feed off) does NOT learn the hidden maze on the fixed learner
(-0.06, -0.07, +0.02; bar +0.5). ASS-041/042's "no memory" therefore stands on a working learner. It was not caused by
the unstable one.

**h probes (step 4), `replace` brains:**
- The cue is in h at the junction, five forced moves after it vanished. h reads it at **1.00** in every brain:
  - fixed walk, trained;
  - fixed walk, untrained;
  - the live run's own junction states.
- Chance floors are 0.54 to 0.56. The posterior reads it at 1.00; the encoder alone reads it at chance (0.47 to 0.54).
- Untrained brains hold it too. Under `replace` this is by construction (ASS-042), so it shows the INPUT carries the
  cue, not that the world model learned to keep it.

**What this says** (descriptive; the cause is not established):
- On the working learner, the information is present in the policy's input at the moment of choice. The policy does not
  use it within 16,384 decisions per stream.
- The bottleneck has moved from storage (ASS-041/042) to the policy's use of h.
- Candidates, none tested:
  - the hybrid's detached latent is a small share of its input beside its own CNN, whose view is the same for both
    colours at the junction;
  - the budget: the visible maze needed a few thousand trials;
  - the credit for one binary choice, five steps after the cue.

**Next (owner's call):** none is queued. Options:
- a longer hidden run on the `replace` arm;
- a policy that reads h alone at the junction, a one-switch diagnostic;
- stop here and return to the developmental track (D0).

## 8. The latent-only diagnostic (registered 2026-12-08 before any run; owner: "go ahead with the one-switch diagnostic after the python check")

**Question.** Section 7.2 found the cue in h at the junction (1.00) in every `replace` brain, yet the `hybrid` policy
plays the hidden maze at chance. Does the policy use h when h is ALL it sees?

The `hybrid` policy also reads the frame through its own CNN. At the junction the frame is the same for both colours, so
that path is useless there and may drown the latent.

**The one difference.** `policy.arch: rssm` instead of `hybrid`: the policy reads the world model's latent alone, with no
CNN of its own. This is an existing key, so there is no code change.
- It is set by `ARCH=rssm` in `rw/cue_wave_arch.sbatch`. That script is the repository's `tools/reftest/cue_wave.sbatch`
  with one hunk added.
- Section 7 ran the tree's copy. For `MODE=keep` with only `FEED` and `ARCH` set, the two copies differ only in that
  overlay key. Their other differences are unset switches or probe-mode code.
- Everything else stays as in section 7: tree `fx_20261207b_code`, forced walk, `world_model.feed_probs: replace`,
  16,384 decisions per stream, `MODE=keep`.

**Effect counter.** Every PPO record in the run's `probe.jsonl` names the live policy's arch. The reader
(`tools/reftest/rssm_check.py`, contracts `tests/audits/_rssm_check_smoke.py` A-D with falsifiers) requires `rssm` in
every record. On section 7's real runs it reads `hybrid` (64 records) and rejects them as `rssm`.

**Chain**, after the matched Python check (afterany 599-602, 611, 612); each step gated:
1. **Dry run**, 1,024 decisions: `vis_lat_fpreplace_rssm` and `hid_lat_fpreplace_rssm`, seed 1 (prefix `m1rsdry`). The
   `dry` reading requires complete runs, arch `rssm` in every record, and reachable outcomes.
2. **Visible control:** `vis_lat_fpreplace_rssm` seed 1 (prefix `m1rs`). It must score above +0.5 in its last tenth.
   - If it fails, the latent-only policy cannot learn even the visible maze, and interpretation stops. That is itself
     the answer: the policy cannot use the latent when the cue IS on screen.
   - The `rssm` policy never learned `basic` before the PPO fix (ASS-037), so this control is the first test of whether
     the fix changed that.
3. **Hidden screen:** `hid_lat_fpreplace_rssm` seeds 1-3, then the `screen` reading.

**Registered reading:**
- A seed is favourable when rssm's last tenth is above +0.3 AND rssm minus section 7.2's `hybrid` `replace` (same seed)
  is greater than section 7.2's twin spread (0.128, recomputed by the reader from the runs).
- **2 or 3 of 3 favourable:** the latent alone carries a usable memory, and in `hybrid` the CNN path keeps the policy
  from using it. Seeds 4 and 5 and any change to `hybrid` are the owner's call.
- **0 or 1 of 3:** the policy does not use h even alone. The next suspects are credit over five steps and the budget,
  not the input.
- Descriptive: each seed's first tenth above +0.3.

This is a diagnostic, not a claim under ASS-007.

**Queued 2026-12-08** (`tools/reftest/m1rs_queue.sh`; `runs/m1rs_dispatch/jobs.txt`):

| Step | Jobs |
|---|---|
| Dry runs | 623 |
| Dry reading | 624 |
| Visible control | 625 |
| Visible reading | 626 |
| Hidden screen | 627 |
| Screen reading | 628 |

All wait for the Python check: `afterany` on 599-602, 611 and 612. The reader's exact command was run on `main` from `/`
before queuing. It imported cleanly, wrote to the absolute path, and stopped at the first run that does not exist yet.

### 8.1 Result (read 2026-12-10; `runs/m1rs_dispatch/{dry,visible,screen}.json`)

The chain started after the matched Python check, after `main` was switched back on (ASS-013 section 9); no job of
this chain had begun before, so every run here is whole.

- **Dry (624): PASS.** Every PPO record of both dry runs names `rssm` (`arch_effective: true`; 4 records each). Last
  tenths: visible +0.647, hidden +0.176.
- **Visible control (626): PASS, +0.993** (first tenth +0.469; 64 PPO records). This is the first time a latent-only
  policy has learned anything: before the PPO fix `rssm` never learned `basic` (ASS-037). On the fixed learner the
  latent alone carries a visible cue to the choice.
- **Hidden screen (628): 0 of 3 favourable.**

  | Seed | rssm first tenth | rssm last tenth | 7.2 `hybrid` `replace` | rssm minus hybrid | Correct side, last tenth |
  |---|---|---|---|---|---|
  | 1 | +0.044 | -0.029 | -0.055 | +0.026 | 0.485 |
  | 2 | -0.066 | -0.007 | +0.044 | -0.051 | 0.496 |
  | 3 | -0.022 | +0.165 | +0.011 | +0.154 | 0.582 |

  Twin spread 0.128 (recomputed by the reader). Seed 3 beats `hybrid` by more than the spread but stays under +0.3, so it
  is not favourable. No seed's first tenth is above +0.3. Every seed reaches the goal in every episode (goal rate 1.0).
- **Registered reading, 0 of 3: the policy does not use h even when h is all it sees.** The CNN path in `hybrid` is
  not what hides the memory. The next suspects, as registered, are credit over the five forced steps and the budget,
  not the input. Seed 3 (0.58 correct) is descriptive only: one seed, under the bar.
- What to test next is the owner's call.

## 9. The LSTM reference on the hidden maze (registered 2026-12-10 before any run; owner: "yes, go ahead with the LSTM reference after 3.15")

**Why.** Every agent that solves memory tasks like this one (IMPALA, R2D2, recurrent PPO) trains its recurrent memory BY
THE REWARD, through time. SkyBot's policy reads the world model's GRU state detached ("PPO cannot reshape it",
`developmental_loop.py`), so its memory is shaped only to predict frames. Before changing SkyBot (GOV-034: a reference on
every rung), this asks whether the standard method learns the hidden forced maze at all. It is step L0 of the plan to
give SkyBot's policy such a memory and, if it proves well, turn it on by default
([GOV-036](../governance/gov-036-working-memory-plan.md)).

**The learner.** `tools/reftest/ppo_ref.py --memory lstm` (contracts `tests/audits/_ppo_ref_lstm_smoke.py` A-D):
CleanRL's ppo_atari_lstm layout, one frame, NatureCNN -> 512 -> LSTM(128), state zeroed at each episode start, each update
re-running every rollout from its saved state (8 envs, 4 minibatches of 2 whole sequences); otherwise R0's recipe
(GOV-034 section 8). `--memory none` is byte-identical to R0 (checked: the same `episodes.csv` before and after on the
bandit and the maze, 4,096 decisions each).
- **Env** `maze_seq:hidden`: the forced maze frame by frame (cue_tmaze_env `forced`), 6 frames a trial, the cue on frame
  1 only (contract A3: frames 0 and 2-5 identical for red and blue). Only the junction frame's action does anything, so
  the policy loss, its advantage normalisation and the entropy use that row only; the value loss uses every row.
- **Local checks** (Mac, Python 3.15, CPU): the update re-runs what was acted exactly (KL 0; a learner that drops the
  saved state gives 6.2e-5); on a colour, 2 grey frames, then a choice, the LSTM reaches +0.99 and the same trainer with
  no memory -0.11.

**Wave** (`tools/reftest/ppo_lstm.sbatch`, `main`, CPU, Python 3.15), 196,608 frames = 32,768 trials each (R0's maze
budget in trials):

| Index | Run | Role |
|---|---|---|
| 0-2 | `ppo_lstm_hid_s1..3` | LSTM, hidden cue: the question |
| 3 | `ppo_lstm_vis_s1` | LSTM, visible cue: positive control |
| 4 | `ppo_stack_hid_s1` | no memory (4 stacked frames: the cue on frame 1 is out of the stack at frame 5), hidden: negative control |

**Registered reading** (`tools/reftest/lstm_ref_check.py`, contracts `tests/audits/_lstm_ref_check_smoke.py` A-E):
- **Valid** only if the visible control's last tenth is above +0.5 AND the no-memory control's is within +-0.2 (nothing
  leaks the cue to the choice).
- **LEARNS:** the hidden LSTM's last tenth is above +0.5 in at least 2 of 3 seeds. The hidden maze is then learnable by
  the standard method, and SkyBot's 0 of 3 (sections 7.2, 8.1) is a suspected defect (GOV-034 rule). The proposed next
  step is a policy-side LSTM in SkyBot trained the same way, behind a default-off switch (owner's call).
- **DOES NOT LEARN** (0-1 of 3, valid): the rung is beyond the standard method at this budget; SkyBot's 0 of 3 is then
  not evidence of a defect. Budget or rung is the owner's call.
- **Descriptive:** the first 512-trial block above +0.9; the mean over trials 4,915-5,460, which is where SkyBot's hidden
  screen ended (5,460 trials), for the matched-budget comparison.
- A reference result, not a claim under ASS-007.

### 9.1 Result (read 2026-12-10; jobs 636 dry, 639 wave, 640 reading; `runs/lstm_dispatch/score.json`)

Dry run (636, 6,144 frames each, `lstmdry_*`): every run complete with its memory named in `summary.json`, one decision
per 6-frame trial, 23 s, peaks 1.1-1.4 GB. Wave 639 on `main`, CPU, Python 3.15: 623-730 s a run.

| Run | Last tenth | First 512-trial block above +0.9 | Blocks below +0.5 after it | Trials 4,915-5,460 (SkyBot's budget) |
|---|---|---|---|---|
| LSTM hidden s1 | +0.999 | 4,096 | 10 | +0.963 |
| LSTM hidden s2 | +0.999 | 5,120 | 3 | +0.971 |
| LSTM hidden s3 | +0.999 | 6,144 | 8 | +0.009 |
| LSTM visible s1 (control) | +0.999 | 1,536 | 2 | +0.993 |
| no memory, hidden s1 (control) | +0.009 | never | - | +0.013 |

- **Valid:** the visible control learns (+0.999) and the no-memory control stays at chance (+0.009): nothing leaks the cue.
- **Registered reading: LEARNS, 3 of 3.** The hidden forced maze is learnable by the standard recurrent PPO. By the GOV-034
  rule, SkyBot's 0 of 3 (sections 7.2, 8.1) is a suspected defect: its policy has no memory trained by reward. Next per the
  registration and GOV-036: L1, a policy-side LSTM in SkyBot behind a default-off switch.
- **Descriptive, and it changes L2's budget:** even this learner first learns at 4,096-6,144 trials, then loses the cue and
  relearns it once or twice (block means fall to about 0.0, e.g. s1 trials 9,700-11,300, s3 trials 13,300-15,400 and
  18,900-20,500) before it holds; the last steady stretch starts at about trial 18,400 (s1), 9,700 (s2) and 21,000 (s3).
  The visible control also dropped once (trials 18,900-19,500). At SkyBot's hidden budget (5,460 trials, 7.2 and 8.1)
  the reference itself had learned in only 2 of 3 seeds. A SkyBot screen at that budget could not have shown memory
  reliably even with a working one; GOV-036 L2 is resized to match (4x, about 21,800 trials).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [RES-019](../research/res-019-ppo-code-audit-2026-12.md): SkyBot's PPO: code audit, defects and the tests that would confirm the fixes
<!-- backlinks:end -->
