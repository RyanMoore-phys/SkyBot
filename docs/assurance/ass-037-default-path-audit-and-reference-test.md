# Cold audit of the default path, and the reference test

> **Document control:** [ASS-037](../README.md#assurance) · Assurance / audit and protocol · **State:** Audit read 2026-11-23; reference test on `basic` read 2026-11-25: SkyBot's pipeline does NOT learn where SB3 does (section 3.1) · **Custodian:** Repository maintainer · Revision history: Git.

**Owner instruction (2026-11-23):** "yes, do the reference test and the code audit and then go back to the reward. Please prioritize this, place it before everything else. Make sure all current and future jobs run using the Slurm". The old campaign queue was held with `campaign_ctl.sh stop-after` (the running FL-3a wave finishes; nothing after it starts).

## 1. Why

No change has ever passed a live behaviour test, the ordinary agent earns what a uniform policy earns, and no experiment since 2026-10-20 changed a default. Two questions had never been asked: does the code that runs with every switch OFF do what it claims (section 2), and can this pipeline learn a standard task a known-good learner learns (section 3)?

## 2. The audit (2026-11-23)

Five independent reviewers each read one part of the default path cold (no conclusion given), composed the default with `tools/compose_run_config.py --games doom`, and ran small CPU checks (scripts in the session scratchpad, not kept in the repo). Nothing in the repo was edited by them.

### 2.1 Findings that matter, ranked

| ID | Part | Finding | Evidence | Severity |
|---|---|---|---|---|
| AU-01 | Reward | **No default reward term pays good play more than random play.** Episodic novelty (85 % of pay) divides distances by their own running mean (`curiosity/episodic_novelty.py` L132-137, `cluster_distance` 0), so any non-repeating frames pay about 0.27 and uniform random play is already at the ceiling (real Doom frames: random 0.25-0.27, walk+turn 0.27; idle or wall 0.01-0.03). | CONFIRMED (local checks) | Stops learning |
| AU-02 | Reward | **The imagination bonus (13 %) measures the policy's own indecision, not model ignorance:** dreams run in eval mode (argmax latent), so rollouts differ only by sampled actions; the bonus shrinks as the policy sharpens, and is paid as a lump on one step in 25. | CONFIRMED | Pushes against learning |
| AU-03 | World model | **The continue head never sees a 0 target:** the sampler admits `done` only on a window's last step and the loss shifts continue targets right by one, so it drops out; no terminal frame is stored. Dreams never discount for death; the death step's reward is dropped too (`rssm.py` 2611-2614, `replay_buffer.py` 1629-1641). | CONFIRMED (0 of 24,000 windows had a 0 target, even at `terminal_fraction` 1.0) | High for dreams, life value, fear |
| AU-04 | Replay | **Integer quotas round to zero:** the terminal pool (`int(1 x 0.05)`) and the reward stratum (`int(4 x 0.15)`) are never drawn at the live batch shape; 95 of 95 pre-death rows never sampled. Same class as MEM-1's defect. | CONFIRMED | High |
| AU-05 | Loop | A stuck-watch rewind is not a PPO boundary (`developmental_loop.py` 7201): GAE bootstraps the last row before a rewind from the restored earlier state, so getting stuck is partly paid. | CONFIRMED | Moderate bias |
| AU-06 | Reward | Learning progress pays rare spikes (normalised by the std of mostly zeros, clip 5): one event is worth about 125 steps of episodic pay, inflating the advantage scale that the flat terms are divided by. | CONFIRMED (arithmetic) | Moderate |
| AU-07 | Doom | Weapon-switch slots 13 and 14 toggle fist and pistol: about 0.43 s unable to fire each time, and a near-uniform policy holds the fist about half the time. | CONFIRMED | Medium for combat |
| AU-08 | Doom | Turn size per decision follows compute load: 3.5 tics a decision at 1 stream, 5.7 +- 0.9 (3 to 9) at 8, so one turn is 12 to 36 degrees. | CONFIRMED | Medium |
| AU-09 | Doom | Evaluator counters double-count after a rewind (`vizdoom_env.py` 518-524): inflates kills, hits and damage (the D1 instrument) and the diagnostic paid reward. | CONFIRMED by reading | Medium (measurement) |
| AU-10 | Loop / WM | At a death the state is zeroed and the respawn frame is never observed; training starts each window from the first frame with a zero action, so live and training differ at every life start. The death step joins two lives and is used as a normal transition by curiosity. | CONFIRMED by reading | Small |
| AU-11 | Ledger | Episodic pay is booked under `damp_boring_view` (stream 0) and `icm_base` (scouts); earlier ledger readings of "icm_base 72-76 %" are mostly episodic novelty. | CONFIRMED | Telemetry |
| AU-12 | Doom | Every stream plays MAP01 by default (no `map_assignment`). | CONFIRMED | Generality |

Smaller items (all CONFIRMED or PLAUSIBLE, low): single-stream rollout bootstraps a non-zero stream at key 0 (`actor_critic.py` 2760); PER weights are all 1.0 at one window per stream; the ring's last slot and wrapping windows are never sampled; persistence (weight 1.0) is dead through an `info` key mismatch and would become a CLAUDE.md 4.3 hazard if "fixed"; empowerment shaping has the 4.3 discount wage and no reset at boundaries; standby gaps drop boundary information; cadences count total timesteps (x streams); the view-keyed farm damp hashes to about 51 cells on random play.

### 2.2 Verified correct

PPO: GAE (exact against hand computation, terminal mid-stream, per-stream bootstrap); act-time and train-time log-probs agree to 4.8e-7; a contextual bandit through the real `select_action`/`train_step` converges to the logit cap (P(paid) 0.06 -> 0.91); masking and the logit cap are identical at act and train time; the policy trains on exactly the latent it acted on, detached from the world model. Real-time credit: delayed pairing and death handling exact over 2,000 steps. Replay: 0 of 24,000 live-size windows out of order, across episodes, mixing streams or misaligned; frames stored and read in 0..1. World model: every loss term has gradient where it should. Doom: frames RGB, upright, fresh; 35 tics/s at 1 and 8 streams; one terminal per death; no impossible or one-way actions.

### 2.3 Reading

**The learner's update is correct; the reward is not.** The PPO update, the credit pairing and the replay alignment pass their checks. What the agent is paid (AU-01, AU-02, AU-06) gives it no gradient toward playing better, which explains "random earns the same" without any learner defect. Separately, dreams and everything built on predicted death (dream training, life value, fear) learn from a continue head that can only say "always continue" (AU-03, AU-04): every result read from those parts so far was measured with this defect in place. No fix is built yet; fixes wait for the reference test (section 3) and the owner.

### 2.4 RF-0: the reward defect fixes (owner 2026-11-27: "Fixing the known defects should come first so they don't mess with results from any runs"; "don't run any local tests (use the homelab)")

**Status: built, not yet run; suites to run on the cluster.** One package, `reward_fixes` in `configs/universal.yaml` (code: `developmental_ai/core/reward_fixes.py`). Each fix has its own default-OFF switch (off = byte-identical behaviour); `reward_fixes.rf0: true` turns all seven on together (the A/B arm). All are universal: no per-game branch, no engine read. While any fix is on, the reward fingerprint carries the flags (unchanged while all are off). Each fix prints a cumulative effect line per segment, `rf0/<switch>:`.

| Finding | Switch | What changes | Effect counter |
|---|---|---|---|
| AU-01 | `episodic_scale` (+ `episodic_scale_horizon`, 100,000) | Episodic novelty divides by the stream's LIFETIME mean neighbour distance (a cumulative mean, then an EMA of that length), not the last ~100 views. Sustained wider exploration than early, near-random play is paid more, and dwelling is paid less. A fixed reference scale was rejected: it would be a declared number, and the encoder's scale drifts. | `rf0/episodic_scale`: scored, mean paid, mean at the old scale |
| AU-02 | `imagination_outcome` | WP-36's `bonus_source: outcome` (U_outcome: one action sequence, sampled latents), plus the piece WP-36 lacked: the past-state baseline in the same units (`baseline_source: match`). The outcome source alone was NOT adequate, because the baseline stayed U_action, so a decided policy drove it to 0 and the bonus to its clip. | `rf0/imagination_outcome`: probes, mean U_outcome, mean U_action, matched baselines |
| GOV-024 7.10-7.12 | `lp_gate_l3` | Learning-progress gate L3 is live (`LearningProgressCuriosity._lp_l3`, same arithmetic as `tools/lp_gate_power.py`). Recent-half noise, z 5.0, drift refusal at t 3.09. Fewer than 8 visits defer to L1. | `rf0/lp_gate_l3`: decided, paid, drift_refused, deferred |
| AU-05 | `rewind_boundary` | After every PPO store of a step, in both stepping bodies, a rewound stream's last stored row is set to done. The episodic body already stores terminated or truncated, so nothing changes there. | `rf0/rewind_boundary`: rewinds, rows_cut |
| AU-06 | `lp_scale` | A paid LP event is divided by the mean PAID raw value and clipped at 1 (was: divided by the std of mostly zeros, clipped at 5). | `rf0/lp_scale`: paid, mean new, mean old |
| AU-03/04 | `terminal_training` | **Replay:** terminal and reward quotas are rounded stochastically, so at one window per stream they are drawn at 5 % and 15 %. **World model:** for each window ending on a death, one prior step from the last state under the executed action is scored by the continue head against 0 and by the reward head against the death step's reward. Inputs are detached, so only the heads learn from it. | `rf0/terminal_training`: asked and drawn per stratum, terminal pool, wm windows / terminal / trained / errors, mean continue logit |
| ASS-037 2.1 smaller items | `shaping_plain` | **Empowerment:** plain difference (gamma 1), with the potential re-adopted with no delta on the step after a life boundary. **Persistence:** reads `attack_run` under `info["world"]`, where the adapter puts it, with gamma 1, so that fixing the key adds no 4.3 tax or wage. | `rf0/shaping_plain`: empowerment plain readings and resets, persistence steps / nonzero / sum |

**Suite:** `tests/curiosity/_reward_fixes_rf0_smoke.py`, contracts A to H. Every fix has a falsifier that must fail on the old behaviour. A switched-off fix must be unchanged: B1 checks against a frozen copy of the old bonus; C1, D2 and G4/G5 check exact equality. The step note and the rewind cut are each called once in each stepping body (contract F5). `_lp_gate_power_smoke` contract G stays the witness of the live L1 gate.

**Not done, with reasons:**
- **Persistence remains effectively Minecraft-only.** No adapter except MineRL emits `attack_run`, so in Doom it still pays 0. A universal re-derivation (the agent's own held-action run) is a new reward term and a design decision for the owner.
- **Persistence lives only in `_collect_segment` and the scout reward.** The episodic body has no persistence term. That drift predates RF-0 and is not changed.
- **The imagination bonus is still paid as a lump on one step in 25 (AU-02, second half).** Spreading it would change the cadence of all imagination pay; left for the owner.
- **An option (SMDP) frame that spans a rewind is not cut.** Options are off in the universal brain.
- **AU-07 to AU-12 are not reward defects** and are not in RF-0.
- **Nothing has been run** (owner's instruction), and nothing is staged or committed.

## 3. The reference test (running)

**Question:** given the same frames and a scenario's built-in score as a diagnostic reward (ADR-011 clause 3), does SkyBot's pipeline learn a standard ViZDoom scenario about as well as a known-good PPO?

- **Environment:** `tools/reftest/vizdoom_scenario_env.py`, one gymnasium environment for both arms: the scenario's own `.cfg`, one action per button plus no-op, 4 tics per action, 64x64 RGB; a timeout is a truncation, a death (or `basic`'s kill) a terminal.
- **Reference arm:** `tools/reftest/sb3_reference.py`, Stable-Baselines3 2.9.2 PPO with the standard Atari recipe (NatureCNN, 4 stacked frames, 8 environments, n_steps 128, 4 epochs, clip 0.1, entropy 0.01, reward normalisation), CPU. Scenarios `basic` (300k decisions), `defend_the_center` and `health_gathering` (1M each), seeds 1-3: Slurm array job 73 (node2 excluded), outputs `/srv/openmc/skybot/reftest_20261123/runs/sb3_<scenario>_s<seed>/`.
- **SkyBot arm:** SkyBot's default learning code from the newest shared snapshot (`af16_20261118_code`, unchanged) through the gym-pixels harness (`tools/brain_portability.py tour`), playing the SAME registered environment (`vizdoom_scenario_env:RefDoom-<scenario>-v0`) through `tools/reftest/ref_gym_adapter.py`, which pays the scenario score x 0.01 as the extrinsic reward (the wrapper clips rewards at +-10) and logs each episode's raw return. Paid-only, as `bench_paid`: intrinsic weight 0, extrinsic 1.0, behind the diagnostic guard. Harness deviations from live: 2 streams, 64x64, 256-decision segments, world model trained 16 iterations every 32 decisions, synchronous. Slot 0 repeats the held input (5 choices to SB3's 4). `basic`: 32,768 decisions, seeds 1-3, Slurm array job 81. Measured speed on CPU about 1.6 decisions a second against SB3's 140-170, mostly world-model training (87 %).
- **First reference result (2026-11-23, 2 of 3 seeds):** SB3 solves `basic`: mean return -109 / -121 in the first tenth of 300k decisions, +80 / +81 in the last (the scenario's ceiling), already +66 / +68 in the second tenth (30k to 60k decisions).
- **Reading, written before any result:** per scenario, mean return over the last tenth of decisions against the first tenth, per seed. If the reference arm learns a scenario and SkyBot's arm does not at the same budget, the pipeline has a defect to find before any reward work; if both learn, the learner is cleared and the reward (section 2.3) is the gap.

### 3.1 Result on `basic` (read 2026-11-25)

SkyBot arm: Slurm array job 86, seeds 1-3 (seed 1 on skybot, 17,195 s; seed 2 on node1, 18,780 s; seed 3 on `main` with `venv_mc`, 1,913 s), each one complete run of 32,768 decisions (2 streams x 16,384), 712 / 678 / 772 episodes. Job 81 had crashed at start on a missing `render_mode` argument (my defect, found only on 2026-11-25; nothing ran for about 30 h); fixed, pre-flight job 85 passed.

Mean episode return, at the SAME budget (decisions 0 to 32,768; SB3 counted over its 8 environments together):

| Seed | SB3, 0-8k | SB3, 24-32k | SkyBot, first tenth | SkyBot, last tenth | SkyBot by fifths |
|---|---|---|---|---|---|
| 1 | -155.9 | **-4.6** | -160.9 | -154.0 | -179, -156, -137, -147, -168 |
| 2 | -169.1 | **-12.1** | -153.2 | -139.0 | -179, -228, -141, -159, -163 |
| 3 | -191.0 | **-17.2** | -116.5 | -84.5 | -127, -160, -150, -125, -114 |

**Reading, by the rule written before the result:** the reference arm learns `basic` within this budget in 3 of 3 seeds (about +150 from its start), and SkyBot's arm does not (no seed shows a trend beyond its own fifth-to-fifth spread of about 50). **The pipeline has a defect to find before any reward work.** The audit (section 2) cleared the PPO update in isolation (the bandit through the real `select_action`/`train_step` converges), so the defect lies between the pixels and that update: the policy's input (the world model's latent, trained 16 iterations every 32 decisions), the segment and update schedule, the advantage scale of a 0.01-scaled reward, or the harness itself. Seed 3's faster host does not change the reading. The tour log carries no entropy or advantage telemetry, so the next step must record them.

### 3.2 Diagnostic ladder (owner 2026-11-25: "yes, build it and queue it on Slurm"; read 2026-11-26)

**Local probe first (Mac, CPU, pre-flight only, 1,024 decisions, the job-86 setup with every PPO update recorded):** the reward reaches the policy unchanged (-0.04 a living step, -0.09 a missed shot, +0.99 a kill, mixed reward = extrinsic exactly); each update has 512 rows, 7 to 11 episode ends, 64 minibatch steps of 32 (4 epochs), approx KL 0.015 to 0.027, value loss 0.05 to 0.11. So the update runs and moves the policy, yet entropy stays at 96 to 98 % of uniform (1.546 to 1.579 of ln 5 = 1.609). The world model, meanwhile, learns the game (held-out error 0.108 -> 0.0014 over job 86's seed 1). **Leading hypothesis, untested: the policy's input moves under it.** It reads the world model's latent, and the world model is retrained 16 iterations every 32 decisions, so the meaning of each input changes while the policy is trying to learn a mapping from it. (Real-time credit is on in the composed config but masked to real-time streams; this synchronous game is untouched, checked in code.)

**Arms** (Slurm array job 89, `ladder.sbatch`, `arms.txt`, `probe.py` in `/srv/openmc/skybot/reftest_20261123/ladder/`; seeds 1-3, 32,768 decisions, the job-86 setup exactly plus the probe; one difference per arm):

| Arm | Difference | Tests |
|---|---|---|
| `base` | none | job 86 repeated with the update record (entropy, KL, advantage, value loss over the whole run) |
| `conv` | `policy.arch: conv`: the policy reads the frame through its own encoder, not the world model's latent | the moving-input hypothesis |
| `sb3ppo` | SB3's PPO settings: 4 epochs, minibatch 256, clip 0.1, entropy 0.01, gamma 0.99, no KL stop | PPO settings |

Pre-flight: `conv` verified to build the conv policy (`arch` recorded per update, no fall-back to flat) and update over 2 segments on the Mac.

**Predictions, written before any result (scored by the section 3.1 rule: last tenth against first tenth per seed, and against SB3's -5 to -17 at 24-32k):** P-L1, `base` reproduces job 86 (no learning; entropy stays above 90 % of uniform). P-L2, if the moving input is the defect, `conv` learns `basic` in at least 2 of 3 seeds (last tenth above -60). P-L3, `sb3ppo` alone does not learn (the update was cleared in section 2.2). If neither `conv` nor `sb3ppo` learns, the defect is elsewhere (harness, action path) and the next rung isolates it.

**Result (job 89, all 9 jobs done 2026-11-26, every tour `pass: true`, 64 updates each; returns, first tenth -> last tenth of episodes; entropy at the last update, ln 5 = 1.609):**

| Arm | Seed 1 | Seed 2 | Seed 3 | Final entropy |
|---|---|---|---|---|
| `base` | -160.9 -> -154.0 | -153.2 -> -139.0 | -116.5 -> -84.5 | 1.16, 1.29, 1.16 |
| `conv` | -50.2 -> **+72.8** | -57.0 -> **+73.2** | -33.5 -> **+74.7** | 0.56, 0.63, 0.44 |
| `sb3ppo` | -154.8 -> -174.7 | -157.1 -> -167.0 | -128.7 -> -89.2 | 1.25, 1.04, 1.13 |

- **P-L1: MET for returns, NOT MET for entropy.** `base` reproduces job 86 (no trend), but its entropy falls to 72-80 % of uniform: the policy becomes more decided without scoring better.
- **P-L2: MET, 3 of 3** (last tenth +73 to +75, above SB3's -5 to -17 at the same budget; `basic`'s best is about +95).
- **P-L3: MET** (PPO settings alone change nothing).
- **Reading:** the defect lies in the policy's input (the world model's latent), not in PPO or the harness. `conv` changes two things at once: the input no longer moves under the policy, and the features differ, so it does not yet separate "moving" from "uninformative for the policy". No fix is built or promoted; a next rung, if the owner names one, would separate them (a frozen world model, or a policy-trained encoder on the latent). Every behaviour test to date ran the latent-reading policy.
- **Probe readings (same runs, mean by quarter of the run):** the `base` critic never fits (value loss 0.10 to 0.13 throughout; `conv` falls to 0.02 to 0.06), state dependence grows slowly (probe I(S;A) 0.03 -> 0.09 to 0.24; `conv` 0.07 to 0.14 -> 0.53 to 0.64), and about 40 % of rows are clipped in every quarter (PPO's clip fraction). The latent-reading policy does move with the state, but not toward reward.

### 3.3 Rung 2: why the latent-reading policy fails (owner 2026-11-26: "Please find out the largest issues regarding skybot's quality of learning, isolate them, and run tests"; Slurm job 98, queued 2026-11-26)

Same setup as section 3.2 (`af16_20261118_code` unchanged, `basic`, 3 seeds, 32,768 decisions, the probe), ONE difference per arm, existing switches only, no code change. Script `/srv/openmc/skybot/reftest_20261123/ladder2/`.

| Arm | Difference | Question |
|---|---|---|
| `frozen` | the world model never trains (`PORT_WM_EVERY` = 10^9): a fixed, random latent | Does a latent that moves under the policy stop it learning? |
| `wm` | `policy.arch: wm`: the world model's encoder features of the current frame (no h, no z) | Is the recurrent or stochastic part the problem? |
| `wmx4` | 4 x world-model training (`PORT_TRAIN_ITERS` 64) | Is the latent only under-trained? |
| `long` | 4 x the decisions (131,072) | Is it only slower? |
| `nodream` | `dream_training.enabled: false` (job 103): no dream actor distilled into the policy, which only a latent-reading policy can receive | Does distillation from a dream actor (trained with the AU-03/AU-04 heads) hold the policy back? |

Predictions, written before any result: **P-L4:** `frozen` learns (last tenth above -50 in at least 2 of 3 seeds), so movement of the latent is a cause. **P-L5:** `wm` learns at least as well as `frozen`. **P-L6:** `wmx4` does not learn (more training moves the latent more). **P-L7:** `long` stays below -50 in its last tenth. **P-L8:** `nodream` does not learn (the trust gate is believed closed, RES-012), so distillation is not the cause.

**Result (read 2026-11-27; all 15 runs).** Mean return of the first and last tenth of episodes:

| Arm | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| `frozen` | -126 -> -201 | -153 -> -148 | -148 -> -190 |
| `wm` | -163 -> -163 | -161 -> -168 | -153 -> -223 |
| `wmx4` | -132 -> -148 | -149 -> -131 | -156 -> -182 |
| `long` (131k decisions) | -167 -> -152 | -176 -> -160 | -143 -> -163 |
| `nodream` | -140 -> -181 | -150 -> -172 | -117 -> -170 |

- **P-L4: NOT MET.** A fixed, random latent fails as well, so a latent that moves under the policy is not the (only) cause.
- **P-L5:** `wm` fails too (current-frame encoder features, no h, no z): the recurrent and stochastic parts are not the cause.
- **P-L6: MET** (more world-model training does not help). **P-L7: MET** (4 x the time does not help). **P-L8: MET** (dream distillation is not the cause).
- **Reading.** Every arm whose policy reads FIXED features (random, trained, recurrent or not, with or without dreams) fails, and several get worse; only the policy that trains its own CNN learns. Two explanations remain, separated by section 3.5: either fixed features cannot carry `basic` for this PPO at all (then the policy needs its own trainable encoder, or the world model must be trained to keep what the policy needs), or the path that feeds fixed features to SkyBot's policy has a defect (then a fixed random CNN learns `basic` outside SkyBot's loop).

### 3.4 Reward test: does the default reward teach a learner that can learn (owner 2026-11-26: "while those run, start investigating the reward issue too"; Slurm job 113, queued 2026-11-26)

Every earlier reward reading (RES-015 section 3.7, AU-01, AU-02) was taken with the latent-reading policy, which section 3.2 shows cannot learn even a clean reward. So "the reward teaches nothing" and "the learner learns nothing" were never separated. This test uses the `conv` policy (which learns `basic` when paid) and pays it the DEFAULT intrinsic reward (weight 0.7, no score), against score-paid controls. The score is logged in every arm as evaluation only (ADR-011). Same harness as section 3.3, 3 seeds, 32,768 decisions; script `/srv/openmc/skybot/reftest_20261123/ladder3/`.

| Arm | Scenario | Pay | Question |
|---|---|---|---|
| `int_basic` | `basic` | default intrinsic only | Does the default reward move any task-relevant behaviour? (paid control: section 3.2 `conv`) |
| `hg_paid` | `health_gathering` | score only | Can the learner learn a survival-and-pickup task? (control) |
| `hg_int` | `health_gathering` | default intrinsic only | Does the default reward teach survival, the task closest to "explore and pick things up"? |
| `hg_mix` | `health_gathering` | 0.3 score + 0.7 intrinsic (the composed weights) | Does the intrinsic reward help or hurt a paid learner? |

Predictions, written before any result: **P-R1:** `int_basic` stays at the random level (last tenth within 20 points of its first tenth in at least 2 of 3 seeds): novelty does not pay shooting. **P-R2:** `hg_paid` learns (last tenth above first tenth in 3 of 3). **P-R3:** `hg_int` does not beat its own first tenth. **P-R4:** `hg_mix` ends below `hg_paid` in at least 2 of 3 seeds (the intrinsic reward dilutes the task). Reading rule: if `hg_int` or `int_basic` improve, the reward does carry task signal and the earlier "flat income" was the learner; if they stay flat while their paid controls learn, the reward is a cause on its own.

**Result (read 2026-11-27; all 12 runs).** Mean score of the first and last tenth of episodes:

| Arm | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| `int_basic` (intrinsic only) | -152 -> **+15** | -112 -> -147 | -154 -> **+60** |
| `hg_paid` (score only) | 425 -> 388 | 442 -> 334 | 378 -> 347 |
| `hg_int` (intrinsic only) | 394 -> 475 | 419 -> 413 | 402 -> 401 |
| `hg_mix` (0.3 score + 0.7 intrinsic) | 408 -> 373 | 436 -> 363 | 392 -> 413 |

- **P-R1: NOT MET.** With a learner that can learn, the default intrinsic reward (no score paid) raised `basic`'s score in 2 of 3 seeds (+167 and +214 points; the paid `conv` arm reaches +73 to +75). **The default reward is therefore not inert: the earlier flat income was largely the learner (section 3.3).** The mechanism is not yet known; a kill ends `basic`'s episode, so a reward that pays a fresh life's views (episodic novelty resets per life) may pay ending episodes rather than aiming; this is untested.
- **P-R2: NOT MET.** The score-paid `conv` learner does not learn `health_gathering` in 32,768 decisions (all 3 seeds fall), so P-R3 and P-R4 cannot be read: on that map no arm is shown to learn. `health_gathering` is therefore dropped from the ASS-038 wave (ASS-038 section 4.1).

### 3.5 Can fixed features carry `basic` at all? (owner 2026-11-26, same instruction; Slurm job 117, queued 2026-11-27)

Stable-Baselines3 PPO, exactly the section 3 reference, with its CNN frozen at random initialisation (`tools/reftest/sb3_reference.py --frozen-cnn`, default off): only the actor and critic heads learn. `basic`, seeds 1 to 3, 32,768 decisions, outside SkyBot's code. **P-L9 (written before the result):** it learns (last tenth above -50 in at least 2 of 3 seeds). If it learns, fixed features are enough and the defect lies in how SkyBot's policy is fed or trained on fixed features; if it does not, a trainable encoder in the policy (or a representation trained for the policy) is required.

**Result (read 2026-11-27; 3 seeds).** Last tenth -149, -126, -160 (first tenth -174, -165, -162). **P-L9: NOT MET.** A standard PPO whose CNN stays at its random initialisation does not learn `basic` in 32,768 decisions either. Fixed features fail outside SkyBot exactly as inside it (section 3.3), so the failure of the latent-reading policy is NOT a defect in how SkyBot feeds features to its policy: **at this budget the policy needs features trained for it** (its own encoder trained by the policy loss, as `conv` and SB3 have, or a world-model representation shaped by what the policy needs). Ways to address it, none built: (a) a policy-owned encoder beside or instead of the latent (as `conv`); (b) a trainable adapter on the latent with the policy gradient flowing into it (not into the world model); (c) policy-relevant auxiliary heads on the world model (reward or value prediction shaping the latent; RES-015 IMP-34 needs the owner's decision, it conflicts with "perception is shaped by prediction, never reward"); (d) training the actor in imagination on the latent (Dreamer-style), which first needs AU-03/AU-04 fixed (RF-0 item 6). Which one is the owner's decision. Reading rule: if `frozen` learns and `base` does not, the trained, moving latent is the cause; if neither learns while `conv` does, the latent lacks what the policy needs (or the policy needs its own trainable encoder); `wmx4` and `long` say whether time or training alone would close it.

### 3.6 Fix (a): a policy-owned encoder beside the latent (owner 2026-11-27: "do a, give the policy its own encoder beside or instead of the latent (you decide which one is best)")

**Decision: beside.** The world model's deterministic state h is the agent's memory across frames, which a frame-only CNN lacks (`basic` does not need it; `my_way_home` and every lifelong task do). Keeping the latent in the policy's input also keeps the policy tied to the representation that dreams, fear and life value use. `conv` alone (section 3.2, already shown to learn `basic`) is the "instead" arm and serves as the control.

**Design (`policy.arch: hybrid`, `developmental_ai/policy/actor_critic.py` `HybridEncoder`).** Features = [ `CNNFeatureEncoder`(frame), trained by the PPO loss exactly as arch `conv` | `LayerNorm`(world-model latent [h, z]) ]. The latent is DETACHED inside the encoder, so no gradient reaches the world model from any call site. The LayerNorm is learnable, owned by the policy and applied to the latent part only, so the latent's scale cannot swamp the conv features. Each transition stores both the frame (the conv is recomputed with gradient at update time) and the act-time latent (stored as for `rssm`, because h cannot be recomputed). Every loop site that tested `arch == "rssm"` to compute, pass, store or bootstrap the latent now asks `_policy_reads_latent()` (both stepping bodies, the episodic body, the standby actor, the option executor's stored rows). The imagination, dream-distill and fear-probe paths decode the imagined latent to a frame for the conv half. A skill copy ships its own conv and LayerNorm and reads the live latent, as an `rssm` skill does. Consolidation reads the latent and the frame. The view key for novelty stays the world model's encoder, as under `rssm`, so the reward is the same as the base arm's. A stored policy of another arch, or a hybrid of another layout, is refused before any copy. Not carried: a world-model growth (`growth.py` grows `rssm` policies only, so a hybrid policy restarts fresh after a grow); planning (`planning.py` stays `rssm`-only).

**Switches (default off; the base config keeps `arch: rssm`):** `policy.arch: hybrid`; `policy.hybrid.latent` (true; false = conv features only through the same code path, the ablation); `policy.hybrid.latent_dropout` (0.0; drops latent entries in the update's forwards only, never when acting); `policy.hybrid.conv_dim` (defaults to `policy.enc_dim`, as `conv`).

**Suite:** `tests/policy/_hybrid_policy_smoke.py` (contracts A to G: shapes and refusals; gradient reaches the conv and the LayerNorm, never the latent's producer, with a no-detach falsifier; stored latent equals the act-time latent and the update's log-probs equal the act-time ones, with a shifted-latent falsifier; `latent: false` equals `conv` structurally and after one update; save and load round trip; resume from `rssm` or `conv` refused; wiring and default unchanged).

**Status: built, untested.** Only `py_compile` was run locally (owner 2026-11-27: "don't run any local tests (use the homelab)"); the suite and the A/B run on the cluster.

**Planned test.** The ladder harness of sections 3.2 and 3.3 on ViZDoom `basic` (score paid, 3 seeds, 32,768 decisions) and on `my_way_home`. Arms, one difference each from `base`: `base` (`rssm`), `conv`, `hybrid`, `hybrid` with `latent: false`. Predictions, written before any result: **P-H1:** `hybrid` learns `basic` (last tenth above -50 in at least 2 of 3 seeds). **P-H2:** `hybrid` is not worse than `conv` on `basic` (last tenth within 15 points of `conv`'s, per seed pair). **P-H3:** on `my_way_home`, where memory matters, `hybrid` ends at or above `conv`. The `latent: false` arm checks that the hybrid code path alone reproduces `conv`.


Downloads approved by the owner 2026-11-23: Stable-Baselines3 2.9.2 and pandas 2.3.3 (with pytz, tzdata) into separate folders (`/workspace/experiments/reftest_20261123/pylib` on `main`, `/srv/openmc/skybot/reftest_20261123/pylib` on the share); ViZDoom 1.3.3 into the shared cluster venv (works headless on skybot and node1 through Slurm, 750 to 1,200 steps a second).

**Pre-flight record (cluster, 2026-11-27 to 28).** Code tree `/srv/openmc/skybot/code/hy_20261127_code` (= `rw_20261127_code` + the hybrid files); wave `rw/hy_wave.sbatch`, arms `rw/hy_arms.txt` (score paid, `basic` and `my_way_home`, 3 seeds, 4 arms, 24 jobs). Two defects of mine, recorded before the fixes: (1) the first suite job (191) copied a `--nodelist=skybot` line from an older script, so it waited about two hours on a busy node while the reward wave was held for it; (2) the ship archive was EMPTY (a file list in one unquoted shell variable is not split by zsh, and the error was hidden), so `hy_20261127_code` had no hybrid code and the hybrid suite exited "file not found" (rc 2, 0 s). The other five suites in that job passed (`_policy_features`, `_ppo_fixes`, `_reward_terms_rw`, `_reward_fixes_rf0`, `_no_engine_reward`). Its dry runs (192) were cancelled unread; the files were re-shipped and checked on arrival (`HybridEncoder` present, the suite file present, no `._*`), and the pre-flight was resubmitted as Slurm jobs 230 (suites) and 231 (dry run).

**Result of the fix (a) A/B (read 2026-11-29; Slurm job 241; `basic` 12 of 12 runs, `my_way_home` 11 of 12; score paid).** Mean score of the first and last tenth of episodes:

| Arm | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| `base` (`rssm`, today's default) | -156 -> -182 | -163 -> -211 | -125 -> -135 |
| `conv` | +20 -> +77 | +14 -> +78 | +24 -> +76 |
| **`hybrid`** | -17 -> **+78** | +1 -> **+72** | -6 -> **+77** |
| `hybrid_nolat` | +20 -> +77 | +14 -> +78 | +24 -> +76 |

- **P-H1 MET** (hybrid learns `basic` in 3 of 3; last tenth +72 to +78).
- **P-H2 MET** (within 15 points of `conv` in every seed; differences +1.0, -5.5, +0.3).
- **P-H3 unreadable.** No arm learns `my_way_home` at this budget: goals are found in about 10 % of episodes in every arm, the random-walk level.
- `hybrid_nolat` reproduces `conv` exactly, as its contract says (same seed, same conv path).
- The hybrid starts lower than `conv` (first tenth -17 to +1 against +14 to +24) and catches up.
- **Reading:** a policy-owned encoder beside the detached latent fixes the learning failure of section 3.3 on `basic`. Not yet shown: whether the latent ADDS anything, i.e. memory. That needs a task where memory matters within the budget. `hybrid` is the policy for every later rung of the ladder. It is NOT promoted to the default (the owner's decision), and no real Doom (owner, 2026-11-29).

## 4. Related records

The reward census this audit explains: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 3.7. The learning-progress gate (AU-06's term): [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) sections 7.10 to 7.12. The diagnostic-reward rule: [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md). Life value and fear, measured with AU-03 in place: [ASS-035](ass-035-lifelong-fixes-protocol.md). The cluster: [OPS-012](../operations/ops-012-slurm-cluster.md).

**2026-12-01:** the open question above (does the latent ADD memory?) is tested on a purpose-built memory task in [ASS-041](ass-041-latent-memory-cue-tmaze.md).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-038](ass-038-reward-repair-quick-ab-protocol.md): Reward repair: quick A/B protocol
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ASS-047](ass-047-what-can-change-the-policy.md): What can change SkyBot's policy or rewards: the list before the permanent brain is born
- [ADR-017](../decisions/adr-017-world-model-rebuild.md): A new world model for SkyBot: objects, abstract prediction, learned from its own experience
- [GOV-033](../governance/gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
- [GOV-037](../governance/gov-037-world-model-rebuild-plan.md): WM2: rebuilding SkyBot's world model after the infant mind
<!-- backlinks:end -->
