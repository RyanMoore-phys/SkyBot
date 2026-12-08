# PPO investigation and the policy-learning improvement register

> **Document control:** [RES-015](../README.md#research) · Research / central improvement register · **State:** IMP-01 to IMP-10 named by the owner on 2026-11-02, built behind default-off switches and queued on `main`, with no learning result yet; IMP-39 to IMP-43 (lives that build on each other) named, built and queued the same day; IMP-49 (segment-group advantages, no critic in the actor's update) named and built on 2026-11-21, running on the Slurm cluster; no default changed; every other improvement waits for the owner to name it · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-02. **Authority:** the owner, 2026-11-02: update the findings, investigate the PPO in the code, theorize and research fixes or whole rewrites that fit the current system and goal, examine bottlenecks and dependencies, keep the suggestions centralized, maintainable and documented, and change or test nothing yet.

**How to keep this register.** This is the single list of policy-learning improvements. Add an item here, give it the next `IMP-` number, and do not copy it elsewhere. When the owner names an item, it gets a package number in [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) and a design in [RES-013](res-013-learning-loop-component-designs.md); only its status changes here. Results go in [ASS-027](../assurance/ass-027-learning-ladder-protocol.md) "Results", never here. Items from [RES-012](res-012-combined-learning-hypotheses-catalogue.md) are referenced by ID and not restated.

**Basis codes, as in RES-012.** **M** measured in a kept run on `main`; **C** read in the code or computed from its constants; **O** offline probe; **L** published elsewhere, in another setting; **H** hypothesis. This note makes **no behavioural claim**. Its run data are three seeds an arm, from the final `diag` reading of 2026-11-02, with no fresh A/A band.

## 1. Answer in brief

1. **PPO's learning is barely visible, even with a clear reward.** Paid directly for kills and items, over three seeds, the agent beat a random policy by 20 % on paid score on the map it trained on, MAP01, in every seed (items +40 %, kills +16 %), and the gap widened through the run. On the unseen maps there is no reliable gain: 351, 494 and 223 target kills against 221, 355 and 295 for random. P-33a is not met (section 3.1).
2. **The normal agent matches random, even on its own reward.** Its income per step stayed flat over 40 minutes, at the level a random policy earns (section 3.6). Kills per stream-hour were 80.5 against 80.7. Its action mix does follow the reward, toward walking while turning, so the policy moves but earns nothing more for it. Either the learner cannot climb, or this reward offers almost nothing to climb. IMP-08 separates the two.
3. **Entropy and I(S;A) are not evidence of learning.** They move at the same speed whether the agent is paid for kills or for view change (section 3.4).
4. **Pooled target kills cannot carry a decision.** 86 to 98 % of them come from one map on two of the eight streams, in this stage and in every older run checked, and a random policy alone ranges from 228 to 401 there (PF-15).
5. **The most important code finding is new and cheap to test:** the policy reads a one-step prior prediction of the state. Read from the code, its stochastic part is a fresh sample from a prior with about 34 of 44.4 nats of entropy, so about half of the policy's input appears to be close to random bits on every row (PF-01).
6. **The budget argues against PPO as the long-term learner.** About 120,000 decisions an hour is the size of the Atari 100k benchmark, where the published successes reuse data heavily or use a model. PPO uses each row in one rollout and discards it, while 75,000 stored transitions sit unused by the policy.
7. **Recommendation.** Repair and measure PPO first, because it costs little and tells us what any learner will face. Then move the source of policy improvement, in two steps: action values for all 16 actions from replay, then the same update fed by short stochastic imagination (IMP-30 and IMP-31). The second step is the closest published form of "almost deterministic intuition through stochastic imagination" this review found. Whether to go there remains the owner's decision.

*Update (2026-11-02, after `pol_20261102_acting_input`).* Point 5 reads weaker. The noise is real, with a sampled class matching the prior's most likely only 31 % of the time, but probes lose nothing on it, and enemy accuracy is not below the posterior's (ASS-027 Results). "Highest value per cost" on IMP-10 is therefore withdrawn as a claim; IMP-10 stays queued as the direct test, with a lower expectation.

*Correction (2026-11-02).* The first version of this section read two paid seeds and one random seed as "PPO can learn, and the reward is the first-order gap". The third paid seed scored below the random floor, and the floor's own range covers most of the early gap, so that reading is withdrawn. Earlier tables are replaced in section 3.1.

## 2. How PPO runs today

Read from `policy/actor_critic.py`, `core/developmental_loop.py`, `configs/minecraft_skybot.yaml`, `configs/universal.yaml`; numbers from `lrn_20261101_diag` and `lrn_20261101_imag_check`.

| Property | Value | Note |
|---|---|---|
| Rows per update | About 8,160: 1,024 decisions x 8 streams | `max_rows_per_update: 2048` cannot limit this, because the trigger is only read at segment end |
| Updates per hour | About 15 (a segment is about 240 s) | Reference PPO on this many rows would make far more, smaller rollouts |
| Minibatch, gradient steps | 32 rows, 1,020 steps per update, 4 of the 10 configured epochs | `_max_updates = rows // 8` ends the update at epoch 4 |
| Optimizer | One Adam, lr 3e-4, default eps | Actor and critic are separate networks with one optimizer |
| Grad clip | 0.5 per group; actor norm applied 0.76 to 1.48 | Every actor step is clipped; Adam then cancels most of that scale |
| Trust region | `target_kl` 0.05 on the rollout, clip 0.2, logit spread capped at 5 | Measured rollout KL 0.047 to 0.056, `clip_frac` 0.35 to 0.51 |
| Discount | gamma 0.995, lambda 0.95 | About 200 decisions (40 s) and about 18 decisions (3.6 s) |
| Decision length | Mean 6.2 to 7.4 tics, range 1 to 208 | Discount is per decision, not per unit of time |
| Life length | About 66 s on source maps. Target average 16 to 19 s hides about 60 s on MAP29, 90 s on MAP30, 9 s on MAP31 and 14 s on MAP32 | `done` at death sets the bootstrap to 0 |
| Input | Latent (h 256 + z 16 x 16) + proprio + knowledge | No normalisation; detached from the world model by design |
| Critic | MSE on symlog of `A + V_old` | No target network |
| Compute | `train_step` about 5 % of the step | The update is not the bottleneck; reward assembly is (section 6) |

## 3. Results that drive this review

### 3.1 Behaviour, `lrn_20261101_diag`, final, three seeds an arm

Source is 40 minutes on MAP01 and target 20 minutes on MAP29 to MAP32, 8 streams. Counts use the rule of `tools/descriptive_counts.py`, limited to the phase's budgeted minutes, so runs that overran are not credited (PF-17). The tool's own target output, which keeps a margin, reads kills 286, 298, 335 for baseline; 404, 516, 243 for paid; 247, 408, 323 for floor. Paid score is kills + 0.2 x items, the positive control's own weights. No run reached an exit.

| Arm, seed | Source kills / items / score | Target kills / items / score |
|---|---|---|
| Baseline, s1 | 454 / 535 / 561 | 245 / 72 / 259 |
| Baseline, s2 | 326 / 402 / 406 | 248 / 69 / 262 |
| Baseline, s3 | 357 / 486 / 454 | 301 / 90 / 319 |
| Paid, s1 | 419 / 578 / 535 | 351 / 90 / 369 |
| Paid, s2 | 450 / 686 / 587 | 494 / 91 / 512 |
| Paid, s3 | 368 / 493 / 467 | 223 / 91 / 241 |
| Random floor, s1 | 386 / 425 / 471 | 221 / 91 / 239 |
| Random floor, s2 | 354 / 421 / 438 | 355 / 82 / 371 |
| Random floor, s3 | 328 / 407 / 409 | 295 / 91 / 313 |

Paired by seed. A t of about 4.3 is the usual 5 % line with three pairs, none reaches it, and many comparisons were looked at.

| Comparison | Seed differences | Mean | t |
|---|---|---|---|
| Source score, paid minus floor | +64, +149, +57 | +90 (+20 %) | 3.0 |
| Source items, paid minus floor | +153, +265, +86 | +168 (+40 %) | 3.2 |
| Source kills, paid minus floor | +33, +96, +40 | +56 (+16 %) | 2.8 |
| Source score, baseline minus floor | +90, -32, +45 | +34 (+8 %) | 1.0 |
| Source score, paid minus baseline | -26, +181, +12 | +56 (+12 %) | 0.9 |
| Target score, paid minus floor | +130, +141, -72 | +66 (+21 %) | 1.0 |
| Target score, baseline minus floor | +20, -110, +6 | -28 (-9 %) | -0.7 |

Mean per source quarter, across seeds:

| | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| Items: paid | 137 | 136 | 142 | 170 |
| Items: baseline | 100 | 123 | 121 | 131 |
| Items: floor | 114 | 109 | 90 | 105 |
| Kills: paid | 104 | 99 | 97 | 113 |
| Kills: baseline | 97 | 103 | 95 | 84 |
| Kills: floor | 102 | 82 | 80 | 92 |

**Reading.** On MAP01 the paid arm is ahead of the floor in all three seeds, and the gap grows (items +23, +27, +52, +65; kills +2, +17, +17, +21), which is what slow learning would look like; three seeds, chosen after seeing the data. Baseline and floor do not separate. On the target maps nothing separates: paid items are 90, 91, 91 against 91, 82, 91, and paid s3 has the lowest kills of the whole stage. Per stream-hour across both phases, kills are 96, 118, 74 paid; 87, 72, 82 baseline; 76, 89, 78 floor. **P-33a, as written, is not met,** and the A/A band it names does not exist for this design, so the floor's own spread stands in for it.

**Where target counts come from.** Streams 0 and 4 play MAP29, 1 and 5 MAP30, 2 and 6 MAP31, 3 and 7 MAP32, in every run:

| Map | Share of kills | Items in 20 min | Share of deaths | Mean life |
|---|---|---|---|---|
| MAP29 | 0 to 5 % | 36 to 52 | 7 to 9 % | About 60 s |
| MAP30 | 1 to 10 % | 32 to 55 | 4 to 6 % | About 90 s |
| MAP31 | Almost none | 0 | 50 to 56 % | About 9 s |
| MAP32 | **90 to 98 %** | 2 to 13 | 32 to 36 % | About 14 s |

The random policy alone scored 228, 401 and 299 kills on MAP32, more per life than any other map. Whether `KILLCOUNT` there credits only the agent's own shots was not checked; monsters killing one another is one untested explanation (IMP-07).

### 3.2 What each arm learned to do (action share, first three source segments to last three)

| Action | Baseline s1, s2, s3 | Paid s1, s2, s3 | Floor s1, s2, s3 |
|---|---|---|---|
| Fire and fire-while-walking (5 + 6) | 13.5 to 10.2, 10.9 to 10.4, 12.6 to 8.8 % | 13.2 to 14.4, 11.4 to 15.1, 13.0 to 10.7 % | 12.6 to 12.7, 12.5 to 12.7, 12.5 to 12.4 % |
| Walk + turn left (10) | 6.0 to 9.4, 6.1 to 10.3, 6.5 to 10.7 % | 5.9 to 4.7, 6.4 to 7.3, 6.4 to 5.6 % | 6.2 to 6.1, 6.3 to 6.3, 6.2 to 6.4 % |

Action mix follows the reward: all three baseline seeds move toward turning while walking and away from firing, and at the end of source the paid arm fires more than its paired baseline in all three (+4.2, +4.7, +1.9 points). **That is a change of average preference. It does not show aiming.** By the end of the target phase, paid fire share is 12.0, 11.8, 10.3 %, no higher than uniform's 12.5 %.

### 3.3 Policy signal, `split_half_r` over 11 updates

Source means: baseline -0.04, -0.01, +0.12; paid -0.12, +0.19, +0.10. Single readings range from -0.65 to +0.72. The run of positive values in paid s2 is not repeated: paid s3 in the target phase reads -0.29, +0.18, -0.49, -0.52, -0.03, -0.42. `ev_before_fit` ends source at 0.87, 0.86, 0.90 for baseline and 0.46, 0.44, 0.48 for paid, on a measure that is self-referential (PF-08). **This measure needs repair before it is used as a criterion:** see PF-07.

### 3.4 Motion without signal

| End of source | Baseline | Paid | Floor |
|---|---|---|---|
| Normalised entropy | 0.917, 0.915, 0.901 | 0.924, 0.924, 0.927 | 0.990, 0.991, 0.988 |
| Probe I(S;A), nats | 0.176, 0.203, 0.200 | 0.207, 0.134, 0.226 | 0.023, 0.022, 0.027 |
| KL from first policy | 0.348, 0.375, 0.328 | 0.315, 0.278, 0.365 | 0.074, 0.061, 0.065 |

The normal and paid arms move the same distance at the same pace. The floor stays put because it acts uniformly, so PPO's clip anchors its actor to uniform on every update; that shows the trust region works, and it also means the floor is not a null for "PPO on noise". **Reading: the size of each update is set by the budget, not by how much there is to learn.** This is why IMP-03 exists.

### 3.5 Rate pilot and imagination check

Full table and prediction scoring: ASS-027 Results. What matters for the policy: `rate_v3` and all target arms triple the prior's sensitivity to the action (0.15 to 0.46 nats), and lower its entropy (34 to 27 to 29 nats), at equal cost, with drift above floor up (5.2 to 8.5 to 10.2 nats). Sensitivity follows the weight on the prior's own training term (`dyn_scale`), not the amount of information cut. In the live imagination check, the value gate passes 0 to 0.5 % of dream rows, and the dream distillation weight is 0.05 to 0.10.

### 3.6 The normal agent's income against a random policy

Whole intrinsic income per step, all streams, source phase, segments 2 to 5 against the last four. `int_scale` is 1.000 throughout, so running normalisation is not hiding a gain.

| Seed | Baseline, first to last | Floor, first to last |
|---|---|---|
| s1 | 0.0189 to 0.0193 | 0.0191 to 0.0191 |
| s2 | 0.0200 to 0.0199 | 0.0192 to 0.0189 |
| s3 | 0.0196 to 0.0194 | 0.0199 to 0.0196 |

Stream 0's ledger reads the same way: episodic 17.6 to 18.7 rising to 18.5 to 19.2 for baseline, 18.0 to 18.4 rising to 18.3 to 18.6 for floor. **After 11 updates, PPO has not raised its own objective above what uniform actions earn.** `lrn_20261101_reward_audit` (M-17, 58 logs) agrees, and baseline and floor read the same channel by channel: the channel it calls `icm_base` holds 72 to 76 %, `imagination` 10 %, `damp_boring_view` 11 %, and `empowerment` is about -0.00003 a step.

### 3.7 What actually teaches the normal agent (read 2026-11-02)

The owner asked whether curiosity is the only mechanism helping the base agent. **In effect, yes, and nearly all of it is one term.** Stream 0's reward census, per step, mean over all 33 source segments of three `diag` baseline seeds (36 for the floor):

| Term | What it pays for | Baseline | Share | Floor |
|---|---|---|---|---|
| Episodic novelty | This frame looks unlike earlier frames of this life, through a frozen view encoder; the memory clears at death | 0.01806 | 85 % | 0.01799 |
| Imagination | Disagreement in imagined futures | 0.00276 | 13 % | 0.00256 |
| Learning progress | The world model or ICM getting better at predicting; 91 of 80,577 evaluations paid (0.11 %) | 0.00024 | 1 % | 0.00025 |
| Whole drive | | 0.02125 | | 0.02093 |

Empowerment is about -0.00003. Everything else switched on in the configuration is absent from the ledger, or inert in Doom:

| Mechanism | State in the baseline run | Reaches the policy? |
|---|---|---|
| World model | Trains all the time, on replay, by prediction only | Only as the policy's input, not as direction |
| Dream learning | Distillation weight 0.05 to 0.10 and value gate 0 to 0.5 % (section 3.5); `dream_training_active` needs `not lifelong` (PF-12) | Effectively no |
| Options and skills | 0 of 90,112 decisions offered a slot (PF-14) | No |
| Knowledge graph, vision model | Off in these runs | No |
| Anticipation, consequence, approach, prospection | Report active at start; no pay in the ledger | No pay seen; not traced further |

An earlier chat statement of mine, "92 % and learning progress +0.0000", came from one segment. These means replace it.

### 3.8 The owner's hypothesis: curiosity cannot help before the agent understands

The owner's argument: curiosity would not improve actions much without first making sense of the environment; if SkyBot cannot identify patterns, curiosity about what it does not understand will not help. **This author's reading: largely right, with one refinement and two cautions. It is untested here until IMP-09 returns.**

**What supports it (M, O).** The prior names the action taken at top-1 0.10 to 0.13 against chance 0.0625; enemy-in-view probes read 0.66 to 0.80, on the posterior; the prior sits about 21 nats from the posterior; KL surprise was at chance on a new map, on a weak model. And taking curiosity away and paying for score directly did not produce a strong learner either, so curiosity is not the whole problem.

**The refinement.** Today's curiosity barely reads understanding at all. Episodic novelty asks whether a frame looks different, and uniform random actions earn it just as well (section 3.6). The term that would depend on understanding, learning progress, pays 1 %. So it is not that curiosity sits on top of a poor model and suffers: the two are almost disconnected. A better world model should not by itself raise this pay. That is prediction P-IMP-09b, and if it holds, reward and understanding need connecting as well as understanding needing to improve.

**The cautions.** (1) The order is not one-way. A model learns from what the agent does, so some activity must come first; infants babble before they understand. The workable order looks like contingency, then prediction, then curiosity about what is learnable, then goals, and the order is the thing to test. (2) "Understanding first" is not required everywhere: Burda et al. found curiosity on even random features played some games, at frame counts far beyond this budget, so it does not settle the question at about 120,000 decisions an hour.

**What separates it.** IMP-09 trains the world model for two hours under uniform play and only then lets the same untouched policy start. Read at equal policy age:

| Result | Reading | Consequence |
|---|---|---|
| Warmed paid arm climbs clearly faster than fresh paid | World-model maturity limits the learner | Action knowledge and contingency move up: WP-35 `dyn_scale`, WP-46, WP-48 |
| No faster | At this level of model, maturity is not the limit | Policy input (IMP-10) and Tier 1 and 2 stay first |
| Warmed normal arm's income climbs against fresh normal | Curiosity does depend on understanding | The owner's order holds for reward too |
| Normal income flat in both (predicted) | The pay does not read understanding | WP-39 and the learning-progress question (IMP-21) come before more curiosity |

**The owner's "more deterministic measures".** The register has these in part: effect signatures and button babbling (WP-46), own-action influence (WP-48), and IMP-38 below states the ordering. None is built. They are the natural next package if the first row above comes back.

### 3.9 Lives that build on each other: this life's novelty against a lifetime measure (owner, 2026-11-02)

The owner's request: novelty memory should not reset at each death; "I want each life to build onto each other properly, but in a universal way"; when stuck, "their interest does get turned down, but their curiosity should increase as to how to increase novelty again. Think of getting stuck in a room, not giving up, but getting curious and attempting to escape"; and "if imagination spikes, make sure that this corresponds to an increase in curiosity and almost random actions to invoke more novelty". Named as IMP-39 to IMP-43.

**What was wrong (C).** Only one list is cleared at a death: the views episodic novelty compares against (`_episodic_novelty`, at every death, reset and rewind). The world model, policy, critic and replay are kept. Read from the code, three consequences: the start area pays fully again every life; a death costs only the low pay left late in a life, and nothing else makes dying cost anything; and nothing pays a later life for going further than an earlier one. Locally, uniform play reached no exit in 20 game-minutes on MAP01 or MAP29 (ASS-013 section 18), and MAP01's only exit is a switch about 4,700 units of route from the start.

**The comparison the owner asked for.**

| | This life's novelty (today) | Persistent memory (IMP-39) | Lifetime familiarity (IMP-40) |
|---|---|---|---|
| Question | Is this view unlike what I have seen since I last died? | Unlike what this stream has seen in the run (its newest 20,000 views)? | How much, over the whole lifetime, have I looked at things like this? |
| Mechanism | k nearest of this life's views (NGU episodic) | the same, never cleared by a death; oldest out | a small network trained slowly to match a fixed random one on every view (RND); its error is high where the agent has rarely looked |
| Speed | one visit makes a view familiar | the same, kept across deaths | slow: many visits over many lives |
| New life, start area | pays fully again | already familiar, pays little | turned down further once known over many lives |
| Late in a long run | restarts every life | can saturate on a small map | familiar places turned down, unseen ones turned up |
| Risk | farmed by spinning; nothing builds | could exhaust the drive; the explore drive and a new map's new views answer it | a learned predictor generalises, so "slowly" is a guess (learning rate 1e-4) |

Never Give Up pays the **product** of the two kinds: `episodic bonus x alpha`, alpha the lifelong multiplier. A place then pays only when it is new in this life **and** not worn out over the lifetime. NGU clips alpha to [1, 5], so it can only raise the unknown; here the clip is [0.2, 5], so a place known over many lives is paid less, which is the owner's "interest turned down", and alpha averages about 1, so the pay changes shape, not scale. Persistent memory alone gives the fast half across deaths; the lifetime measure gives the slow half. The arms below separate them.

**"Stuck, not giving up" (IMP-41, boredom).** Interest is the novelty a stream has just been paid. When its short running mean falls below half its long one, boredom rises by 1/60 a decision, so the longer the agent is stuck the closer it acts to random (eps = 0.9 x boredom), and it falls back by itself once novelty returns. That is curiosity rising as interest falls, without a declared goal. The random choice is held for a few decisions (geometric, mean 4), so it tries a direction rather than dithering (temporally extended exploration, Dabney et al.). A new life starts calm.

**"When imagination spikes" (IMP-42, surprise).** A stream's imagination probe more than 2.5 standard deviations above its own history starts a 12-decision burst at eps 0.9: near-random actions, as asked. **One difference from the owner's wording, deliberately:** curiosity rises in what the agent tries, not in what it is paid. Raising the reward while surprised would teach the policy to seek surprise for its own sake (the noisy-TV trap), and a lone frame of noise can spike imagination. What a burst finds is paid by the same rule as always. A caution read from the game: surprises in Doom are often monsters, so near-random action then may cost lives; the deaths column will show it.

**How the policy stays sound.** A row acted under the drive carries the policy's own log-probability, so PPO's ratio and trust region are unchanged, plus a truncated importance weight min(1, pi(a)/mu(a)) for the mixture mu that actually chose. A row with no drive weighs 1, and an update with no weighted row is the old update exactly.

**Universal.** Every input is the agent's own: its view key, its novelty pay and its imagination bonus. The action goes through the one `select_action` every game's decisions use, through the option executor and both stepping bodies. Nothing reads a game, a map or the engine; the per-life measures below are evaluator-only (ADR-002).

**Controls that make it accurate.** Each drive has a time-shifted twin: the same rule computed in shadow, acted on 300 to 900 decisions later. Same amount and shape of randomness, timing unrelated to the state. If `act` does not beat `shifted`, the trigger did nothing that randomness alone would not.

**What is measured (IMP-43).** One evaluator line per finished life: distance from where it began, 128-unit places visited and those new to the run, stuck spells (20 s of game time within 128 units of one point), whether each ended in escape or death, and the time to escape. `tools/policy_bench.py read` reports early lives against late ones, places per stream at 15, 30, 45 and 60 minutes, deaths, income and the drive's own lines.

| Comparison | Question |
|---|---|
| `nov_persist` against `nov_life` | Does remembering across deaths make later lives reach new places? |
| `nov_lifelong_only` against `nov_life` | Does the slow lifetime measure help on its own? |
| `nov_lifelong` against `nov_persist` | Does it add to persistence (NGU's product)? |
| `nov_bored` against `nov_bored_shift` | Does trying things when stuck beat the same randomness at random times? |
| `nov_surprise` against `nov_surprise_shift` | The same, for imagination spikes |
| `nov_bored`, `nov_surprise` against `nov_lifelong` | Does either drive help at all? |

### 3.10 What the novelty test found, and what clearing a floor takes (2026-11-04)

**The novelty test**, three seeds of one hour per arm (full table and scored predictions: [ASS-027](../assurance/ass-027-learning-ladder-protocol.md) Results). Every life was on MAP01 and no run reached an exit.
- Only the lifetime multiplier (IMP-40) moved behaviour. It covered the map faster, dealt two to three times the damage, and died about twice as often.
- Persistent memory (IMP-39) changed neither novelty pay nor reach.
- Neither explore drive beat its time-shifted twin. Late lives found almost nothing new in any arm.

**Read afterwards from the same runs (2026-11-04):**
- **Deaths fall within the hour in the lifelong arms.** In all six seeds, deaths in the first quarter-hour were 84 to 107 and in the last 48 to 84. Damage dealt falls as much, so this cannot yet tell learned avoidance from fighting less. `nov_life`'s deaths go up and down within the hour (53, 36, 34, 20; 62, 18, 35, 51; 51, 98, 43, 30).
- **Nothing makes being hurt or dying cost the agent anything.** No reward term reads damage or death (searched in the loop, the curiosity terms and the configs). The agent sees the hurt flash as an input (`screen_fx`), and nothing gives it a value.
- **Under memory per life, a death pays.** The start area's views become new again after a death. The arm with persistent memory died least (104 to 186 lives against 142 to 220). That fits, but was not tested.

**What clearing a floor takes, read from the game file** (`environments/doom_map.py`; evaluator analysis only):
- **The exit.** MAP01 has one exit, a switch (line special 11). It sits on a pillar in a sunken platform (floor -96) ringed by deep floor (-480). A player presses USE facing it from within 64 units.
- **What is not needed.** No key is needed, and there is no locked door.
- **What is on the way.** 10 doors (6 close again by themselves), 7 lifts, 7 teleporters and 18 monsters at the skill used: 11 zombiemen, 4 shotgun guys and 3 imps.
- **The distance.** The shortest walk from the start, with every door, lift and teleporter usable, is about 38 cells of 128 units (4,900 units). In a straight line it is 4.5 cells. That matches section 3.9's "about 4,700 units of route".
- **How much is reached.** About 81 % of the floor can walk to the exit. The floor is about 240 cells; the runs reached 70 to 74 a stream.
- **For SkyBot, in code** (`vizdoom_env.py`):
  - An exit is a finished episode with the player alive. The next reset loads MAP02.
  - There is no time limit, and a death reloads MAP01 from its start.
  - Exits are never paid; `first_exit` is an evaluation checkpoint and has never fired.
  - Two of the 16 actions press USE.

**What the walk model ignores.** A first build of the walk said the start could not reach the exit at all. That was the model's error: it moved a point, and a point falls into an 8-unit strip beside the exit's platform. The engine puts the 32-unit player on the highest floor its square touches, so a player walks over a strip that narrow. The model now does the same (`_doom_exit_track_smoke` contract B). It still ignores monsters, crushers and timing, so it is a lower bound on what a player must do.

### 3.11 Pain and fear from the agent's own predicted life (owner, 2026-11-04)

**The owner's request.**
- Pain: "the pain signal NOT hard-wired red-flash pain. Perhaps something like the agent predicting its own life should be quite valuable, make sure this is universal across any game or experience."
- The fear link: "seeing a mob might trigger pain despite there not being any pain (humans have this characteristic)". Built as "both learned life value and predicting harm (as well as potential state, if not already happening)".
- The exit: "track the location of the agent relative to the exit button (don't feed it to the agent)".

Named as IMP-44 to IMP-46.

**What was refused, and why.**
- **A hard-wired hurt flash** gives a colour a meaning. Not every game flashes, and some flash red for other reasons. It fails [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md) clause 1(b), so it is not built.
- **Surprise times agency** (RES-005's trigger, as a drive) was withdrawn by the owner: "Do not add the suprise-times-agency or any changes that are non-universal, these are bad ideas ... these ideas go against the best learning in any environment principle." It is not proposed again.

**The universal form (IMP-44).** The agent learns `v(s)`, the share of the next 500 decisions (1 / (1 - 0.998)) it expects to live, from its latent alone. Nothing names a cue.
- **Labels.** Lives end every minute or so, so most transitions soon have a true label, 1 - g^(decisions left). The rest learn by TD.
- **Pain** is the plain difference of log v (CLAUDE.md 4.3):
  - It pays exactly 0 while the predicted life holds.
  - It charges when the predicted life falls, which is before a death; a recovery refunds it.
  - Over a life it telescopes, so it cannot be farmed by going in and out of danger.
- **The fear link.** A flash, a monster or low health becomes painful only if, in this agent's experience, it comes before death. That is the owner's link, learned rather than declared.
- **Built-in assumption.** The single built-in assumption is that a longer life is better, which ADR-011 allows (self-preservation, WP-57).
- **Where it fits.** It is the life-value form of WP-57's design ([RES-013](res-013-learning-loop-component-designs.md) section 12), built now.

**Predicting harm in imagined futures (IMP-45).** Every 4 decisions, the world model imagines 4 futures of 8 decisions under the live policy from each stream's state. Each future's life value comes from the world model's continue head and v at its end.
- **What is felt.** A drop below the stream's usual bias is felt now, as a per-decision cost, before any real fall. The usual bias is a running mean of the gap between v now and the imagined v.
- **Why it is a per-decision cost.** A potential cannot discourage dwelling (CLAUDE.md 4.3), so this is deliberate. The bias removal means a constant model error never becomes a tax that would make dying early pay.
- **The "potential state".** The imagined futures are the potential states the owner named.
- **Already in the tree, unchanged here.** A risk feature (WP-11, `core/risk.py`, off) can put 1 - P(continue) into the policy's input, for stream 0 only. It stays as it was, so that each arm here changes one thing.

**Universal, and where it is silent.**
- **Same code everywhere.** The code is the same in every game. A death is the game interface's own end-of-life flag (`world.died`). In a game that has no such flag, it follows gymnasium's terminated-and-not-a-restart.
- **What is not a death.** A level exit, a rewind or a healed stream is a break, not a death.
- **Where it is silent.** The pixel-only `player` adapter reports no life end, so in such a game the head learns nothing and the terms pay 0. That gap is not filled with a game-specific detector.
- **What is detached.** The head reads the latent detached, so at zero weight it changes nothing: it is a measurement of whether the agent can predict its own life.

**The exit, for analysis only (IMP-46).**
- **What each life line records:** the straight and walking distance to the exit at the start of the life and at its closest; whether USE could have reached the switch, a 64-unit ray along the view crossing the switch from its front; and whether USE was held then.
- **Boundaries.** It is engine position and the game file, so evaluation only (ADR-002). A contract asserts that no learning module reads it.

| Comparison | Question |
|---|---|
| `lv_base` | Can the agent predict its own life (r and AUC on finished lives)? |
| `lv_pain` against `lv_base` | Does pain from the predicted life make lives longer, and at what cost in places reached? |
| `lv_pain` against `lv_pain_shift` | Is it the timing, or only extra negative pay? |
| `lv_fear` against `lv_pain` | Does foreseen harm add to pain (T2)? |
| `lv_fear` against `lv_fear_shift` | Is it the timing of the fear? |

Every arm is `nov_lifelong` underneath (persistent memory and the lifetime multiplier), the arm the owner liked. Weights were chosen before any run:
- **Pain 0.5.** A death costs about 2.7, about half of a 50-second life's novelty pay.
- **Fear 0.1** per log unit of foreseen drop.
- **Shift 600 decisions,** about 110 seconds, so a shifted value usually comes from another life.

### 3.12 IMP-21 read: learning progress paid least where learning was clearest (2026-11-06)

**Owner instruction:** "go down the list and work on each one if they have not been addressed yet" (2026-11-06; [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) item 1). IMP-21 is the one item of section 7 that needed no host time.

**Method.** `tools/lp_gate_power.py` feeds the live `LearningProgressCuriosity._lp_from_history` 30-visit histories with a PLANTED improvement: error `base x (0.1 + 0.9 exp(-k / tau)) x (1 + cv u_k)`, `u` AR(1) with lag-1 `rho`, live settings (`lp_sig_z` 2.33, `lp_rho_max` 0.9, `lp_abs_frac` 0.05). Share of histories paid, 1,500 a cell; `tau = inf` is the null (offline, synthetic, development evidence).

**Result (M).** The gate is not merely strict; **it is inverted.** Old gate, window at the start of learning:

| tau (visits per e-fold) | drop seen | cv 0.05 | cv 0.1 | cv 0.2 | cv 0.4 (all rho 0) |
|---|---|---|---|---|---|
| null | -1 % | 0 % | 1 % | 0 % | 0 % |
| 120 | 9 % | 67 % | 41 % | 11 % | 3 % |
| 30 | 34 % | 0 % | 24 % | 62 % | 37 % |
| 8 | 68 % | 0 % | 0 % | 1 % | 23 % |

A 68 % error drop at 5 % noise pays 0 % of histories; a 9 % drop pays 67 %. **Cause (M, read from the code and confirmed by the fix):** the noise (within-half variance) and the lag-1 autocorrelation are estimated from deviations about each half's MEAN, so a learning trend inside a half is read as noise and a smooth trend as near-perfect autocorrelation (small first differences against a large variance). The estimate hits `lp_rho_max` 0.9 and the threshold inflates about 19 x. This is CLAUDE.md 4.1 (a guard that the best evidence cannot open). It is consistent with PF-19 (about 1 % paid live) but does not by itself explain it: how often real buckets learn this fast is not measured.

**Fix, default OFF: `curiosity.lp_detrend`.** When the plain estimate's r exceeds 0.5 (the symptom), the variance and r are re-estimated from residuals about one quadratic over the whole window (3 dof), with a larger small-sample correction (4 + 6 r) / m. Four forms were tried and judged on the same grid before choosing; per-half lines and an always-on quadratic leaked up to 6 % under AR(1) 0.8, one straight line lost fast learning, and a hybrid (mean variance, detrended r) lost tau 8. The chosen form, same grid:

| tau | cv 0.05 rho 0 | cv 0.1 rho 0 | cv 0.2 rho 0 | cv 0.4 rho 0 | cv 0.1 rho 0.8 | cv 0.4 rho 0.8 |
|---|---|---|---|---|---|---|
| null | 0 % | 1 % | 0 % | 0 % | 1 % | 1 % |
| 120 | 88 % | 41 % | 11 % | 3 % | 8 % | 2 % |
| 30 | 100 % | 98 % | 82 % | 38 % | 31 % | 7 % |
| 8 | 95 % | 76 % | 87 % | 75 % | 67 % | 22 % |

Nulls up to rho 0.8 are identical to the old gate on the same draws (4,000 a cell); at rho 0.95, beyond the module's own 0.9 clip, 2.7 % against 1.6 %, the one cost. The whole correlated-gate suite (micro-turn farm, A/B oscillation, pinned dwell, mastered bucket, noop, read-only, legacy witness) passes with it on. Contracts: `tests/curiosity/_lp_gate_power_smoke.py` (A to F). Full grids: `tools/lp_gate_power.py [--detrend]`.

**The register's expected reading (section 7, IMP-21 row; no section 9 prediction was written) scored as written:** "Test opens on a planted improvement: it is honest and little is improving". **Not met:** it opens on slow, modest improvements and stays shut on fast, clean ones. **Next:** a live arm `lp_detrend: true` against the unchanged agent on the normal reward, with the gate counters (`pop_gate_stats`) and the reward audit as the primary readings, so the effect on PF-19's 1 % is measured before any behaviour is read (GOV-024 section 3). No default changed.

**Correction after an independent review, same day (appended; the text above describes the first version).** The correction (4 + 6 r) / m leaked nulls away from the calibrated point: 2.4 to 3.3 % on partial histories (12 to 20 visits, as buckets fill) and under random-walk drift, against the old gate's 1.4 to 1.9 %. It is now (6 + 9 r) / m. Every null tested is at or below the old gate's rate: AR(1) to rho 0.95 and random walks, at 12, 20 and 30 visits (`_lp_gate_power_smoke` B1 to B3). The price is power on fast, clean learning: 61 to 95 % instead of 75 to 99 %, against the old gate's 0 %. The table above is the (4, 6) version; `tools/lp_gate_power.py --detrend` prints the current one. GOV-024 section 7.2.

## 4. PPO findings

| ID | Finding | Basis | Where | Consequence |
|---|---|---|---|---|
| **PF-01** | **The policy acts on a sampled prior, not on what it just saw.** Real-time credit feeds `get_latent(imagine_step(posterior, held action))`. That `z` comes from the prior. The acting model is in train mode except inside dream blocks, so the sampler appears to draw at random from a prior holding about 34 of 44.4 nats. The frame reaches the policy only through `h` | C, M (entropy), not yet confirmed live | `core/realtime_credit.py` `lookahead_latent`, `_acting_latent`, `rssm.py:157`, `developmental_loop.py:10943` | About half of the input dimensions may be noise. Actor and critic can tell rows apart by that noise, which invites memorising advantage noise. Also, **every probe in the battery reads the posterior, so nothing has measured what the policy actually sees** |
| **PF-02** | **Updates are rare and huge.** 15 updates an hour, each 1,020 Adam steps on 32-row minibatches, tied to the segment boundary | M, C | `train_step`, `should_update` | Little policy iteration; much reuse within each. Fixing it needs the update decoupled from the segment |
| **PF-03** | **The step size ignores the signal.** Batch normalisation forces advantages to unit variance, grad clip always binds, and Adam then normalises again. At lr 3e-4, 1,020 noise-dominated steps walk a weight about 0.01 (lr x sqrt(steps), a rough estimate) against an initial weight scale of about 0.025 | C, M, H for the size | `train_step` 1765 to 1783, 1975 | The code's own 2026-08-03 note names this "noise amplification". An update with nothing to learn still moves |
| **PF-04** | **The trust region is loose and always in use.** `target_kl` 0.05 against the 0.01 to 0.02 the code comment cites; rollout KL sits at the limit; half the rows are past the clip | M, C | Config, `train_step` | Fits section 3.4. Not independent of PF-03 |
| **PF-05** | **One scalar return for very different rewards.** Episodic pay depends on this life's memory, which is not in the input; extrinsic pay is sparse and action-linked. All share one critic and one `done`. A death sets the value to 0 although the new life's memory is empty and pays well | C, L | `_compute_gae`, `episodic_novelty.py` | The critic chases a target its input cannot explain. RND's result is that intrinsic returns work better non-episodically, with separate value heads |
| **PF-06** | **The critic spends the first hour on the level.** `ret_mean` climbs 0.27 to 1.41 over 11 updates while `adv_mean` stays positive, 0.25 to 0.06 | M | `learning.jsonl` | Advantage is contaminated with level error early, in a run budget that is only an hour |
| **PF-07** | **M-07 has defects of mine.** The folds use globally normalised advantages, so a fold's own mean is not removed, and a fold on a good stretch pushes toward its action histogram, which can make the two folds disagree for reasons unrelated to states. `split_half_r` is nearly equal to `split_half_mean_pref_r`, so it mostly reads the state-independent part, and with about 16 effective dimensions a value of 0.6 is not rare. It cannot yet carry WP-37's verdict | C, M | `_split_half_stats` | Repair first (IMP-01). Readings in section 3.3 are provisional |
| **PF-08** | **`ev_before_fit` is still self-referential, correcting RES-014 section 5.** Its target is `A + V_old`, and a lambda return carries later values, so a temporally smooth `V` raises it without predicting anything | C | `_split_half_stats`, `train_step` 1697 | Baseline 0.76 to 0.87 proves little. There is no held-out critic measure yet (IMP-02) |
| **PF-09** | **Inputs drift under the policy.** The world model publishes every 4 gradient steps, about 646 steps a segment. Stored features are from act time, and the next rollout's mean something slightly different | C, H for size | `async_wm`, `rollout_feats` | The actor and critic re-fit a moving target. Size unknown |
| **PF-10** | **No input normalisation, default initialisation, default Adam eps.** No LayerNorm; the action head is not small-initialised; `h` and one-hot `z` differ in scale | C, L | `ActorNetwork`, `CriticNetwork` | Small items; they matter more once update counts rise |
| **PF-11** | **Time is not in the discount.** A row of 208 tics counts the same as one of 1. Rows keep `tau = 1` in real time | C | `CreditDelay`, `_compute_gae` | Small on average; matters for pauses and for other games' speeds |
| **PF-12** | **Imagination does not reach the policy in the universal brain.** `dream_training_active` needs `not lifelong`; only a weak distillation exists, with a value gate near 0 and no drive head | C, M | `developmental_loop.py:3902` | The owner's central idea has no live path. WP-41 is where it opens |
| **PF-13** | **Experience is used once.** 75,000 replay rows train the world model at a replay ratio of about 20, and never the policy | C, M | Replay, `train_step` | The main structural cost at this budget |
| **PF-14** | **Options machinery runs with no use in Doom.** 0 of 90,112 decisions offered a slot; stream 0 still takes the longer path, and uses a knowledge vector the scouts lack | M, C | `options.py` `act` | Overhead and a small input difference between streams |
| **PF-15** | **Pooled target counts each read mostly one map.** 90 to 98 % of target kills come from MAP32 on 2 streams here, and 86 to 98 % in the 24 older runs checked across 12 stages. Half the deaths come from MAP31, where a life lasts about 9 s and nothing can be collected. Items come from MAP29 and MAP30 | M | Run logs, `eval_run.sh` | The kill measure behind [ASS-024](../assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md) and this stage is two streams on one map, with a random policy spanning 228 to 401. A fixed target map may also be what a transfer reading misses. See IMP-06, IMP-07 |
| **PF-16** | **The normal agent's income does not rise and equals a random policy's** (section 3.6), while its action mix shifts | M | `learning.jsonl`, `reward_audit` | Either no climb is available in this reward, or the learner cannot make it. This is the most basic test of any RL loop and the review had not read it. See IMP-08 |
| **PF-17** | **Three reading defects, mine or in tools.** (a) `descriptive_counts.mechanism` averages target-phase telemetry over the whole file, which also holds the 11 source segments, so its entropy, standing-still and cells columns are whole-run; confirmed on older runs. (b) Phases overrun the budget: source by up to 243 s, with one more segment in the floor arm and paid s3, and target by 118 to 147 s. Unwindowed source totals favoured those runs, including my partial table. (c) `reward_audit` has no episodic channel while the ledger pays 17 to 20; `icm_base` probably holds it, not traced, so the audit cannot yet separate the two | M, C | `tools/descriptive_counts.py`, `core/developmental_loop.py` `_lpi` | Counts in ASS-024 stand. Its mechanism columns need the note. FIX-08 stays partly open |

| **PF-18** | **KILLCOUNT does not measure the agent.** A uniform policy with firing removed scored more kills on MAP32 than with firing (144 to 186 against 102 to 147 in 20 game-minutes) and about half as many on MAP01 (9 to 11 against 20 to 24). HITCOUNT and DAMAGECOUNT read 0 in all six no-fire runs. Monsters killing one another is the likely cause, not separately checked. The `diag` paid arm was therefore partly paid for kills it did not cause, and every kill count since 2026-10-21 includes them | M locally, not yet on `main` | `vizdoom_env.py` `_compose`, `experiments/pol_20261102/RESULTS.md` | Every kill-based reading is at best activity. The paid arm's pay was noisier than intended, so P-33a's verdict stands as scored but tested a weaker signal. New pay and new readings use the player's own damage. Items on MAP29 also track deaths, about one per life, so items can count lives |
| **PF-19** | **Learning progress almost never pays.** 91 of 80,577 evaluations pass its significance test across three baseline seeds, and 122 of 98,779 under a uniform policy, 1 % of the drive. Whether the test is right and little is being learned, or it is a guard too strict to open, is unread | M | `curiosity/learning_progress.py` | The one curiosity term tied to understanding is nearly silent. See IMP-21 |
| **PF-20** | **The shuffled-advantage null still learns when shuffled within each stream** (found 2026-11-21 building IMP-49). A within-stream shuffle keeps each stream's MEAN advantage, so a stream that happened to choose the paid action more keeps more pay and the update pushes its rows up. In a two-stream toy paid for one action, the segment-group null rose from 0.475 to about 0.61 (12 seeds) and the GAE null (IMP-03 as built) to about 0.55 (9 seeds); shuffled across the whole rollout the segment-group null drifted +0.03, within one standard error (13 seeds). A mirror-image comparison (paying the other action) doubled the apparent effect and is not a valid test of a leak | O (local toy, CPU) | `actor_critic.py` IMP-03 block; `tests/policy/_ta_grpo_smoke.py` G | IMP-03's null is a lower bound on "no signal", most of all with few streams; its live readings (8 streams) are kept with this note. New nulls shuffle the whole rollout: `diagnostic.shuffle_scope: all` (default `stream`, so IMP-03's recorded runs keep their definition) |

**What is not wrong.** Per-stream GAE, delayed credit (purity 0.995; 0.4 % of rows dropped), the bootstrap, advantages from values frozen at act time, masking, and the mask-aware logit bound all read correctly. Separate actor and critic networks are already what DNA and PPG argue for. PPO on this input is not shown to be hopeless, since the paid arm gains on MAP01, but the gain is small after an hour's budget.

## 5. Bottlenecks and how they depend on one another

```
           frame ─► encoder ─► posterior z ─► GRU ─► h
                                  │                  │
                  probes read here▲                  ▼
                                               prior z sample   ◄── LAT-01, WP-35 lower its entropy
                                                     │  PF-01
                                                     ▼
 reward terms ─► one scalar ─► GAE ─► normalised A ─► PPO step ─► policy ─► actions ─► experience
   PF-05, ASS-003    ▲           ▲       PF-03        PF-02,04                              │
   (pays turning)    │           │                                                          │
                   critic ◄──────┘ PF-06, PF-08, PF-09                                      │
                                                                                            ▼
 imagination ◄── prior action sensitivity (M-05) ◄── world model ◄── replay ◄───────────────┘
   PF-12         weak; 3 x better with dyn_scale; drift worse         PF-13: policy never reads it
```

| Bottleneck | Depends on | Blocks | Status |
|---|---|---|---|
| Reward teaches view change, not play | Episodic share of income | Any skill in the normal agent | Open, and not shown to be the first gap (PF-16); `reward_audit` read, section 3.6; WP-39 |
| Policy input noise (PF-01) | Prior quality, sampling mode | State-specific learning; all critics | **New, untested** |
| Update noise and cadence (PF-02, 03, 04) | Segment wiring | Speed of everything | Open |
| Critic validity (PF-05, 06, 08) | Input, reward split | Trust in any advantage measure | Open |
| Measures of policy signal (PF-07, 08) | None | WP-37 and every arm below | **Fix first** |
| Reuse of experience (PF-13) | Off-policy correction, stale intrinsic labels | Budget | Open; WP-56 |
| Imagination to policy (PF-12) | M-05 action sensitivity, drive head, trust | The owner's central idea | Open; WP-41, WP-42 |
| Prior's action knowledge | `dyn_scale`; action-conditioned model; real-time clock | All-action imagined values | Partly moved by `rate_v3` |
| Compute per decision | Reward terms, section 6 | Experience per hour | Measured; nothing changed |
| Behaviour instrument | Fresh A/A; ASS-027 section 8; per-map reading (PF-15) | Any behaviour claim, and the bench for every item below | **Worse than thought; fix first (IMP-06)** |

**Earlier bottlenecks, for the record:** action labels lagging by one (fixed, ASS-006), a KL stop on 32 noisy rows (fixed, ASS-003), entropy read against the wrong maximum (fixed), the intrinsic anneal (fixed), a collapsed latent (fixed), an empty scorer (ASS-024), `first_exit` unreachable (RX-25), the dream gate latched (measure-only opening, WP-36).

## 6. Where the time goes, `lrn_20261101_profile`

Whole-step phase timing: curiosity 31 %, `store_ppo` 19 %, act 13 %, env 10 %, world 10 %, `vlm` 9 % with the VLM off, PPO 5 %. GPU mean 31 to 36 %, 3.35 of 8.15 GB. One segment under cProfile, which inflates and ranks only, seconds of 233, overlapping:

| Function | s | Pays, per segment, stream 0 ledger |
|---|---|---|
| `_scout_mixed_reward` | 46.4 | Parent of the scout terms |
| `imagine_trajectory` | 42.5 | Imagination 1.8 to 4.2 |
| `empowerment_score` | 34.2 | **-0.02 to -0.04** |
| `curiosity.icm.train_step` | 28.6 | Novelty 0.12 to 0.28, with learning progress |
| `select_action` | 24.9 | |
| `learning_progress.compute_intrinsic` | 18.3 | With the novelty line |
| `_wm_loss` under `foundation.observable` | 16.4 | Telemetry |
| `train_step` | 11.6 | |
| `_episodic_novelty` | 11.4 | **Episodic 17 to 20** |

The term paying most is among the cheapest, and empowerment costs about three times as much for almost nothing. This answers FIX-08 in part. FIX-15, the `vlm` phase, remains open, since it needs a finer split.

## 7. Register of improvements

**Priority** is this author's judgement of value per cost, not evidence. **Fit** notes any conflict with [GOV-008](../governance/gov-008-human-like-learning-motivation.md), ADR-001, ADR-002, ADR-009 and ADR-011; where nothing is noted, the item supplies no game meaning and reads no engine state. Every item is default off, one difference per stage, with both stepping bodies kept through one helper. "Bench" means the paid arm first (IMP-05), then the unpaid baseline. Status for all: **proposed**.

### Tier 0: make the policy readable (no change to learning)

| ID | Improvement | Why | Kill test or decision | Cost, host | Depends on |
|---|---|---|---|---|---|
| **IMP-01** | **Repair M-07.** Centre advantages within each fold; report state-specific agreement apart from mean preference; repeat over stream permutations and report an interval | PF-07 | A planted-reward fixture must score high, and shuffled advantages about 0 | Small, none beyond next stage | None |
| **IMP-02** | **Honest critic measure.** Correlate `V(s_t)` with a reward-only discounted return from the same stream, excluding the rollout's tail, on rows held out from the critic | PF-08; decides how much of RES-014 transfers | Reads near 0: critic adds noise. Reads high: critic-noise hypothesis weakens | Small | None |
| **IMP-03** | **Null control for PPO.** A diagnostic arm training on real rows with advantages shuffled within stream, its policy acting as usual | Section 3.4 | Entropy and I(S;A) move as in the real arms: both are retired as signs of learning | Small, 3 h | ADR-011 diagnostic arm |
| **IMP-04** | **Measure the real input.** Run M-01 and M-05 on the acting latent, log z entropy at act time and the sampler's mode | PF-01 | Probes as good as on the posterior: PF-01 is minor | Small, none | None |
| **IMP-05** | **Adopt the paid arm as PPO's bench, on a trained map with a floor beside it.** Paid runs of 4 h and floor runs of 2 h, 3 seeds each, read per map within the budget: a learning curve in decisions, plus a state-specific reading graded by the evaluator: `P(fire | enemy in view)` against `P(fire | none)` | Separates "can learn" from "is told what to learn". The final `diag` shows a 20 % gain on MAP01 that a longer curve can confirm or dismiss. Brains discarded, so ADR-011 holds | No rise over 4 h: learner failure, and Tier 2 moves up | Small, 18 h | IMP-06 |
| **IMP-06** | **Per-map, in-window behaviour reading.** Report every count by map and within the budgeted minutes; retire pooled target kills as a criterion; limit `mechanism` to the phase's rows; give the audit an episodic channel. Re-read kept runs with it | PF-15, PF-17. Costs no training, and it can re-score all kept A/Bs | Per-map noise no better than pooled: the target set itself needs the owner's review | Small, none | None |
| **IMP-07** | **What do kills mean on MAP32?** A discarded uniform arm with the fire actions masked, on MAP32 only | PF-15. Kills that persist without firing are not the agent's | Kills collapse without fire: the count stands, and only its noise is the problem | Small, 1 h | ADR-011 diagnostic arm |
| **IMP-09** | **Understand first?** The owner's hypothesis (section 3.8). `diagnostic.warmup_updates`: for 30 updates, about 2 h, act uniformly and discard the rollouts, so the world model trains and the policy stays untouched; then it starts. Paid and normal reward, 3 h, 3 seeds each, read by policy age against fresh arms. Limits: the model trains on uniform play only, and stays training after the switch | Separates "the learner needs a mature model" from "the learner has another problem" | Section 3.8's table | Small, 21 h, plus IMP-05's paid arm as control | ADR-011 diagnostic arm, IMP-05, IMP-06 |
| **IMP-08** | **Can the normal reward be climbed at all?** Income per step under a few fixed action mixes, such as heavy turning, heavy walking or fire, against uniform, in discarded runs | PF-16. Decides whether the normal agent's flat income is the learner's fault or the reward's | No mix beats uniform by more than its seed range: the reward offers nothing to climb, and reward work moves ahead of learner work | Small, 3 h | ADR-011 diagnostic arm |

### Tier 1: repair PPO in place

| ID | Improvement | Why | Kill test | Cost, host | Depends on | Maps to |
|---|---|---|---|---|---|---|
| **IMP-10** | **Policy input: belief, not a sample.** `policy.input`: `lookahead_sample` (today), `lookahead_h` (drop z), `lookahead_probs` (prior probabilities), `lookahead_mode` (argmax). Keeps the lag fix | PF-01. **Highest value per cost in this register** | Paid-bench learning and repaired M-07 unchanged | Small, 9 h | IMP-01, 04, 05 | New |
| **IMP-11** | **Advantage scale from a running return percentile, floored at 1, not batch std.** Updates shrink when there is little to learn | PF-03. DreamerV3's rule; Sullivan et al. tested it on PPO, on the question of reward-scale robustness, so a gain here is not implied | Paid bench slower with no gain in agreement | Small, 6 h | IMP-01 | New |
| **IMP-12** | **Larger batches, fewer steps, tighter KL.** Sweep minibatch 256 with about 128 steps; `target_kl` 0.015; separate settings for actor and critic (DNA) | PF-02, 03, 04; critical batch size work. **RES-014 found no gain from a larger minibatch on random-play data**, so expect a modest result | Agreement and bench flat | Small, 9 h | IMP-01 | POL-07 |
| **IMP-13** | **Update more often.** About 1,024 rows per update, decoupled from the segment; gradient steps per row unchanged | PF-02. Review B's caution stands: only after signal quality | KL-from-first still does not accumulate; bench flat | Medium, 6 h | IMP-10, 12 | POL-07, WP-37 |
| **IMP-14** | **Two value heads:** intrinsic (non-episodic, or per its own discount) and extrinsic, combined for the advantage | PF-05. RND, NGU. Watch for farming by dying, the failure RND names for extrinsic reward | Bench unchanged and no critic gain under IMP-02 | Medium, 6 h | IMP-02 | POL-06 |
| **IMP-15** | **Classification critic with an EMA regulariser** (HL-Gauss or two-hot) | PF-05, PF-06; noisy, non-stationary targets are what the paper addresses. DreamerV3 uses the same family | IMP-02 unchanged | Small, 6 h | IMP-02 | New |
| **IMP-16** | **Hygiene:** LayerNorm on inputs, small action-head init, Adam eps 1e-5 | PF-10. Policy shape changes, so a fresh policy | Bench flat; keep only if it helps | Small, 3 h | None | New |
| **IMP-17** | **Slow features for the policy:** publish to the policy less often, or an EMA of the encoder | PF-09; size first by reading feature change per segment, no run needed | Measured drift small: close | Medium, 3 h | None | New |
| **IMP-18** | **Discount by time:** `gamma ** (tics / mean tics)` | PF-11; same meaning across games | Small, likely no visible effect alone; bundle | Small, none alone | None | New |
| **IMP-19** | **Remove what pays nothing.** Read `reward_audit`, then an arm without empowerment, and without learning progress | Section 6. More decisions per hour, cleaner reward | Income or behaviour falls | Small, 6 h | `reward_audit` | WP-39, FIX-08 |
| **IMP-21** | **Why does learning progress almost never pay?** Read its significance test against a planted improvement, on kept telemetry and offline, before changing it | PF-19; a guard that cannot open would be the class of CLAUDE.md 4.1 | Test opens on a planted improvement: it is honest and little is improving | Small, none | None | WP-39 |
| **IMP-20** | **Skip options wiring when no slot can be offered,** and use one input shape across streams | PF-14. Must stay universal: skip by state, never by game | None needed beyond bit-identical off | Small, none | None | New |

**Carried by existing packages, unchanged:** action persistence (WP-38), novelty repair (WP-39), factored buttons and effect actions (WP-46, POL-13).

### Tier 2: a better source of policy improvement

| ID | Improvement | Why | Risk | Cost, host | Depends on | Maps to |
|---|---|---|---|---|---|---|
| **IMP-30** | **Replay Q-head with an all-action update.** A discrete Q on latents, trained on replay with n-step targets, LayerNorm and a slow target. The actor improves from `Q(s, a)` for all 16 actions, using a clipped-advantage target `π*(a|s) ∝ π(a|s) exp(clip(Â(s,a) / σ, -c, c))` and a KL step (the Muesli update, Mean Actor-Critic's use of all actions). PPO remains as a control | PF-13, PF-03. Removes the noise of sampling one action; reuses stored data; has a built-in trust region; needs **no** model action knowledge, so it does not wait for M-05 | Stale intrinsic labels: recompute, or start with episode-independent terms. Off-policy bias | Medium, 15 h | IMP-02, 05, 10, 14 | POL-08, WP-56; POL-05 |
| **IMP-31** | **Imagined action values: the recommended destination.** Same update, with `Â` from short stochastic rollouts: for each action, K sampled futures of 1 to 3 steps, a drive head, then the real critic. The policy becomes an amortised average over imagined outcomes, so it acts quickly and nearly deterministically where outcomes agree, and stays uncertain at real forks. **This is the closest published form of the owner's "almost deterministic intuition through stochastic imagination"** | PF-12. Muesli's point: model-based action values, no deep search, no acting-time planning, speed near model-free. Short horizons limit drift, which `rate_v3` worsens | **The prior must know what actions do:** M-05 top-1 is 0.10 to 0.13 against chance 0.0625. Runs in the learning phase or the sleep process; the first estimate is 256 x 16 x 4 x 3 prior steps per batch, to be measured | Large, 15 h | WP-35 `dyn_scale`, WP-36, WP-41 drive head, IMP-30 as the comparison, optionally WP-40 | WP-41, WP-42; POL-05, POL-09 |
| **IMP-32** | **Dream actor as primary learner** (DreamerV3 form) | Best-known route on this budget and the code exists, with a return normaliser, two-hot and EMA regulariser still missing | Long rollouts on a prior 21 nats from the posterior, under-dispersed (0.2) and drifting; P-41a may fail. Hence after IMP-31 | Large, 12 h | IMP-31 evidence, P-41a | POL-09, WP-41 |
| **IMP-33** | **BBF-style replay ratio with resets for the value-based learner** | Reached human-level on Atari 100k, about two hours of play | Compute: BBF's ratio on a shared 8 GB GPU; check against WP-31 headroom (GPU about a third busy) | Medium, 12 h | IMP-30 working | WP-58, POL-11 |
| **IMP-34** | **Value-equivalence for perception, as an arm only.** Let a drive head train the latent, as DreamerV3's reward head does | Probes are modest (enemy in view 0.66 to 0.80) and aiming needs where, not whether. **Conflicts with a deliberate rule, "perception is shaped by prediction, never reward": owner's decision** | "Learns to see what pays" | Medium, 8 h | IMP-31, owner | New |
| **IMP-35** | **Plasticity:** head resets and continual backprop, monitored | Matters for lifelong learning across games more than in one hour | Knowledge loss; WP-9's monitor exists | Medium | Long runs | WP-58 |
| **IMP-36** | **Successor features with policy improvement over past policies** | Separates dynamics from reward, which directly serves adaptability when a game or goal changes | A bet; needs features that hold up | Large | IMP-30 | WP-61 |
| **IMP-38** | **Contingency before curiosity.** The owner's ordering as a schedule, not a new drive: pay first for reducing error about what the agent's own buttons change (WP-46, WP-48), then for learnable prediction, then for novelty, each stage opened by the agent's own measured progress, with a fallback so no stage can latch | Section 3.8. Fits "learned, not declared": it names no goal or object. Needs an escape per CLAUDE.md 4.1 | Stages can stall, and a schedule can become a hidden curriculum | Medium, unknown | IMP-09, IMP-21, WP-46 | WP-46, 48, 39 |
| **IMP-37** | **Reward redistribution** (RUDDER or hindsight credit) | Exits and Minecraft's long chains. Doom's kills pay within seconds, so not a current limit | Unknown; a bet | Large | Reachable long-delay events | WP-61 |

### Tier 1b: lives that build on each other (owner, 2026-11-02; section 3.9)

| ID | Improvement | Why | Kill test or decision | Cost, host | Depends on |
|---|---|---|---|---|---|
| **IMP-39** | **Persistent episodic memory.** `curiosity.episodic.memory: persistent`: deaths, resets and rewinds no longer clear the views; a ring of `capacity` (20,000 in the arms), oldest out | A later life is paid for going further; a death costs real future pay without anything being declared | `nov_persist` against `nov_life`: places per stream at 60 min, new places in late lives, deaths | Small; in 24 h stage | IMP-43 |
| **IMP-40** | **Lifetime familiarity.** `curiosity.lifelong`: RND on the view key, multiplier `clip(1 + z, 0.2, 5)` on the episodic bonus | The slow half of NGU; turns a place known over many lives down | `nov_lifelong_only` against `nov_life`; `nov_lifelong` against `nov_persist` | Small | IMP-39 |
| **IMP-41** | **Boredom drive.** `explore.mode: boredom`: falling interest raises eps toward 0.9, held random actions, no latch | "Stuck in a room, not giving up" | `nov_bored` against `nov_bored_shift` and `nov_lifelong`: stuck spells escaped, places, deaths | Small | IMP-39, 40 |
| **IMP-42** | **Surprise drive.** `explore.mode: surprise`: an imagination spike starts a near-random burst; reward never raised | The owner's spike rule | `nov_surprise` against `nov_surprise_shift` and `nov_lifelong` | Small | IMP-39, 40 |
| **IMP-43** | **Per-life evaluator line and reader.** `game.evaluator_life_summary`, `policy_bench.py` lives table | Measures whether lives build at all | Instrument; its own contracts | Small | |

Status: **named by the owner on 2026-11-02, built behind default-off switches, queued** (GOV-021 section 17).

### Tier 1c: the agent's own predicted life (owner, 2026-11-04; section 3.11)

| ID | Improvement | Why | Kill test or decision | Cost, host | Depends on |
|---|---|---|---|---|---|
| **IMP-44** | **Life value and pain.** `life_value`: a head on the detached latent predicts the share of a horizon the agent will live, trained on true labels at each death and TD otherwise; `pain_weight` pays the plain difference of its log | Universal pain: whatever comes before death becomes painful, learned | `lv_base` validity; `lv_pain` against `lv_base` and `lv_pain_shift`: deaths, places, damage | Small; in a 15 h stage | IMP-43 |
| **IMP-45** | **Imagined harm (fear).** `fear_weight`: a drop of the life value foreseen in the world model's imagined futures, beyond the stream's usual bias, felt now | "Seeing a mob might trigger pain despite there not being any pain" | `lv_fear` against `lv_pain` and `lv_fear_shift` | Small; 4 x 8 imagined steps per stream every 4 decisions | IMP-44 |
| **IMP-46** | **Exit distance on the life line.** `game.evaluator_exit_distance` (on with the life line): straight and walking distance to the exit, whether USE could reach the switch | Measures how close lives come to clearing the floor | Instrument; its own contracts | Small | IMP-43 |

Status: **named by the owner on 2026-11-04, built behind default-off switches, queued after `report`** (GOV-021 section 18). Surprise times agency is withdrawn by the owner and is not on this list.

### Tier 2b: the actor without a critic (owner, 2026-11-21)

| ID | Improvement | Why | Kill test or decision | Cost | Depends on |
|---|---|---|---|---|---|
| **IMP-49** | **Segment-group advantages, no critic in the actor's update** (TA-GRPO, arXiv 2611.18397, miHoYo 2026, adapted). `policy.advantage.source: segment_group` (default `gae`): each stream's rows are cut into segments of 8 decisions of one life; a segment's score is SkyBot's own pay over the next 32 decisions, stopping at the life's end; its advantage is (score - group mean) / group std over segments that began at the same LIFE AGE (16 groups, the last holding all older segments), pooled over every stream and up to 64 earlier scores. Every row of a segment gets its segment's advantage (uniform weights, mean one). A segment is scored only when its whole 32-decision window lies inside the rollout; a group needs 4 members and some spread. The critic still trains (the appraisal's V channel reads it) | The critic is weak (fresh EV 0 to 0.36, RES-014, ASS-027 Result of 2026-11-11) and critic noise is the leading hypothesis for slow learning. Where the paper restarts a scenario to compare attempts from the SAME state, a lifelong body cannot; age since the start of a life is the universal stand-in, so the group mean is an age-indexed Monte Carlo baseline, not a same-state one. No game meaning is supplied and no engine state is read (the end of a life is the game's own flag) | Hazard world with pain and fear paid (GOV-031 fix 6), seeds 21-30, against critic PPO, its A/A twin and the whole-rollout shuffled null (P-TG-1 to P-TG-4, ASS-027 Amendment 5). It must beat its null; whether it beats the critic is open | Small; 40 jobs on the Slurm cluster (OPS-012) | None; PF-20 for the null |

Status: **named by the owner on 2026-11-21; BUILT behind a default-off switch, contracts `tests/policy/_ta_grpo_smoke.py` (A-G), report `tools/ta_grpo_report.py`; package WP-75 in [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 19; the wave runs on the Slurm cluster ([OPS-012](../operations/ops-012-slurm-cluster.md)); no result yet; no default changed.** Also read from the paper, not built: shuffling which key does what per run (a transfer aid) and down-weighting repeated actions in imitation (only FL-3a imitates).

### Tier 1d: compute throughput (owner, 2026-11-05; GOV-023)

| ID | Improvement | Why | Kill test or decision | Cost, host | Depends on |
|---|---|---|---|---|---|
| **IMP-47** | **V-trace and truncated importance weights** for PPO rows collected by a policy one or two updates older than the one trained (the process split, [GOV-023](../governance/gov-023-compute-throughput-plan.md) CP-8) | Asynchronous acting and learning make PPO slightly off-policy; uncorrected, the lag biases the advantage | A/B at matched lag: none against V-trace, five seeds | Medium | GOV-023 CP-8 |
| **IMP-48** | **Wider imagination:** more imagined start states per dream | Imagination is the cheapest extra learning signal once its batch is wide; GOV-023 CP-1 measures what width costs | A/B: current width against the widest the cost gate allows | Small to medium | GOV-023 CP-1, CP-3 |

Status: **named by the owner on 2026-11-05 as part of GOV-023; not built.**

### Tier 3: training memory for the world model (owner, 2026-11-27; GOV-033)

Source: Self-Improvement Memory Enables Continual Recursive Self-Improvement, [arXiv 2611.18856](https://arxiv.org/html/2611.18856v1) (Google Cloud AI with two DeepMind co-authors, 13 Nov 2026). Its memory belongs to the OPTIMISER, not the model: each change is stored with its rationale, predicted and observed outcome and provenance, grouped by root-cause hypothesis, and re-read every round; it reports +2 to 4 points, mostly from single runs (**L**, another setting). Translated here to how SkyBot's world model is TRAINED, not to what it learns. These items are world-model training items; they are kept in this register because it is the single improvement list. Plan, switches, order, tests and predictions: [GOV-033](../governance/gov-033-training-memory-plan.md).

| ID | Improvement | Why | Kill test or decision | Cost | Depends on |
|---|---|---|---|---|---|
| **IMP-50** | **Learned replay mix.** A bandit over replay DATA SOURCES (newest rows, old games, recent event anchors, short-episode and cross-episode windows, the lifelong store) replaces hand-set fractions (MEM-1's 50 % share, the episode-window rule, uniform sampling). Each world-model training block records, per source, its predicted and observed held-out error drop; the next mix is chosen from that history. `world_model.replay_mix` (default `mode: fixed` = today). Learning progress is used to SELECT DATA only and is never paid as reward | The window rule starved FrozenLake and the gift and chaser worlds ([GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md); ASS-034 Result 6); MEM-1's share is fixed by hand; toured brains learn new games worse because of the replay mix ([ASS-029](../assurance/ass-029-brain-portability-across-environments.md), GOV-025). Precedents (**L**): Graves et al. 2017, automated curriculum learning; Jiang et al. 2021, prioritized level replay. Unlike the reward-side learning-progress gate (inverted, then silent: [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) sections 7.9 and 7.10), nothing here reaches the policy's reward. Universal and learned: no source is named per game | Gym tour, five seeds: bandit against `fixed` (today's mix), its A/A twin, and a shuffled-outcome bandit that must NOT match the real one (GOV-033 P-TM-3 to P-TM-6) | Small to medium; Slurm (OPS-012) | IMP-52 (per-source outcome), IMP-53 (ledger) |
| **IMP-51** | **Training memory that travels.** The IMP-50 history is saved with the brain on the portable-brain path (ASS-029), so a new game or a grown model starts from what helped before instead of defaults. `world_model.replay_mix.carry` (default false) | A toured brain re-learns its mix from scratch each leg; the paper's gain comes from re-reading the record across rounds | Gym tour: carried history against a fresh history at every new game, A/A twin; judged by speed of learning the new game (GOV-033 P-TM-7, P-TM-8) | Small | IMP-50 |
| **IMP-52** | **Held-out error by learned situation kind.** Held-out world-model error kept per cluster of situations, clusters learned from the model's own surprise, latent change and event records (never declared labels), instead of one `fresh=` number. Reads forgetting (a cluster worsens while the mean holds) and plasticity (new clusters stop improving). `world_model.heldout_by_kind` (default off). Measurement only; also the per-source outcome IMP-50 reads | One mean hides what is lost and what has stopped learning; AF-10 and AF-11 ([ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md)) and GOV-024's plasticity readings already sort experience, but not the held-out error | Instrument checks: a planted forgetting of one kind must show in that kind while the mean holds; shuffled cluster labels must show none (GOV-033 P-TM-1) | Small | None |
| **IMP-53** | **Every training choice judged by its predicted effect.** Each world-model training option (the existing switches and the IMP-50 choices) logs its predicted effect in a `training_ledger` (default off) and is scored on whether that effect appeared; an option whose effect never appears is flagged. The rule AF-11 uses for memories, applied to training settings. Measurement and reporting; no behaviour change | The audits found switches that did nothing: E07's detector can never fire ([ASS-025](../assurance/ass-025-rssm-experiment-protocol.md) Result 1), consolidation mostly inert (ASS-034 Result 6) | A planted inert switch must be flagged and a planted working one must not (GOV-033 P-TM-2) | Small | None |

Status: **PROPOSED; designed in GOV-033, NOT built, nothing run. Deferred: named by the owner on 2026-11-27 for the list of work that starts only once the reward issue ([ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md) sections 3.4 and 3.5) is read and the owner names it.** Order when started: IMP-52 and IMP-53 (instruments), then IMP-50, then IMP-51. World-model gains here will not show in behaviour until the latent-reading policy defect (ASS-037 section 3.3) is resolved, so they are judged by world-model measures.

### Whole rewrites considered

| Option | Verdict | Reason |
|---|---|---|
| Keep PPO, tune only | **Not enough alone** | Budget and PF-13 are structural; tuning still earns its place as cheap measurement |
| PPO plus IMP-30, then IMP-31 | **Recommended direction** | Incremental, default-off, compared at every step; the RSSM and the universal brain stay; one new update path, not a new system |
| DreamerV3 actor only | Later | Same family, but it stakes everything on a prior with known weaknesses |
| PQN | Not now | Designed around massive parallel sampling; 8 streams at 4 Hz is the opposite regime. Its LayerNorm lesson is taken (IMP-16) |
| MuZero-style search when acting | No | Acting budget, GOV-011 D-30 and ADR-009; Gumbel search stays in the learning phase under WP-43 |
| TD-MPC2 swap | No | Declined by the owner on 2026-10-29 |
| Sample Factory scale | No | Built for over 100,000 frames a second; the opposite of small, and real-time Doom cannot be sped up here |
| Demonstrations or pretraining | No | Against GOV-008 |

## 8. Recommended order

```
1  Tier 0: IMP-06 first, then IMP-01, 02, 03, 04, 07, 08, then IMP-05
2  IMP-10 policy input                        most likely large effect, smallest cost
3  IMP-11, IMP-12, IMP-16, then IMP-13        update noise and cadence
4  IMP-19 and WP-39 reward                    after IMP-08 says what is climbable
5  IMP-14, IMP-15                             critic, only if IMP-02 says it matters
6  WP-38 action persistence                   as already planned
7  IMP-30 replay all-action update
8  WP-41 drive head, then IMP-31 imagined values, with WP-35 dyn_scale
9  IMP-32 and IMP-33 if IMP-31 earns them; then WP-60 and the real test (AB-15)
```

**Why this order changed.** This section's own rule said that if the paid arm did not clearly beat the floor at the end of `diag`, the learner comes first and motivation waits. It did not clearly beat it, so reward moved from step 3 to step 4, behind update noise. The gain on MAP01 is why this is not a stronger move, such as going straight to Tier 2. The earlier wording, "the main gap in the normal agent", is withdrawn.

**What would change this order.**

- **IMP-08 finds no climbable mix:** step 4 goes ahead of steps 2 and 3, since no learner can raise a flat reward.
- **IMP-05 shows no rise over 4 h, with IMP-10 and step 3 in place:** Tier 2 comes next, skipping steps 4 to 6.
- **IMP-04 shows the input is fine:** drop IMP-10, and start at step 3.
- **IMP-02 shows a useful critic:** the critic-noise line weakens, and step 5 and part of WP-37 can close.
- **WP-37's `lagged` arm:** already reads as a near no-op (RES-014). Recommend removing it when WP-37 is staged.

**Queue note.** Nothing here changes the running queue. The remaining RSSM screens and `battery_screens` read the world model only and stay useful.

*Status (2026-11-02, appended; supersedes the queue note above).* The owner named these items: "write up the docs for these and queue more tests to main". IMP-01, 02, 03, 04, 05, 06, 07, 08, 10 and the new IMP-09 are built and queued as `pol_20261102_*`, ahead of the last two RSSM screens ([GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 16). IMP-06 has been read (below). Results go to [ASS-027](../assurance/ass-027-learning-ladder-protocol.md). Nothing later on this list is named.

*Status (2026-11-02, later, appended).* The owner named IMP-39 to IMP-43 (section 3.9). Built and queued as `pol_20261102_nov_tests`, `nov_dryrun`, `nov_dryrun_check` and `novelty`, after `null` and before `input` ([GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 17). The rest of this list is unchanged.

## 9. Predictions, for when items are named

Written before any run, to be copied to ASS-027 when an item is staged.

- **P-IMP-07.** Kills on MAP32 fall by at least half with firing masked. Low confidence: the count's size for a random policy is the reason to ask. *(2026-11-02: a local probe points the other way, and this prediction is expected to fail on `main`; left as written.)*
- **P-IMP-09a.** At equal policy age, warmed paid beats fresh paid on damage by more than the seed range. Moderate-to-low confidence.
- **P-IMP-09b.** Warmed normal income does not climb above fresh normal, because 85 % of it reads frame difference. Moderate confidence. If wrong, curiosity depends on understanding more than this review reads.
- **P-IMP-05.** After 4 h, `P(fire | enemy at aim)` exceeds `P(fire | no enemy)` by at least 5 points in all three paid seeds and in no floor seed. Low-to-moderate confidence. *(2026-11-02, appended: the frozen snapshot's aim bin reads the screen's left edge, a defect of mine found by the dry run (ASS-013 section 18), so this cannot be scored as written on the queued runs. They will be read on `P(fire | enemy in view)` instead, reported as a substitute, not as this prediction.)* *(Later the same day, appended: the owner had the graded stages restaged on a corrected tree, so this is scored as written after all; ASS-013 section 18.)*
- **P-IMP-01.** Repaired `sh_state_r` stays within about 0.1 of its null in the normal arm and exceeds it in the paid arm. Moderate.
- **P-IMP-02.** `critic_mc_r` within streams is below 0.3 in the first hour. Moderate.
- **P-IMP-08.** At least one fixed mix out-earns uniform by more than the seed range, because view-change pay should favour turning. Moderate; if wrong, the flat income is the reward's doing.
- **P-IMP-03.** Under shuffled advantages, entropy falls and I(S;A) rises at least half as much as in the real arms. Moderate confidence.
- **P-IMP-04.** Enemy-in-view balanced accuracy is lower on the acting latent than on the posterior by at least 0.03; z entropy at act time is above 25 nats. Fairly confident on the entropy, less on the probe.
- **P-IMP-10.** `lookahead_h` or `lookahead_probs` raises repaired state-specific agreement and paid score against `lookahead_sample`. Moderate; the largest open bet in Tier 1.
- **P-IMP-11.** KL per update falls in the baseline when pay is flat, without slowing the paid arm.
- **P-IMP-30.** At equal decisions the all-action update beats PPO on the paid bench within 2 hours. Moderate-to-low confidence: stale labels and bias are real.
- **P-IMP-31.** It beats IMP-30 only where M-05 is well above its shuffled control. If M-05 stays near chance, it will not.

Added 2026-11-02 for IMP-39 to IMP-42, before any of their runs:

- **P-IMP-39.** Persistent memory lowers novelty income in every seed against `nov_life` (fairly confident: the start area stops paying). Places per stream at 60 minutes higher than `nov_life` in all three seeds: low confidence, because no run so far has shown the normal agent's policy following its pay within an hour (section 3.6).
- **P-IMP-40.** `nov_lifelong_only` does not separate from `nov_life` on places at 60 minutes, and `nov_lifelong` does not separate from `nov_persist`. Low-to-moderate confidence: within one hour the slow measure has little time to differ.
- **P-IMP-41.** `nov_bored` escapes a larger share of stuck spells than `nov_bored_shift` in all three seeds, with deaths per hour inside the control's seed range. Moderate-to-low confidence; this is the drive with the clearest mechanism.
- **P-IMP-42.** `nov_surprise` dies more per hour than `nov_surprise_shift` in at least two seeds and does not reach more places. Low-to-moderate confidence; if it is wrong, spikes mark useful places more than danger.

Added 2026-11-04 for IMP-44 to IMP-46, before any of their runs:

- **P-IMP-44a.** The agent can predict its own life. In `lv_base`, the last line's r is above 0.3 and AUC above 0.7 on finished lives in all three seeds. Moderate confidence: MAP01 kills often, so labels are plenty. The open part is whether the latent carries danger at all.
- **P-IMP-44b.** `lv_pain` dies less per hour than `lv_base` in all three seeds, and less than `lv_pain_shift` in at least two. Low-to-moderate confidence.
- **P-IMP-44c.** `lv_pain` reaches no fewer places at 60 minutes than `lv_base` (not all three seeds below all three). Low confidence: hiding is the known risk of a survival drive (RES-013 section 12).
- **P-IMP-45.** `lv_fear` does not separate from `lv_pain` on deaths. Low-to-moderate confidence: the one-step prior is weak (about 21 nats of prior-posterior divergence, CLAUDE.md), so imagined futures may add little that the head does not already see.
- **P-IMP-46.** No life in any arm comes within USE range of the exit switch facing it, and the best walk distance stays above 10 cells in every run. Moderate confidence: lives end 6 to 7 cells from where they began, against a 38-cell walk.

## 10. Limits

Section 3.8 is this author's reading; Burda et al. was recalled, not re-read for this note. Code readings are from the working tree on 2026-11-02; the train-mode reading in PF-01 was not confirmed on a live process. Run data come from one snapshot and three seeds an arm, source and target maps differ, target counts mix learning and difficulty, and one map dominates each pooled count. The patterns in section 3.1 were looked for after seeing the data. Kills and items are activity, not proof of skill; the program's measure stays adaptability at the owner's checkpoints. Papers were read at search-result or abstract level, in other settings, and say nothing about SkyBot until tested here. Costs are unverified estimates. Line numbers will age; function names are the durable reference.

## 11. Sources

- Schwarzer et al., [Bigger, Better, Faster](https://arxiv.org/abs/2305.19452), ICML 2023: replay ratio, resets, Atari 100k.
- Hessel et al., [Muesli](https://arxiv.org/abs/2104.06159), ICML 2021: clipped MPO target, model-based action values, no deep search.
- Asadi et al., [Mean Actor Critic](https://arxiv.org/abs/1709.00503): gradient over all action values.
- Hafner et al., [DreamerV3](https://arxiv.org/abs/2301.04104): imagined actor-critic, percentile return scale, two-hot critic, EMA regulariser.
- Sullivan et al., [Reward Scale Robustness for PPO via DreamerV3 Tricks](https://slideslive.com/39010856/reward-scale-robustness-for-proximal-policy-optimization-via-dreamerv3-tricks), NeurIPS 2023.
- Hilton et al., [Batch size-invariance for policy optimization](https://arxiv.org/abs/2110.00641), NeurIPS 2022: critical batch size at signal-to-noise about 1.
- Aitchison and Sweetser, [DNA](https://arxiv.org/abs/2206.10027), NeurIPS 2022: policy and value noise differ by an order of magnitude.
- Cobbe et al., [Phasic Policy Gradient](https://proceedings.mlr.press/v139/cobbe21a), ICML 2021.
- Gallici et al., [Simplifying Deep Temporal Difference Learning (PQN)](https://arxiv.org/abs/2407.04811).
- Farebrother et al., [Stop Regressing](https://proceedings.mlr.press/v235/farebrother24a.html), ICML 2024: classification critics.
- Burda et al., [Random Network Distillation](https://arxiv.org/abs/1810.12894): two value heads, non-episodic intrinsic returns; Badia et al., [Never Give Up](https://arxiv.org/abs/2002.06038).
- Burda et al., [Large-Scale Study of Curiosity-Driven Learning](https://arxiv.org/abs/1808.04355), ICLR 2019: curiosity alone, on learned and random features.
- Nikishin et al., [The Primacy Bias](https://arxiv.org/abs/2205.07802); Klein et al., [Plasticity Loss survey](https://arxiv.org/abs/2411.04832).
- Barreto et al., [Successor Features](https://arxiv.org/abs/1606.05312); Arjona-Medina et al., [RUDDER](https://arxiv.org/abs/1806.07857); [temporal credit assignment survey](https://arxiv.org/abs/2312.01072).
- Petrenko et al., [Sample Factory](https://arxiv.org/abs/2006.11751): the frame scale of model-free Doom.
- Dabney, Ostrovski and Barreto, "Temporally-extended epsilon-greedy exploration", ICLR 2021: held random actions; and Pislar et al., "When should agents explore?", ICLR 2022: switching into an explore mode on triggers. Both recalled for section 3.9, not re-read.
- Self-Improvement Memory Enables Continual Recursive Self-Improvement, [arXiv 2611.18856](https://arxiv.org/html/2611.18856v1), Google Cloud AI with two DeepMind co-authors, 13 Nov 2026: the optimiser's memory of changes, outcomes and provenance (Tier 3, IMP-50 to IMP-53).
- Graves et al., [Automated Curriculum Learning for Neural Networks](https://arxiv.org/abs/1704.03003), ICML 2017; Jiang, Grefenstette and Rocktäschel, [Prioritized Level Replay](https://arxiv.org/abs/2010.03934), ICML 2021: learning progress as a data-selection signal (IMP-50). Recalled, not re-read.

## 12. Related records

[ASS-027](../assurance/ass-027-learning-ladder-protocol.md), [GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [RES-012](res-012-combined-learning-hypotheses-catalogue.md), [RES-013](res-013-learning-loop-component-designs.md), [RES-014](res-014-energy-probes-and-critic-noise.md), [ASS-003](../assurance/ass-003-policy-learning.md), [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md), [GOV-008](../governance/gov-008-human-like-learning-motivation.md), [ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md), [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md), [GOV-033](../governance/gov-033-training-memory-plan.md).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md): Adaptability evaluation protocol (the program's main metric)
- [ASS-033](../assurance/ass-033-audit-of-recent-work-2026-11-09.md): Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals
- [ASS-038](../assurance/ass-038-reward-repair-quick-ab-protocol.md): Reward repair: quick A/B protocol
- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ADR-014](../decisions/adr-014-two-learning-systems.md): Two learning systems: a fast learner that acts directly, in front of the slow one
- [GOV-029](../governance/gov-029-implementation-plan-from-ass-033.md): Implementation plan from the ASS-033 audit
- [RES-005](res-005-skill-discovery.md): Skill discovery from the agent's own experience — plan (2026-10-18)
- [RES-016](res-016-forgetting-and-lifelong-memory.md): Forgetting, the FrozenLake leg, G-1 and the lifelong memory: investigation
- [RES-018](res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
- [RES-019](res-019-ppo-code-audit-2026-12.md): SkyBot's PPO: code audit, defects and the tests that would confirm the fixes
<!-- backlinks:end -->
