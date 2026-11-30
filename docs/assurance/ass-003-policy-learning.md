# Why the policy stayed random, the fixes, and how learning is verified (2026-10-18)

> **Document control:** [ASS-003](../README.md#assurance-and-evidence) · Assurance / evaluation protocol · **State:** Protocol; in progress · **Custodian:** Repository maintainer · Revision history: Git.

Status: **fixes being built; this protocol is PRE-REGISTERED before any run of
the fixed code.** Results are appended below the protocol, never edited into
it.

## The finding

In every Doom run (Stage C, the mock deploy, the scale test), policy entropy
stayed at 2.68–2.73 nats. The log printed that as "70 % of max", but it
divided by ln 48. Doom has 16 valid actions (ln 16 = 2.77), so the policy was
**97–98 % uniform** after 40 minutes. It never left MAP01 and never exited.

Causes, verified in code (details in CLAUDE.md §10):

1. **Real-time action lag.**
   - `vizdoom_env._step_realtime` (and `player/adapter.step`) set the held
     buttons to a_t and return the newest frame at once.
   - The game clock played that whole interval with a_{t-1}.
   - So every transition was labelled one decision late. This affected:
     - the world model, inverse dynamics and empowerment;
     - curiosity's action gate (measured attribution 0.0076);
     - PPO.
2. **The dominant reward (episodic novelty, 72–89 %) barely depends on the
   action.** The learning-progress term was ≈0, because its gate depends
   on (1).
3. **The intrinsic weight annealed toward an extrinsic reward Doom never
   pays.** It reaches 0 in about 8 hours, and resets at every launch.
4. **PPO barely moved.**
   - A per-32-row KL stop froze the actor at ~0.02 nats per segment.
   - The bootstrap value was computed without proprio.
   - The critic and action head were reset on every relaunch.
5. **Dream distillation pulled toward a near-uniform teacher.** Adam cancels
   its small weight, and it ignored the action mask.
6. **Smaller issues.**
   - Masked logits counted toward the logit cap.
   - The 7 scout streams were paid by a different reward function from
     stream 0.
   - The farm damp read the engine's position.

**The fixes correct how credit is assigned and how the optimizer behaves.
They add no reward term and do not steer behaviour.** The game's kills,
items, deaths and exits stay evaluation-only.

## Pre-registered protocol

**Arms.** Two runs on `main`, run one after the other (RAM allows only one at
a time):

| Arm | Code | Switches |
|---|---|---|
| **ON** | fixed | every new switch on |
| **OFF** | same build | every new switch off = the old behaviour |

**Shared conditions.**
- The same starting brain: a copy of `main`'s brain. Its live-size world
  model is refused at resume, so both arms start a fresh tiny world model
  and a fresh policy.
- Same restored replay, tiny × 8 Doom streams, mock root on `main`, training
  paused.
- **Length:** 120 minutes each. If an arm is inconclusive, ON may be
  extended; OFF is never re-run selectively.
- **Snapshots:** the per-segment telemetry (`learning.jsonl`, run log) is the
  data.

**Mechanism criteria** (ON arm, absolute; these test the fixes themselves):

| # | Measure | Pass |
|---|---|---|
| M1 | lag probe (`tools/replay_lag_probe.py`) on replay written by the arm | best shift = 0 (OFF: expected −1) |
| M2 | action attribution, mean of the last 60 min | ≥ 0.05 (was 0.0076) |
| M3 | inverse-dynamics accuracy (lag probe at shift 0) | ≥ 2 × chance (chance = 1/16) |
| M4 | critic explained variance, mean of the last 60 min | > 0.2 |
| M5 | intrinsic mixer weight | constant over the run |

**Learning criteria** (does the policy learn anything, without reference to
its reward?):

| # | Measure | Pass |
|---|---|---|
| L1 | I(S;A) on the fixed probe states (nats; how much the action depends on the state) | rises: mean of the last 6 updates > mean of updates 2–7, with a bootstrap 95 % CI excluding 0; AND that rise in ON > the rise in OFF |
| L2 | conditional policy entropy / ln(valid actions), end of run | < 0.90 (was 0.97–0.98) |
| L3 | KL(π_first ‖ π_now) on the probe | grows over the run (the policy keeps changing, not frozen) |

**Behaviour, judged on the game's own counters (evaluation only, never fed
back):**
- per stream-hour: kills, items, deaths, distance travelled (oracle
  dead-reckoning line), maps reached, exits;
- for each, compare the last third against the first third within each arm.

| # | Measure | Pass |
|---|---|---|
| B1 | direction | ON's within-arm change is better than OFF's for at least 3 of the 4 rates (kills ↑, items ↑, deaths ↓, distance ↑) |
| B2 | magnitude | reported with per-segment bootstrap CIs; not gated (two hours is short) |

**Decision rules.**
- **M1–M5 all pass and L1–L3 pass:** learning is progressing. The fixes are
  confirmed; B1 is reported.
- **Mechanism passes but learning fails:** the credit is now right, but the
  objective does not reward anything action-dependent enough. Report, then
  examine the reward (episodic weight and sharpness are the owner's call)
  before claiming anything.
- **Mechanism fails:** a fix is not working. Bisect it with its switch, fix
  it, and re-run ON only.
- Persistence is checked inside the ON arm:
  - one relaunch at about 60 min: the policy is restored, I(S;A) and entropy
    are continuous, no boost;
  - one forced tiny→small grow in a separate short run: policy logits are
    identical across the grow, and the policy is not reset.

## Amendment 1 (2026-10-18, before any run of the fixed code; no results existed)

Reason: [RES-001](../research/res-001-central-behavioral-problem-and-plan.md)
asks that the real-time credit fix be judged on its own, with one change at a
time, and that behavioural claims rest on more than one seed. The original
two-arm design (ON vs OFF) could not separate the credit fix from the other
fixes. Changes:

- **Three arms instead of two:**

  | Arm | Switches |
  |---|---|
  | **OFF** | every new switch off |
  | **CREDIT** | only `realtime_credit` on; measurement-only telemetry on in every arm |
  | **ALL** | every switch on |

  "ON" in the criteria above means ALL. M1–M3 and L1–L3 are also reported
  for CREDIT versus OFF; that is the primary test of the timing fix.
- **Seeds:** B1 (behaviour) is gated only after a second seed of OFF and ALL
  (`--seed 1`). The first seed's behaviour is reported, not gated.
- **Two added measurement items:**
  - the distribution of decision durations (tics per interval) in each arm,
    because RES-001 asks whether variable durations are discounted
    consistently;
  - the actor gradient norm over the updates actually applied, plus the
    KL-freeze trip point (RES-001: the final-epoch value can hide an early
    freeze).
- **Evaluator logging:** `game.log_every: 512` in every arm's Doom config.
  This is evaluation-only, so it gives a counter line per stream per
  segment.

Nothing else changed: same criteria, thresholds, durations and decision rules.

## Amendment 2 (2026-10-19, still no results)

- **Fresh brain in both arms.** The protocol said "a copy of `main`'s
  brain". Its replay was written with the lagged labels, and restoring it
  would hand the fixed arm the very data under test. Both arms now start
  from nothing (tiny x 8, empty replay, fresh policy).
- **The runner is `tools/policy_learning_arms.sh`, the analysis is
  `tools/learning_report.py`.** The ON arm stops and relaunches once, at 60
  minutes, to test policy persistence.
- **Status: not run.** `main` was offline when this was written (no route
  for ~11 h).

## Results (2026-10-20, appended; the protocol above is unchanged)

Runs on `main`, tiny x 8 Doom, 120 minutes each, fresh brain per arm. Five
runs: OFF and ON at seed 0, ON re-run at seed 0 after fixing a bug in ON
(below), OFF and ON at seed 1. The ON seed-0 re-run and ON seed 1 stopped and
relaunched once at 60 minutes. Method: `tools/policy_learning_arms.sh`,
`tools/learning_report.py`; values are the mean of the first third and the
last third of each run's segments.

**Bug found by the first ON run.** The scouts' imagination policy lacked the
knowledge input, so the imagination-curiosity term raised on every call
(9,515 swallowed tracebacks, bonus silently 0). Fixed
(`_imagination_policy_fn`, `_imagination_curiosity_smoke` E, red without the
fix). The first ON run therefore ran without that term; the later runs have 0
tracebacks. Its mechanism and learning numbers matched the re-run.

| # | Criterion | Seed 0 (ON re-run) | Seed 1 (ON) | OFF (seeds 0 / 1) | Result |
|---|---|---|---|---|---|
| M1 | lag probe best shift | 0 on 8/8 streams | 0 on 8/8 streams | -1 on 8/8 / -1 on 8/8 | **Pass** |
| M2 | action attribution, last third | 0.154 (0.05 -> 0.15) | 0.200 | ~0.02 / 0.025 | **Pass** |
| M3 | inverse accuracy at shift 0 (probe) | 0.19-0.24 vs 0.12 chance | same range | peak at -1 | **Pass** (probe-based; the world model's own inverse accuracy was not logged) |
| M4 | critic explained variance | 0.95-0.98 | 0.98 | 0.88 / 0.93 | **Pass**, but OFF also exceeds 0.2, so it does not discriminate |
| M5 | intrinsic weight constant | 0.70 | 0.70 | fell 0.66 -> 0.53 / 0.67 -> 0.53 | **Pass** |
| L1 | I(S;A) rises, ON rise > OFF rise | 0.05 -> 0.23 (first hour) | 0.13 -> 0.32 | 0.06 -> 0.14 / 0.05 -> 0.19 | **Pass** (bootstrap CIs exclude 0; ON higher at the end in both seeds) |
| L2 | conditional entropy / ln(valid) < 0.90 at end | 0.876 | 0.866 | 0.939 / 0.918 | **Pass** (OFF fails in both) |
| L3 | KL from first policy grows | 0.08 -> 0.41 | 0.17 -> 0.38 | 0.19 -> 0.33 / 0.12 -> 0.39 | Grows in both arms; it does not separate them |
| B1 | behaviour direction (kills, items, deaths; distance not measured) | mixed | ON better on all 3 | worse on kills and items in both seeds | **Not met** |

**Persistence.** After the 60-minute relaunch the whole policy was restored
(reward fingerprint unchanged), and state dependence and entropy continued
without a reset. The forced tiny -> small grow check was not repeated here.

**Behaviour, stated plainly.** Neither arm reached an exit or left MAP01. In
seed 1 ON was better than OFF on kills (up 0.16 vs down 0.58 per
stream-hour), items (flat vs down 1.5) and deaths (down 32 vs down 14). In
seed 0 the re-run did not beat OFF: kills and items fell and deaths did not
improve over its first hour. Counters restart at a relaunch, so the second
half of an ON run is not comparable. The behaviour criterion therefore fails
the "consistent across seeds" bar and is **not** claimed. Distance travelled
was not extracted.

**Decision-rule outcome.** Mechanism criteria pass and the learning criteria
L1 and L2 pass in both seeds: the credit is now correct and the policy
depends on state more, with lower entropy, than before. This is the
"mechanism passes, behaviour not yet" branch: do not claim improved play. The
open question, per [RES-001](../research/res-001-central-behavioral-problem-and-plan.md),
is whether the objective rewards anything action-dependent enough, with
episodic novelty at 80-90 % of income unchanged.

*Note (2026-10-28, appended; nothing above is changed).* The analysis tool this record calls `tools/learning_report.py` is now `tools/segment_report.py`: the name belonged to the offline telemetry report of [OPS-004](../operations/ops-004-monitoring.md), which the per-segment tool had silently replaced on 2026-10-20 ([GOV-015](../governance/gov-015-corrective-plan-categorical-findings.md) section 9.12). Its logic is unchanged.

## Result, 2026-10-31: why action entropy stays high (kept logs and offline diagnostics; owner's question)

**Evidence class.** Read-only analysis of kept logs, plus offline diagnostics on a Mac copy of real frames and a real encoder. **Not evidence for a decision and not a behavioural claim:** the offline part is one dataset of sticky-random actions (80 % repeats), a small replica of the policy network, and 3 to 5 splits. Scripts and output: [experiments/entropy_20261031](../../experiments/entropy_20261031/RESULTS.md).

**Correction.** The "97 % of uniform" in ASS-026 RX-26 is the *action histogram* H(A), which stays high even for a policy that depends on the state. The policy's own entropy H(A|S) is the measure that matters: median 91.3 % during the target phase across 119 runs, 90.3 % at its end. It is not frozen: over the ten `rw5` runs it falls steadily from 99.3 % to 89.9 %, while I(S;A) rises from 0.025 to about 0.22 nats.

**What was measured.**

| Question | Measurement | Reading |
|---|---|---|
| How much learning is there? | 11 updates in the source phase and 6 in the target: 17 an hour, about 139,000 rows | Few updates. A rate limit, not a defect |
| Does movement accumulate? | At the end of the source phase, KL from the first policy is 0.304. The updates spent 0.483 in total. Moving in a straight line would give about 5.3 (rough: KL behaves like squared distance, and the probe is a fixed sample) | Below even a random walk: most movement does not build up |
| Which way does the policy move? | After 11 updates no action's share moved more than 0.7 points from 6.25 %. Walk+turn did not rise | What is learned is state-specific, not a habit |
| Does it earn more? | Episodic pay per step 0.0186 at the start, 0.0183 at the end | No, across the whole run |
| Does the reward depend on the action? | Yes. Next-frame pay: action explains 25.3 % of variance (shuffled 0.09 %). Only rows where the action just changed: 9.0 % (shuffled 0.5 %). GAE horizon: 7.1 %. Turning and walk+turn pay most; no-op and use least | **The reward holds a real action signal, so "the reward ignores the action" is false** |
| Is the entropy bonus holding it up? | Advantage gaps between actions are about 0.3 to 0.5 clean, perhaps 0.1 at live scale, against a coefficient of 0.03 | No |
| Does dying pay? | The first 10 views of a life pay exactly 0, and pay is flat with age (0.24 to 0.20) | No. Hypothesis rejected |
| Is lower entropy better? | Across 119 target phases, higher entropy goes with slightly MORE items (rho +0.20) and cells (+0.20). I(S;A) has no link to kills, items or deaths | Entropy is a symptom, not a target |

**Main hypothesis: advantage noise from the critic.** Two independent rollouts, one PPO update each from the same start, compared on unseen views:

| Advantage | Critic EV | Gap of a planted-reward action | Its logit change | Rollouts agree on average preference |
|---|---|---|---|---|
| No critic (return minus its mean) | 0 | +1.42 | +0.37 | **r = +0.50** |
| Critic fit on other episodes | -0.29 | +0.37 | +0.18 | r = +0.13 |
| Critic fit on the same episodes | +0.99 | -0.14 | -0.06 | r = +0.03 |

With the real pay and no planted reward, the same three rows give gaps +0.58, +0.17 and -0.08 and agreement +0.50, -0.12 and -0.08. So PPO recovers the signal when the advantage is clean, and loses most of it with a critic. Live, the raw advantage SD (0.17) is 2.5 times the SD of the novelty pay over the same horizon (0.068), which fits. **The live EV of 0.93 is not reassurance:** it is read during training on the rows the critic is fitting. The third row's total loss is partly an artefact: with sticky actions the latent reveals the current action. **This is a hypothesis. It has not been tested on `main`.**

**What the reward would teach if learning worked.** It pays for the view changing, so its best response is to keep turning, not to play. Fixing the noise alone would lower entropy without producing play.

**Method errors, recorded.** The first novelty and replica runs scored `act[i]` against the pay of frame i, which that action cannot have caused (the ASS-006 lag again). The reported numbers use frame i+1. The first planted-reward check then failed, which is what exposed the role of the critic. Offline runs of repeated updates were discarded: same misalignment and overlapping data.

*Note (2026-11-01, appended; nothing above is changed).* The critic-noise hypothesis of the Result of 2026-10-31 is carried by [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) WP-37 and measured online by split-half preference agreement ([ASS-027](ass-027-learning-ladder-protocol.md) M-07). "It does not earn more" may be partly structural: the episodic scale `d_m` follows the neighbour distance within about 22 s ([ASS-028](ass-028-learning-review-findings-and-queue-record.md), FIX-07 of [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md)).

*Correction (2026-11-01, appended; nothing above is changed).* Live advantages are computed once from values stored at act time, before any fitting on those rows (`policy/actor_critic.py:1202`, `:1679`). So the "critic fit on the same episodes" row above does not describe the live system, and "critic fit on other episodes" is the closer one. The reported EV is worse than in-sample: its target contains the old prediction, and in a local simulation a critic at -0.285 on fresh returns reported +0.933. Local probes, not evidence: [RES-014](../research/res-014-energy-probes-and-critic-noise.md) section 4.

*Note (2026-11-02, appended; nothing above is changed).* First online control, partial, two paid seeds and one floor seed: target-phase kills 404 and 516 when paid, 286 and 298 for the normal agent, 247 for random; entropy and I(S;A) moved at the same pace in the paid and normal arms, so **neither reads as learning**. This supports "the reward teaches turning" as the first gap, and does not clear the learner. Findings and proposals: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md).

*Correction (2026-11-02, appended).* The figures in the note above were partial and overread. Final, three seeds an arm: the paid arm's target kills are 404, 516, 243 against 247, 408, 323 for random, so the target phase shows no reliable gain, and the action-mix shift toward turning is confirmed. The normal agent's income equals a random policy's, so "first gap" is not established; either the reward has nothing to climb or the learner cannot climb it. [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) sections 3.1 and 3.6.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-005](ass-005-testing-plan.md): Testing plan — proving the new machinery works, and keeps working
- [ASS-006](ass-006-realtime-action-lag-incident.md): Real-time action-lag incident (2026-10-18)
- [ASS-007](ass-007-adaptability-evaluation-protocol.md): Adaptability evaluation protocol (the program's main metric)
- [ASS-010](ass-010-current-system-limitations.md): Current system limitations (baseline for the human-like learning program)
- [ASS-015](ass-015-ab00-interim-analysis.md): AB-00 Doom A/A: interim analysis (16 of 20 runs)
- [ASS-026](ass-026-rssm-experiment-implementation-findings.md): RSSM experiment implementation: findings and outstanding host evidence
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [GOV-005](../governance/gov-005-claims-evidence-register.md): Claims and evidence register
- [GOV-008](../governance/gov-008-human-like-learning-motivation.md): Human-like learning program: motivation, scope and change record
- [GOV-009](../governance/gov-009-implementation-plan.md): Implementation plan: human-like learning program
- [RES-006](../research/res-006-human-like-learning-gap-analysis.md): Human-like learning gap analysis: SkyBot against the AI-counterpart learning map
- [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md): The world model's math: a critique, and options that reflect human-like learning
- [RES-013](../research/res-013-learning-loop-component-designs.md): Designs for the learning-loop components: equations, new parts and failure modes
<!-- backlinks:end -->
