# What can change SkyBot's policy or rewards: the list before the permanent brain is born

> **Document control:** [ASS-047](../README.md#assurance-and-evidence) · Assurance / audit · **State:** Read 2026-12-21, corrected by a cold audit 2026-12-22; B-1 and B-6 being built, default off · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:** the owner, 2026-12-21: "yes start on the list ... Follow your recommended". Serves the birth of the
continuing brain in SkyBot's body ([GOV-037](../governance/gov-037-world-model-rebuild-plan.md) 5.4 to 5.6).

**Scope:** the composed default config under `world_model.kind: wm2` (a gym game) and the live stepping body
`_collect_segment`. **This document changes nothing.** Each verdict in section 5 is a proposal for the owner.

## 1. Summary

1. **SkyBot's own drive does not yet point at anything.** Episodic novelty is about three quarters of what it pays, and it pays
   random play as much as good play (AU-01, [ASS-037](ass-037-default-path-audit-and-reference-test.md) 2.1).
2. **The approved drive, learning progress, is almost silent:** 1,343 payments in 1,410,624 scored visits (0.10 %).
3. **The imagination bonus pays for being undecided,** and the existing fix for it cannot work under WM2 (section 3.2).
4. **Saved skill copies can act instead of the policy.** In one WM2 tour they made 30 % of all decisions and 70 % of the
   last leg's, so "relearns the maze" may partly be a copy replaying (section 3.3).
5. **Changing any reward setting or the number of actions discards the policy's action head and critic.** This conflicts
   with "one brain, never reset" (section 3.4).
6. **No WM2 learning run has used SkyBot's own drive.** Every one was paid the game score with the drive's weight at 0;
   only the 768-decision probe E-2b ran the default. The body has no game score, so there the drive is all there is.

## 2. The list

"Share" is the share of POSITIVE pay (before farm damp takes its part) in the three D0 watching runs (`d0_watch_s1` to `s3`, RSSM, default reward, 32,768
decisions each): the only surviving complete runs paid by the drive alone. **Watching is not acting:** the shares will
differ in the body. "Cannot fire" means its input (a menu, a mined block, a camera pitch) does not exist in the body.

### 2.1 What pays (reaches the reward)

| Term (setting) | Default | Share | Evidence |
|---|---|---|---|
| Game score (`extrinsic_reward_weight`) | 0.3 | 0 (no score) | Works: every learning result rests on it, at weight 1.0 |
| Episodic novelty (`curiosity.episodic_weight`) | 0.07 | 72-78 % | Pays random play at its ceiling (AU-01) |
| Learning progress on forward error + WM2 surprise (`curiosity.mode`) | on | under 1 % | Section 3.1 |
| Imagination bonus (`imagination_curiosity`) | on | 22-28 %, with view novelty | Section 3.2 |
| View novelty (`novelty_weight`) | 0.08 | in the row above on stream 0 | A second novelty count; about 20 % of the drive in one `basic` run |
| Empowerment (`infra.empowerment_weight`) | 0.05 | 0.3 % | Never shown to help |
| Persistence, gaze level, GUI costs, effort, approach, anticipation, possession | on | 0 | Cannot fire; several read engine state, which section 2 of CLAUDE.md forbids for rewards |
| Symbol novelty and centring, reach, the vision magnet | on / off | 0 | The symbolizer and the vision model are off |
| WM2's imagined reward (inside the imagination bonus, weight 0.1, decaying) | on | not separated | WM2's own reward guess reaches the pay |
| Goal completion ("Consolidate competence", reward 6 to 24 in the log) | on | 0 | A log number: it is not in the reward |

### 2.2 What scales pay

| Mechanism | What it does | Evidence |
|---|---|---|
| Farm damp (`infra.farm_key: view`) | cuts the drive when the same view is revisited | removed 12-17 % of positive pay; its mean factor fell to 0.41 in a stretch of the WM2 tour. An infant repeating an action revisits views, so this may punish practice |
| Boring-view and habituation damps | cut pay for sky-like views and mastered blocks | read 1.0 in the watching runs |
| Mixer (`adaptive_gating`, `return_ratio_cap`) | shifts weight from drive to score | holds at 0.7 until the FIRST score ever seen, then can fall to 0 (`min_intrinsic` 0) |
| Base scale (`icm_base_scale`) | halves learning progress | 0.5 |
| Episodic memory reset | novelty is counted afresh in each life | dying renews the pay |
| Stuck boost | doubles view novelty for 2,048 steps, extendable to 16,384 | reverses itself; touches only view novelty |

### 2.3 What changes the policy's weights

| Path | State under WM2 |
|---|---|
| PPO | on: the one path with evidence |
| Dream actor copied into the policy | measured, never applied since 2026-12-21 (ASS-013 51.3) |
| Dream actor's own training | on, but nothing uses it: compute only |
| Skill practice, awake | on; 0 updates in all 21 WM2 `basic` logs |
| Skill practice, in dreams | shut: its trust value starts at 0 and only the RSSM trust gate moves it. **A future WM2 trust gate that writes `_wm_trust_ema` would open it silently** |
| Features-only resume | replaces the action head and critic with fresh ones (section 3.4) |
| Any restart | drops the curiosity model and its histories, the dream actor and WM2's reward head, unless `loop.portable_brain` is on |
| Consolidation, curriculum, competence, adaptive optimiser, meta-adaptation, relations, planning, peers, attention memory, risk, affect | off |

### 2.4 What chooses actions or feeds the policy

| Path | State |
|---|---|
| Saved skills (`skills_as_options`, 24 slots, up to 16 steps each) | on in games; switched off by the code when actions are continuous |
| Goal vector (`symbolic.enabled`) | on, stream 0 only: the second stream is given none, so one policy sees two kinds of input |
| WM2 latent (detached), LSTM, own CNN | on; `hybrid` and the LSTM each passed their tests |

## 3. Findings

### 3.1 Learning progress is almost silent

- Over every surviving non-dry run (76), 0.10 % of scored visits paid. The WM2 tour paid 276 of 20,320 (1.4 %).
- "Paid" counts gate passes, also where the drive's weight was 0. The memory-maze runs hold 71 % of the visits and pay
  almost nothing; without them the rate is 0.29 %.
- The gate's worst noise case pays 1.3 % (4 visits) to 2.5 %, fast learning 0 %, slow learning up to 9.1 %
  ([GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) 7.10 to 7.12). One group reached 3.2 %, no other passed
  2.7 %. **So there is no evidence that it pays more than noise would;** whether its payments fall where learning happens
  was never tested.
- Gate L3 (`reward_fixes.lp_gate_l3`) sees fast learning offline, but paid 0 of 13,796 in the one surviving run with it.
- Payment is also multiplied by how much the action explains the change, so pure watching pays about 0 by design.
- E-2b showed WM2's surprise REACHES this drive. It did not show that the drive then pays for learning.

### 3.2 The imagination bonus under WM2

The bonus starts from the spread of 8 imagined futures from one state. What is paid is how far that spread lies above the
same policy's usual spread at remembered states (clipped, weight 0.3), plus 0.1 x a decaying imagined reward. So it pays for
being MORE undecided than usual. WM2 is deterministic, so only the policy's own random
actions can make them differ. Checked on a small WM2 after 60 training steps:

| Policy | Raw spread | Spread with the actions shared (the RF-0 fix) |
|---|---|---|
| uniform | 0.000650 | 0 |
| 70 % on one action | 0.000490 | 0 |
| 97 % on one action | 0.000137 | 0 |
| certain | 0 | 0 |

- It rewards indecision (AU-02), now by construction.
- `reward_fixes.imagination_outcome` reads exactly 0 under WM2, so it must not be used there.
- Its "boredom" factor reads a vision-model number that is always 0, so the bonus is always fully on.

### 3.3 Skill copies act for the policy

- `fxwm2_tour32k_s7` (cancelled in its third leg): 56,840 of 190,464 decisions came from two saved skills, frozen since
  they were saved: 14 % in leg 1, 9 % in leg 2 and 70 % in leg 3 (the maze again), 83-90 % through its first half.
- **Effect on earlier reads:** C3, "the maze is relearned", counts trials whoever chose the actions. The registered
  verdicts stand as registered, but C3 is not evidence that the POLICY kept or relearned the maze until the share is known.
- **The memory claim is not affected:** in all 16 surviving L2/L4 runs the policy made every decision.
- One older tour-like run (`rw_rf0_aa_basic`) shows 7.8 %. These are two samples. The ten X-4 tours are to keep their ledger, which measures it per leg without a new run.

### 3.4 The reset rule

- A stored policy resumes whole only if its reward fingerprint is unchanged. The fingerprint covers every curiosity
  weight, gamma and lambda, the mixer, `realtime_credit`, the games list and the number of actions. A missing record or a
  shape that does not fit has the same effect. Otherwise the action head and critic start fresh and exploration is
  raised 3 x, fading over 20 updates. Tour logs show it at every change of game.
- **One more joint is worse:** WM2's layers are sized by the number of actions, so the stored world model does not fit, and
  the policy is then not loaded at all. The run goes on with a fresh brain and a warning, and its next checkpoint
  overwrites the old one (from the code; the contract in 5.2 shows it).
- **For the permanent brain:** tuning one reward weight would erase what its hands have learned, and one more joint would
  erase everything. `loop.portable_brain` (default off) removes only the games list from the fingerprint.

### 3.5 For A2 (continuous arm control)

`_scout_mixed_reward` and `_infra_step` call `int(action)`, which raises for a two-joint action. The first would stop
the run. The second is inside a catch-all that returns 0, so the farm detector would stop silently.
Two more: the learning-progress gate builds its "did nothing" action by setting entry 0 to 1, which for an arm is joint 0 at
full drive, not rest; and the imagination policy samples one-hot (button) actions.

## 4. What this does not show

- It does not show that any term is harmful: it shows which have no evidence.
- Shares come from RSSM runs. No WM2 run has been paid by the drive.
- Most older runs deleted their ledgers, so section 3.1 covers the surviving runs, not all runs.

## 5. Proposed birth set (each the owner's call)

| # | Proposal | Why | Check before it is used |
|---|---|---|---|
| B-1 | Replace learning progress with C-8 built on WM2's own error, tested offline first | the approved drive does not work today | pays known learning, stays at 0 on noise and on mastered views |
| B-2 | Imagination bonus off under WM2 | pays indecision; its fix reads 0 | short equivalence run, score-paid: behaviour unchanged |
| B-3 | View novelty and empowerment off | a duplicate, and a term with no evidence | same run |
| B-4 | Set to 0 every term that cannot fire in the body | nothing should wake up later in a brain that is never reset | contract: only listed terms can pay |
| B-5 | Stop training the dream actor under WM2 until a trust gate exists | compute with no use | same run; steps per second |
| B-6 | Policy survives a changed reward or a new joint: keep the action head, add new outputs beside it | "never reset" | contract: old outputs identical after growth |
| B-7 | Farm damp off in the body | may punish practice | with and without, on the reach world, after A2 |
| B-8 | Decide on skill copies after X-4 | they may be hiding the policy's own retention | skill share per leg |

**Order recommended:** B-6 and B-1 first (the brain cannot be born safely without them), then B-2 to B-5 together as one
"off" set. Episodic novelty stays until B-1 passes, or the body would have no drive at all.

### 5.1 B-1, the drive rebuilt (owner 2026-12-22: "go ahead and fix the reset problem and the curiosity reward")

`curiosity.wm_progress` (default off; WM2 only), `developmental_ai/curiosity/wm_progress.py`. **The pay is how much better
WM2 predicts this moment than an older copy of itself did.** Noise fools both copies equally, a mastered view is known to
both, so only what was recently learned pays. No return visits and no significance test are needed. It replaces the
bucketed gate's pay, is never multiplied by agency, and never pays the error itself. The idea is published (gamma-progress,
Kim et al. 2020). It is signed: cut at zero, chance alone would become a wage (contract C shows it).

**Offline check, registered 2026-12-22 before its result was read** (`tools/devworld/wm_progress_check.py`: a small WM2 on
a bouncing ball, pure noise and a still picture; fresh clips each reading; seeds 0-2; 1,500 updates, lag 100, read every 50;
shrunk from 3,000 and 300 before any reading existed, because an update took 5 s on the CPU). It passes if, in each of
the 3 seeds:
- **pays learning:** the ball's mean pay over the readings where its error is still falling (the first half) is at least
  +0.05, and at least 5 x the size of the noise's mean pay over the same readings;
- **silent on noise:** the noise's mean pay over the second half lies within +-0.02;
- **silent when mastered:** the still picture's mean pay over the second half lies within +-0.05.

A miss is recorded and the design changed before any lab run. Passing shows the signal is right, not that it teaches.
**Then** a behaviour screen on the reach world, after A2: with the drive, without it, and with a shuffled drive.

**Read (2026-12-22; seed 0, `runs/wmprog_dev/b_s0.json`, development tree): NOT met.** The check needs 3 of 3 seeds, so
seeds 1 and 2 were stopped (seed 1 at 850 of 1,500 updates; `main`'s CPU was at its heat limit).
- Pays for learning: **yes** (ball +0.150 over the first half, noise +0.002).
- Silent on noise: **yes** (0.000 over the second half).
- Silent on what is mastered: **no** (still picture +0.234 over the second half; bar 0.05). Seed 1 showed the same: +0.49 at
  update 850.

Likely cause, not tested: the pay is RELATIVE. The still picture's error keeps falling by tiny amounts (0.0024 to 0.0018), and
a tiny gain on a tiny error is a large percentage. Left so, SkyBot could be paid for staring at a still scene, the failure
this project has met most often. The drive stays off. Next: a pay that also weighs how large the gain is, registered with
the same bars before it runs, on fresh seeds.

**Correction (2026-12-22): the test shared the fault.** It assumed the still picture is mastered at once. The full curve says
otherwise: its error fell steadily from 0.081 to 0.002 and was still falling in the second half, so part of that pay was for
real learning. The pay is short too: once the picture WAS mastered (error at most 5 % of its first reading, from update 950;
12 readings) it still paid 0.19.

**The fix, `unit: typical` (the new default of a drive that is itself off):** the gain is divided by WM2's typical error over
everything it has met, not by the error at hand. Recomputed from seed 0's saved numbers (development only, so not evidence):
ball +0.145 first half, noise +0.005 and 0.000, still +0.034 over the second half and +0.019 once mastered.

**Registered before it runs:** the same check (1,500 updates, lag 100) on fresh seeds 10-12, `unit: typical`, `main`'s GPU, one
seed at a time. **The bars are 5.1's, unchanged**, in 3 of 3 seeds. Also reported, not a bar: the pay once mastered. Known limit
of this check: the ball's error stops at about 0.0076 within 300 updates, so it tests learning the ball's look, hardly its flight.

**Read (2026-12-22; seeds 10-12, `runs/wmprog_dev/c_s*.json`, development tree): NOT met, 2 of 3.**

| Seed | Ball, 1st half (>= 0.05) | Noise, 1st half | Noise, 2nd half (within 0.02) | Still, 2nd half (within 0.05) | Still once mastered (reported) |
|---|---|---|---|---|---|
| 10 | +0.146 | +0.006 | 0.000 | +0.044 | +0.017 |
| 11 | +0.146 | -0.001 | 0.000 | +0.035 | +0.022 |
| 12 | +0.145 | -0.022 | 0.000 | **+0.054** | +0.021 |

The bar stands and seed 12 misses it. The known fault of the TEST is the likely reason: the still picture is not mastered until
update 950-1,000, so the second half of 1,500 updates still holds real learning. Cutting the check from 3,000 updates to
1,500 to save CPU time (above) caused that.

**Registered before it runs: the original length.** 3,000 updates, everything else and every bar unchanged (lag 100, `unit:
typical`), fresh seeds 20-22, 3 of 3 needed. This is the last change to the test: if it fails, the drive is what is short.

**Read (2026-12-22; `runs/wmprog_dev/d_s{20,21,22}.json`, development tree): PASSES, 3 of 3.**

| Seed | Ball, 1st half (>= 0.05) | Noise, 1st half | Noise, 2nd half (within 0.02) | Still, 2nd half (within 0.05) | Still once mastered (reported) |
|---|---|---|---|---|---|
| 20 | +0.071 | +0.002 | 0.000 | -0.001 | +0.007 |
| 21 | +0.070 | +0.001 | 0.000 | +0.003 | +0.009 |
| 22 | +0.070 | +0.001 | 0.000 | +0.003 | +0.007 |

It took three registrations: the first form of the pay failed, the second missed by 0.004 on a test too short to be fair, this
one passes at the original length with the original bars. **What it does not show:** nearly all of the ball's pay comes from
the first two readings (updates 100-150), when WM2 learns what the ball looks like; its flight is hardly learned here, so
pay for learning a MOTION is untested. The drive stays off. Next is behaviour: with, without and shuffled, in the reach world.

### 5.2 B-6, nothing learned is thrown away (same instruction)

- `loop.keep_policy_on_reward_change` (default off): a changed reward or game keeps the action head, critic and Adam;
  exploration is still raised for 20 updates, so a now-wrong habit can be left.
- `loop.refuse_brain_loss` (default off, for the continuing SkyBot): if a stored world model or policy would not come back
  whole, the run stops before anything trains or saves. This guard is meant to stay shut until a person acts.
- **Joints are not added later.** SkyBot's body is born with its full set of outputs and body senses, and a stage unlocks
  joints that already exist (the games' controller is already a fixed 48 slots). A2 is built this way, so no stage changes
  the brain's shape.

**Screen, registered before any run:** the X-4 tour with `keep_policy_on_reward_change` on, seeds 6-8, against X-4's own
seeds 6-8. The risk is that a policy settled on the maze cannot leave it for `basic`, which is why the head used to be
thrown away. It passes if `basic` after the maze is learned in at least as many seeds as in X-4, less one.

**Two of three tours read (2026-12-27; jobs 1288, 1289; seeds 6 and 7).** Each is the exact twin of X-4's tour up to the first change of game: the first leg's ten numbers are the same.

| Seed | | `basic` after the maze | Maze again, first tenth | Maze again, last tenth | Moves by saved skills, last leg |
|---|---|---|---|---|---|
| 6 | X-4 / kept | +74.0 / +62.7 | 0.249 / **0.775** | 0.893 / 0.980 | 52 % / **4 %** |
| 7 | X-4 / kept | +27.9 / +71.8 | -0.013 / **0.811** | 0.937 / 0.986 | 43 % / **5 %** |

- **The screen PASSES already:** X-4 learned `basic` in 3 of 3, so 2 of 3 are needed, and both have it. The feared cost, a policy that cannot leave the maze, did not show.
- **More than was asked:** the maze is still there when SkyBot comes back, and its own policy plays it, not saved copies. The forgetting seen in X-4 was, in these two, mostly the head being thrown away at each change of game. Not a registered measure: a lead until seed 8 and then fresh seeds.
- Seed 7 fails C1 in both, by the same dip in its first leg, before the switch can act.
- The default is the owner's. By the claim rule it needs five seeds first; seed 8 is running (1290).

**Seed 8 read (2026-12-28; job 1290): the maze is kept again, and for the first time the feared cost shows.**

| Seed | | `basic` after the maze | Maze again, first tenth | Maze again, last tenth | Moves by saved skills, last leg |
|---|---|---|---|---|---|
| 8 | X-4 / kept | +76.4 / **-61.9** | 0.542 / **0.867** | 0.994 / 1.000 | 62 % / **6 %** |

- **The screen's rule is met, 2 of 3.** But in seed 8 the kept policy did not learn `basic`: from -268 it was still climbing at -62 when the leg ended, where its twin was at +40 by the fourth tenth. The first leg's ten numbers are the same in both.
- **So it is a trade so far, not a free gain:** the maze is kept in 3 of 3, the next game was lost or slowed in 1 of 3.
- **Seeds 9 and 10 are queued** (jobs 1319, 1320; owner 2026-12-27: "please follow 1-3"). **Registered before they run:** I propose the default only if, over the five seeds, `basic` is learned in at least 4 and the maze starts higher on return than in X-4 in at least 4. A second lost `basic` means no, and a gentler way (keep the head, let it explore for longer) is looked for first.

**Seed 9 read (2026-12-28; job 1319): a second lost `basic`, so the answer is no.**

| Seed | | `basic` after the maze | Maze again, first tenth | Maze again, last tenth |
|---|---|---|---|---|
| 9 | X-4 / kept | -20.0 / **-80.2** | 0.917 / 0.927 | 0.983 / 0.983 |

- **By the rule registered above, `keep_policy_on_reward_change` is not proposed as the default.** `basic` is learned in 2 of 4, so 4 of 5 is out of reach whatever seed 10 (job 1320) says.
- In both losses `basic` was still climbing when the leg ended (-256 to -80 here, -268 to -62 in seed 8): slowed, not shown to be lost.
- What it does well stands: the maze is there on return in 4 of 4 (0.78 to 0.93).
- **A lead, from the records of seeds 6 to 9** (four seeds, looked at after reading): the two that lost `basic` left the maze the most certain (entropy 0.65 and 0.56 at its end; 1.12 and 1.00 in the two that learned it), and began `basic` exploring less than their twins (1.06 against 1.66, 1.20 against 1.32). The raised exploration fades over 20 of about 125 updates.

**The gentler way, registered before it runs** (2026-12-28; jobs 1434 to 1436, `rw/fx_tour_gentle.sbatch`, `runs/q_20261228_gentle_ids.txt`): the same tours with the head kept and `loop.policy_features_boost.updates` 60 instead of 20. No new code; every start of the boost is written down.
- **The two seeds that failed first,** 8, then 9. It goes on only if both learn `basic` (last tenth above -50) and both begin the maze at 0.75 or more on return. If seed 8 fails, seed 9 is not run and this way is closed: no other length is tried on the same seeds.
- If both pass, seeds 6, 7 and 10 follow under the first rule (4 of 5 in both). The seeds were chosen because they failed, so two passes alone prove little.
- It waits behind the tests of sight: a tour takes 8 to 10 hours of the card.

**Seed 10 read (2026-12-28; job 1320): `basic` is learned, the maze is not there on return. The five seeds are complete.**

| Seed | | `basic` after the maze | Maze again, first tenth | Maze again, last tenth | Moves by saved skills, last leg (kept) |
|---|---|---|---|---|---|
| 10 | X-4 / kept | +47.0 / +59.9 | 0.699 / 0.692 | 0.978 / 0.989 | 5 % |

- **The rule over five seeds:** `basic` learned in 3 of 5 (X-4: 5 of 5; at least 4 needed), the maze higher on return than in X-4 in 4 of 5 (at least 4 needed). **Not met, so not the default**, as already said after seed 9.
- **Seed 10 kept nothing that shows:** the maze began at 0.692 on return and at 0.683 when it was new.
- **Seed 9's return was not the policy's own either:** saved skills made 85 % of its moves in the last leg. So a policy that kept the maze by itself is shown in seeds 6, 7 and 8, not in 9 or 10.
- **The lead above is weaker than it looked:** seed 10 left the maze as certain as any (entropy 0.55) and began `basic` exploring less than its twin (1.17 against 1.63), and still learned it. Being too certain does not explain the losses by itself.
- The gentler way stays as registered: last in the queue, seed 8 first, stopped if that fails. It is now less likely to help.

### 5.3 Does the drive choose well? Registered 2026-12-26 before any counted run (owner 2026-12-26: "Can you make and queue the 8 other tests in order")

SkyBot's own loop in the play world (`tools/devworld/play_life.py`, `play_life.sbatch`, `configs/games/body/reach_play.yaml`): 10,240 decisions a life, no reward, nothing told.
**The body is moved by the planner, not by the policy head, so `curiosity.wm_progress` cannot steer by being paid to the head.** `body_planner.goals` (default: off) lets it choose the planner's goals instead. That is what this tests; whether it can train a policy head stays open.
- **Ways:** `progress` (aims at postures round which WM2 has lately got better at foreseeing), `random`, and `level`, the control: the same pay with every place's own mean made equal and its luck left where it was. Seeds 11, 12, 13, the two-lamp world of GOV-038 3.5. After decision 4,000.
- **`steers`:** the share of its goals at the lawful lamp is above both others in 3 of 3 seeds, by at least 0.10 on average over `level`. **`pays_off`,** reported and not judged here: the lawful lamp is foreseen better than after both.
- **Held against it:** a drive can look right only because it shuns places where it is uncertain. A cold review showed that my first control (the pay slid to other moments) misses this: with the same pay everywhere but more luck on one side, the drive chose the quiet side 0.84 of the
  time. Two changes: a place now counts only when it pays more than the AVERAGE moment, both uncertainties counted, and `level` replaces the slid pay. The same stand-in now gives 0.28 to 0.44 where nothing is to be found (random 0.42), and 1.00 where there is (level 0.47).
- Moments for which the drive has no reading yet (a fresh episode, a fresh older copy) are left out; they used to count as "nothing learned here".

**A brain blind to the lamps voids its seed in every way of choosing** (registered 2026-12-27, before any life was read: GOV-038 3.10.5). The first life ended blind and is not counted; the others are held until the sight is fixed.

**That rule is replaced, before any counted life was read** (2026-12-28; owner: "yes go ahead"; why: GOV-038 3.10.6). Play brains know the lawful lamp from the feel of the hand without looking *(what tells them was not shown: GOV-038 3.19)*, so blindness to the lamps is told and voids nothing.
- **Void now, in all three ways of choosing:** a seed one of whose lives collapsed (20 lessons in a row whose push is above 5 times the middle of the 300 before: `lesson_watch.collapsed`), or whose lessons were not all written down. Fewer than three seeds left decide nothing; a void seed is lived again in all three ways.
- **The rule was tried on what exists:** it names all 10 recorded studies known to have collapsed, each at its lesson, and none of the 8 calm records, the four watched lives among them.
- **Nine new lives.** Life 1229 and the two of GOV-038 3.10.6 have been read and do not count. The bars above are unchanged. All with the limit of 100 and the recorded walk, no cap: what a life has today.
- **Known beforehand, so said:** in those lives `progress` had 0.89 and 0.95 of its goals at the lawful lamp and `random` 0.34 (seed 11 only). `level`, the control that matters, has never been lived.
- **A cold review before queueing** found no fault in how the lives are lived, and four ways the score could mislead without a word; all are closed. A life that failed the check of its limit was still scored; a finished life could be lived again after a requeue and the first draw lost from sight; a push that is no number within
  the first 300 lessons was missed (now 20 of those in a row void a life anywhere); a collapse could be told as missing records. The score now also refuses lives lived under different settings, lists every life that was set aside, and says how often the pay chose a goal: a `level` life whose pay never chose is only another `random`.
- **Said, not judged:** a hard but finite push within a life's first 300 lessons is a newborn's and voids nothing. If one way of choosing causes most of the voids, no claim is made (GOV-038 3.10.5, point 5).

## 6. Reproduce

- Ledgers: `rw/ledger_sum.py`, `rw/ledger_pool.py`, `rw/s7_sources.py` on the cluster (read only).
- Section 3.2: a WM2 with 4 actions at 64 x 64, 60 training steps, `ImaginationCuriosity._measure_uncertainty`, 12 reads each.

## 7. Two statements checked against the records (2026-12-23)

The cold audit could not confirm two statements. The last reward weights in every surviving `learning.jsonl` were read (109 records).
- **"The only surviving complete runs paid by the drive alone" (section 2): holds.** Drive weight 0.7 in the three `d0_watch` runs, their short dry run, and LB-1's life that was killed on purpose (its policy
  does not learn: the planner acts). All other 104 records: drive 0, score 1.
- **"No WM2 learning run has used SkyBot's own drive" (section 1, item 6): holds as far as it can be read.** 7 of the 8 WM2 records that survive say drive 0, score 1; the eighth is LB-1's killed life. The records of the
  `basic` runs of 17 and 18 December and of tour seed 6 are gone; the `basic` job script sets drive 0 and score 1, unchanged since 17 December, and tour seed 6's saved overlay says the same.

### 5.4 Play score amendment before the replacement runs (2026-12-28)

[ASS-048 §5](ass-048-skybot-audit-2026-12-28.md) records the false decisions and eligibility rules. One paid goal is the minimum for each active arm in each seed. No paid random goals. Compare exact per-seed fractions. Preserve the original steering threshold and descriptive sight rule.

### 5.5 The lives of 5.3 are not lived; the question moves to the rich world (2026-12-28)

[GOV-038 §3.15](../governance/gov-038-learning-efficiency-plan.md) says why: `level` chose 0 to 1.5 % of its goals by pay on four kept records, so 5.4's rule (at least one paid goal in each active arm) would have voided every seed, and the easy world leaves nothing to show. No counted life had been lived.

## 8. What is still switched on that should not be (asked by the owner, 2026-12-29)

Read from the composed settings (87 switches on, 99 off, game `acrobot`; the body's worlds compared beside it). Nothing was changed.

**Still on, against the evidence of sections 2 and 3** (the proposals B-2 to B-5, B-7 and B-8, open since 2026-12-21):

| Switch | Why it should not be | Proposal |
|---|---|---|
| `imagination_curiosity.enabled` | under WM2 it pays for being undecided; its repair reads exactly 0 (3.2) | off (B-2) |
| `curiosity.novelty_weight` 0.08, `infra.empowerment_weight` 0.05 | a second count of the same novelty; a term never shown to help | 0 (B-3) |
| `curiosity.pitch_level_weight`, `gui_dwell_weight`, `reach_weight`, `infra.approach`, `infra.anticipation` and possession | cannot fire in the body, and several read engine state, which the standing rules forbid for rewards | 0 (B-4) |
| training of the dream actor (`dream_training`, held at "measured, never applied") | nothing uses what it learns: compute only | off under WM2 (B-5) |
| `infra.farm_key: view` | cuts the drive when a view comes back, so it may punish practice | off in the body (B-7), with and without |
| `skills_as_options.enabled` in games | saved copies made 43 to 89 % of the moves in some tours and hide what the policy itself kept | the owner's (B-8); already off in the body |

**What this has harmed so far: no recent verdict.** In `basic` and the tours the drive is weighted 0, and in the reaching lives the planner acts, not the policy. They would matter in the first life whose policy is paid by its own curiosity, so they are to be settled before one.

**Off, but with evidence for it:**

| Switch | Evidence | Waits for |
|---|---|---|
| `wm2.open_eye` | whole lives: 5 of 5 end seeing against 3 of 5 (GOV-038 3.18.1) | the slots (3.20), `basic`, the lamp room, the owner |
| WM2's step 1e-4 | five full studies pass (GOV-039 8.27) | `basic`, five lives, the owner |
| `wm2.record` | the same lesson (2e-7), a third of the time (GOV-037 5.6); every reaching life uses it, `basic` does not | the owner. Its price: a study on the card then no longer repeats exactly |
| `loop.whole_save`, `loop.refuse_brain_loss`, `loop.portable_brain` | built and tested in software (GOV-040) | the permanent brain; no throwaway brain needs them. **Changed 2026-12-30 (owner): `loop.whole_save` is `auto`, on by default** (GOV-040 section 4) |

**Tested and failed, and truly off:** `occlusion_p`, `inverse_weight`, `look_harder`, `last_round`, `scene_token`, `touch_young`, `keep_policy_on_reward_change`. Of `world_model.wm2` only `lean` is set.

**Harmless but misleading:** some twenty `world_model` settings (`flow_automask`, `film_conditioning`, `inverse_dynamics`, `latent_target`, ...) belong to the old RSSM and say "on" while WM2 never reads them.

### 8.1 The six are off (owner, 2026-12-29: "Take those 6 switches off")

Off by default in `configs/universal.yaml`, the file that wins in every game and every world of the body. This decides B-2, B-3, B-4, B-5, B-7 and B-8. B-7 and B-8 were to be tested first; the owner decided without it.

| Row | What was set |
|---|---|
| Imagination bonus | `imagination_curiosity.enabled: false` |
| Second novelty and "empowerment" | `curiosity.novelty_weight: 0`, `infra.empowerment_weight: 0` |
| Old game rewards | `curiosity.reach_weight`, `pitch_level_weight`, `gui_dwell_weight: 0`; `infra.approach.weight: 0`; `infra.anticipation.enabled: false`; `infra.consequence.possession_weight: 0` |
| Dream actor training | `dream_training.enabled: false` |
| Repeat-view penalty | `infra.farm_detector: false`. The key stays `view`: any other key would read the engine's position |
| Saved skill copies | `skills_as_options.enabled: false` |

- **It acts** (two short lives of `cartpole`, one with the six put back, 6 segments of 128 each, on the Mac's processor): with them, novelty, imagination, empowerment and the repeat-view cut all stand in the reward record; without them none does. The dream actor studied 20 batches with them, 0 without.
- **Tests:** `_composed_defaults_smoke.py` now asks for all six in every gym game and body world, and its falsifier finds all six on once these lines are taken out. 56 of the 57 suites run pass. The other, `_tail_guard_smoke.py` D, is a timing race that is older than this: repeated four times each on the Mac, it fails 3 of 4 on the commit before and 1 of 4 on this one.
- **What is left to pay SkyBot in its own drive:** learning progress (nearly silent, 3.1), episodic novelty (0.07) and the symbol terms. So the drive is honest now, but weak. Its replacement, `curiosity.wm_progress` (B-1), is still off and untested in behaviour. It is the next thing to settle before a life is paid by its own curiosity.
- **Side effects:** the stuck watch's remedy doubles the novelty weight, so it now does nothing. A games brain saved before this has 24 more outputs, so its action head starts fresh; no such brain is being kept.
- **Not touched:** jobs already queued run on their own fixed trees with the old settings, so their comparisons stay fair.
- **Still to pass before any wave on the new default is read:** `basic` (32,768 decisions, last tenth above -50, the control's own bar), on tree `six_20261229_code` (job 1539, `runs/q_20261229_six_ids.txt`, behind the five lives).
- **To go back:** remove those lines from `configs/universal.yaml`; the old values still stand in `configs/minecraft_skybot.yaml`.

### 8.2 `basic` with the six off: FAILED, and the cause is a fault in our code (read 2026-12-29; job 1539)

- **Result:** last tenth **-180.2** against the bar of -50 (seed 1, 32,756 decisions, 1,087 games; tenths -280, -299, -301, -301, -293, -187, -162, -134, -156, -183). Same seed with the opened eye and the six on: +77.5. The first ten games score the same (-16); from the 11th on it
  stays near -300, a whole game of doing nothing useful. None of the 36 earlier runs of this game that were compared starts like that, the 3 failed ones included.
- **Cause, seen in the run's own record** (`probe.jsonl`): the game has 5 actions; SkyBot's output has 48 places, because one brain serves every game. In the passing run every choice falls on those 5 (entropy 1.51 at the first update). In this run the choices are spread over all 48 (entropy 3.85; an even
  spread over 48 is 3.87). A place the game does not have is played as "do nothing" (`UniversalControllerWrapper.to_native`), so about 9 choices in 10 were lost.
- **Why:** the list of real actions was handed only to the part that plays saved skills (`_install_stream_masks`). With that part off, neither the choosing nor the learning knew which actions exist. The fault is older than the six switches; switching saved skills off laid it bare. The other five switches are not shown to do harm, and not
  yet shown to be harmless either.
- **What it touches:** any game with buttons played on a tree with saved skills off (`six_20261229_code` and later). The two short `cartpole` lives of 8.1 ran with it too: they still show what is paid, and nothing about learning. The body worlds are not touched: joints have no such list.
- **Why no test saw it:** the test of 8.1 asked whether the six are off, not what else hung on them.

### 8.3 The mend, and the check again (registered 2026-12-29, before the run)

- **Mend** (`developmental_loop.py`, `_plain_mask`): with saved skills off, the list of real actions reaches both the choosing and the rows SkyBot learns from. No switch: it acts only where the fault was. With saved skills on, or in a body, nothing changes.
- **Test:** `tests/policy/_plain_mask_smoke.py`. Without the list, 346 of 400 choices fall on actions the game lacks and the entropy is 3.86; with it 0 of 400 and 1.60 (ln 5 is 1.61).
- **The check of 8.1 again,** same game, seed, length and bar (last tenth above -50), on tree `sixb_20261230_code` = what pull request 5 would merge (job 1561, `runs/q_20261230_sixb_ids.txt`). Also asked, from `probe.jsonl`: no choice outside the game's 5 actions in any update.
- **What each outcome means.** Pass: the new default stands, and waves on it may be read. Fail with every choice inside the 5: one of the six does harm for another reason; the six go back on by the owner's word until it is found. One seed cannot tell a small harm: under the old settings 3 of 20 fresh WM2 brains failed this game too (GOV-037 5.6).
- **Practice game** (processor, the same game on that tree, first update): 0 of 512 choices outside the game's 5 actions, entropy 1.57 (3.85 before the mend). It shows that the mend acts in the real game, not that SkyBot learns.
- **Read cold by a second reader:** no fault in the mend. Two older gaps of the same kind, in paths no run uses now, are left and written down: the loop for a single game without parallel streams (`_run_episode`) still has no list; and imagined play (dreams, the imagination bonus; both off) draws from all 48 places, with
  skills on or off. Either must be mended before that path is used again.

#### 8.3.1 Read (2026-12-30; job 1561): it PASSES. The new default stands

| | Six switches off, before the mend (1539) | Six switches off, mended (1561) |
|---|---|---|
| Return by tenths of the run | -280 ... -156, -183 | -148, -124, +31, +69, +76, +77, +80, +79, +78, +78 |
| **Last tenth** (bar: above -50) | -180.2 | **+78.4** |
| Choices outside the game's 5 actions | 52,894 of 65,536 | **0 of 65,536** |
| Entropy, first and last update shown | 3.85, 3.31 | 1.57, 0.33 |
| Episodes; ended by the exit | 1,087; 325 | 4,552; 4,161 |

- **Both bars are met.** The six switches stay off by default, and waves on tree `sixb_20261230_code` or later may be read.
- **It ends where the old settings ended** on the same seed (+78.3, GOV-037 5.3 E-3; +77.6 with the opened eye, GOV-038 3.18.1). So in this game the six were not needed, and the failure of 8.2 was the missing list of actions.
- **What it does not say.** One seed cannot show a small harm, and `basic` is a simple game that any reward which ends episodes can teach (ASS-038). Whether the drive that is left is strong enough for a life is still open (8.1).
- It took 6.4 hours beside three to four other tests.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-013](ass-013-unattended-test-campaign.md): Unattended test campaign
- [GOV-040](../governance/gov-040-ready-for-birth-plan.md): Ready for birth: the safeguards, the gate and the freedom steps of SkyBot's permanent brain
<!-- backlinks:end -->
