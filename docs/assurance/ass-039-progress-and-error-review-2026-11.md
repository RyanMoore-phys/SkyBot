# Progress and error review, November 2026

> **Document control:** [ASS-039](../README.md#assurance) · Assurance / review record · **State:** Record, 2026-11-30; read-only review; no code changed, no test run, nothing on `main` or the cluster touched; not independent (section 8) · **Custodian:** Repository maintainer · Revision history: Git.

**Request (owner, 2026-11-29).** Review the last month of work and testing, and answer four questions:

- Is SkyBot progressing toward its objective despite the repeated setbacks?
- Are there signs of promise in this field?
- Is the work riddled with errors?
- If so, why?

The owner then asked for the answer as a document in the repository, to share outside it.

**Scope and method.**

- **Period:** about 30 October to 29 November 2026.
- **Sources (reading only):** [CLAUDE.md](../../CLAUDE.md) section 0, [ASS-013](ass-013-unattended-test-campaign.md), [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md), [ASS-029](ass-029-brain-portability-across-environments.md) to [ASS-038](ass-038-reward-repair-quick-ab-protocol.md), [GOV-022](../governance/gov-022-lifelong-memory-plan.md) to [GOV-033](../governance/gov-033-training-memory-plan.md), [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) to [RES-018](../research/res-018-affective-memory-and-learning.md), and the code tree.
- **Figures** are quoted from those records, not measured again. The exception is the size figures in section 3.1, measured on 2026-11-29.
- **Not done:** nothing was run, changed, staged or promoted.

## 0. For a reader new to the project

- **SkyBot** is a reinforcement-learning agent. It is meant to learn games from the screen and the buttons alone:
  - no demonstrations;
  - no scripted skills;
  - no reading of the game's memory.

  It pays itself: curiosity, novelty and, lately, its own appraisal of events, rather than the game's score. One brain is meant to play every game.
- **The end goal (owner, 2026-11-06):** an agent that learns forever, at the best possible quality, in any environment. Benchmarks measure it; they are not the target. A change is judged by:
  - how fast it learns a new environment;
  - what it retains;
  - whether it stays able to learn as it ages;
  - whether there is a ceiling.
- **The parts:**
  - a world model (a DreamerV3-style RSSM). It learns to predict the next frame and keeps a compact summary of the situation, called the latent;
  - a policy, trained with PPO, that chooses actions;
  - the reward terms;
  - the replay memory the world model trains from.
- **How a change is tested:**
  - Every change sits behind a switch that is off by default.
  - It is tested by an A/B: the same run with and without the change, over several random seeds.
  - An A/A twin (the same arm on other seeds) measures how much runs differ by chance alone.
  - A behaviour claim needs at least 4 of 5 one-hour seeds to be favourable beyond that chance level ([ASS-007](ass-007-adaptability-evaluation-protocol.md)).
  - Predictions are written down before any result.
- **Where tests run:** unattended, on the training host `main` (GPU, real-time Doom). Since 21 November, CPU work also runs on a four-machine Slurm cluster ([OPS-012](../operations/ops-012-slurm-cluster.md)).
- **Games used this month:**
  - six small gym games shown as pictures (CartPole, FrozenLake and others);
  - small purpose-built worlds (hazard, door, gift, chaser);
  - real Doom;
  - three standard ViZDoom training scenarios:
    - `basic`: shoot one monster; a kill ends the episode;
    - `defend_the_center`: survive and shoot; a kill does not end the episode, a death does;
    - `my_way_home`: find a room in a maze.

## 1. Answers in brief

1. **Is it progressing?** Slowly, and mostly in the last week.
   - For most of the month the agent's policy could not learn even a simple task. So almost no behaviour result could show progress, or its absence.
   - This was found on 25 November, by comparing SkyBot against a standard reference learner on the same game ([ASS-037](ass-037-default-path-audit-and-reference-test.md) section 3).
   - It was fixed on 29 November: a policy with its own image encoder now learns `basic` as well as the reference does.
   - The month's firmest findings are about memory and replay.
   - No change was promoted to the default agent this month. SkyBot has never finished a Doom level.
2. **Is the work riddled with errors?** Yes.
   - The records hold about 67 places where the working agent names a defect as its own, 32 of them in the test-campaign register. Section 3 lists over 40 defects from this month alone.
   - They are of three kinds: instruments that measured nothing or the wrong thing; defects in the agent's learning code; and staging and operations mistakes.
   - The cold audit of 23 November also confirmed that the core update rules are correct.
3. **Why?**
   - Mainly because there was no positive control. With a learner that cannot learn, three cases look the same: a broken learner, a broken instrument, and a change with no effect. So defects went unnoticed until an audit.
   - Then: slow feedback; fast growth of the code and of parallel programs; code snapshots assembled by hand with no version control; lessons kept as prose instead of checks; and a hard problem (section 4).
4. **Is there promise?** Yes, in specific places (section 6):
   - The base learner now works.
   - The replay findings are real and explained.
   - The brain moves between games without loss.
   - The test process catches its own mistakes.

   In the wider field, the parts exist separately. Nobody has combined them into an agent that learns forever from its own motivation, so slow progress is the normal state of this problem.

## 2. What happened this month

| Date | Event | Record |
|---|---|---|
| 30 Oct | Every T1 and T2 checkpoint record of the October A/Bs is empty: the checkpoints were never reached, or were already true at the start. This was known since 22 October. Re-scored from the logs, 17 changes across 108 comparisons show nothing beyond chance. | [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md) |
| 1 Nov | Two learning reviews merged. Decision [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md) accepted: learning evidence is read bottom-up. | [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md) |
| 2 Nov | PPO review. The normal agent's income is flat and equal to a random policy's. Entropy and state dependence move the same in paid and unpaid arms. The game's kill counter does not measure the agent. | [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) |
| 4 Nov | One brain carried across six gym games: the move is lossless, but the brain forgets. A defect is found that made many waves run on the wrong stepping body. | [ASS-029](ass-029-brain-portability-across-environments.md), [RES-016](../research/res-016-forgetting-and-lifelong-memory.md) |
| 5 Nov | The re-run portability waves trained nothing: each leg was measured before training had happened. | ASS-029 Result 5 |
| 7 Nov | A toured brain learns new games worse because of the old games' replay, not its weights. The learning-progress gate is found inverted. | [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md), [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) |
| 8 Nov | MEM-1 (a share of new data in each batch) is a claim on CliffWalking; MEM-1b (training windows across episode ends) is a claim on FrozenLake, both 5 of 5 seeds. MEM-1 never fired live: a fraction rounded down to zero. | GOV-025 sections 14 to 20, [ASS-030](ass-030-lifelong-memory-protocol.md) |
| 9 Nov | The live MEM-1 A/B makes no claim. An audit finds confounds that favour the treated arm in two queued A/Bs. | [ASS-033](ass-033-audit-of-recent-work-2026-11-09.md) |
| 11 Nov | The affective program is proposed. The phase 0 reading is "the reward is the first gap", based on a paid run in which damage dealt rose. | [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md) |
| 12 to 20 Nov | Built and queued on the unverified learner: appraisal; event memory, consolidation and recall; memory carried across lives and death; dreams from failures; lifelong fixes 1 to 6; the fast learner. Phase 1 ladder climbed by 5 of 5 seeds. Pain and fear as reward die less, 8 of 10 seeds. | [ASS-034](ass-034-affective-learning-evaluation-protocol.md), [ASS-035](ass-035-lifelong-fixes-protocol.md), [ASS-036](ass-036-fast-learner-protocol.md) |
| 21 to 23 Nov | Slurm cluster in use. IMP-49 (a critic-free advantage) learns but is not shown equal to PPO. | OPS-012, ASS-027 |
| 23 Nov | Cold audit of the default path, findings AU-01 to AU-12. The reference test starts. | ASS-037 section 2 |
| 25 Nov | **SkyBot's default pipeline does not learn `basic`; the reference learner does.** | ASS-037 section 3.1 |
| 26 to 27 Nov | A policy with its own encoder learns `basic`. Every policy that reads fixed features fails, a reference learner with a frozen encoder included. | ASS-037 sections 3.2 to 3.5 |
| 27 Nov | The reward repairs (RF-0) and three new reward terms are built. | ASS-038 |
| 29 Nov | The `hybrid` policy learns `basic` in 3 of 3 seeds. Reward A/B: RF-0 is safe; E3B and control progress are no better than the default; emotion pay is harmful. That harm exposes a defect: successes were labelled as deaths. Fixed. A screen on `defend_the_center` is prepared. | ASS-037 section 3.6, ASS-038 sections 4.2 to 4.4 |

## 3. Is the work riddled with errors?

### 3.1 Size and pace (measured 2026-11-29)

- **Main loop:** `developmental_ai/core/developmental_loop.py` is 17,163 lines. [CLAUDE.md](../../CLAUDE.md) section 1 still says 9.4k.
- **Configuration:** `configs/universal.yaml` has about 555 setting lines. CLAUDE.md section 0 mentions default-off switches 32 times.
- **Code and tests:** 286 test suites and 191 modules.
- **Documents:** about 30 new controlled documents in November (GOV-022 to GOV-033, ASS-029 to ASS-038, RES-016 to RES-018, ADR-012 to ADR-014, ARC-011, OPS-012).
- **Campaign revisions:** CLAUDE.md records 30 revisions between 4 and 23 November.
  - Six were never activated, because a pre-flight found a defect: 11, 28, 29, 29b, 30 and 31.
  - Many others were re-issued with corrections, for example 7c, 7d, 11b, 17b, 28b, 29c and 33c.
- **Commits:** the last commit is from 4 November. All of November's work exists only in the working tree and in hand-built snapshots.

### 3.2 Catalogue of this month's defects (not exhaustive)

The "Cost" column has three values:
- **invalidated results:** a result was read, or would have been read, from a defective run;
- **lost time:** queue or machine time was lost;
- **caught early:** found before any run was spent.

**Instruments that measured nothing, or the wrong thing**

| Defect | Cost | Record |
|---|---|---|
| The checkpoint records of every October T1/T2 A/B were empty for weeks, and nobody opened them | invalidated results | ASS-024 |
| The game's kill counter scores kills for a random policy that cannot fire | invalidated results | RES-015 PF-18 |
| Effective rank cannot see a complete latent collapse | invalidated results | ASS-023 Amendment 8 |
| The critic's reported fit (explained variance) is self-referential: -0.285 on fresh returns reported as +0.933 | invalidated results | [RES-014](../research/res-014-energy-probes-and-critic-noise.md) |
| The fire grade's aim measure read the screen's left edge | caught early | ASS-013 section 18 |
| The surprise drive fired on 0 of about 1,000 probes: it read a clipped value | caught early | ASS-013 section 18 |
| Portability re-run waves trained nothing (measured before training) | invalidated results | ASS-029 Result 5 |
| The retention measure explodes on small gains | invalidated results | ASS-029 Result 4 |
| Four checks read pruned log copies and failed falsely, or read nothing | lost time | GOV-024 section 7.9, GOV-025 section 10 |
| A/A twins ran on the control's own seed: an exact copy, so the chance level was zero, in five waves | invalidated results | ASS-013 section 38 (revision 35) |
| A dry-run check read a key the producer never returns; 11 stages were held about 14 h | lost time | ASS-013 section 38 (revision 33b) |
| A counter reset each time it was read, so fix 6's first reading had no verdict | invalidated results | ASS-035 Result 1 |
| Confounds favoured the treated arm, and the chance floor from 5 seeds was about 1.5 x too lenient | invalidated results | ASS-033 |
| The reward A/B's effect counters never reached the logs | caught early | ASS-038 section 4.1 |
| Evaluator counters double-count after a rewind; the ledger books episodic pay under other names | invalidated results | ASS-037 AU-09, AU-11 |

**Defects in the agent's learning code**

| Defect | Cost | Record |
|---|---|---|
| A flag reused for another object made runs use the wrong stepping body (revisions v3 to v6 and the first portability waves) | invalidated results | RES-016 section 3.5 |
| The learning-progress gate was inverted, and it pays fast learning at 0 % | invalidated results | GOV-024 sections 7.9 to 7.10 |
| Fractional quotas rounded down to zero, three times: MEM-1 live, the terminal pool, and the reward stratum | invalidated results | GOV-025 section 19, ASS-037 AU-04 |
| The newest ~13 minutes of every live stream never trained the world model; about 0.7 to 0.8 % of windows were spliced across overwritten rows | invalidated results | GOV-025 sections 15 to 20 |
| Short episodes were almost never sampled (the window rule) | invalidated results | GOV-025 section 10 |
| The world model's continue head never saw a death, so dreams, life value and fear learned "always continue" | invalidated results | ASS-037 AU-03 |
| The appraisal scored a death as a rise | invalidated results | ASS-013 section 38 (revision 27d) |
| In gym and reference games, successes were labelled as deaths | invalidated results | ASS-038 section 4.3 |
| Episodic novelty is already at its ceiling under random play, and the imagination bonus pays indecision | invalidated results | ASS-037 AU-01, AU-02 |
| The dream trust gate was latched shut (6 nats against 19 to 25): a guard that became a latch, CLAUDE.md 4.1 | invalidated results | RES-012 |

**Staging and operations**

| Defect | Cost | Record |
|---|---|---|
| A driver copied from the wrong parent dropped a program's stages | caught early | GOV-025 section 10 |
| Unstaged lines from other work were shipped, and the dry run crashed | lost time | ASS-013 section 27 (revision 17b) |
| NameErrors in two wave builders | caught early | revision 32b |
| `PORT_TRAIN_ITERS="0"` meant a GPU training size on CPU: about 750 h of queue against 50 h estimated | caught early | revision 33c |
| A parent snapshot lacked a fix that the test needed | lost time | OPS-012 / CLAUDE.md (IMP-49) |
| A missing argument meant nothing ran for about 30 h | lost time | ASS-037 section 3.1 |
| An empty archive (an unquoted variable is not split by zsh), and a copied node pin that waited 2 h | lost time | ASS-037 section 3.6 |
| A wrong controller size, and an import of a class that does not exist | lost time | ASS-038 section 4.1 |
| Booleans the JSON writer cannot store; an overlay key that collided with an argument | caught early / lost time | revision 28, GOV-019 section 11h |
| A file the game rewrites was on a checksum list and stopped a program | lost time | ASS-026 RX-20 |
| Wave jobs were not restart-safe: three long seeds were lost to a host restart | lost time | GOV-025 section 10 |
| Not a code defect: five abrupt host restarts in ten days, and a power cut that destroyed logs | lost time | ASS-026 RX-21 to RX-23 |

### 3.3 Reading

- **The core is sound.** The cold audit verified PPO, the advantage computation, the credit pairing and the replay alignment exactly ([ASS-037](ass-037-default-path-audit-and-reference-test.md) section 2.2).
- **The worst defects invalidated weeks of results:**
  - the wrong stepping body;
  - the A/A copies;
  - MEM-1 not firing live;
  - the death label;
  - above all, a policy that could not learn.
- **Most staging defects cost time, not results**, and pre-flights caught several of them before any run. That part of the process works.
- **The same kinds of defect recur after they are written down:**
  - fractional quotas that round to zero (three times);
  - checks that read pruned files (four);
  - checks tested against data the test wrote, not against what the producer returns (twice);
  - guards that become latches.

## 4. Why: causes, ranked by how much they explain

### 4.1 No positive control until 26 November (the largest cause)

A positive control is a test the system must pass if it works at all. A reinforcement learner's obvious positive control is a standard task that a standard learner solves.

**Without one, a null result cannot tell apart:**
- a learner that cannot learn;
- an instrument that cannot see;
- a change that does nothing.

So defects of all three kinds survive until an audit finds them in a batch.

**The warnings came early:**
- 20 October: a near-uniform policy, and behaviour that did not improve ([ASS-003](ass-003-policy-learning.md)).
- 2 November: income equal to a random policy's, and the same "learning" signs in paid and unpaid arms ([RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md)).
- 1 November: the bottom-up rule was accepted ([ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md)).

The reference test ran on 23 November. In between, phases 0 to 4 of the affective program, the lifelong fixes, the fast learner and IMP-49 were all built and run on the unverified learner. As a result:
- their **null results cannot be read**;
- their **positive results stand as recorded, but their mechanisms are uncertain.** The latent-reading policy did change how often it chose each action, and drifted with the state ([ASS-037](ass-037-default-path-audit-and-reference-test.md) section 3.2). It did not learn the state-to-action mapping that `basic` needs.

**A positive result was misread as clearing the learner.** On 11 November the paid run `bench_paid` showed damage dealt rising about ten-fold, and was read as "the learner climbs a reward, so the reward is the first gap" ([GOV-030](../governance/gov-030-affective-learning-implementation-plan.md) section 9). The simplest reading now is that the policy fired more often, which needs no reading of the screen. This reinterpretation is the reviewer's own and is untested.

**Evidence that this cause dominates:** once a learner that works existed, the next defect showed up within a day, as a large and obvious effect. Emotion pay made the agent unlearn `basic` in 5 of 5 seeds, which exposed the death label ([ASS-038](ass-038-reward-repair-quick-ab-protocol.md) section 4.3). A working base turns hidden defects into visible effects.

### 4.2 Slow feedback

- **Speed:** SkyBot's test harness runs about 1.6 decisions a second on CPU, against 140 to 170 for the reference learner. 87 % of that time is world-model training (ASS-037 section 3).
- **Run time:** one 32,768-decision run takes about 32 minutes on `main` and about 5 hours on a cluster node.
- **Cost of a defect:** one found after a queue costs about a day. Examples:
  - a missing argument meant nothing ran for about 30 h;
  - a dry-run check held 11 stages for about 14 h.
- **No local runs:** on 27 November the owner stopped local test runs ("don't run any local tests (use the homelab)"). Defects that a one-minute local run catches, such as an empty archive or an import of a class that does not exist, now surface only after a cluster queue. This is a trade-off and the owner's call. Local runs were never counted as evidence.

### 4.3 Growth faster than verification

- **Size and pace** (section 3.1): the main loop has nearly doubled; about 30 documents in a month; dozens of default-off switches.
- **Switch combinations are rarely tested.** Each switch is tested alone and seldom with the others. A reused flag silently changed which stepping body ran.
- **Each experiment brings new tools.** It usually comes with its own harness, measure and report script, all new and untested, and a defect in any of them looks like "no effect".
- **Programs ran in parallel in the same month:**
  - the cluster;
  - the test board and its controls;
  - driver releases from CI;
  - compute throughput;
  - object-centric dynamics;
  - lifelong memory;
  - the continuous run;
  - the affective program;
  - the fast learner.

### 4.4 Snapshots assembled by hand, without version control

There has been no commit since 4 November. Every code tree sent to `main` or the cluster since then was assembled by hand from a large uncommitted working tree, as "parent snapshot + this revision's hunk". Defects that follow directly:
- unstaged lines from other work were shipped (revision 17);
- a driver built from the wrong parent dropped stages (revision 14);
- a parent lacked a fix the test needed (IMP-49's first tree);
- an archive was empty.

Version control would answer "which snapshot contains which fix" mechanically. Committing is the owner's decision (CLAUDE.md section 3).

### 4.5 Lessons kept as prose, not as checks

- **CLAUDE.md is too long to use as a checklist.** It is 1,176 lines, mostly a history of revisions. Its "read first" block alone is longer than most design documents.
- **The work is done by agent sessions with limited context.** Most of the code, staging and records in this repository are written by AI coding-agent sessions working from the owner's instructions; this review is one of them. Each session holds a limited context. A written lesson helps only if it is read and applied at the right moment.
- **So the same defects recur** after being written up (section 3.3).
- **Checks hold where prose does not.** The rules that hold are the ones turned into tests that fail: `tests/policy/_no_scripted_skills_smoke.py`, `tools/stage_lint.py`, and the falsifier contracts in the suites.

### 4.6 A hard problem with few aids

- **The setting is hard.** SkyBot learns from pixels only, on its own reward only, with one brain for every game and no reads of the game's memory. Budgets are tens of thousands of decisions over five seeds.
- **Most honest results are null**, even without defects, and nulls hide defects.
- **Two choices have a measured cost.**
  - **Perception is shaped by prediction, never by reward.** So the world model's latent is not trained for the policy. ASS-037 section 3.5 shows that, at this budget, a policy cannot learn `basic` from features that were not trained for it, even in the reference learner.
  - **Five seeds have little statistical power.** They detect only effects above roughly 10 to 30 %, depending on the measure (ASS-024, GOV-025 section 21).

## 5. Is it progressing? A scorecard against the end goal

| What the end goal needs | State on 29 November | Record |
|---|---|---|
| Learns a new task from pixels when paid | **Yes, since 29 November:** `hybrid` reaches +72 to +78 on `basic` in 3 of 3 seeds, above the reference learner at the same budget. Before that, no. | ASS-037 section 3.6 |
| Learns, from its own reward, a task in which success does not end the episode | Not shown. The first screen (`defend_the_center`) is prepared. | ASS-038 section 4.4 |
| Learns a harder map (`my_way_home`) | No arm does; goals are found at the random-walk rate (about 10 % of episodes). | ASS-037 section 3.6, ASS-038 section 4.2 |
| Retention | Large forgetting: CartPole's error rises 33 to 60 x after one other game. MEM-1 and MEM-1b reduce interference in the gym games (claims); the live A/B makes no claim. | RES-016, ASS-030 Results 6 to 9 |
| Still able to learn with age | A brain that toured other games learns unseen games worse than a fresh one, in 18 of 18 cases. Traced to the replay mix, not the weights. MEM-1b fixes FrozenLake. | ASS-029 Result 6, GOV-025 |
| Transfer | A toured world model predicts an unseen game 6 to 12 x better from its first frames (one seed, descriptive). | ASS-029 P6 |
| Carrying and growing the brain | Lossless across games; growth preserves the brain's behaviour. | ASS-029 |
| Real Doom | 0 level exits, ever. No real Doom until the base works (owner, 2026-11-29). | CLAUDE.md section 0 |
| Defaults changed this month | None. | |

**Reading.** This month's progress was in understanding, not capability. The default agent at the end of the month is the one it began with. What changed is that the project now knows why that agent does not learn, and has a learner that does. That is the right kind of progress for where the project stands. It should have come weeks earlier.

## 6. Signs of promise

### 6.1 In this project

- **The base learner works.** With the repairs (RF-0), the default intrinsic reward brings `basic` to the paid level without the score being paid (ASS-038 section 4.2). The caveat: in `basic` a kill ends the episode, so a reward that pays a fresh life may simply pay for ending episodes. That has not been tested, and the `defend_the_center` screen is designed to separate the two.
- **The replay findings are real, replicated and explained** (GOV-025, ASS-030):
  - Old replay, not the old weights, is why a toured brain learns new games badly.
  - The window rule is why short episodes were almost never trained on.
  - **MEM-1** cuts CliffWalking's end error from 0.0069 to 0.0028 (5 of 5 seeds), closing 35 to 48 % of the gap.
  - **MEM-1b** cuts FrozenLake's end error from 0.059 to 0.0076 (5 of 5), at no cost to the old games.

  These bear directly on the loss-of-plasticity problem in the literature.
- **The appraisal signals carry meaning** ([ASS-034](ass-034-affective-learning-evaluation-protocol.md) Result 4, one seed):
  - surprise marks deaths (0.97) and being stuck (0.91);
  - the control signal is low where control is lost, and high at a door SkyBot opens (0.76).
- **Learning in the small worlds:**
  - The curriculum of small worlds was climbed by 5 of 5 seeds (ASS-034 Result 2).
  - Pain and fear as reward reduced deaths in the hazard world in 8 of 10 seeds ([ASS-035](ass-035-lifelong-fixes-protocol.md) Result 2; mechanism untested).
- **The process catches its own mistakes.** Predictions written in advance, A/A twins, falsifiers and cold audits found every defect in section 3. Many of the errors are visible because they are recorded. Most projects record far fewer because they look less.

### 6.2 In the field

The following is the reviewer's general knowledge, not checked against sources for this record:

- **World models learn hard games from scratch.** DreamerV3 learned to collect diamonds in Minecraft from scratch, with the game's reward.
- **Curiosity solves hard exploration.** ICM, RND and E3B, among others, solve hard-exploration problems. This includes ViZDoom's `my_way_home` maze with its sparse reward plus curiosity, at budgets far larger than 32,768 decisions.
- **Loss of plasticity is a recognised problem.** That deep networks lose the ability to learn over long training is well known, with remedies under active study.
- **No one has the whole.** An agent that learns forever in any environment from its own motivation remains an open problem. A careful project at that frontier should expect mostly null and negative results, and the occasional finding that holds.

## 7. Proposals (not built; the owner decides)

- **R-1. A standing positive control.** Before any wave from a new snapshot is read, the snapshot must reproduce a known result at a short budget: the paid `hybrid` policy learns `basic` (one seed, 16,384 decisions, last tenth above -50). The same principle applies to instruments: a new measure must first be shown to move on a case whose answer is known.
- **R-2. Snapshots from commits.** Commit each snapshot to a private branch or tag, and record the commit in its manifest. "Which parent holds which fix" then becomes a git question. This needs the owner's permission (CLAUDE.md section 3).
- **R-3. Turn recurring lessons into checks.** Extend `tools/stage_lint.py` and the change-preflight checklist to:
  - flag integer quotas at the live batch shape;
  - require each dry-run check to be tested against what the producer really returns;
  - require an A/A twin's seeds to differ from its control's;
  - refuse to read pruned copies;
  - fail a leg whose measure did not change at all.
- **R-4. Hold the scope.** Build no new package until the ladder reaches the layer it needs. Then re-test the November packages on the working learner, in dependency order:
  1. reward terms;
  2. life value and emotion pay;
  3. the fast learner and event memory.
- **R-5. A faster loop.**
  - Allow the one-minute suites locally again, as pre-flight only.
  - In ladder rungs where the policy is the question, cut world-model training, or move the rungs to the GPU.
- **R-6. A shorter CLAUDE.md.** Move the revision history into ASS-013. Keep in CLAUDE.md only:
  - the current state;
  - the standing rules;
  - the lessons not yet turned into checks.

## 8. Limits of this review

- **Not independent.** It was written by an AI agent session of the same kind whose work it reviews, including some of the defects it lists.
- **Not re-measured.** Figures come from the records. No run logs were re-read, and the state of the host and the cluster was not checked.
- **The defect count is approximate.** The count of self-reported defects comes from a phrase search and undercounts. The catalogue in section 3.2 is not exhaustive.
- **Judgements are labelled as such.** The ranking of causes in section 4 is a judgement. The reinterpretation of `bench_paid` (section 4.1) is untested. Section 6.2 is general knowledge.

## 9. Related records

- [ASS-037](ass-037-default-path-audit-and-reference-test.md): the audit and the reference test.
- [ASS-038](ass-038-reward-repair-quick-ab-protocol.md): the reward A/B and the death label.
- [ASS-033](ass-033-audit-of-recent-work-2026-11-09.md): the previous audit.
- [ASS-013](ass-013-unattended-test-campaign.md): the campaign register.
- [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md), [ASS-029](ass-029-brain-portability-across-environments.md), [ASS-030](ass-030-lifelong-memory-protocol.md), [ASS-034](ass-034-affective-learning-evaluation-protocol.md), [ASS-035](ass-035-lifelong-fixes-protocol.md): the results cited.
- [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md), [GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md), [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md): the plans cited.
- [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md), [RES-016](../research/res-016-forgetting-and-lifelong-memory.md): the research cited.
- [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md): bottom-up evidence.

## 10. Owner decisions and execution (2026-11-30)

**Owner (verbatim):** "I will give access via a deploy key, the first commit should be a catchup commit, r-5 approved but do local quick tests on main (making sure that you are actively watching), I want this incase my laptop closes so quick test suites can continue for pre-flight. Go ahead with R-1 to R-6".

| Proposal | Done | Where |
|---|---|---|
| R-2 commits | Deploy key with write access (SSH host `github-skybot`). Catch-up commit `6ac672e` on `Adjustments`: 272 files, scanned first for addresses, logins, keys and tokens; the host login was removed from OPS-012 and from a test fixture. Pushes only to the working branch, never forced, never to the default branch. | git history |
| R-3 checks | `tools/stage_lint.py` rules `quota`, `pruned`, `keys`, `nochange` and subcommand `aa`; helper `tools/measure_guard.py`. Contracts H to L in `tests/campaign/_stage_lint_smoke.py`, each with a falsifier that passes the corrected form. | ASS-013 section 9 (pre-flight on `main`: ALL PASS) |
| R-5 quick suites | `scripts/preflight_main.sh`: detached runs on `main` in an isolated tree, CPU, nice 19, a summary file watched until `DONE`. First use found one defect of the ship (missing imports), recorded before the fix. | ASS-013 section 9 |
| R-1 positive control | `tools/reftest/posctl.sbatch` + `posctl_check.py` (copied to the cluster's `rw/`): paid `hybrid` on `basic`, one seed, pass if the last tenth is above -50 and above the first tenth. Budget cut from 16,384 to 8,192 decisions the same day (owner: no run longer than needed): at 8,192 the 2026-11-29 runs separate cleanly (working +52 to +75, 6 of 6; broken -165 to -188, 3 of 3); at 4,096 they do not. First use: job 304 on `dl_20261129_code`, the tree of the running screen (job 302 at 16,384 was cancelled before it started). | change-preflight skill section 9 |
| R-4 scope | Written as a standing rule in the change-preflight skill and the new CLAUDE.md. | |
| R-6 CLAUDE.md | Shown to the owner, approved ("Follow 5"), installed: 169 lines against 1,177. The old text is kept word for word as `legacy/CLAUDE-2026-11-30.md`. | ASS-013 section 42 |

### 10.1 First use of the positive control (2026-11-30)

Job 304 on `dl_20261129_code` passed: first tenth -125.6, last tenth +52.2, 8,190 decisions, 16.7 min on `main`. The `defend_the_center` screen on that tree was read only after this pass (ASS-038 4.5).

### 10.2 GPU measurement (owner, 2026-11-29: "yes look into the GPU after this screen")

**Finding before measuring.** The reference-test runs were thought to be CPU runs. They are not.
- The loop picks CUDA whenever a GPU exists (`developmental_loop.py`, `self.device = cuda if available`). The harness's `PORT_DEVICE` is ignored, and `result.json` reports it wrongly as `cpu`.
- So every run on `main` used its RTX 5050. That includes every `defend_the_center` run and every `basic` calibration run; only two `my_way_home` runs, which ran elsewhere, used the CPU.
- That GPU is why `skybot` and `node1`, which have none, are 6 to 9 x slower.
- Rule: never mix GPU and CPU nodes inside one comparison.

**Measurement.** Slurm job 320, `rw/gpubench.sbatch`, measures only and changes nothing. The paid `hybrid` posctl harness ran on `basic`, with k copies at once on `main`. The rate is decisions per second from the first to the last episode, so start-up is excluded.

| Level | Rate per copy (decisions/s) | Total (decisions/s) | Peak RAM per copy | Peak VRAM, total | Mean GPU use |
|---|---|---|---|---|---|
| GPU, k = 1 | 8.35 | 8.35 | 3.57 GB | 1.09 GB | 25 % |
| GPU, k = 2 (today's setting) | 7.62 | 15.2 | 3.55 GB | 2.17 GB | 69 % |
| GPU, k = 3 | 6.67 | 20.0 | 3.57 GB | 3.25 GB | 75 % |
| CPU only (`CUDA_VISIBLE_DEVICES=""`), k = 1 | 2.15 | 2.15 | 1.97 GB | 0 | 0 |

**Reading:**
- On `main`, one GPU run is 3.9 x faster than the same run on `main`'s CPU.
- A third run at once raises total throughput by 31 % (15.2 to 20.0 decisions/s). Each run slows by about 12 %.
- The GPU is far from full: 3.3 of 8 GB, 75 % use.
- The limit is memory. Slurm keeps 2 GB of `main` for the system (`MemSpecLimit=2048`), which leaves 12,952 MB for jobs. Today's jobs ask 5,000 MB each, so only two fit.
- A 16,384-decision run reached about 4.1 GB of RAM by its 28th minute, as its replay grows. Three such runs would need about 12.6 GB or more, at the edge of what the node can hold.

**Proposal (not done; the owner decides).** Run three at a time on `main` by asking 4,300 MB per job. That is about 25 % less wall time for a 12-run screen (about 3.6 h down to about 2.7 h).
- Safe now for the 8,192-decision control (3.6 GB peak).
- For 16,384-decision waves, first measure the peak RSS at the end of one run. Alternatively, lower `MemSpecLimit` to about 1.5 GB, which is a host change.
- `skybot` and `node1` stay off these runs: they are CPU nodes, and adding them would mix devices.

**Defect of this measurement, recorded.** The first submission (job 319) omitted `PROBE_OUT`, which `ladder/probe.py` requires. Every copy exited at start-up, about 3 min was lost, and the job was resubmitted as job 320.
- The failed run directory was kept as `runs/gpubench_20261130T0830_FAILED_noPROBE_OUT`.
- Cause: the script was built from `posctl.sbatch` by hand, and that variable was dropped.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-040](ass-040-learned-replay-mix-screen.md): Learned replay mix (IMP-50, smallest version): build, pre-flight and screen
- [ASS-041](ass-041-latent-memory-cue-tmaze.md): Does the world model's latent give the policy memory? The cue T-maze screen
<!-- backlinks:end -->
