# Affective memory: what SkyBot remembers, how it feels, and how boundaries are treated

> **Document control:** [ADR-012](../README.md#decisions) · Decision · **State:** Accepted (owner, 2026-11-11) as design principles for the GOV-030 program; no code yet · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source.** The owner's statements of 2026-11-11, quoted verbatim below, ending with: "Using everything we have discusses about, please write up all of the necessary documents for this project." The theory is [RES-018](../research/res-018-affective-memory-and-learning.md); the teacher is a separate decision, [ADR-013](adr-013-teacher-help-path.md).

## Context

SkyBot's memory is frames and windows selected uniformly or by age; its only long-lived episodic store answers "have I seen this view?" and is never recalled; working memory is wiped at every death by the game's flag; nothing decides what mattered (RES-018 section 2). Lives do not build on each other.

## Decision

1. **The core idea (agreed):** "SkyBot should remember the moments where its expectations broke and its future changed, weighted backwards onto what led there, kept until they stop teaching, and carried across lives."
2. **Emotion is appraisal from SkyBot's own models.** Sources: the environment as perceived, the environment acting on SkyBot, SkyBot acting on the environment (pride, frustration, helplessness), modulated by novelty; plus boredom, memory and other streams. Owner: "Emotions are stemmed from SkyBot interpretation of the environment, the way it influences the environment as well as how the environment influences SkyBot." **No engine-fed body signals:** "being able to be fed health, ammo, being stuck go directly against our main principle of universal."
3. **Good and bad are learned.** "Good and bad ultimately rests on SkyBot's shoulders, we should not be manually guiding. Our choice of environment will do exactly that for us." Our only levers are the environments and the accuracy of the tools for experiencing good and bad. No appraisal channel carries a meaning about any object.
4. **The unit of memory is cause, context, effect and feeling, never frames.** "The idea of the memory is far stronger than frames which are not universal to any situation." Records are latent and object codes; pictures are redrawn by the world model when needed.
5. **Judged after the fact; the policy judges the moment, the world model judges afterwards.** "A memory be judged at the moment sounds like part of the PPO's responsibility, while the world model should be incharge of memories after the fact for a more careful examination."
6. **What a memory is worth is what it taught about causes:** "the error drop when trained on something would be best if we target this error towards failed predictions of casual relationships." Unresolvable randomness is learned as a kind of thing ("static causes static"), not kept as instances.
7. **Memories are reinforced by repetition that confirms them, and must lose their place:** "A memory can and must lose its place at a later date." A memory is demoted when its predictions are repeatedly contradicted or it no longer teaches (the escape path of CLAUDE.md 4.1).
8. **Both learners lean on long-kept memory:** "both world model and policy should be actively utilizing their long-kept memories more than short term memories ... so as long as the model can still learn despite biases."
9. **Recall is by objects, actively, even when only partly similar:** "actively recalled even in not so similar situations. By similar I mean by object similar not by pixel similar."
10. **Working memory survives death; boundaries are experienced, not flagged.** "An agent's working memory must survive death, so the next life literally beings with I just died, there. Absolutely." "It shouldn't be closer to a flag, it should be the sudden nonprompted change of the screen which triggers confusion and curiosity." The done flag stays with the evaluator; training and acting treat boundaries the same.
11. **Rumination on the important failures:** "biasing the dreaming to be of its most important failures and their relationship to the current moment is very important too."
12. **Emotion changes learning in the moment:** "Emotion should 100% change how SkyBot learns in the moment." Every modulation is bounded and decays; none may freeze learning or action.
13. **Helplessness switches mode:** stop and think, backtrack, ask for help; asking matters most early and tapers as thinking and backtracking improve ([ADR-013](adr-013-teacher-help-path.md)).
14. **A curriculum from the simplest worlds:** "starting SkyBot from the most simple environments (frame wise and object wise) imaginable with as minimal actions then slowly and surely working the way up when prediction error reaches a low value." A stage is passed on causal prediction with information in the latent, never by reward.
15. **Built-in salience must be universal.** "Perhaps SkyBot does need a few salience signals at birth ... these signals cannot be environment specific." Each built-in channel passes [ADR-011](adr-011-innate-capacities-and-diagnostic-reward.md)'s test.

16. **SkyBot's own emotion becomes its reward** (owner, 2026-11-11: "Have SkyBot's own emotion signal become the reward", answering GOV-030 Q-3 after Phase 0 showed the ordinary reward is the first gap). Pay is derived from the appraisal channels of SkyBot's own models, never from the evaluator; each channel is validated on known truth before it pays (GOV-030 Phase 2), and the replacement of today's pay is an A/B.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Keep uniform replay, add more capacity | Keeps everything lightly, nothing deeply; lives still do not build (RES-018 I-3). |
| Prioritised replay by raw surprise | The noisy-TV trap; an overconfident model makes it worse (RES-018 I-4). |
| Keep the reset at death (DreamerV3 `is_first`) | A declared rule; the opposite of lives that build. Kept only as the control arm. |
| Frame-level memories with a salience score | Not universal across worlds; no cause or effect to recall by. |
| Hand-written emotions ("monster = fear") | Declared meaning; ruled out by the owner ("Ignore the happiness at a mob thing, that was biased of me"). |

## Consequences and limits

- The object model becomes foundational; MEM-1b with objects (GOV-029 PR-5) is a prerequisite.
- The critic and the world model's calibration must be repaired before signals built on them are trusted.
- Removing the done flag from learning changes the value function to a continuing one; it is an A/B, not a default change.
- Program evidence keeps every existing rule: one difference per stage, default off, five seeds with the amended floor (ASS-007 Amendment 10), from `main`.

## Related records

[RES-018](../research/res-018-affective-memory-and-learning.md), [ADR-013](adr-013-teacher-help-path.md), [ARC-011](../architecture/arc-011-affective-learning-architecture.md), [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md), [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md), [ADR-011](adr-011-innate-capacities-and-diagnostic-reward.md).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-038](../assurance/ass-038-reward-repair-quick-ab-protocol.md): Reward repair: quick A/B protocol
- [ADR-014](adr-014-two-learning-systems.md): Two learning systems: a fast learner that acts directly, in front of the slow one
- [ADR-018](adr-018-care-of-the-permanent-brain.md): The care of SkyBot's permanent brain
<!-- backlinks:end -->
