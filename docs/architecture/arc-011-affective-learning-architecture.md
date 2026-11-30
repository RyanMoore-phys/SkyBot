# Target structure of affective memory and learning

> **Document control:** [ARC-011](../README.md#architecture) · Architecture / target design · **State:** Proposed 2026-11-11; describes intent, not the implemented system · **Custodian:** Repository maintainer · Revision history: Git.

The theory and the reasons are [RES-018](../research/res-018-affective-memory-and-learning.md); the principles [ADR-012](../decisions/adr-012-affective-memory-principles.md) and [ADR-013](../decisions/adr-013-teacher-help-path.md); the steps [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md). This record fixes the parts, what each consumes and produces, and where each attaches to today's loop, so that every package in GOV-030 has a defined interface. It extends [ARC-010](arc-010-target-learning-loop.md) (wake and sleep); it does not replace it.

## 1. The loop today (short)

Environment -> encoder -> RSSM (`h`, `z`) -> PPO policy -> action. Replay ring -> world-model training. Pay = episodic novelty + imagination + learning progress (+ optional drives). Dreams from replay. Working memory reset at the game's done flag. Details: RES-018 section 1.

## 2. The target, in one picture

```text
             senses (pixels, sound)                 teacher (outside the brain, ADR-013)
                     |                                   | suggestion (actions), pointing (attention map)
                     v                                   v
  +------------- PERCEPTION ---------------+     +---- HELP CHANNEL ----+
  | encoder -> RSSM h,z (no reset at death) |<----| pointing channel     |
  | slots (objects) -> object dynamics      |     | suggestion executor  |
  +------------------+----------------------+     +----------^-----------+
                     | latent, slots, predictions             | call (reflex, then learned action)
                     v                                        |
  +------------- APPRAISAL ----------------+                  |
  | S sensory surprise (precision-weighted) |                  |
  | V value surprise (critic TD error)      |---- helplessness detector (K low, future flat)
  | C consequence (predicted future change) |                  |   -> mode: think | backtrack | ask
  | K control  N novelty  B boredom          |                  |
  | R recall (anticipation)  O others        |                  |
  +---+---------------+----------------+----+                  |
      | arousal,       | tags           | modulation            |
      | valence        v                v                       |
      |      +---- EVENT MEMORY ----+   learning rate, sample weight,
      |      | tag buffer (fading)  |   exploration, attention (bounded, decaying)
      |      | candidates           |
      |      | deep store: events   |<--- consolidation ("sleep"): world model judges
      |      |  (context, cause,    |     learnability on causal predictions; merge,
      |      |   effect, feeling)   |     demote on contradiction, fold chaos into kinds
      |      +--+--------+------+---+
      |   recall|  rehearsal|  dream seeds
      v         v          v      v
   POLICY (PPO + memory read)   WORLD MODEL (broad replay + opinionated share)   DREAMS (rumination)
```

## 3. Parts

| Part | Consumes | Produces | Attaches to (today) | Switch (proposed) |
|---|---|---|---|---|
| **P1 Calibrated perception** | frames | `h`, `z`, a predicted uncertainty per prediction | `rssm.py` (learned precision, WP-24 of GOV-019) | `world_model.precision` |
| **P2 Objects** | encoder feature map | slots, object-dynamics predictions, per-slot change | `slots/attention.py`, `world_model/object_dynamics.py` (OC-1, OC-2) | `slots.enabled`, `world_model.object_dynamics` |
| **A Appraisal** | P1 errors and uncertainty, critic TD error, life value, action effect, novelty, learning progress, recall | per-step channels S, V, C, K, N, B, R, O; arousal (magnitude) and valence (sign) | new `affect/appraisal.py`, called once per step from ONE helper used by both stepping bodies (CLAUDE.md 4.2) | `affect.appraisal` |
| **E1 Event segmentation** | S spikes, P2 change | event boundaries (no done flag) | `affect/events.py` | `affect.events` |
| **E2 Tag buffer** | per-step context, arousal | fading tags on recent moments; capture on a later spike | `affect/events.py` | same |
| **E3 Deep store** | captured candidates | event records: context (slot set + latent summary), cause (action or slot change), effect (slot or latent change, consequence), feeling (appraisal then and after), counters (confirmations, contradictions, last taught) | new `memory/event_store.py`; persisted with the brain | `memory.events` |
| **E4 Consolidation** | candidates, world model | keep, merge, demote or fold-into-kind decisions by causal learnability | the sleep phase of ARC-010, or between segments | `memory.consolidate` |
| **E5 Recall** | current slots and latent | k recalled events by object similarity (including partial matches) | `memory/event_store.py` | `memory.recall` |
| **U1 Policy memory read** | recalled events | an attention read added to the policy input | `policy/actor_critic.py` | `policy.memory_read` |
| **U2 Opinionated rehearsal** | deep store | a share of world-model batches drawn from event contexts (latent rehearsal, as the lifelong store's latent archive does) | `replay_buffer.py`, `lifelong_memory.py` | `world_model.event_rehearsal` |
| **U3 Anticipation** | recalled events | channel R: the change the recalled event predicts here | A | `affect.recall_channel` |
| **B1 Working memory across death** | sensed discontinuity (the done flag stays with the evaluator) | no reset of `h`, `z` in acting and in training | `developmental_loop.py` acting; `rssm.py` `cross_episode` | `world_model.carry_across_death` |
| **B2 Continuing value** | pay without terminals | a value that does not stop at death | `policy/actor_critic.py` | `policy.continuing` |
| **D Rumination** | deep store, current slots | dream starts weighted by salience x relevance; counterfactual action sequences | dream actor | `dreams.seed_from_events` |
| **M Modulation** | arousal, valence | per-sample learning weight (world model, PPO), entropy coefficient, attention bias, tag strength; each bounded and decaying | loop | `affect.modulation` |
| **H1 Helplessness detector** | K, C trend, novelty, learning progress over a time window | helpless or not; the self-rescue record | A | `affect.helplessness` |
| **H2 Stop and think** | world model | an action sequence chosen from imagined alternatives that predict change | planner over the RSSM | `remedy.think` |
| **H3 Backtrack** | deep store (high-K contexts), recent action history | a route back toward a remembered situation where actions worked | `remedy/backtrack.py` | `remedy.backtrack` |
| **T1 Help channel** | a call | a waiting period, then a suggestion executed through the action interface, and a pointing map on its own input channel | `teacher/channel.py`, the policy input | `teacher.enabled` |
| **T2 Teacher backends** | frames; evaluator knowledge (engine backend only) | suggestion, point | `teacher/backends/{null,placebo,engine,local}.py` | `teacher.backend` |
| **T3 Asking** | H1, competence | reflex calls (fading); a universal call action in the action space | action-space growth (function-preserving) | `teacher.reflex`, `teacher.call_action` |
| **T4 Taper** | self-rescue rate, causal prediction score | wait length, allowance per hour | `teacher/channel.py` | `teacher.taper` |
| **C Curriculum** | worlds L0 to L5, graduation instrument | the next world when the current one is learned | `tools/curriculum.py` over the portability harness | campaign stages |

## 4. Interfaces that must hold

- **Universality.** Every part reads only what any player has: pixels, sound, its own actions and its own models. The evaluator's engine data never enters the brain. The `engine` teacher reads it outside the brain and outputs only actions and a point (ADR-013).
- **One helper, two bodies.** Every per-step computation is one function called from `_run_episode_parallel` and `_collect_segment` (grep count 2; CLAUDE.md 4.2).
- **No frames in memory.** E3 stores latent and slot codes only. A test fails if any record holds a pixel array.
- **Training and acting agree on boundaries.** If acting carries `h` across a death, training does too (B1), and the reverse.
- **Effects are counted.** Every switch prints a segment line with its effect (records formed, recalled, used; calls, waits, suggestions executed), and every dry-run check asks for that effect (change-preflight rule 3).
- **Bounded modulation.** Every multiplier from M has a hard range and a decay to 1; a contract shows it cannot hold learning or action at zero.
- **Help is not pay.** No teacher output enters any reward; a contract shows pay is identical with the channel on and off for the same transitions.

## 5. What stays

The RSSM and PPO remain the learners. The replay ring remains the broad stream. MEM-1, MEM-1b's sampling, the tail guard and the lifelong store remain options. Episodic novelty remains until the appraisal channels replace it by A/B. The evaluator, the campaign and the claim rule remain the measurement.

## 6. Compatibility

Every part is default off; with all switches off the brain is byte-identical to today. Checkpoints gain new components (event store, call action), each restored through the resume pre-flight's shape check or started fresh. Action-space growth for the call action is function-preserving: the new logit starts where the old action distribution is unchanged to within a stated tolerance.

## 7. Limits

This is a target. P1, P2, the critic behind V, D and the dream gate depend on repairs not yet proven. If a foundation fails, the parts above it are re-planned (GOV-030 section 2).

## 8. Related records

[RES-018](../research/res-018-affective-memory-and-learning.md), [ADR-012](../decisions/adr-012-affective-memory-principles.md), [ADR-013](../decisions/adr-013-teacher-help-path.md), [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md), [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md), [ARC-010](arc-010-target-learning-loop.md).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [GOV-021](../governance/gov-021-learning-loop-repair-plan.md): Implementation plan: repairing SkyBot's learning loop (WP-30 to WP-61)
<!-- backlinks:end -->
