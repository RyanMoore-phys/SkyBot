# What built-in capacity is allowed under "learned, not declared", and the diagnostic reward exception

> **Document control:** [ADR-011](../README.md#decisions) · Decision · **State:** Accepted (owner, 2026-11-01), all clauses, with the recommended rulings · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source:** drafted on the owner's request of 2026-11-01 and accepted by the owner the same day ("Accept ADR-010 and ADR-011 ... Follow your recommended"): self-preservation allowed and tested, the discarded-brain positive control allowed, the random floor run. Both reviews raised this boundary: no learner begins with no assumptions (architecture, temporal continuity, access to actions, an optimiser), and the achievable principle is the absence of supplied game-specific meaning. The standing rule ([GOV-008](../governance/gov-008-human-like-learning-motivation.md) section 4, principle 1) can be changed only by the owner, and this record does not change it. It records the owner's reading where [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) needs a reading.

## Context

Convolution, recurrence and FiLM are already inductive biases, and the flow head already assumes that motion explains frames. Humans arrive with motion detection, sustained motor commitment and aversion to harm, and nobody calls those declared knowledge of a game. Several proposals in [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md) sit at this edge. Separately, a positive control ([ASS-027](../assurance/ass-027-learning-ladder-protocol.md) rung 4) would pay the agent from evaluator state, which [ADR-002](adr-002-evaluator-state-is-not-a-learning-input.md) forbids for a learning input.

## Decision

1. **Test for a built-in capacity.** Allowed if it is (a) the same in every game, (b) free of game-specific meaning, names, goals or rules, (c) free of engine state, (d) something the agent can learn to overrule or weaken, and (e) tested behind a switch.
2. **Applying the test.**

| Capacity | Package | Proposed status | Note |
|---|---|---|---|
| Motion channel or correlation layer | WP-44 | Allowed | Capacity |
| Action persistence with a learned hold | WP-38 | Allowed | The rate is learned; the cap guarantees a way out |
| Heavy-tailed starting durations | WP-38 | Allowed | A starting point, overruled by learning |
| Button babbling at first contact | WP-46 | Allowed | Ends by itself; uses only the agent's own counts |
| Effect signatures of actions | WP-46 | Allowed | Measured from the agent's own experience |
| Reach and goal sampling from own past views | WP-50 | Allowed | Goals are the agent's own |
| Slow novelty scale, lifelong multiplier | WP-39 | Allowed | Numeric form of an existing drive |
| Influence and progress drives | WP-48 | Allowed | Same class as existing curiosity; no meaning |
| **Self-preservation value** (a longer life is better) | WP-57 | Allowed and tested (owner, 2026-11-01) | One built-in drive. What threatens life is earned, but that it matters is given; all motivation assumes some drive |
| A supplied list of objects, rooms, enemies or rewards | none | **Refused** | Declared meaning |

3. **Diagnostic exception to ADR-002.** Evaluator score may be fed as reward **only** in a stage whose brain is discarded and whose name marks it diagnostic, purely to learn whether the machinery can learn. A test fails if such an arm can resume from or write to a kept brain. Its results are never program evidence and never promote anything. Allowed (WP-33).
4. **Random floor.** The reference declined on 2026-10-22 runs now, because the positive control needs it (owner, 2026-11-01).

## Alternatives considered

| Alternative | Why not |
|---|---|
| No built-in capacity beyond what exists | Holds a line already crossed by architecture; persistence may be needed for any held-action skill, and it would have to emerge from a dithering policy |
| Treat all human innate structure as allowed | Opens the door to declared meaning (face detectors, danger lists) |
| Positive control through a separate policy only | Would not test this learner |
| Offline planted reward only | Already done (ASS-003); it cannot show that the online loop works |

## Consequences and limits

"Learned, not declared" stays in force and the owner's reading governs. Clause 1 is a reviewable test, not a licence. A capacity that transfers only by accident of two games' shared camera remains a limit of that evidence. The word "innate" here means built before the first experience, with no claim about biology.

## Related records

[GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md), [RES-013](../research/res-013-learning-loop-component-designs.md), [ASS-027](../assurance/ass-027-learning-ladder-protocol.md), [ADR-002](adr-002-evaluator-state-is-not-a-learning-input.md), [GOV-008](../governance/gov-008-human-like-learning-motivation.md), [RES-007](../research/res-007-hard-and-deferred-differences.md).

*Note (2026-11-02, appended; the decision is unchanged).* RES-015's arms read clause 3 and clause 4 this way, on the owner's instruction of 2026-11-02 to queue those tests: a fixed state-blind action mix is a variation on the random floor; shuffled advantages and a held-back policy use no evaluator state at all, and sit under the same guard so they cannot reach a kept brain; the paid arms pay evaluator **damage** instead of kills, still evaluator score under clause 3. **Not covered, and not built:** evaluator state as a policy INPUT, such as an oracle arm testing a policy with perfect perception. That would need the owner's ruling.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md): Cold audit of the default path, and the reference test
- [ADR-012](adr-012-affective-memory-principles.md): Affective memory: what SkyBot remembers, how it feels, and how boundaries are treated
- [ADR-013](adr-013-teacher-help-path.md): A teacher outside the brain: help that suggests, never states
- [ADR-015](adr-015-human-artificial-intelligence-developmental-path.md): Human Artificial Intelligence: SkyBot follows the path of human development
- [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md): PPO investigation and the policy-learning improvement register
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
