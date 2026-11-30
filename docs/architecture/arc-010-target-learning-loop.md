# Target structure of the learning loop

> **Document control:** [ARC-010](../README.md#architecture) · Architecture / target design · **State:** Proposed; describes intent, not the implemented system; [ARC-001](arc-001-architecture.md) and [ARC-002](arc-002-flow-maps.md) describe today · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-01. **Plan:** [GOV-021](../governance/gov-021-learning-loop-repair-plan.md). **Designs:** [RES-013](../research/res-013-learning-loop-component-designs.md). **Why:** [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md), [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md). Nothing here is built. It is a direction that later evidence may change; every part stays behind a default-off switch until a result supports it.

## 1. The loop as it runs today

```
Real game ──frames, actions──▶ RSSM ──latent──▶ PPO ──▶ action
                                │                ▲
                                │                └── reward: mostly novelty terms
                                ▼
                     dream actor (mode rollouts, reward head at 0) ─X─▶ distillation latched off
```

Measured limits: 17 policy updates an hour, about 91 % of uniform, an action draw about every 220 ms, no exit in about 1,350 stream-hours, and no transfer visible from source training (ASS-016).

## 2. The target

```
                            WAKE (acting, real time)
 Real game ─▶ encoder + motion ─▶ RSSM (rate-priced) ─▶ policy (hold, effect-embedded actions) ─▶ action
      │                 │                                    ▲
      │                 └── news-only decoding               │ fast intuition
      ▼                                                      │
 replay + memory ── retrieval into the prior                 │
      │                                                      │
      ▼                     SLEEP (separate process, idle GPU)
 world-model trainer ──▶ inference copy ──▶ sampled short branches from real states
                                                │
                     drive head (real intrinsic labels, detached) ──▶ dream actor, goal achiever
                                                │
                     counterfactuals, all-action values, few-simulation search
                                                │
                                validated decisions only ──▶ distil into the policy

 EVALUATOR (never feeds back): ladder measures, view reach, ladders, checkpoints
```

## 3. Principles of the shape

1. **Belief stays stochastic; action becomes decisive.** The prior keeps real uncertainty. A stable ranking of actions across sampled futures earns confident behaviour. A determinate action does not need a determinate model.
2. **The latent pays for news.** Static content comes from the previous frame; bits are priced; surprise can be read.
3. **Causal knowledge comes from the agent's own interventions.** The action is known, so it can be compared with what would have happened. The result is a model's estimate, kept revisable.
4. **Fast and slow learning are separate.** Retrieval handles the once-seen; gradient descent consolidates the recurrent.
5. **Provenance is structural.** Real, predicted and imagined signals are kept apart, and imagined bonuses never become training labels.
6. **The evaluator never feeds back.**

## 4. Processes (proposed, subject to WP-31)

| Process | Runs | Priority | If it dies |
|---|---|---|---|
| Acting | Streams, inference, storage | Highest; bounded latency | Today's behaviour: supervisor, heal |
| World-model trainer | As `async_wm` today | Middle | Today's behaviour |
| Sleeper (new) | Dreams, drive head, search, distillation proposal | Lowest; yields GPU on pressure | Acting continues on the last published policy; bounded restart |
| Evaluator and diagnostics | Between runs or read-only | Off the learning path | No effect on learning |

**Publication.** The sleeper proposes; a small published actor delta is applied between segments so that the live policy is never written mid-decision. A separate sleeper must not hold the world-model lock during acting.

**Memory budget.** About 3.4 of 8 GB VRAM in one snapshot. The sleeper's rollouts use no decoder, so a tiny latent batch should be small. **Unmeasured until WP-31 and WP-40.** Under pressure, [ADR-005](../decisions/adr-005-compute-pressure-order.md)'s order applies.

## 5. What stays

The RSSM family (RES-011 7a); PPO as the on-policy learner unless evidence says otherwise; the replay buffer and its budget; real-time credit; the sensor bus and the RED guard; the game interface and onboarding standard ([ARC-005](arc-005-game-onboarding-standard.md)); checkpoints; the decoder in the tree (ADR-009 4). One brain for all games ([ADR-001](../decisions/adr-001-shared-universal-brain.md)).

## 6. Compatibility

A rate change keeps shapes, so a resumed checkpoint keeps its weights but sits in a new regime; comparisons start fresh. Effect-embedded actions change the policy's input and need a fresh or carried policy, the known cost of Stage D. Growth refuses new packages by name until it supports them.

## 7. Limits

This is a synthesis of hypotheses. Each part could fail on its own, and interactions are unknown. The diagram does not show the many existing infra drives; several may later be removed if unused. Nothing here establishes that the target loop can learn wood-chopping within an hour.

## 8. Related records

[GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md), [RES-013](../research/res-013-learning-loop-component-designs.md), [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md), [ARC-001](arc-001-architecture.md), [ARC-002](arc-002-flow-maps.md), [ARC-005](arc-005-game-onboarding-standard.md), [ADR-001](../decisions/adr-001-shared-universal-brain.md), [ADR-005](../decisions/adr-005-compute-pressure-order.md), [ASS-016](../assurance/ass-016-ab00-final-and-fresh-control.md).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ARC-011](arc-011-affective-learning-architecture.md): Target structure of affective memory and learning
<!-- backlinks:end -->
