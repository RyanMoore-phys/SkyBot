# Two learning systems: a fast learner that acts directly, in front of the slow one

> **Document control:** [ADR-014](../README.md#decisions) · Decision · **State:** Accepted (owner, 2026-11-17); built behind a default-off switch ([GOV-032](../governance/gov-032-fast-learner-plan.md)) · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source.** The owner, 2026-11-17 (verbatim): "This fast learner should act directly." Then: "go with your recommendations, build it in parallel. Make sure to build out the docs. I want this fast learner to draw its values in the same way that humans do (from their experiences ...)."

## Decision

1. SkyBot learns with **two systems at once**, joined by consolidation:
   - a **fast learner** (the hippocampus's role): episodic, no gradients, learns from one experience and **acts directly**;
   - a **slow learner** (the neocortex's role): the world model and the policy, trained by gradient descent on a balanced, consolidated mix.
2. The fast learner's **values are drawn from experience**: what followed an action, in SkyBot's own felt currency (the change of log v, its predicted remaining life), completed at a short horizon by the slow learner's prediction; a death is written at once. Further appraisal channels join the value only after each is validated against truth (ADR-012 clause 16).
3. **Who acts is earned, not declared**: the fast learner acts only while its predictions of outcomes beat the slow learner's expectation, and keeps a share of decisions for the slow policy (curiosity).
4. **PPO stays as the slow habit learner** (the basal ganglia's role in the analogy). Fast decisions reach it only through the existing explore channel, with the policy's own log-probability and the importance weight min(1, pi(a)) (RES-015 IMP-41/42), so its maths is unchanged. Consolidation (the fast learner teaching the slow policy and world model) is a later package (GOV-032 section 4).
5. This **amends GOV-030 AF-14**: "an attention read over recalled events added to the policy input" (advisory) is replaced by the fast learner acting directly; AF-15 rehearsal becomes consolidation from fast into slow.

## Why

Gradient descent on one dense network, with one learning speed and a changing stream, forgets and learns new things slowly; the measured causes so far were the data mix and the reward (GOV-025, GOV-030 section 9.0). Brains add a fast episodic system whose memories do not overwrite one another and are replayed into the slow system. A fast learner is the most direct route to "lives build on each other", which no run has shown.

## Consequences

- The fast learner is only as good as its keys: it compares situations in the slow learner's latent. Key quality and key drift are measured (ASS-036).
- One-shot learning also learns coincidences: earned trust, the eps share and later AF-11 demotion are the defences.
- Memory grows: bounded capacity now, consolidation later.
- Acting directly changes the data PPO sees; the importance weights correct it, and a dry run checks the fast learner actually acts.

## Related records

[GOV-032](../governance/gov-032-fast-learner-plan.md), [ASS-036](../assurance/ass-036-fast-learner-protocol.md), [ADR-012](adr-012-affective-memory-principles.md), [GOV-030](../governance/gov-030-affective-learning-implementation-plan.md), [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md).
