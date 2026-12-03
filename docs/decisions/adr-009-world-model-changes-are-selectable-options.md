# World-model objective and structure changes are selectable options

> **Document control:** [ADR-009](../README.md#decisions) · Decision · **State:** Proposed (owner request 2026-10-28; becomes Accepted when the owner confirms the plan in GOV-019 section 9) · **Custodian:** Repository maintainer · Revision history: Git.

**Decision source:** the owner, 2026-10-28: draft the improvements to the world model's math and structure (a sound KL balance, a JEPA-style target, predictive-coding inference,
precision, a time hierarchy, objects), "so long as the tests prove it works", and "follow correct formatting and motivation for such changes".

## Context

[ADR-007](adr-007-two-selectable-world-model-cores.md) kept two latent cores in one tree until a comparison decides. The proposals in
[RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md) touch more of the world model than the latent core: the loss, the sampler, the target of prediction,
the recurrence. The program's rules are one difference at a time ([GOV-008](../governance/gov-008-human-like-learning-motivation.md)), a behaviour claim only from five positive seeds
([ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md)), and no change to the default without evidence. The same history that produced those rules (a collapsed latent that read as healthy, 2026-10-17) applies directly to these changes.

## Decision

1. **Every change is its own default-off key under `world_model.*`** (or a new `world_model.<package>` block). Absent or off reproduces today's model exactly: the same graph, the same parameters, the same checkpoints.
2. **The defaults do not change without a superseding record** that cites a passed pilot ([ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md) stage 1) and a five-seed A/B (stage 2). The RSSM objective as it stands is the baseline arm of every comparison.
3. **One package per stage.** A pilot or A/B arm differs from its baseline in one package only. WP-20 (predictive-coding core) and WP-22 (latent-prediction target) both touch the embedding path and are never in the same arm.
4. **The pixel decoder stays.** Whatever the objective, a decoder remains in the tree, trained either as today or, in a lead mode, as a *detached probe* whose gradient stops at the latent, so that open-loop error, the viewer and every pixel-based test keep working in every mode.
5. **Anti-collapse is a requirement, not an option.** Any package that removes or reduces a pixel signal must carry a measured guard against representation collapse, and its pilot must include the falsifier arm (the guard off) that is expected to collapse.
6. **The first form of a hierarchy does not widen the policy's input.** The policy reads `[h, z]` today; widening it forces a fresh policy (Stage D growth notes in `CLAUDE.md`). A slow state may condition the world model and imagination only, until a separate package, with its own test, decides otherwise.
7. **Checkpoints record the options** in `world_model_arch.json`. A checkpoint without the keys is the baseline. Options that add tensors are refused at resume by shape (the existing pre-flight), never partially loaded.
8. **Guards need an escape** ([CLAUDE.md](../../CLAUDE.md) section 4.1). A controller that raises or lowers a weight, or a gate that opens a slow update, states what re-opens it and has a bound it cannot leave.

9. **Diagnostics that read the model feed nothing.** A score or head that describes the model (a confidence score, an uncertainty estimate, a probe) is trained with stop-gradient into every shared parameter and is read by no policy, curiosity, reward, dream or replay path. Using one to gate, discount or penalise anything requires a superseding record. (Owner, 2026-10-29: the confidence scores of WP-28 are outputs only; the gate, the safety trigger and the imagined-reward penalty were declined.)

## Alternatives considered

- **Change the default objective directly.** Rejected: nothing about these changes is proven on this system, and the last unverified default (a mean-reduced reconstruction) cost a whole experiment series.
- **A new model class per idea.** Rejected for the same reason ADR-007 subclassed: parallel classes drift. Options are branches inside the existing classes, behind keys.
- **Replace pixel reconstruction at once.** Rejected: it removes the only signal known to keep small objects, and removes the telemetry that detects collapse. The owner's aim (2026-10-29) is a decoder-free latent target; it is reached stepwise (`aux`, `lead`, `free`), each step gated.
- **Replace the RSSM by another model family (TD-MPC2).** Considered and not adopted (owner, 2026-10-29; RES-011 section 7a).

## Consequences and limits

- More switches to keep green; each package adds a test suite that fails if its off-state is not byte-identical to the baseline.
- The pilot harness (offline, fixed data, same batches) is reused from [GOV-016](../governance/gov-016-predictive-coding-core-plan.md) section 5; no new evidence class is created.
- **First use (2026-10-29):** WP-21 was built under this record; the five options are default-off and the suite asserts the off-state is bit-identical ([GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) section 11a).
- **Clause 9 in use (2026-10-29):** WP-28's confidence heads read `sg[h]`, are trained on detached targets, draw their random masks from their own generator and are not computed in the acting path; the suite asserts that the model's gradients equal the gradients without them ([GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) section 11e).
- **This record authorises drafting and, on the owner's instruction, building and testing.** It authorises no promotion and no change to a live run.
- Compute follows [ADR-005](adr-005-compute-pressure-order.md): a package that needs more compute is first tried at a smaller size.
- Growth ([GOV-016](../governance/gov-016-predictive-coding-core-plan.md) notes) does not support options that add recurrent levels until a growth rule is written for them; the growth tool refuses them by name.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md): RSSM experiment program: preregistered comparison and adoption protocol
- [ADR-010](adr-010-learning-evidence-is-read-bottom-up.md): Learning evidence is read bottom-up, and behaviour hours follow lower evidence
- [GOV-021](../governance/gov-021-learning-loop-repair-plan.md): Implementation plan: repairing SkyBot's learning loop (WP-30 to WP-61)
- [GOV-026](../governance/gov-026-object-centric-latent-dynamics-plan.md): Object-centric dynamics alongside the latent: plan and record
- [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md): PPO investigation and the policy-learning improvement register
<!-- backlinks:end -->
