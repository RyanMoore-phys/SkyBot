# Object-centric dynamics alongside the latent: plan and record

> **Document control:** [GOV-026](../README.md#governance) · Governance / implementation plan and execution record · **State:** OC-1 built 2026-11-07 behind default-off switches, its suite passes locally (10 contracts); staging on `main` recorded in ASS-013 section 24; no result yet; no default changed; OC-2 to OC-6 planned, not built · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-07. **Owner instructions:**
- "how does our current world model code and setup handle edge cases and generalizations? … It would be nice for our world model to not only use latent-space byt also object-centric at the same time?" (2026-11-06; answered without changes)
- "Build the slot-alongside-latent option behind a switch. Lets try to expand towards both latent space and object-centric dynamics at the same time for what the model should look like once we are finished. To get there please draft documents, implement changes, create appropriate tests on main to verify functionality and the likely cost for the wm with this new structure. … Explore the cost of this model as well as if it is aligned with the projects goal when implementing and suggesting. Do some research, report back your thoughts before implementing, then simply start" (2026-11-07)

**Research and fit:** [RES-017](../research/res-017-object-centric-latent-dynamics.md). **Protocol and predictions:** [ASS-032](../assurance/ass-032-object-centric-dynamics-protocol.md). **Decisions it keeps:** the RSSM stays (owner, 2026-10-29); one difference per change ([ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md)); only learned, universal signals (owner, 2026-11-04); the compute order ([ADR-005](../decisions/adr-005-compute-pressure-order.md)).

## 1. The end state

```
frame -> encoder -> feature map --+--> RSSM: h(t), z(t) ........ the scene, its uncertainty, the context
                                  |       ^ reads slot summary (OC-5)
                                  +--> slots S(t) (SAVi, flow target, identity + presence)
                                          |  dynamics: S_hat(t+1) = S(t) + f(S(t), h(t), a(t))   (OC-1)
                                          v
             policy and imagination read [h, z, slot summary]  (OC-4); imagination rolls both forward (OC-6)
```

Both representations learn from the same frames. Neither is declared: objects are what moves together (flow), and the latent is what predicts the frame. The RSSM keeps the stochastic future (SOLD, with slots only, is weak on simple control); slots carry instances and interactions (a single global latent cannot express "two trees, one near").

## 2. Phases

| ID | Package | Switch | Kind | Judged by | State |
|---|---|---|---|---|---|
| OC-1 | Object dynamics: a transformer over K slot tokens, an `h` context token and an action token predicts the next slots (residual, starts as copy); SOLD's loss in this model's space (predicted against inferred next slots, plus the flow decoded from the predicted slots); read-outs `od_vs_copy`, `slots_used`, `slot_peak` | `world_model.object_dynamics` (`mode: probe` or `joint`), needs `slots.enabled` | probe = measurement (the rest of the world model learns exactly the same; contract C); joint = learning change | Suite, cost bench, pilot, dry run (ASS-032) | **Built, queued** |
| OC-2 | Slots seeded in training from the peak of the mover residual (what the agent's own motion does not explain), as the module was designed | `slots.seed: mover` | Learning change (slots) | A/B on slot binding (M-1, M-2) | Planned |
| OC-3 | Object probes: occlusion persistence (a slot keeps its identity through a short occlusion), counting (slots used against movers seen), per-slot prediction error over k steps | tool, evaluation only | Measurement | Their own contracts | Planned |
| OC-4 | The policy (and the critic) read a pooled slot summary next to `[h, z]` | `policy.slot_input` | Learning change (policy input width grows; a stored policy of the old width starts fresh) | A/B, five seeds | Planned |
| OC-5 | The RSSM reads the slot summary (prior and posterior get it as input) | `world_model.latent_reads_slots` | Learning change (the latent's math) | Pilot gates, then A/B | Planned |
| OC-6 | Imagination rolls the slots forward with OC-1's dynamics next to the latent | `imagination.object_rollout` | Learning change | A/B | Planned |

Order: OC-1 measures whether the slots are predictable and what it costs. OC-2 and OC-3 come before anything reads the slots, because a model that reads bad slots learns from noise (planning success tracks slot quality at r = 0.96, RES-017). OC-4 to OC-6 each wait for the evidence before them, and for the owner naming them.

## 3. What OC-1 changes, file by file

- `developmental_ai/world_model/object_dynamics.py` (new): `ObjectDynamics`, `parse`, `slot_usage`. It logs `object dynamics: updates N mode M od_vs_copy …` every 200 updates (the live trainer prints few world-model numbers).
- `developmental_ai/world_model/rssm.py`, five small hooks:
  1. the constructor argument;
  2. building the module after the slots, under `torch.random.fork_rng` so it does not shift the initialisation of later modules; it refuses to build without slots;
  3. its own optimisation group in probe mode (`_optimization_groups`), so its gradients never change the learner's clip factor;
  4. collecting slots in the existing slot loop and computing its loss after it;
  5. the loss and read-outs in the totals.
- `developmental_ai/slots/attention.py`: the flow decoding moved into `SAViSlots.decode(slots, detach_params=False)`; `step` calls it (same arithmetic, contract G). With detached weights, the probe trains through the decoder without the decoder learning from it.
- `developmental_ai/core/developmental_loop.py`: one constructor argument.
- `configs/universal.yaml`: `world_model.object_dynamics`, enabled false.
- `tools/compute_bench.py`: variants `slots`, `slots_od` (drift against `slots` on the learner's losses only), `slots_od_joint`; a read-out curve every 250 steps; a dry-run check key `object`.
- `tools/object_program.py` and one hook in `tools/campaign.py`; the board category "Object-centric world model"; the driver-release lists.
- `tests/world_model/_object_dynamics_smoke.py` (new): 10 contracts.

## 4. Rules

One difference per arm; default off; probe mode must leave learning unchanged (contract C) or it is not a probe; nothing reads the slots before their quality is measured; no labels and no cues; each later phase is named by the owner; evidence from `main` only.

## 5. Record

**2026-11-07, OC-1 built.**
- **Research and coordination.** Research is RES-017. A peer session was editing `rssm.py` and the loop at the same time (GOV-024, GOV-025), and messages to it could not be delivered earlier. So the change is a new module plus short, anchored hooks, and every touched file was diffed line by line against that session's newest snapshot on `main` (`gap_20261107_code`) before packing.
- **Numbering.** GOV-025 was taken by that session while this was being written, so this plan is GOV-026; the code's references were renumbered.
- **Defects found while building, each before its fix:**
  1. The module was first built before the flow head, so its initialisation would have shifted the random stream for every later module (caught while writing contract C; fixed with `fork_rng`).
  2. The suite's first run failed A, C and D because the models were trained one after the other from different random states (the latent is sampled during training). The suite now reseeds before each run; then A and C passed.
  3. Contract D first claimed the RSSM ends identical in joint mode. It cannot: the slots share the encoder, so shaping them moves the RSSM's inputs. D now checks that the dynamics loss alone reaches the slots and not the RSSM's parameters.
  4. Contract I first had episodes shorter than the bench's 32-step windows.
- **Local results (pre-flight, not evidence):** all 10 contracts pass, including C. With the dynamics in probe mode, every one of 116 tensors outside it, and every learner loss, is bit-identical to slots alone. On a fixed batch the dynamics beat copy (`od_vs_copy` 0.68 after 40 steps). CPU cost at 32 px with small slots: 3.2, 9.0 and 12.1 s per step for base, slots and slots plus dynamics. The touched suites pass (config keys, WP-21 objective, report regressions, growth, posterior collapse, resume, spatial slots, foundation perception, compute bench; ASS-013 section 9).

**OC-2 built (2026-11-11, GOV-030 step 0.7):** `slots.seed: mover`, default none; suite `tests/world_model/_slot_seed_smoke.py` passes locally; not staged; see [GOV-030](gov-030-affective-learning-implementation-plan.md) section 9.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-013](../assurance/ass-013-unattended-test-campaign.md): Unattended test campaign
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
