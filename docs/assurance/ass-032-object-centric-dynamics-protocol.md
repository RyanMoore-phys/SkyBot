# Object-centric dynamics: test protocol and predictions

> **Document control:** [ASS-032](../README.md#assurance) · Assurance / test protocol · **State:** Written 2026-11-07 before any stage ran; predictions registered; results are appended below, never edited into the protocol · **Custodian:** Repository maintainer · Revision history: Git.

**Plan:** [GOV-026](../governance/gov-026-object-centric-latent-dynamics-plan.md). **Research:** [RES-017](../research/res-017-object-centric-latent-dynamics.md). **Queue record:** [ASS-013](ass-013-unattended-test-campaign.md) section 24.

## 1. What is tested, and where

| Stage on `main` | Question | Kind |
|---|---|---|
| `obj_20261107_tests` | Do the contracts hold in the snapshot's own tree (the new suite and eleven touched ones)? | Function |
| `obj_20261107_bench` | What do slots and object dynamics cost on the GPU (600 steps: s/step, VRAM, acting ms, imagination ms), and is probe mode still bit-identical to slots alone on CUDA? | Cost |
| `obj_20261107_pilot` | On 3,000 steps of real Doom frames, does the dynamics beat "copy", do slots bind regions, and does the world model's own quality move? | Function, descriptive |
| `obj_20261107_dryrun`, `_check` | Does it run in the real trainer for 14 minutes, logging its read-outs while the world model trains? | Function |

## 2. Measurements

- **M-1 slot binding:** `slots_used` (slots claiming at least 5 % of the map) and `slot_peak` (1 = one cell, 0 = uniform), averaged over the last 50 steps.
- **M-2 dynamics against copy:** `od_vs_copy` = the dynamics' slot error over the error of "the slots do not change"; below 1 is better than copy.
- **M-3 cost:** seconds per training step, frames trained per second, peak VRAM; ratios against `base` and against `slots`.
- **M-4 probe identity:** the drift of the learner's losses (reconstruction, KL, slot, flow, reward, continue, inverse) of `slots_od` against `slots`.
- **M-5 world-model quality:** held-out reconstruction, open-loop error against copy-last, and z-info, against `base`.

## 3. Predictions (registered 2026-11-07, before any stage ran)

| ID | Stage | Prediction |
|---|---|---|
| P-OC-1 | `tests` | Every suite passes in the snapshot's tree |
| P-OC-2 | `bench` | Slots cost 1.5x to 4x base's seconds per step; the dynamics adds at most 1.6x on top of slots; VRAM stays under 8 GB for every variant |
| P-OC-3 | `bench` | Probe identity holds on CUDA within bf16 nondeterminism: max relative drift of the learner's losses of `slots_od` against `slots` below 1e-2 at every step |
| P-OC-4 | `bench` | Acting ms (2 and 8 streams) within 10 % of base for every slot variant (slots do not run while acting in OC-1) |
| P-OC-5 | `pilot` | `od_vs_copy` falls below 1.0 by step 3,000 |
| P-OC-6 | `pilot` | Slots bind weakly unseeded: `slot_peak` stays below 0.3 at step 3,000 (the reason OC-2 exists); not a failure of OC-1 |
| P-OC-7 | `pilot` | With slots on, held-out reconstruction and open-loop error are within 10 % of base (the shared encoder's extra loss neither helps nor hurts much at this length) |
| P-OC-8 | `dryrun`, `_check` | 14 minutes without a traceback, `object dynamics:` lines logged while world-model blocks run |

## 4. Decision rules

- **OC-2 (seeding) is the next package if** P-OC-5 holds and slots bind weakly (P-OC-6).
- **If P-OC-5 fails** (the dynamics cannot beat copy even in probe mode), nothing reads the slots until the cause is found: slot quality or the dynamics' capacity.
- **If P-OC-2 fails high** (slots more than 4x base), the cost reductions of RES-017 section 4 come before any later phase.
- **No behaviour claim** comes from these stages. Behaviour waits for OC-4 and its five-seed A/B.

## 5. Results

### Result 1 (read 2026-11-08; `main`, revision 14 stages)

**Owner instruction (2026-11-08):** "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6. Do all of them, document, create tests and wait" (item 5). Sources: `obj_20261107_bench/bench/bench.json`, `obj_20261107_pilot/bench/bench.json`, the dry run's kept log. Development evidence.

- **P-OC-1, met.** `obj_20261107_tests` passed.
- **P-OC-2, met.**
  - Slots cost 2.4 x base's seconds per step (0.349 against 0.145 s).
  - The dynamics adds 1.41 x on top of slots (0.492 s).
  - VRAM is 1.9 to 2.9 GB against 8 GB.
- **P-OC-3, NOT met as written; cause open.**
  - On CUDA the learner's losses of `slots_od` drift from `slots` from step 4 to 5 (mean relative 2 % on reconstruction, 7 % on KL). The max relative drift (74 on reward, 50 on continue) is inflated by near-zero losses.
  - The bench has no CUDA repeat of one configuration, so bf16 and atomic-add nondeterminism cannot be separated from a real coupling. Contract C (CPU) is bit-identical.
  - **Next:** a CUDA A/A of `slots` against itself in the bench.
- **P-OC-4, met.** Acting time 1.04 to 1.06 ms against 1.04 to 1.05 ms.
- **P-OC-5, met.** `od_vs_copy` is 0.069 at step 3,000 (0.091 at step 250): the dynamics predicts the next slots about 14 x better than copying them.
- **P-OC-6, met.** `slot_peak` 0.077 < 0.3: the slots bind weakly unseeded, which is why OC-2 exists.
- **P-OC-7, met.** Held-out reconstruction 0.986 x and open-loop 0.953 x base, within the 10 % run-to-run noise.
- **P-OC-8.**
  - The dry run ran 14 minutes without a traceback and logged three object-dynamics read-outs (`od_vs_copy` 0.72, 0.032, 0.013 over 600 updates).
  - Its check failed twice on tool defects: first on the pruned log copy, then on a world-model block line this trainer path never prints (ASS-013 sections 27 and 28).
  - Re-checked on `main` with the repaired tool: PASS. `obj_20261107_dryrun_check3` re-runs it as a stage.
- **The OC-2 gate (section 4) is open:** P-OC-5 holds and the slots bind weakly. OC-2 (seeding the slots) is the owner's decision, after the P-OC-3 A/A.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-033](ass-033-audit-of-recent-work-2026-11-09.md): Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals
<!-- backlinks:end -->
