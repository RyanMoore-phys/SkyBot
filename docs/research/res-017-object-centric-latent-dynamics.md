# Object-centric dynamics alongside the latent: research and fit

> **Document control:** [RES-017](../README.md#research) · Research note · **State:** Written 2026-11-07 before OC-1 was built; no result on `main` yet · **Custodian:** Repository maintainer · Revision history: Git.

**Owner instruction (2026-11-07):** "Build the slot-alongside-latent option behind a switch. Lets try to expand towards both latent space and object-centric dynamics at the same time for what the model should look like once we are finished. … For research look upp object-centric latent dynamic models? Keep the goal of this whole project in mind? Explore the cost of this model as well as if it is aligned with the projects goal when implementing and suggesting."

**Plan:** [GOV-026](../governance/gov-026-object-centric-latent-dynamics-plan.md). **Protocol and predictions:** [ASS-032](../assurance/ass-032-object-centric-dynamics-protocol.md).

## 1. What exists in this repository (read 2026-11-06)

- **Slots exist and have never run.** `developmental_ai/slots/attention.py` is a SAVi-style module over the encoder's feature map. It decodes **optical flow**, not pixels (DINOSAUR found that pixel targets make slots latch onto texture). It keeps identity apart from appearance and has a presence gate. It was off in every measured run and shipped with no contract tests.
- **It is a side loss.** Its flow loss shapes the shared encoder; the RSSM latent does not read the slots, nothing predicts how they move, and the policy never sees them.
- **Its seeding is not used in training.** `rssm.py` starts the slots with `initial(fm[:, 0])` and no hints. The module's own docstring says unseeded slots do not scale. In Doom the fovea, one of its two seeds, does not run.

## 2. The literature

| Work | What it does | What it shows | Bearing here |
|---|---|---|---|
| [SOLD](https://arxiv.org/html/2410.08822v1) (Mosbach et al., ICML 2025) | SAVi slots (pre-trained, then fine-tuned jointly, not frozen); next slots predicted from the history of slots and actions by a transformer alternating attention over time and between slots; deterministic; loss = predicted slots against inferred slots plus reconstruction of the predicted frames | Beats DreamerV3 and TD-MPC2 on multi-object manipulation; weaker on simple control (Cartpole); a frozen SAVi fails; 2 to 10 slots of 128; at most 3 to 5 objects tested; no wall-clock comparison | The template for the dynamics and its loss. **No global latent**, which is where it is weak |
| [Object-Centric Dreamer](https://link.springer.com/chapter/10.1007/978-3-032-04558-4_13) | Slot attention with the RSSM and a per-object graph dynamics model | Slots and an RSSM can be combined | The "both at once" shape |
| [SlotFormer](https://arxiv.org/pdf/2210.05861) (ICLR 2023) | Autoregressive transformer over slots | Strong long-horizon object dynamics | Supports a transformer over slots |
| [Better Slots, Better Worlds](https://arxiv.org/abs/2608.12078v1) (2026) | Object-centric world models for planning (offline, MPC) | Planning success tracks slot quality (r = 0.96 with FG-ARI); a single global latent was the least robust to appearance change; everything failed under geometric change | **Slot quality is the precondition**; the hybrid is the robust direction |
| [VideoSAUR](https://arxiv.org/pdf/2306.04829), ClevrTex | Real-world video slots; textured benchmarks | Slot methods do poorly on textured scenes unless they reconstruct strong features | Doom is textured: the main risk |
| [Spelke's core principles](https://pmc.ncbi.nlm.nih.gov/articles/PMC3665331) | Infants' object knowledge: cohesion, continuity, contact | Objects are found as what moves together and persists | The developmental grounding for slots learned from motion |

## 3. Fit with the project's goal

The goal (GOV-008, the owner's 2026-11-06 statement) is an agent that keeps learning, at the best quality its hardware allows, in any environment, with meaning earned and never declared.

- **Aligned.** Objects found from motion, with no labels, fit "learned, not declared" and the one-learning-process rule: the same module runs in every game.
- **The hybrid is the end state.** The RSSM latent carries the scene, the stochastic future and the context that perception is read in (predictive processing). Slots carry individual things and how they interact, which a single global latent cannot express ("two trees, one near and one far").
- **Lifelong learning.** Objects are the units that transfer between games (a door is a door). This is a hypothesis, not a measured result.
- **What would break alignment:** a hard-wired object list, a pretrained segmenter trained on labelled data, or a "monster" cue. None is proposed; seeds stay learned signals (the mover residual), per the owner's 2026-11-04 ruling on cues.

## 4. Cost, as far as it can be known before measuring

- **Parameters.** OC-1's dynamics adds 0.32 M parameters to a 7.5 M tiny model at the default sizes (CPU build, 2026-11-07).
- **Training time is the cost.** On CPU, at 32 px with small slots: base 3.2 s per step, slots 9.0 s (2.8x), slots plus dynamics 12.1 s (3.7x base, 1.34x slots). At 64 px with default slots, a step took about 46 s with slots against about 145 s with dynamics. The slot loop runs slot attention and a per-slot flow decoder for every frame pair, and the dynamics decodes the predicted slots again. CPU timings are not evidence; the GPU cost is `obj_20261107_bench`.
- **Acting time: none in OC-1.** Slots run only in world-model training. Reading slots while acting (OC-4) will cost acting time.
- **Memory.** Activations for K slots x 31 frame pairs x batch; VRAM is measured by the bench (`main` used 3.35 of 8.15 GB in the live profile).
- **If the cost is too high:** decode at a smaller flow size, use fewer frame pairs per sequence, or fewer slots. ADR-005's order applies.

## 5. Main risks

1. **Slots may split textures, not objects** (ClevrTex, VideoSAUR). Measured first: slot usage and peak (ASS-032 M-1), then probes.
2. **Unseeded slots may not bind** (the module's own docstring). OC-2 seeds them from the mover residual.
3. **A deterministic object model under-predicts uncertain futures** (SOLD's Cartpole result); the RSSM keeps the uncertainty.
4. **Cost.** If slots double world-model training time, the replay ratio halves at the same wall clock.

## 6. Limits

The literature reviewed is manipulation and synthetic video with few objects; none of it is a textured first-person game learned online. Every claim about this repository's slots waits for `main`.
