# Combined catalogue of what to test, explore and fix in SkyBot's learning

> **Document control:** [RES-012](../README.md#research) · Research / hypothesis catalogue · **State:** Proposed; nothing here is built or run; every item is a hypothesis unless its basis says otherwise · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-01. **Authority:** the owner, 2026-11-01: combine two independent reviews of the same prompt into one long list of everything worth testing and exploring, with the associated fixes, and draft the documents for it.
**Sources.** Review A: Claude, read-only review of the documents, code and kept logs, 2026-10-31 to 2026-11-01. Review B: Codex, the owner's second review of the same prompt, supplied by the owner on 2026-11-01. Existing packages in [GOV-009](../governance/gov-009-implementation-plan.md), [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) and [GOV-020](../governance/gov-020-rssm-experiment-program.md) are mapped where an item overlaps them.
**Companions.** Designs and equations: [RES-013](res-013-learning-loop-component-designs.md). Plan: [GOV-021](../governance/gov-021-learning-loop-repair-plan.md). Protocol: [ASS-027](../assurance/ass-027-learning-ladder-protocol.md). Findings and queue record: [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md). Decisions: [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md). Target structure: [ARC-010](../architecture/arc-010-target-learning-loop.md).

This note makes **no behavioural claim**. No test was run for it.

## 1. How to read the catalogue

**Source column.** `A` = Review A, `B` = Review B, `A+B` = both, independently. `doc` = already in the repository; the package is named.

**Basis column.**

| Code | Meaning |
|---|---|
| **M** | Measured in a kept run on `main`; the record is named in ASS-028 |
| **C** | Read directly in the code, or computed from the code's constants |
| **O** | Offline diagnostic in this repository (not evidence for a decision, per CLAUDE.md section 0) |
| **L** | Published elsewhere, in another setting; says nothing about SkyBot until tested here |
| **H** | Hypothesis or conjecture with no supporting measurement yet |

**WP column.** The package in GOV-021 that carries the item. `bet` = the higher-risk bucket WP-61. `read` = a change of how a result is read, no code.

## 2. Where the two reviews agree and differ

**Agreement.** Neither review blames size or the RSSM family. Both find a broken loop across components: experience is poor, the reward favours changing the view, the policy signal is weak, the prior is far from the posterior and under-dispersed, and the instrument cannot see an improvement if one occurs. Both want imagination branched from real states, uncertainty kept out of unearned control, reachable measures, and the principle kept as "no supplied game meaning" rather than "no structure of any kind".

| Point | Review A | Review B | Resolution |
|---|---|---|---|
| First suspect | The latent: reconstruction is about 99.5 % of the loss, each nat costs about 53 x less than in DreamerV3 | The policy signal: the critic may hide the action signal (ASS-003 offline) | Not a conflict. Each has a cheap measurement that does not depend on the other, so both run first (ASS-027 rungs 1 and 4). The online positive control (INS-09) separates "cannot learn" from "not motivated" |
| Meaning of the 21 nats | Mostly code churn, because the latent is nearly free | Do not assume it is wrong; break it down by action, stream, event and timing | Do both: the decomposition (LAT-02) is the test of the code-churn reading (LAT-01) |
| Off-policy learning | A replay critic is a strong next step | Compare as a separate arm; bias and non-stationary reward are real costs | Separate arm after the on-policy estimators (POL-08 after POL-01 to POL-05) |
| Imagination | Dreams do not sample at all today; fix first (FIX-02) | Keep rollouts short, calibrate locally, and keep provenance | Compatible and ordered: truth first, then short branches, then longer ones as calibration earns them |
| Ensembles | Useful later | The project's own synthetic result found ensemble variance a worse error predictor than a single model's (E2b: 0.247 against 0.516) | Do not assume ensembles measure ignorance; WP-28 stays outputs only and is judged by C7 |
| Prior work | A reward-free cross-game skill in an hour on this hardware is not known to the author | DreamerV3 reached Minecraft diamonds from pixels with no demonstrations, under a different setup, objective and budget | Both hold. "From scratch" has been done with a task reward and a far larger budget. SkyBot's distinct question is compact, reward-free and adaptable |
| "No prior knowledge" | Built-in capacities are the honest replacement for innate structure | No learner begins with no assumptions; the achievable principle is no supplied game-specific meaning | Adopted as the position in ADR-011, for the owner to accept or change |

## 3. Defects, latches and misreadings (FIX)

These are the items with the firmest basis. Evidence and exact locations are in ASS-028 section 2.

| ID | Item | Source | Basis | Associated fix | WP |
|---|---|---|---|---|---|
| FIX-01 | **The dream trust gate is latched closed.** `trust_kl_max: 6.0` compares a per-frame KL with z-info of 19 to 25 nats, a value that arrived with the posterior-collapse fix. `trust_ema` sits near 0.02, `eff_w` near 0.02, below `distill_min_weight` 0.05, so no distillation step is ever taken. CLAUDE.md 4.1 bug class. The same trust signal gates other dream consumers | A | M, C | Replace the fixed number with the stream's own running quantile, and re-derive after LAT-01; state the escape | WP-36 |
| FIX-02 | **Dreams never sample.** The dream actor, imagination curiosity and prospection call `world_model.eval()`, and in eval the sampler takes the argmax. RES-011 M-9 left this unaudited | A | C | An explicit sampling argument, independent of the module's train or eval mode | WP-36 |
| FIX-03 | **"Disagreement" is not uncertainty.** With an argmax latent, K rollouts from one state differ only because the policy samples different actions, so the bonus measures action spread, not "my model does not know" | A | C | Same action sequence across K with sampled latents, or real epistemic heads; rename until then | WP-36 |
| FIX-04 | **E06 cannot pass if it works.** Target 8 nats; the guard refuses anything under half the baseline (10.5 to 12.7 nats). It also leaves the dynamics term weak and scores on pixels | A | C | Void E06's admission verdict, keep its raw data, replace it with WP-35 | WP-34 |
| FIX-05 | **WP-22's required falsifier is ill-posed.** It predicts collapse with VICReg off, but an EMA target plus a predictor can avoid collapse by themselves (BYOL) | A | M, L | Amend: a falsifier that can collapse (no EMA, no predictor), and a constant-target control | WP-34 |
| FIX-06 | **Pixel error is the primary score for changes meant to stop spending bits on pixels** (ASS-025 C2, reconstruction guard) | A | C | ASS-027 rung 1 measures beside it; pixels become one reported measure for representation changes | WP-30, WP-34 |
| FIX-07 | **The novelty formula cancels sustained progress.** `d_m` tracks the neighbour distance with a time constant of about 22 s, so a lasting improvement is normalised away; 0.30 x 0.07 = 0.021 against a logged 0.017 to 0.019 per step | A | C, M | Slow or life-spanning scale; see MOT-01 | WP-39 |
| FIX-08 | **Learning progress pays exactly 0 while curiosity takes 26 % of the step.** Not all of that time is ICM, so measure first | A | M | Profile, then drop or repair (MOT-03, MOT-11) | WP-31, WP-39 |
| FIX-09 | **The flow head may be starving.** The auto-mask keeps 35 to 38 % of pixels, and the flow loss was flat from step 250 to 3,000 in one run (0.057 to 0.059) | A | M | Measure on several seeds; a mask that excludes what the head got wrong can latch | WP-30 |
| FIX-10 | **"Not drifting" is confounded.** The 1.26 ratio sits on a 21-nat floor while sampled pixel error grows 75 % over 12 steps (0.0224 to 0.0391); at 9,000 steps the ratio is 1.34 to 1.39 | A | M | Read drift above the one-step floor; RES-011 9d | read |
| FIX-11 | **The KL floors of WP-21 were not active.** About 1.3 nats per categorical against 0.1, and 21 nats against a 3.2 frame floor, so those arms mostly could not matter | A | M, C | Read as untested, not refuted; RES-011 9d | read |
| FIX-12 | **Empty scorer read as a null** (ASS-024) and **a shared T1 baseline** (ASS-024 4.2) | A+B | M | Reachable instrument and in-stage baselines (INS-01, MET-04) | WP-32 |
| FIX-13 | **The gates of the behaviour program do not match.** The instrument passes on one exit in two runs, while the A/A then needs ten scorable pairs; `first_exit` has never fired in about 1,350 stream-hours (RX-25) | A | M | Hold the behaviour stages; ASS-027 section 8 proposes the replacement | WP-32 |
| FIX-14 | **In-sample explained variance is not reassurance.** 0.93 is read on the rows the critic fits; it says nothing about action differences | A+B | O | Report held-out EV and split-half preference agreement | WP-30 |
| FIX-15 | **The `vlm` phase takes 9 % of the step in Doom, where the VLM is off.** Cause unknown | A | M | Profile | WP-31 |
| FIX-16 | **The inverse-action probe has almost no resolution** (0.09 to 0.24 against baselines of 0.06 to 0.12), although a person reads a turn from two frames at a glance | A | M | Score by action family, with a motion-aware head (LAT-09) | WP-30 |

## 4. Instruments and evidence (INS, MET)

| ID | Item | Source | Basis | What it decides | WP |
|---|---|---|---|---|---|
| INS-01 | Reachable ladders: items and kills attainment area, beside survival, cells and deaths (ASS-024 section 11); wandering collects items, so never alone | A+B | M | A behaviour measure with a noise floor | WP-32 |
| INS-02 | **View-reach test:** given a view from earlier in this life, how often and how fast does the agent get back? Reachable, game-agnostic, learned goals, evaluator-graded | A | H | Capability without a task reward | WP-32 |
| INS-03 | Linear state probes on the latent against evaluator-only facts (wall ahead, enemy visible, health band, place): sufficiency of the representation | A | H | Whether a rate cut lost anything real | WP-30 |
| INS-04 | Event alignment: does surprise line up with evaluator-only events (kill, pickup, door, damage) better than chance | A | H | Whether the KL means anything | WP-30 |
| INS-05 | Action sensitivity against matched real interventions | B | H | Whether the model knows what actions do | WP-30 |
| INS-06 | Nursery exit rate on small maps | A | H | A reachable exit with variance | WP-51 |
| INS-07 | Split-half preference agreement: two independent rollouts' updates, compared on unseen states | B | O | The direct measure of the policy signal | WP-30 |
| INS-08 | Random-policy floor (declined by the owner on 2026-10-22; raised again because the positive control needs a reference) | A | H | Anchors every level | WP-33 |
| INS-09 | Online positive control: the unmodified agent paid Doom's real score, diagnostic only | A | H | Motivation failure or learning failure | WP-33 |
| INS-10 | Record environment interactions, wall time, model size, memory, acting latency and updates for every comparison; "fast" has several meanings | B | H | Honest cost accounting | WP-30 |
| INS-11 | Self-generated "physics exams": sample past histories, predict what short action sequences change, score against later encounters; separate from reward | B | H | Retained causal knowledge across contexts | WP-30 |
| INS-12 | Effective new independent experience per update | B | H | Whether more updates can help | WP-31 |
| INS-13 | First-contact speed: time to discover each button's effect in an unseen game | A | H | Adaptability below the final checkpoint | WP-46 |
| INS-14 | Branching index: prior entropy by action over time; falls where familiar, stays high at real forks | A | H | A developmental measure of intuition | WP-30 |
| MET-01 | Read evidence bottom-up in a ladder; no behaviour stage until lower rungs pass | A+B | H | Queue policy | ADR-010 |
| MET-02 | Bundle first, then ablate, to learn whether anything can move behaviour | A | H | Cost of the one-difference rule while no effect exists | ADR-010, WP-60 |
| MET-03 | Fresh A/A on every snapshot and budget before reading small effects | B | M | Noise | WP-32 |
| MET-04 | In-stage baselines, never a shared one | A+B | M | ASS-024 artefact | WP-32 |
| MET-05 | Fixed-family inference and pre-registered primaries; no metric switching | doc | doc | ASS-025 | ASS-027 |
| MET-06 | Close dead branches explicitly: blocked hours must not read as remaining work | A | M | Status honesty | WP-34 |

## 5. Policy learning (POL)

| ID | Item | Source | Basis | Test that could kill it | WP |
|---|---|---|---|---|---|
| POL-01 | Cross-fitted or lagged critic: fit on other episodes or streams, compute advantages on the rest, rotate | B | O | Split-half agreement does not rise, or variance swamps the gain | WP-37 |
| POL-02 | Return-based baseline with no critic, as a control arm | A+B | O | Agreement no better than the current critic online | WP-37 |
| POL-03 | Mixture of advantage estimators chosen by held-out quality; a lower value error alone is not success | B | H | Agreement unchanged | WP-37 |
| POL-04 | Action-difference critic centred within a state, so large state variation cannot dominate; the baseline must not depend on the sampled action | B | H | Differences do not predict real outcomes | WP-37 |
| POL-05 | All-action gradient from imagined values (Mean Actor-Critic form), removing the noise of sampling one action | A | L, H | Agreement flat, or the model's action sensitivity is too poor to use | WP-42 |
| POL-06 | Simplify the reward economy per channel: scale, persistence, action dependence, gradient into the actor; a signal can vanish when mixed | B | H | Each channel measured; no change needed | WP-30, WP-39 |
| POL-07 | Update frequency, only after signal quality is measured; 17 an hour may limit adaptation but more updates on noise amplify drift | B | M | KL-from-first still does not accumulate | WP-37 |
| POL-08 | Off-policy replay critic with a slow target; 75,000 stored transitions go unused by the policy. Separate architecture arm | A+B | H | Off-policy bias or non-stationary reward dominate | WP-56 |
| POL-09 | Imagination actor as the primary learner, PPO as fine-tuner | A | L, H | Dream gains do not survive reality | WP-41 |
| POL-10 | **Action persistence:** a learned hold or switch output, with a heavy-tailed start (temporally extended exploration). 480 blocks walked ends about 16 from the start | A | M, L | Net displacement does not rise, or it only adds wall-hugging | WP-38 |
| POL-11 | Periodic partial resets at higher replay ratios (primacy bias; selective, expendable heads first) | A+B | L | Fresh-data speed unchanged, or knowledge lost | WP-58 |
| POL-12 | Use replay for representation and auxiliary learning while PPO stays on-policy: the less disruptive first step | B | H | No gain in probes | WP-53 |
| POL-13 | Factored button policy: independent button outputs, with chords learned; universal across controllers | A | H | Slower learning than the 16 composites | WP-46 |

*Note (2026-11-02, appended).* New policy-learning items are kept in one place, [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md), which refers to the POL items above rather than repeating them. First online results bear on FIX-08, FIX-14, LAT-01 and POL-05: [ASS-027](../assurance/ass-027-learning-ladder-protocol.md) Results.

## 6. The world model (LAT)

| ID | Item | Source | Basis | Test that could kill it | WP |
|---|---|---|---|---|---|
| LAT-01 | **Rate control.** KL on the per-frame sum scale with a swept target. Each nat costs 0.019 / 0.0019 here against 1.0 / 0.1 in DreamerV3; z-info fills 50 / 45 / 44 % of capacity at tiny / medium / live | A | C, M | Probes get worse with no gain in event alignment or dispersion | WP-35 |
| LAT-02 | Decompose the one-step gap by action, stream, event, episode boundary and time since an action change. Candidate causes: unavailable information, timing, memory, weak conditioning, real randomness, a moving encoder, optimisation imbalance | B | H | Identifies which fix applies; E02 adds the gradient audit | WP-30 |
| LAT-03 | Measure action sensitivity from one real history under different candidate actions | B | H | Sensitivity alone can be spurious; compare to INS-05 | WP-30 |
| LAT-04 | Action-conditioned latent prediction at several horizons, with a slow target and collapse checks. This is WP-22; understand its cost and failed falsifier before duplicating it | A+B | M | Amended falsifier collapses and the arm does not improve probes | WP-34, WP-35 |
| LAT-05 | **Code only the news:** a warp-first decoder using the flow head, so the frame is the previous frame moved, plus a learned fill; Δ-IRIS is a related published idea | A | L, H | z-info and error do not fall, or imagination compounds warp artefacts | WP-44 |
| LAT-06 | Separate what I did from what happened; the division must stay learned and revisable. Builds on E10 and WP-26 | A+B | H | The split carries no difference in probes | WP-45 |
| LAT-07 | Coherent branching: a small shared cause or limited autoregression, with a best-of-K loss so samples cover outcomes. Overlaps E04; measure at equal compute | A+B | H | Best-of-8 stays near the mean; calibration flat | WP-54 |
| LAT-08 | Gist horizon: predict 16 x 16 frames at 4 and 16 steps | A | H | No probe or long-horizon gain | WP-55 |
| LAT-09 | Motion front-end: frame difference or a correlation layer, so a shift can be compared directly | A | H | Inverse accuracy by family unchanged | WP-44 |
| LAT-10 | Multi-timescale state updated at learned or event-sensitive boundaries; overlaps WP-25 and E05; needs LAT-01 for a meaningful surprise | A+B | H | Gate degenerates, or no long-horizon gain | WP-55 |
| LAT-11 | Compact event prediction apart from pixels: appearance, persistence, contact-like change, without labels; a surprise detector can fixate on noise | B | H | Alignment with evaluator events at chance | WP-55 |
| LAT-12 | Predictive coding as a small correction module on a working RSSM rather than a replacement; the full core has not passed its gate | B | M | Isolated arm no better | bet |
| LAT-13 | Predictive information bottleneck: rate pressure plus a predictive target, keeping only bits that predict the future (needs a combination exception) | A | L, H | Worse than either alone | WP-60 |
| LAT-14 | Fast adaptation state: a small context vector from recent prediction errors to infer new dynamics without overwriting weights; compare with plain recurrence | B | H | Mistakes noise for regime change | bet |
| LAT-15 | Cheap predictor for routine cases, costly inference only on surprising or decision-sensitive transitions; worst-case latency must stay bounded | B | H | Scheduling overhead exceeds the saving | bet |
| LAT-16 | The 15 queued packages E01 to E15 (burn-in, gradient audit, blocked core, dependent prior, slow context, capacity, plasticity, elapsed time, residual posterior, action residual, masks, random starts, coupled queries, hindsight teacher, skip draw) | doc | none yet | ASS-025; read with the battery of WP-30 | GOV-020 |

## 7. Causality (CAU)

| ID | Item | Source | Basis | Test that could kill it | WP |
|---|---|---|---|---|---|
| CAU-01 | **Counterfactual imagination through the Gumbel sampler:** infer the noise behind what happened, hold it, change the action. The sampler already has the Gumbel-max form; E13 only shares noise | A | L, H | Fails on fixtures with a known answer. Answers depend on the assumed noise model | WP-42 |
| CAU-02 | Intervention ledger: context, action, predicted outcome, observed outcome, uncertainty; retrieve to compare actions; names nothing | B | H | Retrieval no better than chance at predicting differences | WP-49 |
| CAU-03 | Controlled contrasts: short sequences differing in one decision from similar histories; confounding remains | B | H | Contrast estimates disagree with matched interventions | WP-49 |
| CAU-04 | Mechanism library: local predictors with a tracked domain of validity, keeping counterexamples, not permanent rules | B | H | Library predictions do not transfer across backgrounds | WP-49 |
| CAU-05 | Preserve competing explanations, plus a "none of the above" signal. The foundation experiments met a confidently wrong posterior when the truth was absent | B | O | Fixtures fail | WP-49 |
| CAU-06 | Learn causal structure only at the level the data warrants; an action is an intervention on actuators, not on one latent variable | B | L | A reading constraint on all of the above | read |
| CAU-07 | **Effect-embedded actions and motor babbling:** represent actions by what they do, not by slot; "turn left" and "look left" start close; the transfer lever for Doom to Minecraft | A | H | No first-contact speed-up in an unseen action layout | WP-46 |
| CAU-08 | **Circular reactions:** when surprise x agency fires, set a short-lived goal to reproduce it, and use success as probation data. Pays no standing reward | A | H | Reproduction at the base rate | WP-47 |
| CAU-09 | Reversible micro-experiments: discover sequences that change a feature and sequences that undo it; irreversibility is learned, not assumed away | B | H | Few reversible pairs found | bet |
| CAU-10 | Counterfactual disagreement as replay priority, later resolved by real interventions | B | H | No gain in action sensitivity | bet |

## 8. Imagination and intuition (IMG)

**The shared definition.** The agent holds several plausible futures, compares actions across them, acts confidently when the best action survives across them, and gathers information when it does not. A fast policy then learns the answer that many imagined futures would have given. The internal belief stays stochastic while the chosen action becomes consistent when the evidence supports it. The model is never forced to generate one definite future in order to make behaviour decisive.

| ID | Item | Source | Basis | Test that could kill it | WP |
|---|---|---|---|---|---|
| IMG-01 | Make dreams sample (FIX-02) and make the bonus measure what it says (FIX-03) | A | C | Sampled dreams harm stability | WP-36 |
| IMG-02 | A separate sleep process on idle capacity (one snapshot: GPU 20 %, 3.4 of 8 GB, load 1.9 of 12) | A | M | Headroom absent across a whole run, or it slows acting | WP-40 |
| IMG-03 | Drive head: a value signal for dreams trained on real intrinsic reward with a stop-gradient at the latent, so daydreams still cannot train themselves | A | H | Provenance test fails, or dream values do not predict real pay | WP-41 |
| IMG-04 | Short branches from real states, extended only where held-out action-conditioned prediction stays useful (MBPO) | B | L | Short branches show no gain | WP-41 |
| IMG-05 | Compare actions over several futures, rank by expected outcome and consistency; never best-of-N alone | B | H | Ranking no better than the policy | WP-43 |
| IMG-06 | Two working uncertainty signals: outcome variability and model disagreement. Neither is calibrated by default | A+B | O | Foundation E2b suggests caution | WP-28 outputs, WP-43 |
| IMG-07 | Calibrate trust locally by horizon, action and situation; no unearned gate | A+B | H | Uncertainty does not rank error out of sample | WP-36, WP-43 |
| IMG-08 | Distil search into the policy: Gumbel search from replayed states during sleep, with few simulations; only validated decisions, and the habit stays revisable | A+B | L, H | Later real outcomes do not support the distilled choices | WP-43 |
| IMG-09 | Provenance: real, predicted and imagined stay distinguishable; the loop documented at `developmental_loop.py` must stay open | A+B | C | Contract test | WP-41 |
| IMG-10 | Branch only where the prior is unsure; follow the mode where it is sure | A | H | Costs more than K flat rollouts for the same quality | WP-43 |
| IMG-11 | Learn when to stop imagining: stop when the preferred action is stable, spend more when the ranking changes; unanimity is only useful if samples are diverse | B | H | Unanimously wrong | WP-43 |
| IMG-12 | Habit when sure, imagine when not. Needs the owner to reverse the ADR-009 clause on confidence gates | A | H | Deferred until calibration evidence | deferred |

## 9. Motivation (MOT)

| ID | Item | Source | Basis | Test that could kill it | WP |
|---|---|---|---|---|---|
| MOT-01 | Repair novelty: a slow scale so sustained exploration keeps paying | A | C | Pay still flat, or farming returns | WP-39 |
| MOT-02 | Lifelong modulation across lives, as NGU, so going further than last life pays | A | L | Coverage does not rise | WP-39 |
| MOT-03 | Learning progress on held-out recent experience, with retention over longer windows; forgetting and relearning must not farm it | A+B | H | Still pays 0, or farmable | WP-48 |
| MOT-04 | Targeted questions: choose interactions that discriminate answers. The foundation fixture avoided a learnable distractor (5.125 bits, 3.2 % of interactions on the lamp); fixture evidence only | B | O | No transfer to the real loop | WP-49 |
| MOT-05 | Controllability over time: reward repeatable effects (produce, withhold, reproduce), with credit decaying as mastered | B | H | Trivial camera control still dominates | WP-48 |
| MOT-06 | Influence reward: conditional mutual information of action and next latent (causal influence detection). Needs LAT-01; could be farmed by weapon switching | A | L, H | Farmed, or no behaviour change | WP-48 |
| MOT-07 | **Goal play:** past views as goals, an achiever trained in imagination (LEXA); balance easy and unreachable goals | A+B | L, H | Reach rate at the random floor | WP-50 |
| MOT-08 | Value of information: "look again", "repeat" as experiments (Plan2Explore precedent) | B | L | Information gain not realised | WP-48 |
| MOT-09 | Tell novelty of viewpoint from novelty of knowledge: learn to recognise re-observation so a rotating camera stops paying; learned, never told what a room is | A+B | H | Representation does not discount rediscovery | WP-39 |
| MOT-10 | Learned self-preservation: changes in expected remaining life from the continue head. Requires the owner's ruling (ADR-011) | A | H | No survival gain, or farmed | WP-57 |
| MOT-11 | Remove dead income once replacements work | A | M | Profile shows little saving | WP-39 |
| MOT-12 | Return to the frontier (Go-Explore form) after goal play exists | A | L | No reach beyond earlier lives | WP-50 |
| MOT-13 | A developmental curriculum of capabilities: goals from the agent's own competence frontier; a selection mechanism, not supplied objectives | B | H | Stuck in a safe narrow set | WP-51 |
| MOT-14 | A learned "scientist" that proposes questions and earns credit only when answers improve later held-out prediction or control; the two networks can collude | B | H | Collusion around easy questions | bet |

## 10. Memory and retention (MEM)

| ID | Item | Source | Basis | Test that could kill it | WP |
|---|---|---|---|---|---|
| MEM-01 | Retrieval into prediction and into the policy: a few similar past moments and what followed; a route to learning from very few examples; must tolerate encoder drift and not treat visual similarity as causal | A+B | H | One-shot prediction test shows no gain over the GRU | WP-52 |
| MEM-02 | Replay contrasts: success and failure in similar contexts, action changes, first encounters, disagreements, plus a representative background | B | H | Distorted frequencies harm the prior | WP-53 |
| MEM-03 | Replay by expected learning value: does another update improve held-out prediction, not merely high loss; cap irreducible noise | B | H | No gain over uniform | WP-53 |
| MEM-04 | Protect plasticity: rank, gradient flow, saturation, retention, speed on fresh data; selective reinitialisation only if adaptation slows. Overlaps E07 and WP-9 | B | L | Plasticity is not the cause here | WP-58 |
| MEM-05 | Consolidate mechanisms, not only episodes: compress repeated patterns, keep counterexamples | B | H | Library no smaller or no better | WP-49 |

## 11. Compute, environments (CMP, ENV)

| ID | Item | Source | Basis | Test that could kill it | WP |
|---|---|---|---|---|---|
| CMP-01 | Profile the step: curiosity 26 %, PPO storage 19 %, `vlm` 9 % of 220 ms | A | M | Little removable | WP-31 |
| CMP-02 | Split acting, world-model training and sleep across processes; batch stream inference | A | M | Latency worsens | WP-40 |
| CMP-03 | Re-examine ADR-005 and the 25 % cost gates against measured headroom | A | M | Headroom absent across a run | WP-31 |
| CMP-04 | Synchronous clock for diagnostics, so labels and replay ratio can be controlled apart from real time | A | H | Results do not carry to real time | WP-33 |
| CMP-05 | Replay-ratio sweep (18.6 logged against 256 in DreamerV3's Atari100k config, definitions differ) | A | M, L | Memorising outweighs gain (Batch 12 precedent) | WP-58 |
| ENV-01 | Nursery of small maps with a reachable exit and few early monsters; changes only the environment | A | H | Exit rate stays 0 | WP-51 |
| ENV-02 | Button-babble onboarding: first minutes in a game estimate each button's effect | A | H | No first-contact gain | WP-46 |
| ENV-03 | Real source diversity (WP-6), read through the ladder | doc | M | t1_wp6 showed nothing at this resolution | WP-51 |
| ENV-04 | Target maps of graded difficulty: MAP29 to MAP32 kill about every 18 s, so counts are dominated by hazards | A | M | No resolution gain | WP-32 |

## 12. The conceptual aim (recorded, not a package)

**Confident action from uncertain imagination.** Experience updates both the predictions and the estimate of when they deserve trust. A determinate action does not require a determinate model. Measured by the branching index (INS-14), the agreement of action rankings across samples (IMG-05) and the policy's convergence to validated search (IMG-08).

**Limits, both reviews.** No learner begins free of assumptions. No mechanism here is shown to work in SkyBot. A causal answer from a model is a model's answer. Local reproductions, fixtures and pilots are not behaviour evidence. Doom-to-wood in an hour on this hardware is the long-term test, not a near-term expectation.

## 13. Coverage check: every item of Review B

| Review B section | Items here |
|---|---|
| 1A to 1F policy | POL-01, POL-03, POL-04, POL-06, POL-07, POL-08, POL-12 |
| 2A to 2H RSSM | LAT-02, LAT-03 and INS-05, LAT-04, LAT-06, LAT-10, LAT-11, LAT-07, LAT-12 |
| 3A to 3F curiosity | MOT-03, MOT-04, MOT-05, MOT-07, MOT-08, MOT-09 |
| 4A to 4E causal | CAU-02, CAU-03, CAU-04, CAU-05, CAU-06 |
| 5A to 5F imagination | IMG-04, IMG-05, IMG-06, IMG-07, IMG-08, IMG-09 |
| 6A to 6E memory | MEM-01 to MEM-05 |
| 7.1 to 7.8 higher-risk | MOT-14, CAU-09, CAU-10, INS-11, LAT-14, LAT-15, IMG-11, MOT-13 |
| Recommended order | GOV-021 section 3; INS-10 |

## 14. Related records

[RES-013](res-013-learning-loop-component-designs.md), [GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [ASS-027](../assurance/ass-027-learning-ladder-protocol.md), [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md), [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md), [ARC-010](../architecture/arc-010-target-learning-loop.md), [RES-011](res-011-world-model-math-critique-and-human-like-options.md), [RES-005](res-005-skill-discovery.md), [RES-001](res-001-central-behavioral-problem-and-plan.md), [ASS-003](../assurance/ass-003-policy-learning.md), [ASS-024](../assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md), [GOV-008](../governance/gov-008-human-like-learning-motivation.md), [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md), [GOV-020](../governance/gov-020-rssm-experiment-program.md).

## 15. External references

**Opened on 2026-10-31 or 2026-11-01:** [DreamerV3 `rssm.py`](https://raw.githubusercontent.com/danijar/dreamerv3/main/dreamerv3/rssm.py) and [`configs.yaml`](https://raw.githubusercontent.com/danijar/dreamerv3/main/dreamerv3/configs.yaml); [Oberst and Sontag, Gumbel-max SCMs](https://proceedings.mlr.press/v97/oberst19a.html); [Danihelka et al., planning with Gumbel](https://mlanthology.org/iclr/2022/danihelka2022iclr-policy); [Mendonca et al., LEXA](https://arxiv.org/abs/2110.09514v1); [Seitzer et al., causal influence detection](https://proceedings.neurips.cc/paper/2021/hash/c1722a7941d61aad6e651a35b65a9c3e-Abstract.html); [Dabney et al., temporally extended exploration](https://arxiv.org/pdf/2006.01782); [Simulus](https://arxiv.org/abs/2502.11537v3).

**Cited by Review B, not opened here:** [DreamerV3 paper](https://arxiv.org/abs/2301.04104), [Plan2Explore](https://arxiv.org/abs/2005.05960), [causal representations from general environments](https://arxiv.org/abs/2311.12267), [MBPO](https://arxiv.org/abs/1906.08253), [continual RL plasticity study](https://arxiv.org/abs/2303.07507).

**From memory, to be confirmed before use outside this repository:** Δ-IRIS, BYOL, NGU, Go-Explore, Mean Actor-Critic, BBF and primacy bias, predictive information bottleneck, complementary learning systems. None validates this implementation.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [RES-014](res-014-energy-probes-and-critic-noise.md): Energy-based models for SkyBot, and what the local critic probes add
<!-- backlinks:end -->
