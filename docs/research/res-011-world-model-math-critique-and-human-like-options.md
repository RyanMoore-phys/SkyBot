# The world model's math: a critique, and options that reflect human-like learning

> **Document control:** [RES-011](../README.md#research) · Research / design note and hypotheses · **State:** Proposed; WP-21, the calibration measurement, WP-22 (modes aux, lead, free), WP-29 (anchored forward-backward consistency) and WP-28 (confidence scores, outputs only; not staged) built behind default-off switches 2026-10-29 (GOV-019 sections 11a to 11e), untested; the rest nothing built, nothing run · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-10-28. **Authority:** the owner, 2026-10-28, after a walk-through of the world model's and policy's equations: draft an improvement
document that adds the human-like ideas discussed (hierarchy, objects, precision, a JEPA-style target, predictive-coding inference), fix what is
wrong in the math, and make the KL balance sound. **Decision record:** [ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md).
**Plan:** [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md). **Test protocol:** [ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md).
This note makes **no behavioural claim**. Every "should" is a hypothesis with a stated way to be wrong (section 6). Code was read for this note
(`world_model/rssm.py`, `world_model/representation.py`, `world_model/predictive_coding.py`); no code was changed and nothing was run.

## 1. The question and why it is asked

The program's aim is learning that is as human-like as can be achieved, judged by adaptability to unfamiliar games
([GOV-008](../governance/gov-008-human-like-learning-motivation.md), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md)).
The world model is a DreamerV3-style RSSM ([ARC-001](../architecture/arc-001-architecture.md)). Two questions follow from the owner's request:

1. **Is the present math sound?** Not "is it published", but: does each term do what its comment says, and does the balance between terms leave any part of the model without a learning signal?
2. **Which human-like properties can be added to it, in what order, and how would each be shown to work or fail?**

## 2. The present math, in brief (as implemented)

Plain-text notation: `Σ` sum, `E[.]` expectation, `sg[.]` stop-gradient, `‖` the "given" bar in a KL.

```
State                s_t = (h_t, z_t);  z_t = 32 categoricals x 32 classes (one-hot each; 160 bits at most per frame)
Recurrence           h_t = LayerNorm( GRU( f(z_{t-1}, a_{t-1}), h_{t-1} ) ),   f(z,a) = gamma(a) * z + beta(a)   (FiLM)
Prior                p(z_t | h_t)         = Π_i Cat( softmax( prior_net(h_t)_i ) )
Posterior            q(z_t | h_t, e_t)    = Π_i Cat( softmax( posterior_net(h_t, e_t)_i ) ),   e_t = Encoder(o_t)
Sample               z = onehot( argmax_k( logit_k + Gumbel_k ) ),  gradient through softmax(logit)   (gumbel_softmax, tau 1, hard)

Loss                 L = N * L_recon + 0.3 * L_KL + 1.0 * L_rew + 5.0 * L_cont + w_inv * L_inv + (flow, horizon, slot, PC terms)
L_recon              (1/N) Σ_pixels ( Decoder(h,z) - o )^2,   weight N = number of pixel values (the sum form, 2026-10-17 fix)
L_KL                 mean_i [ 1.0 * max(0.1, KL_i( sg[q] ‖ p )) + 0.1 * max(0.1, KL_i( q ‖ sg[p] )) ]      (per categorical i)
L_rew                twohot cross-entropy over a symlog grid, rare non-zero rewards up-weighted (cap 100)
```

## 3. Findings on the math

Each finding says what was observed, how it is known (**code-read**, **measured**, or **theory**), and whether it is an *error*, a *departure from the stated intent*, or a *design choice with a cost*. None is an arithmetic error: the model trains and the collapse of 2026-10-17 was found and fixed. These are the places where the math does less than it appears to.

| ID | Finding | Known by | Kind | Consequence |
|---|---|---|---|---|
| M-1 | **The prior's loss is clamped by free nats.** `compute_kl_loss` states that the prior term exists so that "the prior ALWAYS gets a learning signal ... free nats can completely block gradient flow to the prior", then applies `clamp(min=0.1)` to the prior term as well as the posterior term (`rssm.py` lines 450-452). Where a categorical's divergence is below 0.1 nats, the prior receives no gradient for it. | code-read | Departure from stated intent | The prior (the dreaming model) stops improving once each variable is within 0.1 nats of the posterior, i.e. up to 3.2 nats per frame summed over 32 variables. Dream accuracy plateaus on a floor set by a constant, not by learning. The `kl 0.110` floor in the logs is this clamp. The size of the effect is **unmeasured**. |
| M-2 | **Free nats are per categorical, not per frame.** The floor is applied to each of 32 variables, then averaged. | code-read | Design choice with a cost | What is "free" is 0.1 per variable, which varies with how information is spread across variables. A per-frame total (DreamerV3's form) is easier to reason about and to monitor against z-info. |
| M-3 | **No uniform mixing.** The probabilities are `softmax(logits)`, and the KL uses `log(p + 1e-8)`. A near-deterministic prior or posterior gives a very large KL for a rare class, and the gradient through `1e-8` is unstable. | code-read | Design choice with a cost | A numerical hazard, and a reason the KL can spike. DreamerV3 mixes 1 % uniform into every categorical (`unimix`) so that the KL is bounded. |
| M-4 | **The sampler is Gumbel-softmax with `hard=True`.** The forward sample is exact; the gradient is that of a softmax over noisy logits at temperature 1. The conventional estimator takes the gradient of the *probabilities* (`z = onehot(sample) + p - sg[p]`). | code-read, theory | Design choice with a cost | Extra gradient noise through `z`, which every downstream head and the GRU receive. The sampled distribution is the same; only the gradient differs. The effect is **unmeasured**. |
| M-5 | **The reconstruction target is raw pixels under a fixed-variance Gaussian.** Weighted as a sum, every pixel is equal. A small, informative object costs a few pixels; a large flat wall costs many. | theory, partly measured | Design choice with a cost | The latent is paid for describing texture and layout before it is paid for what the agent can change. `recon_residual_lambda` up-weights moving pixels, a heuristic patch. This is the main case for a latent-space target (section 4.1). |
| M-6 | **A constant KL weight (0.3 overall, 1.0 / 0.1 inside).** The information rate is whatever the constant produces on each game. | code-read | Design choice with a cost | The 2026-10-17 collapse was this balance failing, found by a human reading z-info. A controller toward a *target information rate* would make that a measured, bounded quantity, but a controller is a guard and CLAUDE.md section 4.1 applies (it needs an escape the agent can reach). Deferred (GOV-019 WP-21e). |
| M-7 | **Reward and continue heads sit on the same latent that the pixel loss shapes.** The latent is optimised to reconstruct first and to be useful second. | theory | Design choice with a cost | Not an error. It is the usual weakness of reconstruction-based world models and the motive for M-5's remedy. |
| M-8 | **The unclamped information is measured but not controlled.** z-info (the unclamped KL) is logged and the autoscaler holds below 1 nat, but the loss never sees it directly. | code-read | Design choice | Fine as monitoring. It is why a collapse can be *seen*; it is not a safeguard. |
| M-9 | **Rollouts that decide our metrics run in eval mode, where the sampler is an argmax.** `StraightThroughCategorical` draws a Gumbel sample only when `self.training`; otherwise it takes the most likely class (`rssm.py` line 139 onward). The open-loop evaluation (`tools/rssm_size_experiment.py evaluate`, `core/evaluation.py`) and the imagination-curiosity path call `world_model.eval()`, so they roll out ONE most-likely future. Training and the dream rollouts that do not switch modes sample. Which mode each dream consumer runs in has not been audited. | code-read | Departure from stated intent (the model is stochastic; the metric treats it as deterministic) | The open-loop error is the error of the mode-following rollout against one realised future; it penalises honest uncertainty and says nothing about whether sampled futures cover reality. **Calibration is not measured anywhere** (section 3.1). |

**What is not wrong.** The twohot symlog reward head, the class-balanced continue head, the KL balancing split into a prior-learning and a posterior-regularising term (the weights 1.0 and 0.1 are DreamerV3's ratio), the sum-form reconstruction (a deliberate fix) and the inverse-dynamics head reading embeddings (a deliberate fix) are all sound as built. M-1 to M-4 are repairs of the *implementation* of an established objective, M-5 and M-6 are changes of the *objective*.

**On the KL balance specifically** (the owner's request). The standard analysis: the KL splits into a *dynamics* term (train the prior toward the posterior, `sg` on the posterior) and a *representation* term (hold the posterior near the prior, `sg` on the prior). The two must be weighted unequally (the prior should learn fast, the posterior should be restrained gently), which we do (1.0 : 0.1). The failure to fix is that free nats belong on the **representation** term only: they exist to stop the posterior being squeezed to nothing, which is a posterior problem. A floor on the dynamics term only blocks the prior's learning (M-1). So the sound form is: **no floor on the dynamics term; a per-frame floor on the representation term; 1 % uniform mixing in both; a sampler whose gradient is the probabilities'.** That is WP-21.


### 3.1 Does the RSSM predict one deterministic future? (added 2026-10-28, after the owner's question)

**No, by construction; but some of our measurements and some limits make it look as if it did.**

- `h` is deterministic, but `z` is a sample from the prior over 32 categoricals of 32 classes each. Different draws are different futures, and each draw is a *coherent* scenario (a branch), not an average. That is how a stochastic world (a monster that turns left or right) is represented.
- **Perfect prediction of a random world is impossible for any model.** The target is a calibrated distribution over futures, so the question is whether the sampled futures cover reality at the rates the model states.

What is limited, with how each is known:

| ID | Limit | Known by | Effect |
|---|---|---|---|
| L-1 | **Deterministic metric on a stochastic model** (M-9): eval-mode rollouts follow the mode | code-read | The open-loop numbers in every pilot are mode-following; sampled-future quality is unreported |
| L-2 | **Conditional independence within a step.** The prior is a product of 32 independent categoricals given `h`. Correlations between variables must come through `h`; there is no autoregressive dependence inside one step | code-read, theory | A single draw can mix features of incompatible branches ("all of these change or none" is blurred). Size of the effect is unmeasured |
| L-3 | **Aleatoric uncertainty only.** The latent represents randomness in the world, not the model's ignorance (no ensemble, no Bayesian weights) | theory | Out of distribution, such as an unfamiliar game, the model can be confidently wrong; the curiosity signal inherits that |
| L-4 | **Compounding error.** Each step conditions on a sampled `z`; error in the rolled-forward belief grows with horizon | theory, partly measured (open-loop error by step) | Policies trained on dreams can learn to exploit model errors |
| L-5 | **Calibration is not measured.** We track reconstruction, open-loop error and z-info, never whether sampled futures cover reality | code-read | "Wrong scenarios in the latent" is possible and currently invisible |

**What the repository does about it, and what it does not.** WP-21 step 0 (GOV-019) adds the missing measurements (sampled-versus-mode error, best-of-N, a dispersion ratio, multi-step prior drift, a reliability error), run on the *unchanged* baseline first so that later changes are judged against a measured calibration, not an assumed one. Stronger predictive structure (an autoregressive prior inside a step, an ensemble of priors for epistemic uncertainty, a diffusion-style head) is **not** drafted as a package: each is a large change, and the plan proposes none until the baseline measurement shows a calibration problem. WP-25's slow level addresses L-4 directly and is already planned.

## 4. Options that reflect human-like learning

Humans form a model by predicting what matters, at several timescales, in terms of things and of what they themselves can change, and they weight evidence by how reliable it is. The table maps each such property onto this system. "Exists" says what the repository already holds; **it matters, because most of these are not blank slates**.

| Ref | Property | What is proposed | Exists in the repository | Effort | Risk |
|---|---|---|---|---|---|
| 4.1 | **Predict in representation space, not pixels** (the JEPA idea) | A target-encoder embedding of the future frame is the thing predicted from the model state; the pixel decoder becomes a detached probe | PC core already settles against the *embedding* (`obs_pred_net` predicts the embedding, not pixels). WP-19 has a CPC-style `predictive` loss between consecutive embeddings (no action, no EMA target, no model state) | Medium | Representation collapse (needs an explicit guard); losing small, task-relevant detail |
| 4.2 | **Iterative, precision-weighted inference** (predictive coding) | Settling on the embedding energy, then per-dimension learned precision | WP-20 (`core: pc`), blocked by two failed pilot gates; scalar precision only | Small after WP-20 passes; medium for per-dimension precision | The known open problem: the Hebbian generative head does not converge (GOV-016 11c to 11l) |
| 4.3 | **Time hierarchy** (slow beliefs about the situation, fast beliefs about the moment) | A second recurrent level whose state changes on a slower clock, first fixed, then *gated by the agent's own surprise*; conditions the fast level top-down | The two latent horizons (4 and 16 steps) are only loss terms; no slow state exists. `options.py` is a policy-side temporal abstraction | Medium to large | Latent grows; policy input must not widen in the first form (ADR-009) |
| 4.4 | **Agency: what I caused versus what happened** | Split the latent into a part the action explains and a part it does not | The surprise-times-agency trigger (RES-005) already computes the gap between the action-conditioned and action-averaged prior; the inverse-dynamics head exists | Large; research | Easy to build a split that learns nothing |
| 4.5 | **Objects** | Slot-structured latent: one small categorical state per slot, shared dynamics, attention between slots | `slots/` (SAVi, trained to explain optical flow, gated on the flow head, off by default); slot loss exists in `compute_loss`. **The slots are not connected to the latent.** | Large; research | Slots may bind to textures or fail on diverse frames (SAVi's own stated limit) |
| 4.7 | **Anchored forward-backward consistency** (efference-copy style: where did I come from, given what I did) | A reverse model trained from the REAL end state; a loop from the real start, forward through the prior, back through the frozen reverse model, compared with the real states | The inverse-dynamics head (one step, action out, shapes the encoder only); the multi-horizon term (forward only) | Small to medium (built) | A cycle satisfied by a wrong forward model; a degenerate fixed point on static frames |
| 4.6 | **Retrieved memory in the model** | Let the world model read retrieved episodes (not only reward them) | WP-18 (queryable episodic memory) is a policy-side package; novelty memory pays reward only | Large | Out of scope here; recorded so it is not lost (section 7) |

### 4.1 A JEPA-style target

In a joint-embedding predictive architecture the model predicts the *embedding* of a future (or masked) observation from context, never the pixels. The loss is a distance in embedding space, the target comes from a slowly moving average of the encoder, and the architecture needs an explicit guard against the trivial solution where the encoder outputs a constant.

```
Online encoder   e_t        = f_theta(o_t)
Target encoder   e'_t       = f_xi(o_t),    xi <- m * xi + (1 - m) * theta        (EMA, m in [0.99, 0.9995]); no gradient
Prediction       e^_{t+k}   = P_psi( s^_{t+k|t} )   where s^_{t+k|t} is the prior rolled forward k steps with the actions taken
Prediction loss  L_pred     = Σ_{k in K} w_k * (1/D) * ‖ e^_{t+k} - sg[e'_{t+k}] ‖^2       (embeddings layer-normalised)
Anti-collapse    L_var      = (1/D) Σ_d max(0, 1 - std_batch(e_d))         (variance floor, VICReg form)
                 L_cov      = (1/D) Σ_{d != d'} Cov(e)_{d d'}^2            (decorrelation)
Probe decoder    L_probe    = ‖ Decoder( sg[s_t] ) - o_t ‖^2               (gradient stops at the latent: it measures, it does not shape)
```

Why this matches the aim: the model is paid for what it can *predict* about the world's representation, with the actions it took, rather than for painting it. Why it is not a drop-in: the reward, continue and inverse heads still need the latent to keep what matters to the task, and an embedding target can discard it; the pixel decoder is the only thing in the model that has been shown to keep small objects. The plan therefore has two modes, **`aux`** (JEPA term beside the pixel loss) and **`lead`** (pixel weight reduced and the decoder detached to a probe), and does not go to `lead` unless `aux` passes, nor to `free` (no pixel term in the training signal at all, the owner's stated aim) unless `lead` passes (GOV-019 WP-22).

**What it is not.** WP-19's `predictive` mode is related and not the same: that loss is InfoNCE between the embedding of frame `t` and frame `t+1`, with no action input, no model state and no target network. WP-22 predicts from the model's own prior with the actions taken, against an EMA target. Whether WP-22 reuses WP-19's augmentation and projection code or supersedes the mode must be decided by reading that code when the plan is executed; it is not decided here.

### 4.2 Predictive-coding inference on that target

WP-20's settling already minimises

```
E(l) = 0.5 * Pi_o * mean_d ( x_d - g(h, softmax(l))_d )^2  +  Pi_p * KL( softmax(l) ‖ prior ),     x = embedding of the observation
```

so it already works in embedding space and is therefore *compatible* with 4.1: if the embedding is the JEPA target space, the settling's `x` is the same quantity. Two dependencies must be stated honestly. First, **WP-20 has not passed its pilot** (two failed gates; the head's local rule does not converge). Second, 4.1's predictor `P_psi` is a direct control for that failure: trained by ordinary backprop it predicts an embedding from the model state, which is the same job as `obs_pred_net`. If it learns well while the Hebbian head does not, the failure is the local rule and not the target. That makes WP-22 informative for WP-20 whether or not WP-20 proceeds.

**Per-dimension, context-dependent precision** (the first follow-up GOV-016 section 5 names) replaces the scalar `Pi_o` with a learned variance:

```
sigma_d^2 = exp( v_d(h) ),   v learned;    L_nll = (1/D) Σ_d [ (x_d - xhat_d)^2 / (2 sigma_d^2) + 0.5 * v_d ]
Pi_d      = 1 / (sigma_d^2 + eps)
```

Known failure: a learned variance can inflate on hard dimensions and so switch them off (the model "explains" them away as noise). The mitigation is to bound `v` and to use the beta-weighted form of the NLL (gradients scaled by `sigma^(2*beta)`), and the test must include a dimension that is predictable and a dimension that is pure noise, and check the precision separates them.

### 4.3 A time hierarchy

```
Slow level       h^s_t  = g_t * GRU_s( [z^s_{t-1}, summary(z_{t-k+1..t})], h^s_{t-1} ) + (1 - g_t) * h^s_{t-1}
                 p(z^s_t | h^s_t) and q(z^s_t | h^s_t, summary(e)) as the fast level, with their own balanced KL
Top-down         the fast prior reads the slow state:  p(z_t | h_t, h^s_t)
Boundary gate    g_t in {0, 1}
   fixed stride    g_t = 1 when t mod k == 0                               (k is capacity, not meaning)
   surprise-gated  g_t = 1 when KL_t(q ‖ p) > tau_t,  tau_t = running quantile of the stream's own KL   (learned from the stream; RES-005's trigger family)
```

The fixed stride is the controlled first step. The surprise-gated form is closer to "learned, not declared" (a slow level that updates when the agent is surprised is how event boundaries are thought to work in people) but adds a gate that can latch (never fires, or always fires); CLAUDE.md section 4.1 applies, and the escape is a bounded firing-rate target (the gate's quantile is the escape: it fires on a fixed fraction of steps by construction). First form: the slow state conditions the world model's *prior* and the dreaming horizon only; **it does not widen the policy input**, because widening forces a fresh policy (CLAUDE.md, Stage D). Wiring the slow state to the policy is a separate, later package.

### 4.4 Agency and objects (recorded; research-stage)

*Agency.* Define the agency measure `A_t = KL( p(z | h, a_t) ‖ E_a p(z | h, a) )`, which the surprise-times-agency trigger already computes. A latent split `z = (z^a, z^e)` would require `z^e` to be independent of the action given `h`. The first step is **measurement, not architecture**: does `A_t` separate, on recorded Doom play, frames where the agent's action changed something from frames where it did not (the RES-005 step 0 design, using evaluator-side answer keys for grading only, ADR-002)? If it does not, a split has nothing to learn from.

*Objects.* `SAViSlots` exists and is trained to explain optical flow ("what moves together is an object"), which is learned, not declared. The step that would put objects *in the latent* (a state per slot, shared dynamics, attention between slots) is a large change with a thin literature at this scale. The first step is again a **measurement**: with the flow head on and the slots on, do slots persist and track the same moving region across frames (consistency of assignment under motion), without any label? Only if they do is a slot-structured latent worth building.


### 4.7 Anchored forward-backward consistency (added 2026-10-29, owner's proposal refined in discussion)

**The proposal.** Predict forward from a real state, then ask the reverse question ("given where I ended up and what I did, where did I start?"), and make both ends of the loop real: the forward pass always starts in truth and the backward pass is scored against truth. The first draft chained the loop through imagined states; the owner's refinement anchors it, and extends it to k steps.

```
y_t         = [ LayerNorm(h_t), softmax(posterior logits_t) ]            the REAL posterior state vector (no gradient)
B(y_j, a_{j-1}) -> y_{j-1}                                                the reverse model (h: squared error; z: cross-entropy to the posterior probabilities)

29a  L_back  : walk B back k steps from the REAL end y_{t+k}; every step scored against the real y;          gradient to B only
29b  L_cycle : roll the prior forward k steps from the REAL start y_t (detached) to the IMAGINED end y^_{t+k};
               walk B (parameters frozen) back k steps; every step scored against the real y;                gradient to the forward model only
cy_ratio     = L_cycle / L_back      how much worse the loop through the forward prediction is than the loop from truth
```

**Why the reverse model is frozen inside the loop.** A cycle can be satisfied by a wrong forward model that merely keeps its input recoverable (the CycleGAN "steganography" failure). Here it is easier still: the hidden state `h_{t+1}` is built from `a_t`, so an imagined state can carry the action in plain sight. Truth enters the loop only through its ends, never through the imagined middle. A reverse model trained on real states only, and not allowed to adapt inside the loop, can decode an imagined end only if it looks like a real state. The arm with the freeze removed (`29cyc_unfrozen`) is the falsifier: it should lower the cycle loss without making the forward model any more accurate.

**How it differs from the inverse-dynamics head already in the model.**

| | Inverse head (existing) | Anchored cycle (WP-29) |
|---|---|---|
| Question | which action turned the frame at t into the frame at t+1? | where was I k steps ago, given the state now and my actions? |
| Output | an action (a classifier) | a state (the previous latent), k steps back |
| Input | encoder embeddings of two real frames (`inverse_input: embed`) | the RSSM latent (`h`, `z`) and the actions |
| Which parameters it shapes | the **encoder** (and the head); by design it cannot reach the transition model, because the latent at t+1 contains the action | the **transition model** (GRU, prior, FiLM); the start of the loop is detached so the encoder is untouched |
| Horizon | one step | k steps (default 4) |
| Anchoring | both inputs real | both ends real, the middle imagined |

**Can the inverse head "get in the way"?** The two act on different parameters, so direct interference is limited. Indirect interaction is possible: the head changes the encoder, the encoder changes the posterior states that are WP-29's targets, so WP-29 chases a target the head also moves. Whether the head helps, is neutral, or hinders the loop is an empirical question, so the pilot carries `29noinv` (head removed alone) and `29cyc_noinv` (head removed with the loop). Whether the loop has a larger effect than the head is a hypothesis (H-29b): the head cannot touch the dynamics at all in the present configuration, so there is room; the size of the effect is unknown and is expected to be small at tiny size.

**What it is not.** It is not a cure for compounding error by itself: one loop of k steps scored against real states regularises the transition over k steps, nothing more. It is not a policy-learning signal: PPO's own gradient is unchanged; the effect on the agent is through a more action-sensitive world model (dream quality, imagination curiosity, features). Hypotheses are in section 6 (H-29a to H-29d).

## 5. Is it easy? An honest account

| Package (GOV-019) | Honest effort | Why |
|---|---|---|
| WP-21 objective repair (M-1 to M-4) | Small. A few lines each, all behind switches, offline pilot | Pure changes to `compute_kl_loss` and the sampler; checkpoints keep their weights |
| WP-22 JEPA-style target | Medium | New target encoder, predictor, anti-collapse losses and a probe decoder; the guard against collapse is the hard part and must be measured |
| WP-23 PC settling on the new target | Small *if* WP-20 passes; otherwise blocked | The code exists; the pilot gate is the obstacle |
| WP-24 per-dimension precision | Small to medium | One head and one loss, but the failure mode needs its own test |
| WP-25 time hierarchy | Medium to large | New recurrent level, new KL, new checkpoint keys, growth rules; the policy is deliberately not touched |
| WP-26 agency split | Large; start with a measurement | A split with nothing to learn from is worse than none |
| WP-29 anchored forward-backward consistency | Small to medium | A small reverse model, two extra rollouts of length k, a frozen-parameter call; the hard part is the evidence, not the code |
| WP-27 objects in the latent | Large; research | Thin evidence outside synthetic data; start with a measurement |

"Easily" is therefore true of the first two and partly of the next two; the last two are research programs and are drafted as measurements first.

## 6. Hypotheses and how each can fail (pre-registered; thresholds in ASS-023)

| ID | Hypothesis | Fails if |
|---|---|---|
| H-21 | Removing the floor on the dynamics term lets the prior keep improving: open-loop error is lower or equal, and z-info is within 20 % of the baseline | open-loop error is worse by more than 10 %, or z-info falls below 1 nat (the representation term is no longer restraining) |
| H-22 | A JEPA-style term beside pixels (`aux`) leaves the pixel probe within 10 % of baseline and improves a downstream measure (inverse-dynamics accuracy or the transfer probe) | the pixel probe worsens by more than 10 % with no downstream gain, or the embedding collapses (effective rank below the pre-registered floor) |
| H-22b | With pixels reduced (`lead`), downstream measures are no worse than the baseline's even though the pixel probe is worse | any downstream measure is worse by more than the noise floor (the embedding discarded something the heads need) |
| H-22c (falsifier) | **Without** the anti-collapse terms, the embedding collapses | it does not collapse (then the guard is not what protects it, and the test is not measuring what we think) |
| H-22d | In mode `free`, the embedding does not collapse and its open-loop error stays within the noise floor of base | it collapses, or exceeds base by more than 25 % (then pixels were doing work the latent losses do not replace) |
| H-28 | A learned error head and an ensemble of prior heads produce scores that rank realised error (Spearman rho > 0.3) and rise on held-out episodes | rho <= 0.1, or no rise on held-out episodes (then the scores do not measure what they claim) |
| H-29a | The reverse model, trained from real end states, predicts earlier states better than copying the later state (cy_back below the copy baseline) and its loss falls during training | it does not (then the state vector or the reverse model is ill-posed) |
| H-29b | With the loop (`29cyc`), the sampled error at the last imagined step is lower than base's by more than 3 %, with the one-step error and z-info within the gates | it is higher by more than 3 %, or within 1 % (no effect at this size) |
| H-29c (falsifier) | With the reverse model unfrozen (`29cyc_unfrozen`), the cycle loss is LOWER than the frozen loop's but the open-loop error is not better | its open-loop error is clearly better too (then the freeze is not what matters and the design is reviewed) |
| H-29d | Removing the inverse head (`29noinv`, `29cyc_noinv`) changes the loop's effect by less than 5 % (the head does not get in the way) | it changes by more than 5 % either way |
| H-24 | A learned per-dimension precision separates a predictable dimension from a pure-noise dimension in the test fixture | the precisions are equal within 2x on the fixture, or the noise dimension's precision exceeds the signal's |
| H-25 | A slow level improves multi-step (k >= 16) open-loop embedding error without hurting one-step error | one-step error worsens by more than 10 %, or the gate degenerates (fires on under 2 % or over 98 % of steps) |
| H-26 / H-27 | The agency gap and slot-tracking measurements show structure on recorded play | the measurement is at chance on recorded play; then 4.4 is not built |
| H-C | On the unchanged baseline, sampled futures are *under-dispersed* (dispersion ratio below 0.8) or the prior drifts: KL(posterior ‖ imagined prior) at 12 steps exceeds 4x its 1-step value | the dispersion ratio is within 0.8 to 1.25 and the drift ratio is under 4x (then L-2 and L-4 are not the bottleneck at this size, and no stronger predictive structure is proposed) |

Predictions are written in GOV-019 section 7 *before* any run, as the program's rule requires.

## 7. Out of scope, deliberately

- **Active-inference expected-free-energy objectives.** Elegant, with little evidence of an advantage over PPO plus curiosity at this scale; not drafted.
- **Local learning of the encoder, GRU, decoder and heads.** Unchanged from [RES-010](res-010-predictive-coding-core.md) section 5; a separate package after the latent core's pilot.
- **Retrieved memory read by the world model** (4.6). WP-18 covers the policy side. A world model that reads retrieved episodes is recorded here and in [RES-007](res-007-hard-and-deferred-differences.md) terms as deferred; it depends on WP-18's tests.
- **Changing the policy's math** (PPO, GAE, the KL stop). The policy was walked through with the world model, and its open items are in [ASS-003](../assurance/ass-003-policy-learning.md).
- **Larger stochastic codes.** The code uses at most 160 bits and measured z-info is 10 to 36 nats (about 14 to 52 bits); capacity is not the bottleneck, and [RES-004](res-004-rssm-size-experiment.md) found size does not matter at this stage.

## 7a. Considered on the owner's question (2026-10-29): another model family, and confidence-gated imagination

**Owner decision, same day (WP-28 built the same day as outputs only, GOV-019 section 11e).** Do not swap the model family. Add TD-MPC2's one transferable ability, prediction in latent space with no pixel decoder, inside the current RSSM (WP-22, mode `free`, GOV-019 section 4). Keep the confidence scores as **outputs only (WP-28)**; the policy gate, the safety trigger and the imagined-reward penalty described below are **declined** and are kept here only as the record of what was considered and why it was risky.

**Replacing the RSSM by TD-MPC2: not adopted.** TD-MPC2 learns a decoder-free latent model with deterministic dynamics, plans with a sampling optimiser (MPPI) over short horizons (a few steps) and bootstraps with a learned value ensemble. (a) It does not dream longer with less error; it avoids compounding error by not dreaming far. (b) Deterministic latent dynamics cannot represent a branching future (a monster that may turn either way), which is the case this note's section 3.1 is about. (c) MPPI is built for continuous actions; the Doom action layout is discrete (16 valid actions) and the policy here is an option-based PPO whose curiosity and dream training read the RSSM latent. (d) It adds planning compute per step on an 8 GB card with 8 streams ([ADR-005](../decisions/adr-005-compute-pressure-order.md)). (e) A replacement is a rewrite, not one difference ([GOV-008](../governance/gov-008-human-like-learning-motivation.md)). **What is taken from it:** the decoder-free latent-consistency target, which is WP-22, kept inside the RSSM.

**Confidence scores and a gate on imagination (considered; the confidence outputs are WP-28, the gate and penalty are declined).** The idea is established under other names (ensembles of dynamics heads in PETS and MBPO, an uncertainty penalty in MOPO, disagreement as a curiosity signal in Plan2Explore). Sketch, to be examined after the calibration baseline:

```
K prior heads on h:      p_k(z | h),  k = 1..K          (cheap: heads on the existing h; no second model)
epistemic uncertainty:   u_t = mean_i  Var_k[ p_k(z_i | h_t) ]   or the mean pairwise KL between heads
gate on an imagined rollout:   stop (or discount) when u_t exceeds tau_t = a running quantile of the stream's own u
reward in imagination:   r~ = r - lambda * u_t           (pessimism, MOPO form)
```

Cautions (they are the reasons the gate was declined, and WP-28 is built so that none of them can occur, because nothing consumes the scores): (i) **guard-becomes-latch** ([CLAUDE.md](../../CLAUDE.md) section 4.1): if dreaming stops wherever the model is unsure, the agent never learns there; a quantile threshold over the stream's own uncertainty is the escape, because real experience lowers `u` in those states; (ii) **uncertainty is also the curiosity signal**: the gate must apply to imagined training only and never to real-world curiosity; (iii) **"safety" cannot be declared**: the learned version is the continue head (death prediction) and its confidence, not a hand-written danger list; (iv) it is only worth building if the baseline calibration (ASS-023 2.3) shows the model is poorly calibrated, otherwise the gate has nothing to correct. The acronym "RLCD" in the owner's message was not identified with a world-model technique (the method of that name known to the author is a language-model alignment procedure); the mechanism above is the author's reading of the intent and is to be confirmed with the owner before it is drafted as a package.

## 8. Learned, not declared

Each proposal was checked against the standing rule ([GOV-008](../governance/gov-008-human-like-learning-motivation.md), root `CLAUDE.md` section 0):

- 21: no meaning enters; constants are numerics (floor, mixing).
- 22: the target is the agent's own encoder's average; nothing says what to attend to. The anti-collapse terms say "do not be constant", not what to represent.
- 24: precision is learned from the residuals the agent produces.
- 25: a fixed stride is capacity (a declared number, like layer width) and is the control; the surprise-gated boundary is the learned form.
- 26, 27: the first steps are measurements; the agency gap uses only the agent's own actions, and slots earn their regions by explaining motion.
- No engine state is read at any point (ADR-002); evaluator-side labels may grade a measurement and never enter a loss.

## 9. Risks

- **Many changes at once.** The rule is one difference at a time ([GOV-008](../governance/gov-008-human-like-learning-motivation.md)). The plan is therefore a *sequence* of independently switchable packages, each with its own pilot, not one bundle ([ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md)).
- **Pixel-based telemetry depends on the decoder.** Open-loop error, the viewer and several tests read decoded frames. The probe decoder keeps every one of them working in every mode.
- **A busy host.** About 100 host-hours are queued ([ASS-013](../assurance/ass-013-unattended-test-campaign.md)); every pilot here queues behind that.
- **Confounds.** WP-20 and WP-22 both touch the embedding path. They must not be in the same arm; GOV-019 sequences them.
- **An unrun design.** Nothing here has been executed.

## 9a. Knowledge notes (2026-10-29; recorded for reference, no proposal and no package)

The owner asked that the following be recorded as knowledge only. Tags: **[measured]** = observed in this repository's runs and records; **[code]** = read in the code; **[general]** = standard in the literature, not measured here.

### 9a.1 Outliers in the world model, and why "a bit of uniformity" is not one thing

- Four different things go by "outliers": (a) rare-class **probability** outliers that make the KL and its gradient spike; (b) **data** outliers, a few frames (a damage flash, a respawn, a scene cut, a map change) that dominate a summed pixel loss; (c) **latent** outliers (`h` is LayerNorm'd and `z` is one-hot, so neither can really blow up; the encoder embedding and the logits can) [code]; (d) **random actions**, which are legitimate data; the harm measured here came from *mislabelled* actions under the real-time lag, not from randomness ([ASS-006](../assurance/ass-006-realtime-action-lag-incident.md)) [measured].
- Uniform mixing of the categorical probabilities (`unimix`, WP-21c) addresses (a). In the build it mixes into the sampler as well as the loss, so at 1 % about 27 % of frames have at least one of the 32 categoricals redrawn when the model is confident (1 - (1 - 0.0097)^32); whatever reads the sampled latent, including the policy, sees that noise [general, computed]. Applying the mixing in the loss only would bound the KL without changing the sampled latent; this is a remark, not a package.
- Other mechanisms in the literature for (b) and (c): robust pixel losses (Charbonnier or Huber), per-sequence loss capping, soft caps on logits, rank-based or capped replay priorities (raw-error priorities over-sample outliers; the replay's prioritisation is off in `configs/universal.yaml`) [general, code]. **How heavy-tailed the per-frame error is in this system has not been measured.**

### 9a.2 Weaknesses of the RSSM + PPO combination

World model [tag]:
- Reconstruction decides what the latent keeps, not what the agent needs; the latent collapsed to 0.00-0.06 nats per frame once and read as healthy [measured].
- The 32 categoricals are conditionally independent given `h`; a single draw can mix incompatible branches [code].
- It models randomness in the world, not its own ignorance; no epistemic uncertainty, so it can be confidently wrong out of distribution [general].
- Imagination compounds error with horizon; a policy trained on dreams can exploit model errors [general].
- One GRU of memory; no retrieval of past episodes [code].
- Hand-set KL weights and free nats; the clamped KL reads exactly 0.110 at its floor and carries no information [measured]; the dynamics term is clamped contrary to its docstring [code].
- Metrics roll out an argmax, not samples [code].
- The straight-through gradient through discrete `z` is biased [general].

PPO [tag]:
- On-policy: data is used once and discarded; one update per roughly 3.5 minutes, about 17 an hour [measured, ASS-003].
- Advantage noise: a critic offset of about +-0.2 became most of the advantage after normalisation [measured, ASS-003].
- Entropy stayed at 97-98 % of uniform on Doom, so the policy stayed near random [measured, ASS-003].
- Sparse or absent extrinsic reward and long horizons: the agent never left MAP01 and found no exit [measured].
- The clip does not guarantee a trust region; a per-minibatch KL stop froze the actor on noise [measured, ASS-003].
- The critic chases a non-stationary reward whose weights and sources change (curiosity weights decayed, episodic novelty became 66-96 % of income) [measured].
- A discrete action space with masks needs logit bounding that must match at act and train time [code].

Interaction [tag]:
- The world model is not trained for the policy's needs and moves under it; a resize or a change of the latent forces a fresh policy [measured, Stage D].
- Prediction-error rewards pay for unpredictable things, so a stochastic world can reward noise; the farm detector and ledger alarms exist because of this [measured].
- Dream distillation toward a near-uniform teacher pulled the actor toward uniform [measured, ASS-003].
- Action lag mispaired every transition with the wrong action [measured, ASS-006; fixed behind switches, behaviour not confirmed better].
- Reward numbers misled every time, so progress is judged by other measures [measured, CLAUDE.md section 9].
- The two learners share one GPU; world-model training and the acting loop are kernel-launch bound at the live batch size [measured].

## 9b. Results read (2026-10-30; recorded, not an interpretation of the program's claims)

The baseline calibration of the unchanged model ([GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) section 11h) answers part of section 3.1: **H-C holds in its first half** (the sampled futures are under-dispersed: dispersion 0.164 against a calibrated 1.0; it also reads 0.15 to 0.21 in every other base run) and **fails in its second** (the prior does not drift: the 12-step to 1-step divergence ratio is 1.26, far below the 4 that H-C names). The limits L-1 to L-5 therefore read, for this model at tiny size on fixed Doom data: **L-4 (compounding error) is small; L-1 and L-5 matter** (the argmax rollout is about 9 % worse than a sampled one, and calibration had never been measured); the large quantity is the one-step prior-versus-posterior divergence (about 21 nats per frame), i.e. the prior explains little of what the posterior encodes, which is a weakness of the prior at step one and not a property of long horizons. The prior is under-confident (it is right about 37 % of the time while stating 27 % confidence). This bears on the proposals: the benefit expected of WP-25 (a time hierarchy, aimed at long horizons) and of WP-29 (a loop over k steps) rests on a compounding problem the baseline does not show; the weakness is in the one-step prior. Pilot results for WP-21, WP-22 and WP-29 are in GOV-019 11h; none licenses a claim.

## 9c. Correction to the KL interpretation, 2026-10-30

The earlier assertion in section 3 that DreamerV3 free nats belong only on the representation term is incorrect. The [official RSSM implementation](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/rssm.py) applies its free-nats maximum to **both** dynamics and representation KL (`RSSM.loss`, inspected 2026-10-30). The observation that our clamped term has zero gradient below its floor remains a code fact; it does not establish that the established method is implemented incorrectly, nor that removing the floor improves learning. WP-21's no-dynamics-floor option is an empirical ablation of that design choice. Earlier protocols and results remain historical, not rewritten as corrected evidence.

The additional two-review recommendations are now 15 individually selectable, default-off experiments: [GOV-020](../governance/gov-020-rssm-experiment-program.md) and [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md). Adaptive capacity in that program preserves both current KL floors. No theoretical proposal is a proven benefit or a universal best choice.

## 9d. Readings qualified, 2026-11-01

Sections 3, 3.1 and 9b stay as written. Later review ([RES-012](res-012-combined-learning-hypotheses-catalogue.md), [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md)) qualifies them: (1) M-9's audit is done: dream, curiosity and prospection rollouts all run in eval mode and take the argmax. (2) The "weak one-step prior" may largely be code churn in a nearly free latent, since the mean over categoricals prices a nat about 53 x below DreamerV3; this is an inference, tested by [ASS-027](../assurance/ass-027-learning-ladder-protocol.md) rung 1. (3) "L-4 is small" reads a ratio on a 21-nat floor while sampled pixel error grows 75 % over 12 steps, so compounding is not shown to be small. (4) "M-1" floors were mostly inactive at the measured KL.

## 10. Related records

[ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md), [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md),
[ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md), [RES-010](res-010-predictive-coding-core.md),
[GOV-016](../governance/gov-016-predictive-coding-core-plan.md), [ADR-007](../decisions/adr-007-two-selectable-world-model-cores.md),
[ASS-019](../assurance/ass-019-predictive-coding-core-comparison-protocol.md), [RES-004](res-004-rssm-size-experiment.md),
[RES-005](res-005-skill-discovery.md), [GOV-009](../governance/gov-009-implementation-plan.md) (WP-18, WP-19),
[GOV-008](../governance/gov-008-human-like-learning-motivation.md), [ARC-001](../architecture/arc-001-architecture.md), [ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md).

## 11. External references

These motivate the design. None validates this implementation; identifiers should be confirmed against the publisher before any use outside this repository.

- Hafner, Pasukonis, Ba and Lillicrap (2023), *Mastering Diverse Domains through World Models* (DreamerV3), [arXiv:2301.04104](https://arxiv.org/abs/2301.04104): the objective, free bits, KL balancing and uniform mixing.
- Assran et al. (2023), *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), [arXiv:2301.08243](https://arxiv.org/abs/2301.08243); Bardes et al. (2024), *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA), [arXiv:2404.08471](https://arxiv.org/abs/2404.08471): prediction in representation space.
- Bardes, Ponce and LeCun (2022), *VICReg*, [arXiv:2105.04906](https://arxiv.org/abs/2105.04906): the variance and covariance terms that prevent collapse. Grill et al. (2020), *Bootstrap Your Own Latent* (BYOL), [arXiv:2006.07733](https://arxiv.org/abs/2006.07733): the EMA target network.
- Chung, Ahn and Bengio (2016), *Hierarchical Multiscale Recurrent Neural Networks*, [arXiv:1609.01704](https://arxiv.org/abs/1609.01704); Saxena et al. (2021), *Clockwork Variational Autoencoders*, [arXiv:2102.09532](https://arxiv.org/abs/2102.09532); Hafner et al. (2022), *Deep Hierarchical Planning from Pixels* (Director), [arXiv:2206.04114](https://arxiv.org/abs/2206.04114): temporal hierarchies.
- Locatello et al. (2020), *Object-Centric Learning with Slot Attention*, [arXiv:2006.15055](https://arxiv.org/abs/2006.15055); Kipf et al. (2022), *Conditional Object-Centric Learning from Video* (SAVi), [arXiv:2111.12594](https://arxiv.org/abs/2111.12594); Wu et al. (2023), *SlotFormer*, [arXiv:2210.05861](https://arxiv.org/abs/2210.05861): objects from motion and in dynamics.
- Seitzer et al. (2022), *On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks*, [arXiv:2203.09168](https://arxiv.org/abs/2203.09168): the beta-weighted NLL for learned variances.
- The predictive-coding sources are listed in [RES-010](res-010-predictive-coding-core.md) section 8.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-026](../assurance/ass-026-rssm-experiment-implementation-findings.md): RSSM experiment implementation: findings and outstanding host evidence
- [RES-013](res-013-learning-loop-component-designs.md): Designs for the learning-loop components: equations, new parts and failure modes
<!-- backlinks:end -->
