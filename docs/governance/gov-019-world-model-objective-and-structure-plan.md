# Implementation plan: world-model objective repair, latent-prediction target and structured latents (WP-21 to WP-29)

> **Document control:** [GOV-019](../README.md#governance) · Governance / implementation plan · **State:** Proposed; WP-21 and its calibration measurement BUILT behind default-off switches and QUEUED for tests on `main` (2026-10-29, section 11; the first run of the suites failed on test defects, corrected and re-queued, section 11f); WP-22 and WP-29 BUILT behind default-off switches and queued the same day (sections 11c, 11d); WP-28 BUILT the same day but NOT yet staged on `main` (section 11e); WP-23 to WP-27 plan only (owner decisions of 2026-10-29 are in section 9a). Nothing has been run · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-10-28. **Authority:** the owner, 2026-10-28 (draft the improvements; docs only). **Motivation and critique:** [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md).
**Decision record:** [ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md). **Test protocol:** [ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md).
**Related plan:** [GOV-016](gov-016-predictive-coding-core-plan.md) (WP-20), whose pilot gate this plan does not alter.
Per the branch override ([CLAUDE.md](../../CLAUDE.md) section 0), code changes begin only when the owner issues the instruction for a named package.

## 1. Scope

Nine packages (WP-21 to WP-29), numbered after WP-20, each a single switchable difference, in an order that puts the cheapest and most certain first:

| WP | Name | One-line purpose | Depends on | Effort (RES-011 s5) |
|---|---|---|---|---|
| WP-21 | Objective repair | Fix the KL implementation (M-1 to M-4): no floor on the dynamics term, per-frame floor on the representation term, uniform mixing, probability-gradient sampler | none | Small |
| WP-22 | Latent-prediction target, decoder-free | A JEPA-style embedding target from an EMA encoder, predicted from the model's prior; stepwise `aux` -> `lead` -> `free`, where `free` removes pixel reconstruction from the training signal (owner's aim, 2026-10-29); a detached probe decoder keeps the measurements | none (compared with `base`; independent of WP-21) | Medium |
| WP-23 | Settling on the new target | WP-20's predictive-coding inference with the WP-22 embedding as `x` | WP-20 pilot passed, WP-22 passed | Small if unblocked |
| WP-24 | Learned per-dimension precision | Replace the scalar observation precision with a learned, context-dependent one | WP-23, or WP-22 alone with backprop settling | Small to medium |
| WP-25 | Time hierarchy | A slow level, fixed stride then surprise-gated, conditioning the prior and dreaming | WP-21 passed | Medium to large |
| WP-26 | Agency measurement, then split | Measure whether the agency gap carries structure; build a split only if it does | RES-005 step 0 | Large; research |
| WP-27 | Object measurement, then slot latent | Measure slot tracking from the flow-trained slots; build a slot-structured latent only if it tracks | flow head on | Large; research |
| WP-29 | Anchored forward-backward consistency | A reverse model trained from the REAL end state, and a loop that rolls the prior forward k steps from the real start and walks the FROZEN reverse model back to it, scored against the real states at every step | none (compared with `base`; independent of WP-21 and WP-22) | Small to medium |
| WP-28 | Confidence scores (outputs only; BUILT 2026-10-29, not staged) | The world model outputs calibrated uncertainty about its own predictions: disagreement of an ensemble of prior heads, and a head that predicts its own error. **Nothing consumes them**: no gate, no reward penalty, no safety trigger | none (judged by the measure C7; independent of the other pilots) | Small to medium |

Not in scope: policy math, local learning of the encoder / GRU / heads, retrieved memory read by the world model, active-inference objectives, replacing the RSSM by another model family (RES-011 sections 7 and 7a). The policy gate, the imagined-reward penalty and the safety trigger once considered for uncertainty-aware imagination were **declined by the owner on 2026-10-29** (RES-011 section 7a); WP-28 keeps only the confidence outputs.

## 2. Constraints that bind every package

1. **One difference at a time.** Each pilot and each A/B differs from its baseline in one package ([GOV-008](gov-008-human-like-learning-motivation.md)).
2. **Default off; off is byte-identical** (ADR-009 1). Each package ships with a suite that fails if the off-state changes the graph, parameters or a loss value.
3. **Learned, not declared; no engine reads** (RES-011 section 8). Evaluator-side labels may grade a measurement, never enter a loss ([ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md)).
4. **Tests run on `main`, queued by `tools/campaign.py`** (evidence comes from there only); **a new short suite is first run locally as a pre-flight** (owner, 2026-10-29; ASS-013 section 9) ([ASS-013](../assurance/ass-013-unattended-test-campaign.md)). Short unit and contract suites follow the existing convention for the tier they belong to.
5. **Compute order** ([ADR-005](../decisions/adr-005-compute-pressure-order.md)): model size, then streams, then step rate. Both arms of a comparison run the same configuration.
6. **A behaviour claim needs five seeds of one hour, positive on all five** ([ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md)). A passed pilot licenses the A/B; it is not a claim.
7. **Guards need an escape** (CLAUDE.md section 4.1), stated per package below.
8. **The pixel decoder and its telemetry stay working** in every mode (ADR-009 4).

## 3. WP-21. Objective repair

**Theory.** RES-011 section 3: M-1 (the dynamics term is clamped although its docstring says the prior must always learn), M-2 (the floor is per variable), M-3 (no uniform mixing, `log(p + 1e-8)`), M-4 (a noisier sampler gradient). These are repairs of an established objective, not a new one.

**Equations (as built, 2026-10-29).** One correction to the first draft of this section: the first draft wrote the KL as a per-frame *sum* over the 32 categoricals. Today's loss is the *mean* over them, so the sum would have made the KL 32 times stronger and changed two things at once. The built form keeps the mean (the sum divided by the number of categoricals `S`) so that `kl_scale` keeps its meaning and each arm differs in the named option only.

```
p~   = (1 - eps) * softmax(logits) + eps / K          eps = unimix (default 0), K = 32 classes     (prior and posterior)
KL_i(a ‖ b) = Σ_k a~_k * ( log a~_k - log b~_k )        no 1e-8 when unimix > 0: the mixing bounds the log
KLsum(a ‖ b) = Σ_{i=1..S} KL_i(a ‖ b)                    per-frame total over the S = 32 categoricals

L_dyn = mean_i KL_i( sg[q] ‖ p )                         21a: NO floor.  Default: mean_i max(0.1, KL_i)
L_rep = max( F, KLsum( q ‖ sg[p] ) ) / S                 21b: ONE floor of F nats on the per-frame sum.  Default: mean_i max(0.1, KL_i)
L_KL  = 1.0 * L_dyn + 0.1 * L_rep                        (the 1.0 : 0.1 ratio and the overall kl_scale 0.3 are kept)

Sampler (21d):   z = onehot( sample(p~) ) + p~ - sg[p~]                (gradient of the probabilities)
```

With S = 32, `F = 3.2` makes the frame floor on the representation term the same size as today's total allowance (`max(F, 0) / 32 = 0.1`); the test asserts it.

Today's form, for comparison, is `mean_i[ 1.0 * max(0.1, KL_i(sg[q]‖p)) + 0.1 * max(0.1, KL_i(q‖sg[p])) ]` with `softmax` probabilities and a Gumbel-softmax sampler.

**Sub-changes, each its own key and its own arm** (so each is a single difference):

| Key (under `world_model`) | Change | Default |
|---|---|---|
| `kl_dyn_floor: perfeature \| none` | 21a: remove the floor from the dynamics term | `perfeature` (today) |
| `kl_rep_floor: perfeature \| frame` and `kl_rep_free_nats` | 21b: floor on the per-frame sum for the representation term; F is a pilot variable (see ASS-023: 1.0 and 3.2, the latter equals today's total allowance) | `perfeature`, 0.1 |
| `unimix: 0.0` | 21c: uniform mixing eps in prior, posterior, KL and sampling | 0.0 (off) |
| `z_sampler: gumbel \| st_probs` | 21d: the sampler | `gumbel` |

**Why this order of arms.** 21a is the finding with the clearest stated intent (the code's own docstring). 21b is only meaningful once 21a is decided, because the representation floor is what then bounds the posterior. 21c is numerics. 21d changes gradients of every head, so it goes last.

**Escape (guard-becomes-latch).** Removing the dynamics floor cannot latch anything: it only lets the prior keep learning. The representation floor `F` is a constant; the pilot reports z-info so that a floor that is too strict (z-info under 1 nat) is seen, and the autoscaler's existing hold on z-info below 1 nat remains the live monitor.

**Tests.** Unit: the off-state reproduces today's `compute_kl_loss` bit for bit on a fixed batch; with `unimix > 0` the KL stays finite when a class has probability exactly 0 and 1 (the old form returns a large value); with `kl_dyn_floor: none`, the prior's gradient is non-zero for a batch whose per-variable KL is 0.05 (today it is zero); with `z_sampler: st_probs` the forward sample equals a categorical draw and the gradient equals that of the probabilities (compared to an analytic case). Falsifiers: each test fails on the old code.

**Pilot arms** (ASS-023 stage 1; names as built in `tools/wm_pilot.py`): `base`, `21a`, `21b1` (= 21a + frame floor F = 1.0), `21b32` (= 21a + frame floor F = 3.2), `21c` (unimix 0.01), `21d` (st_probs). Six arms at tiny size, 3,000 steps, same batches, is about the cost of `pc_pilot2`. Each arm differs from its comparator in exactly the named option (`21b1`/`21b32` build on `21a`, which the test asserts). Every arm also reports the calibration measurements of ASS-023 2.3.

**Step 0, the calibration baseline (RES-011 section 3.1).** Before the arms are judged, the unchanged model is measured once for the sampled-versus-mode error, best-of-N, dispersion, multi-step prior drift and reliability (`tools/wm_calibration.py`, stage `wm_calibration_base`). It has no pass or fail; its numbers are the reference for the calibration flags.

## 4. WP-22. Latent-prediction target (JEPA-style)

**Theory.** RES-011 section 4.1. The model is paid for predicting a representation of the future with the actions taken, not for painting pixels.

**Equations.** As in RES-011 4.1: EMA target encoder `f_xi`, predictor `P_psi` from the rolled-forward prior, `L_pred = Σ_k w_k * mean_d (e^_{t+k} - sg[e'_{t+k}])^2`, variance and covariance guards `L_var`, `L_cov`, and a probe `L_probe` with the gradient stopped at the latent.

**Keys** (`world_model.latent_target`): `mode: off | aux | lead`, `horizons: [1, 4, 16]` (the model's existing horizons, so no new capacity decision), `ema: 0.996`, `weight`, `var_weight`, `cov_weight`, `pixel_weight` (only used in `lead`; `aux` keeps 1.0), `anticollapse: true`.

**Modes** (each a separate pilot arm; each must pass before the next is built into any A/B, ADR-009 5):

- `aux`: pixel loss unchanged, `L_pred + anti-collapse` added. Question: does it help without hurting.
- `lead`: pixel loss weight lowered to `pixel_weight` (0.3, then 0.1); the decoder still shapes the latent, at that weight (first draft said the decoder moved to the probe here; as built, only `free` detaches it). Question: can the pixels be demoted.
- `free` (**the owner's stated aim, 2026-10-29: predict in latent space with no pixel decoder inside the RSSM**): `pixel_weight = 0`. Nothing in the training signal comes from reconstructing pixels; the latent is shaped by the latent-prediction loss, the anti-collapse terms, the KL, and the reward, continue and inverse heads. The decoder is kept as a detached probe (`L_probe`: it reads a stop-gradient latent and is still trained, so open-loop error, the viewer and the pixel-based tests keep working). Removing the decoder from the compute path altogether (`probe: false`) is NOT built; it would change what the per-sequence priorities and several readers expect. Question: can the model do without pixels as a training signal at all.
- `anticollapse: false` is the falsifier arm and is run in the pilot, never in an A/B. **It is run on `free`** (arm `22free_nog`), because with pixels still present (`aux`) collapse cannot occur and the arm would prove nothing; the first draft named it `aux_noguard`.

**What `free` risks, and how it is judged.** Without a pixel term, small and task-relevant detail (an enemy a few pixels wide) is kept only if the reward, continue, inverse and latent-prediction losses ask for it. The pilot's data has no rewards and no labelled action head, so pilot gates on `lead` and `free` cover stability, collapse (effective rank of the embedding) and one **downstream probe that exists offline without rewards**: a linear inverse-dynamics probe on the encoder embeddings `[e_t, e_t+1] -> a_t` (ASS-023 Amendment 3), with the pixel probe decoder reported and not gated; the reward-head and inverse-dynamics clauses, and the adaptability measure, are judged in stage 2 (ASS-023 Amendment 1). A `free` that passes the pilot is therefore a licence for the five-seed A/B only, never a claim.

**Relation to WP-19.** WP-19's `predictive` mode (InfoNCE between consecutive embeddings, no action, no model state, no EMA target) is a different loss. When this package is executed, `representation.py` is read first and the plan records one of: reuse the augmentation and projection, or supersede the mode. WP-19 is not run in the same arm as WP-22.

**Information for WP-20.** `P_psi`, trained by backprop, does the job of the PC core's `obs_pred_net` (predict an embedding from the model state). Its result separates "the target is hard to predict" from "the local rule does not converge" (GOV-016 11h). This is recorded as an additional reading of the WP-22 pilot, not as a gate on WP-20.

**Escape.** Collapse is detected, not assumed away: the pilot and every run log embedding standard deviation per dimension, effective rank (exp of the entropy of the normalised singular values of the batch embedding), and z-info. If effective rank falls below the pre-registered floor, the run ends in the stage record as a collapse, not as "worse".

**Tests.** Unit: with the guards on, an encoder that outputs a constant incurs a large `L_var`; with them off the same encoder drives `L_pred` to zero (the falsifier: this proves the guard is the thing preventing collapse). The target encoder receives no gradient and moves only by EMA (parameter delta equals `(1 - m)(theta - xi)`). `L_probe` produces no gradient on any latent-side parameter. Off-state byte-identical to baseline. In `lead` the decoded-frame telemetry is still produced.

## 5. WP-23. Settling on the new target

**Change.** With `core: pc` and `latent_target.mode != off`, the settling's observation `x` is the WP-22 *target* embedding (stop-gradient, EMA encoder) instead of the online embedding. Everything else in WP-20 is unchanged.

**Gate.** Not built until WP-20's pilot has passed *or* the owner chooses to run settling with backprop-trained networks (`pc_learning: backprop`, the `pc_bp` arm) as the experiment. Reported either way as what it is.

**Equation.** As in GOV-016 / RES-010: `E(l) = 0.5 * Pi_o * mean_d (x_d - g(h, softmax(l))_d)^2 + Pi_p * KL(softmax(l) ‖ prior)`, with `x = sg[e']`.

**Tests.** The settled energy is lower than the amortised guess's on a fixture; refusals are counted; off-state equals WP-20 as it stands.

## 6. WP-24 to WP-29

### WP-24. Learned per-dimension precision

`log sigma_d^2 = v_d(h)`, `Pi_d = 1 / (exp(v_d) + eps)`, loss `L_nll = mean_d[ (x_d - xhat_d)^2 / (2 exp(v_d)) + 0.5 v_d ]` in the beta-weighted form (gradients of the squared term scaled by `sg[exp(v_d)]^beta`, beta 0.5) with `v` bounded to `[-6, 2]`. **Tests:** a fixture with one predictable dimension and one pure-noise dimension; the precision of the first must exceed the second by more than 2x, and both stay finite; scalar precision remains available. **Escape:** the bound on `v` is the escape; a dimension cannot be switched off completely. **Failure:** variance inflation on hard dimensions (the reason for the beta weighting).

### WP-25. Time hierarchy

Equations in RES-011 4.3. Keys `world_model.hierarchy`: `mode: off | stride | surprise`, `stride: 8` (the control, capacity not meaning), `target_rate: 0.1` (surprise mode: the gate fires on that fraction of steps by construction, which is the escape), `slow_hidden`, `slow_stoch`. **First form wires the slow state to the fast prior and to imagination only; the policy input is unchanged** (ADR-009 6). **Tests:** off byte-identical; the slow state is constant between gates and changes at a gate; the surprise gate fires within `[0.5, 2]` x `target_rate` on a synthetic stream with a known number of surprises, and does not latch at 0 or 1 on a constant stream; slow-level KL is balanced by the WP-21 form; growth refuses a hierarchical model by name. **Failure:** one-step error worsens, or the gate degenerates.

### WP-26. Agency measurement, then split

**Step 0 (measurement only, no model change).** Compute `A_t = KL( p(z | h, a_t) ‖ E_a p(z | h, a) )` over recorded Doom play and grade it against evaluator-side answer keys (damage dealt, pickup, door), as RES-005 step 0 does for surprise-times-agency. Report AUC. **Step 1 (only if AUC is above the pre-registered floor):** a latent split `z = (z^a, z^e)` with a loss that makes `z^e`'s prior invariant to the action (the gap above, penalised), tested on the fixture where one half of the world responds to the action and one half does not. If step 0 is at chance, WP-26 is closed as a negative result.

### WP-27. Object measurement, then slot latent

**Step 0 (measurement only).** With the flow head and `slots` on, measure assignment consistency: the fraction of moving regions that keep their slot across frames, without labels; optionally graded against evaluator-side object tracks. **Step 1 (only if consistency is above the pre-registered floor):** a slot-structured latent (one small categorical state per slot, shared dynamics, attention between slots). Otherwise closed as a negative result and recorded in the deferred-differences register ([RES-007](../research/res-007-hard-and-deferred-differences.md)).

### WP-28. Confidence scores (outputs only)

**Owner decision, 2026-10-29.** Keep the idea that the world model outputs confidence scores about its own predictions; **ignore the policy gate and the safety trigger** (and with them the imagined-reward penalty). The scores are an output and a measurement. Nothing in the policy, the curiosity, the reward, the dream training or the replay reads them. Using them for anything requires a new record (ADR-009 9).

**Two readouts, built as separate arms** (each stop-gradient: the confidence heads read `sg[h]` and their losses reach no parameter of the encoder, GRU, prior, posterior or decoder, so they cannot distort the model they describe):

```
(a) Ensemble disagreement (epistemic: "the model does not know")
    K = 4 extra prior heads  p_k(z | sg[h]),  trained like the prior (KL toward sg[q]) on a random 50 % of the batch rows each (a bootstrap mask, so the heads differ)
    u_ens(t) = mean over categoricals i and pairs (j,k) of  JS( p_j,i , p_k,i )          (Jensen-Shannon, nats)

(b) Learned error head (aleatoric plus epistemic: "I expect to be this wrong here")
    c(t) = MLP( sg[h_t] )  ->  predicted log of the realised one-step error
    target e(t) = sg[ KLsum( q_t ‖ p_t ) ] (nats per frame);  loss = ( c(t) - log(e(t) + 1e-3) )^2
    u_err(t) = exp( c(t) )
```

Output (**as built, 2026-10-29; the first draft said "in the model's `infos` and in one telemetry line per segment"**): the scores appear in the training metrics (`cf_*`: mean and 90th percentile of each score, the realised error, both losses) and on demand from `WorldModel.confidence_scores(h)`. They are **not** computed in the acting path (`observe_sequence`): nothing reads them there and the acting loop is cost-limited. The loop's progress printer is not changed. The module adds `K` small heads and one MLP on `h` (default hidden width 128; parameters reported against gate W0, which is computed for information).

**Keys** (`world_model.confidence`, default `mode: "off"`): `mode` (off | ens | err | both), `heads` (4), `bootstrap` (0.5), `hidden` (128), `weight` (1.0), `err_floor` (0.001). Built in `world_model/confidence.py`. The bootstrap masks come from the module's own generator, so the global random stream (and so every other term of the loss) is untouched.

**How they are judged (ASS-023 2.3, C7; never gated; `confidence_quality` in `tools/wm_calibration.py`).** On held-out windows, in eval mode: (1) Spearman correlation between each score and the realised one-step error `e(t)` and, separately, between the score at the last observed state and the realised `k = 4` step drift (a mode rollout); (2) AUROC for flagging the worst quarter of steps; (3) shift sensitivity, `mean u` on the held-out windows divided by `mean u` on 128 training windows (above 1 is the useful direction for an epistemic score); (4) the reliability (ECE) of the ensemble-mean prior against the single prior. There is **no stage 2** for this package: it changes nothing the policy sees, so it is judged by C7 only.

**Tests** (`tests/world_model/_wm_confidence_smoke.py`, each with a falsifier where one exists): off is invisible; validation by name; **outputs only** (the gradient on every non-confidence parameter equals the gradient without the module, the confidence loss alone moves nothing outside the module, the global RNG is untouched); the arithmetic (Jensen-Shannon is 0 for identical heads and ln 2 for two heads on different classes; masks differ between heads at the stated rate); the error head predicts a higher error for the noisy half of a heteroscedastic fixture (with shuffled targets it does not); the ensemble disagrees more on unseen states than on the distribution it was trained on, and less on that distribution after training than before; training is finite and the metrics are present; persistence, growth refusal, the on-demand API and no score in the acting path; the C7 functions on known cases (rank correlation, AUROC) and on a real tiny model; the pilot arm definitions and profile.

**Why no latch is possible.** Nothing is gated, so nothing can be starved; the cost of a bad score is a bad number, not a changed behaviour. That is the point of declining the gate for now.

### WP-29. Anchored forward-backward consistency

**Origin and decisions (owner, 2026-10-29).** Proposed as a way to make the forward model predict an action and not accrue error: roll forward, then ask what must have happened. Refined in discussion to anchor both ends in truth, to run k steps, and to be its own world-model package (not part of the skill work). RES-011 section 4.7 holds the argument, the comparison with the inverse-dynamics head and the hypotheses.

**Equations** (`state vector y_t = [LayerNorm(h_t), softmax(posterior logits_t)]`, the real posterior state, no gradient):

```
B(y_j, a_{j-1}) -> y_{j-1}                        reverse model: a LayerNorm MLP; h part squared error, z part cross-entropy to the posterior probabilities
L_back   (29a) = mean over steps m = 1..k of  loss( B-rollout from the REAL y_{t+k}, real y_{t+k-m} )                 gradient to B only
L_cycle  (29b) = mean over steps m = 1..k of  loss( B_frozen-rollout from the IMAGINED y^_{t+k}, real y_{t+k-m} )      gradient to the forward model only
                 y^_{t+k}: the prior rolled forward k steps from the real y_t (detached) with the real actions; its z part is the prior's probabilities
cy_ratio = L_cycle / L_back
total added = back_weight * L_back  +  cycle_weight * L_cycle        (the second term only in mode cycle)
```

Keys (`world_model.anchored_cycle`, default `mode: "off"`): `mode` (off | back | cycle), `horizons` (default [4]; starts strided by k as the horizon term does), `back_weight`, `cycle_weight`, `hidden` (256), `freeze_backward` (true). Built in `world_model/anchored_cycle.py`.

**Why frozen, and why detached.** The loop's middle is imagined, so truth enters only through its ends; an unfrozen reverse model could be satisfied by a forward model that hides its inputs in the imagined state (the hidden state is built from the action). Frozen means a reverse model trained on real states only (`functional_call` on detached parameters). The start of the loop is detached so that the term trains the TRANSITION, not the encoder (the same choice as the multi-horizon term).

**Arms** (one pilot, tools/wm_pilot.py): `29back` (the reverse model alone; changes nothing else: a control and the measurement of how well the model runs backward from truth), `29cyc` (the loop, gated), `29cyc_unfrozen` (the falsifier: never gated), `29noinv` (the inverse head removed alone) and `29cyc_noinv` (removed with the loop): these two answer the owner's question whether the inverse head gets in the way and are diagnostics, reported and never gated. Gate profile `wp29`: trainable parameters <= 1.10 x base, z-info, pixels <= 1.10 x, cost <= 1.25 x (ASS-023 Amendment 4); benefit (open-loop ratio, last-step sampled-error ratio, drift-ratio ratio, `cy_ratio`) is reported, never gated.

**Escape.** Nothing here gates or starves anything; the term only adds a loss. A bad cycle costs a worse number, not a changed behaviour. The degenerate fixed point (static frames: "nothing changes" is perfectly consistent) is watched through the benefit report, and a class-balanced or change-weighted variant is the first follow-up if the loop is found to learn only the static case; none is built.

**Tests** (`tests/world_model/_wm_anchored_cycle_smoke.py`, each with a falsifier): off is invisible; validation by name; the reverse model is paired right and learns from truth on a fixture with an exact backward relation (with actions permuted or shifted one step it does not); mode `back` changes no gradient on any RSSM or encoder parameter; in mode `cycle` the gradient reaches the GRU and prior, never the encoder or posterior, and never the reverse model when frozen (it does when unfrozen); training is finite; persistence and growth refusal; the pilot gate profile and arm definitions.

## 7. Predictions (written before any run)

These are expectations with the way each can be wrong, not claims.

| ID | Prediction | Wrong if |
|---|---|---|
| P21-1 | 21a lowers or holds open-loop error (within 5 % either way) | open-loop error rises by more than 10 % |
| P21-2 | 21a changes z-info by less than 20 % | z-info moves by more than 20 % (then the dynamics term was shaping the posterior more than assumed) |
| P21-3 | 21c removes occasional KL spikes: the 99th percentile of the per-step KL falls | no change in the tail |
| P21-4 | 21d changes open-loop error by under 5 % (a gradient-noise change) | a change above 10 % either way |
| P22-1 | `aux` holds the pixel probe within 10 % of baseline | worse by more than 10 % with no downstream gain |
| P22-2 | `anticollapse: false` collapses (effective rank below floor) | it does not collapse (the guard is not what protects the model) |
| P22-3 | `lead` at pixel weight 0.3 keeps inverse-dynamics accuracy within the noise floor | it falls below baseline minus the noise floor |
| P22-4 | `P_psi` (backprop) predicts the target embedding better than the Hebbian `obs_pred_net` does | it does not (then the target, not the local rule, is the difficulty) |
| P22-5 | `free` at tiny size keeps the embedding open-loop error within the noise floor of base and does not collapse (effective rank above the floor) | it collapses, or the embedding error exceeds base by more than 25 % |
| P24-1 | the learned precision separates signal from noise on the fixture | it does not |
| P25-1 | the slow level lowers 16-step embedding error | no change, or one-step error worsens |
| P28-1 | the learned error head ranks realised error with Spearman rho > 0.3 on held-out windows at 3,000 steps | rho <= 0.1 |
| P28-2 | ensemble disagreement is higher on held-out episodes than on training episodes (ratio > 1.1) | ratio <= 1.0 (then it measures noise, not ignorance) |
| P29-1 | `29back` leaves every forward metric within 5 % of base (it changes nothing else) | any forward metric differs by more than 5 % |
| P29-2 | `29cyc` lowers the sampled error at the last imagined step by more than 3 % against base, with one-step error and z-info inside the gates | it raises it by more than 3 %, or changes it by under 1 % (no effect at this size) |
| P29-3 | `29cyc_unfrozen` reaches a lower cycle loss than `29cyc` without a lower open-loop error | its open-loop error is clearly better too |
| P29-4 | removing the inverse head changes the loop's effect by under 5 % (`29cyc_noinv` against `29noinv`) | more than 5 % either way |
| P29-5 | `cy_ratio` falls during training in `29cyc` | it rises |
| P26-1 | the agency gap's AUC against answer keys is above 0.6 | at or below 0.5 |
| P27-1 | slots keep identity across frames for most moving regions | consistency at chance |

## 8. Order, queue and cost

Recommended order and why (updated 2026-10-29 for the owner's decisions):

1. **WP-21** first: cheapest, certain in direction, and it removes a confound from every later pilot. **Staged and queued.**
2. **WP-22** and **WP-29** are built and queued (independent, each compared with `base`). **WP-22** is the owner's priority (decoder-free latent prediction). It is compared with `base`, so it does not have to wait for the WP-21 verdict to be built; its pilot is queued after WP-21's so that any arm that passes WP-21 can be a later comparator. Its backprop predictor also informs the stalled WP-20 question.
3. **WP-28** was built on the owner's instruction (2026-10-29) and is **not yet staged**; its readouts are judged by C7, which needs no baseline threshold, and it needs no A/B. Staging it adds about 1.7 host-hours (`wm28_tests` 0.3, `wm28_pilot` 1.4) behind the stages already queued.
4. **WP-24, then WP-23** conditionally on the WP-20 outcome.
5. **WP-25** after 21 and 22: the biggest structural change that stays inside the world model.
6. **WP-26 and WP-27** as measurements, in any gaps.

Queue (WP-21, created 2026-10-29): `wm21_tests` -> `wm_calibration_base` -> `wm21_pilot`, all `on_fail: continue`, required by nothing. Reserved, not created: `t1_wp21_<arm>` (needs the owner's choice of arm after the pilot); `wm22_tests`, `wm22_pilot`, `t1_wp22_target`; and so on. The campaign holds about 100 host-hours ([ASS-013](../assurance/ass-013-unattended-test-campaign.md)); each pilot is of the order of the existing `pc_pilot2` (offline, 3,000 steps per arm), each T1 is 5 seeds x 2 arms x 1 hour (10 host-hours) as every other T1. The WP-21 stages above are queued (section 11); the A/B and WP-22 onward are not.

## 9. Open owner decisions

1. Approve the order in section 8, or reorder (for example WP-25 before WP-22).
2. WP-21b: the floor `F` (the pilot compares 1.0 and 3.2); and whether the dynamics-term change (21a) may be tried first on its own.
3. ~~WP-22 `lead`: is it acceptable to demote the pixel loss~~ Answered in section 9a (the aim is `free`, stepwise, gated).
4. WP-25: accept that the first form leaves the policy input unchanged.
5. WP-26 and WP-27: accept measurement-first and a negative-result closure.
6. Whether WP-20 continues in parallel in the queue or is paused until WP-22's reading on the target.
7. Whether to raise ADR-009 to Accepted as drafted.

## 9a. Decisions recorded (owner, 2026-10-29)

1. **The RSSM is kept; no swap to another model family** (TD-MPC2 considered and not adopted, RES-011 section 7a).
2. **WP-22's aim is latent-space prediction with no pixel decoder inside the current RSSM** (mode `free`), reached stepwise (`aux`, `lead`, `free`) and gated by the pilot and then the five-seed A/B.
3. **WP-28 keeps the confidence scores** (ensemble disagreement and a learned error head) **as outputs only**; the policy gate, the safety trigger and the imagined-reward penalty are **declined**.
4. Open questions 3 in section 9 (demoting the pixel loss) is answered in principle by decision 2; the stepwise gates still decide whether it is allowed in practice.

## 10. Risks

- **Pace.** Eight packages at one pilot and one A/B each is a long program on one host; the plan is a menu with an order, not a commitment to run all seven.
- **Interaction.** Packages interact (the KL form changes what WP-25's slow level learns). The sequence builds on passed packages only; each A/B baseline is the then-current default, recorded.
- **Unrun.** Everything here is untested; the math in section 3 has not been checked against the code's tensors beyond reading.
- **Documentation drift.** If a package is built, GOV-011-style execution notes are appended here (section 11), not edited into the plan.

## 11. Execution record

### 11a. WP-21 and the calibration measurement: built, untested (2026-10-29)

Owner instruction 2026-10-29: add the calibration section to ASS-023 and RES-011, continue the earlier work, keep the documents current and queue tasks to `main`. WP-21 is first in the order of section 8 and needs no owner choice to start (the pilot arms cover both candidate floors), so it was built; WP-22 onward was not.

What was built (all default-off; the off-state is the model before WP-21, asserted bit for bit by the suite):

| Change | Where |
|---|---|
| Sampler options `mode` (gumbel / st_probs) and `unimix`, `mixed_probs()` | `world_model/rssm.py`, `StraightThroughCategorical`; the original lines run untouched when both are at their defaults |
| `RSSM.configure_objective()`, `compute_kl_loss` dispatch, `_compute_kl_loss_options`, `prior_divergence` on mixed probabilities | `world_model/rssm.py`; the original body is kept verbatim behind `_legacy_objective()` |
| Five `WorldModel` arguments `kl_dyn_floor`, `kl_rep_floor`, `kl_rep_free_nats`, `unimix`, `z_sampler`; `unimix` with `core: pc` refused | `world_model/rssm.py`; recorded in `init_kwargs` so `world_model_arch.json` and growth carry them |
| Loop plumbing and config keys (defaults off) | `core/developmental_loop.py` (`wm_cfg.get`), `configs/universal.yaml` |
| Calibration measures C1-C6 and z-info, flags, reading rule | `tools/wm_calibration.py` |
| The pilot: arms, gate W0-W4, verdict | `tools/wm_pilot.py`; `tools/rssm_size_experiment.py build()` gained an optional `wm=` overlay (default none) |
| Contract suite (nine groups A-I, each with a falsifier) | `tests/world_model/_wm_objective_smoke.py`, registered in `tests/run_all.py` |
| Queue stages `wm21_tests`, `wm_calibration_base`, `wm21_pilot` and their registration checks | `tools/campaign.py`, `tests/world_model/_pc_pilot2_smoke.py` |

**Not run.** Per the standing rule the suite and the pilot run on `main`; they were compiled, not executed, on the development machine. A reading-through before queueing corrected three defects in the first version of the suite (an assertion bound that the unimix KL (about 8 nats per categorical) could not meet, a drift index that failed when the horizon is shorter than 12, and non-scalar loss entries read as scalars). That the suite itself may still hold errors is a risk of an unrun test, not a result.

**Differences from the plan as first drafted.** (1) The KL is the mean over categoricals, not the sum (section 3). (2) `kl_rep_free_nats` keeps its meaning per categorical when `kl_rep_floor` is `perfeature`. (3) W3's reward-head and inverse-dynamics clauses are not evaluated in the pilot (ASS-023 2.1 amendment 2026-10-29: the pilot data has zero rewards and no labelled action head); they are carried by stage 2.

### 11b. Staged and queued on `main` (2026-10-29 05:53 UTC)

Shipped as a minimal patch against the files already staged, **in the flat test layout that `main` still has** (the grouped layout of 2026-10-28 stays local until the owner's go; this staging did not touch it): `developmental_ai/world_model/rssm.py`, `developmental_ai/core/developmental_loop.py`, `configs/universal.yaml`, `tools/rssm_size_experiment.py`, `tools/wm_pilot.py`, `tools/wm_calibration.py`, `tools/campaign.py` (main's copy plus the three stages), `tests/_wm_objective_smoke.py`, `tests/run_all.py`, `tests/_pc_pilot2_smoke.py`. Only the WP-21 hunks were applied; the comment-only path edits of the local layout migration were left out (the shipped diff against the staged files is +104 lines in `rssm.py`, +6 in the loop, +10 in the YAML, +2/-1 in the size-experiment tool, and no other line changed). Recipe as in ASS-017 / GOV-016: driver stopped (running evaluations continue), `gov015_code` extended, `pc_code` re-synced (`SNAPSHOT_HASH` `72a68ac514f4`), `tools/campaign.py` copied into the frozen `code/` (campaign code hash `9f3d974644f2` -> `6617f1eb72b8`, accepted; 19 recorded evaluator hashes re-synced, backups `.pre_campaign_hash8`), driver restarted and `t2_rw1_modulation` re-attached ("already running").

Queued, behind the stage that is running: `wm21_tests` (runnable), `wm_calibration_base` (waits for the suites), `wm21_pilot` (waits for both); about 2.4 host-hours. Not queued: any A/B (it needs the owner's choice of arm after the pilot) and WP-22 onward.

Open: the arm names, the stage ids and the thresholds are as in ASS-023; nothing about WP-21's effect is known until `wm21_pilot` returns. The suite `_wm_objective_smoke` has never been executed; a red there is expected to be read as a possible error in the test itself before it is read as an error in the model.



### 11c. WP-22 built and queued: modes aux, lead, free (2026-10-29)

Owner instruction 2026-10-29: "Yes, start building WP-22." Built behind `world_model.latent_target` (default off; `mode: "off"` quoted in the YAML, because an unquoted `off` is the boolean `False` in YAML 1.1 and the parser accepts both). Off builds no module, no keys and no loss entry, and the suite asserts it.

| Change | Where |
|---|---|
| `LatentTarget`: EMA target encoder (no gradient), predictor `P` from the rolled-forward prior, `L_pred` (0.5 x squared error summed over the embedding, horizons 1, 4, 16), the VICReg-form guard (`var_floor` 0.5, `var_weight` 1, `cov_weight` 0.05), the monitors `lt_std` and `lt_rank` | `world_model/latent_target.py` (new) |
| Constructor argument `latent_target`; creation after the encoder, RSSM and decoder; refused with non-pixel observations and with `core: pc` | `world_model/rssm.py` |
| In `compute_loss`: the term added to the total and returned as `latent_target`; in mode `free` the decoder reads a detached latent (still trained); in `lead` the pixel term is multiplied by `pixel_weight` | `world_model/rssm.py` |
| In `train_step`: the EMA update after every finite optimiser step; guard monitors in the metrics | `world_model/rssm.py` |
| Growth refuses a `latent_target` model by name | `world_model/growth.py` |
| Loop plumbing and the config block (all off) | `core/developmental_loop.py`, `configs/universal.yaml` |
| Offline measures for every pilot arm: embedding effective rank and std; the inverse-dynamics probe on the encoder embeddings (never on the RSSM latent, which at t+1 is built from the action) | `tools/wm_calibration.py` |
| Arms `22aux`, `22lead3`, `22lead1`, `22free`, `22free_nog` (falsifier), gate profiles `wp22_aux`, `wp22_lead`, `wp22_free`, `falsifier`; trainable-parameter count | `tools/wm_pilot.py` |
| Contract suite (groups A-I, each with a falsifier) | `tests/world_model/_wm_latent_target_smoke.py`, registered in `tests/run_all.py` |
| Queue stages `wm22_tests`, `wm22_pilot` and their registration checks | `tools/campaign.py`, `tests/world_model/_pc_pilot2_smoke.py` |

**Staged and queued** (2026-10-29 06:17 UTC), as a second minimal patch in the flat layout `main` has (snapshot `8f56b64344a9`, campaign code hash `6617f1eb72b8` -> `a4ce006a73ca`, 19 recorded evaluator hashes re-synced, backups `.pre_campaign_hash9`; no stage was running on the snapshot; the same patch re-staged the WP-21 files unchanged). Queue after the running stage: `wm21_tests` -> `wm_calibration_base` -> `wm21_pilot`, `wm22_tests` -> `wm22_pilot` (about 2.6 more host-hours). No A/B is queued.

**Not run.** Both new suites and tools were compiled, not executed, on the development machine. Reading the first version of the WP-22 suite found no errors, but an unexecuted test can hold some; a red result is to be read as a possible error in the test before it is read as an error in the model.

**What this build does not do.** No decoder removal from the compute path; no reward or inverse-dynamics gate in the pilot (zero rewards in the pilot data); growth is not supported; the interaction with WP-19's `predictive` mode was not resolved (they are not run in one arm; `representation.py` was not read for reuse); the target encoder is persisted in the checkpoint, so a resumed run continues from it.

### 11d. WP-29 built and queued: anchored forward-backward consistency (2026-10-29)

Owner instruction 2026-10-29: "Yes, draft it as WP-29 ... include [the k-step real-end form] in the docs, implementation plan, and construct a task and queue it to main." Built behind `world_model.anchored_cycle` (default off; `mode: "off"` quoted in the YAML).

| Change | Where |
|---|---|
| `AnchoredCycle`: the reverse model, `back_loss` (29a), `cycle_loss` (29b, frozen via `torch.func.functional_call` on detached parameters, start detached), `real_states`, the `cy_back` / `cy_cycle` / `cy_ratio` monitors | `world_model/anchored_cycle.py` (new) |
| Constructor argument `anchored_cycle`; the term added to the total and returned as `anchored_cycle`; metrics; refused with `core: pc` | `world_model/rssm.py` |
| Growth refuses it by name | `world_model/growth.py` |
| Loop plumbing and the config block (off) | `core/developmental_loop.py`, `configs/universal.yaml` |
| Arms `29back`, `29cyc`, `29cyc_unfrozen`, `29noinv`, `29cyc_noinv`; profiles `wp29`, `diag`, `falsifier29`; the benefit report; the falsifier-versus-frozen comparison in the verdict | `tools/wm_pilot.py` |
| Contract suite | `tests/world_model/_wm_anchored_cycle_smoke.py`, registered in `tests/run_all.py` |
| Queue stages `wm29_tests`, `wm29_pilot` and their registration checks | `tools/campaign.py`, `tests/world_model/_pc_pilot2_smoke.py` |

**Staged and queued** (2026-10-29 07:01 UTC), a third minimal flat-layout patch against the files on `main` (snapshot `2a5e1ee62d07`, campaign code hash `a4ce006a73ca` -> `e5d273ff4fdf`, 19 recorded evaluator hashes re-synced, backups `.pre_campaign_hash10`; `t2_rw1_modulation` was on its last seed and nothing ran on the snapshot). Queue order after the running stage: WP-21 (`wm21_tests`, `wm_calibration_base`, `wm21_pilot`), WP-22 (`wm22_tests`, `wm22_pilot`), WP-29 (`wm29_tests`, `wm29_pilot`). Estimated host-hours of the world-model stages: WP-21 2.4, WP-22 2.6, WP-29 2.65, about 7.7 in all (the first statement of this record, "about 5", under-added; corrected 2026-10-29). The pilot figures are estimates scaled from `pc_pilot2` (1.6 h for six arms) and exclude the extra evaluation these pilots do (calibration rollouts, the probes). No A/B is queued.

**Not run.** The suite and the tools were compiled, not executed, on the development machine. Reading the suite against the code found no errors, but a red result is to be read as a possible error in the test before an error in the model.

**Not built:** the meeting-in-the-middle variant (forward from the real start and backward from the real end agreeing at the midpoint, mentioned in the discussion); a change-weighted or class-balanced loss for the static-frame fixed point; use of the reverse model as a controller. All are recorded as follow-ups, not packages.

### 11e. WP-28 built, not staged: confidence scores, outputs only (2026-10-29)

Owner instruction 2026-10-29: "Can you build WP-28, make sure it follows the docs (while keeping those fully updated). That's all." Built behind `world_model.confidence` (default off; `mode: "off"` quoted in the YAML). **Nothing was staged on `main` and nothing was queued there**, because the instruction was to build; the stage definitions exist in the local `tools/campaign.py` and the registration checks in `tests/world_model/_pc_pilot2_smoke.py`, so staging is the same minimal flat-layout patch as before.

| Change | Where |
|---|---|
| `Confidence`: K bootstrap-trained prior heads and their Jensen-Shannon disagreement (`u_ens`), the error head (`u_err`), `err_loss`, the scores API, the `cf_*` monitors; all inputs detached, own random generator | `world_model/confidence.py` (new) |
| Constructor argument `confidence`; the loss added last among the extra terms and returned as `confidence`; metrics; `WorldModel.confidence_scores(h)` | `world_model/rssm.py` |
| Growth refuses it by name | `world_model/growth.py` |
| Loop plumbing and the config block (off) | `core/developmental_loop.py`, `configs/universal.yaml` |
| The measure C7: `spearman`, `auroc_top_quartile`, `confidence_quality` (and an ECE helper) | `tools/wm_calibration.py` |
| Arms `conf_ens`, `conf_err`; profile `wp28` (gates computed for information, never counted); C7 attached to the verdict | `tools/wm_pilot.py` |
| Contract suite (groups A-J) | `tests/world_model/_wm_confidence_smoke.py`, registered in `tests/run_all.py` |
| Stages `wm28_tests` (0.3 h), `wm28_pilot` (1.4 h; arms base, conf_ens, conf_err) | `tools/campaign.py` (local, not staged) |

**Differences from the first draft of WP-28 (section 6):** (1) the scores are not placed in `infos` or computed in the acting path; they are training metrics plus an on-demand method; (2) hidden width 128, not unspecified; (3) the k-step drift in C7 is a `k = 4` mode rollout from the last observed state; (4) the shift ratio uses 128 training windows as the denominator; (5) no `both` pilot arm (the mode exists).

**Not run.** The suite and the tools were compiled, not executed, on the development machine. A red result is to be read as a possible error in the test before an error in the model.

**What to read when it returns.** The pilot's verdict carries, for each confidence arm, `confidence` (C7): `rho_step_*`, `auroc_*`, `rho_drift_*`, `shift_*`, `ece_main`, `ece_ens_mean`. Predictions P28-1 and P28-2 (section 7) were written before any run. Every non-confidence metric of a confidence arm should equal base's, since nothing it computes reaches the model: a difference is a defect in the build, not a finding.

### 11f. First run of the new suites on `main`: three of four failed on defects of the TESTS; corrected and re-queued (2026-10-29)

`wm21_tests`, `wm22_tests` and `wm29_tests` ran on `main` between 08:43 and 08:47 UTC (after `t2_rw1_modulation`) and all ended `failed`; their pilots (`wm21_pilot`, `wm22_pilot`, `wm29_pilot`) and `wm_calibration_base` were therefore **blocked, as designed, and no pilot ran**. Records: `stages/<id>/stage.log`.

| Suite | Result | Cause |
|---|---|---|
| `_wm_latent_target_smoke` (WP-22) | **ALL PASS**, every group A-I | none; the first executed evidence for WP-22's build contracts (off is invisible, validation, the EMA, the guard both ways, the three modes' gradient paths, training, persistence, the pilot gate), not evidence that it helps |
| `_wm_objective_smoke` (WP-21) | failed at check 16 of group E (checks 1-15, groups A-D, passed) | **test defect**: it asserted that `hard + probs - probs.detach()` is bit-exact one-hot; it is evaluated left to right and is one-hot only to float rounding (about 1e-8). The straight-through trick is unchanged; the assertion was too strict |
| `_wm_anchored_cycle_smoke` (WP-29) | failed at check 13 (groups A, B and two checks of C passed) | **test defect**: the off-by-one falsifier demanded a margin of 0.4 on the whole loss, which includes a constant floor (the cross-entropy of uniform targets, ln 4 = 1.386); the real gap was 2.02 against 1.63. The h part alone is 0.63 against 0.24 (2.6 x), so the test did discriminate; its threshold did not |
| `_pc_pilot2_smoke` (registration) | failed at check 32 | **test defect from 2026-10-28**: it asserted that nothing requires `pc_launcher_tests`, but `pc_boot_check3` legitimately does. The check had never run on `main` before |
| `_predictive_coding_smoke`, `_posterior_collapse_smoke`, `_growth_smoke`, `_config_keys_smoke` | ALL PASS in all three runs | the changes of WP-21/22/29 did not disturb the PC core, the collapse contract, growth or the config-key audit |

**What this does not tell us.** A suite stops at its first failure. Checks 17 onward of `_wm_objective_smoke` (the st_probs sampler's distribution and gradient, validation, wiring, the calibration measures, the pilot gate), checks 14 onward of `_wm_anchored_cycle_smoke` (the gradient paths of the cycle, training, persistence, the pilot gate) and checks 33 onward of the registration suite (including every WP-21/22/29 stage check) **have not run**. They may hold further errors of their own.

**Corrections** (tests only; no model code changed): the one-hot assertion is now "to float rounding"; the WP-29 falsifiers compare the h part net of the constant floor (threshold 1.8 x plus 0.05) and read `float(... .detach())`; the registration check lets `pc_boot_check3` require `pc_launcher_tests` and forbids any other dependant. Finished stages cannot be re-run, so the campaign has new ids: `wm21_tests2`, `wm22_tests2`, `wm29_tests2` (the failed records stay on record), and `wm_calibration_base`, `wm21_pilot`, `wm22_pilot`, `wm29_pilot` now wait for the `...tests2` stages. Staged on 2026-10-29 16:21 UTC as a fourth minimal flat-layout patch (four files: `tests/_wm_objective_smoke.py`, `tests/_wm_anchored_cycle_smoke.py`, `tests/_pc_pilot2_smoke.py`, `tools/campaign.py`; snapshot `4269eb3be44e`, campaign code hash `e5d273ff4fdf` -> `49a2bd26ff7c`, 20 recorded evaluator hashes re-synced, backups `.pre_campaign_hash11`).

**When they run.** The driver is serial. `t2_rw2_attention` started at 08:47 UTC and was on its last seed at 16:21 UTC, so the corrected suites start at about 18:00 to 19:00 UTC, followed by the three pilots (about 7.7 estimated host-hours, listed ahead of `t2_rw3` onward), so the pilots' results are expected after about 02:00 UTC on 2026-10-30. The tests2 stages themselves take 0.15 to 0.25 hours each.

**A lesson recorded.** Three of the four new suites failed on defects of the tests, found only on `main` because suites are run there and not on the development machine. A pre-flight run of the new short CPU suites on the development machine would have found all three in seconds; the owner allowed it on 2026-10-29 (section 11g).

### 11g. Local pre-flight of the new suites, and what it changed (2026-10-29)

Owner decision 2026-10-29: new short suites, and any other fast CPU suite that stays accurate and relevant, may be run on the development machine as a pre-flight, with every run recorded (CLAUDE.md section 0; the register is ASS-013 section 9). The four new world-model suites (WP-21, WP-22, WP-29, WP-28) all pass locally, as do the PC, collapse, growth, config-key, pilot-gate, target-norm and launcher suites, the unit tier and the contract tier (the contract tier apart from the known Mac `flock` red).

What the pre-flight found beyond 11f: (1) the registration check for the WP-21 pilot forbade the baseline stage from being required by anything, but the pilot requires it; **corrected and staged** (fifth patch, 2026-10-29 16:45 UTC, snapshot `a721e9182ea2`, only `tests/_pc_pilot2_smoke.py` changed; without it `wm21_tests2` would have failed on `main` on that line); (2) `_incident_bundle_smoke` could not find `scripts/host_hardening.sh` because the unstaged layout migration had moved it; fixed in the local test, not staged (the flat layout on `main` is correct). WP-28's suite passes locally for the first time; **WP-28 is still not staged.**

What it does not show: how the pilots behave on the GPU, or whether any option helps; a local pass is a licence to spend a queue slot, not a result.

### 11h. Results of the corrected suites and the three pilots (read 2026-10-30)

**Suites.** `wm21_tests2`, `wm22_tests2` and `wm29_tests2` finished `done` with every suite in them green (6, 7 and 8 suites; the PC, collapse, growth, config-key and registration suites included). The local pre-flight of 11g predicted this.

**What ran.** The baseline measurement `wm_calibration_base`, `wm21_pilot` (all six arms, exit 0), `wm22_pilot` (all six arms, exit 1: no gated arm passed) and `wm29_pilot` (the first four arms; it then **crashed**, exit 2). Records: `stages/<id>/stage.log` and `verdict.json`.

**Noise, measured.** The unchanged `base` model was trained four times on the same data and batches on one day: open-loop error 0.0398, 0.0381, 0.0368 and 0.0362 (mean 0.0377; the range is 10 % end to end, about +-5 % around the mean); z-info 21.07, 21.20, 20.86 and 20.69 (+-1 %). The WP-29 control arm `29back`, whose gradients on the shared parameters are asserted equal to base's, moved the last-step sampled error by -7.3 %, the open-loop error by +2.2 % and z-info by +0.7 %. **So differences in open-loop error below about 10 % and in the last-step sampled error below about 7 % are not distinguishable from a rerun; z-info differences above about 3 % are real.** Every pilot here is a single run per arm.

**Baseline calibration (`wm_calibration_base`, the unchanged model).** Mode (argmax) rollout error 0.0362, sampled 0.0331, best of 8 samples 0.0293; **dispersion C4 = 0.164** (the other base runs: 0.152 to 0.209); prior drift KL(posterior vs imagined prior) 21.2, 24.3 and 26.8 nats per frame at k = 1, 4 and 12 (ratio 1.26); reliability error 0.103 with mean confidence 0.265 against a hit rate of 0.368; z-info 20.7. By the reading rule of ASS-023 2.3 the model is **under-dispersed (H-C: yes) and not drifting (the 12:1 ratio is 1.26, far below 4)**. Reading, as a description: sampled futures are far more alike than they are close to the truth, and even the best of eight samples is barely better than a typical one, so the error is mostly a bias of the prior, not spread; the one-step prior-versus-posterior divergence is already 21 nats and grows by about a quarter over twelve steps, so the weakness is at step one, not compounding; the prior is under-confident (it is right more often than it says); and sampling is better than the argmax by about 9 % on the same windows, so the open-loop numbers of earlier pilots (argmax) slightly overstate the error. This bears directly on RES-011 L-1 to L-5 and on WP-28.

**WP-21 (all five arms passed W0-W4, no calibration flag).**

| Arm | open-loop error (vs this run's base) | reconstruction | z-info | s per step |
|---|---|---|---|---|
| base | 0.0398 | 0.0181 | 21.07 | 0.145 |
| 21a (no dynamics floor) | 0.0388 (-2.5 %) | 0.0180 | 20.78 | 0.145 |
| 21b1 (frame floor F = 1) | 0.0391 (-1.8 %) | 0.0180 | 21.30 | 0.145 |
| 21b32 (frame floor F = 3.2) | 0.0364 (-8.5 %) | 0.0179 | 20.95 | 0.145 |
| 21c (unimix 0.01) | 0.0356 (-10.6 %) | 0.0176 | 20.23 | 0.151 |
| 21d (st_probs sampler) | 0.0337 (-15.3 %) | 0.0179 | **17.03 (-19 %)** | 0.148 |

Reading: nothing hurts and all five are within cost, so by the pilot's rule each is licensed for a five-seed A/B (not queued: the owner chooses). The open-loop gains of 21a to 21c are inside the measured noise. **21d is the only arm that moves something beyond it**: its z-info is 19 % lower, outside the +-1 % seen in the bases, and its clamped KL is 1.18 against 1.46, so the sampler change makes the latent carry less information rather than merely less noisy gradients; its -15 % open-loop error is about -11 % against the mean of four bases, just beyond the noise range. Predictions: P21-1 held (21a -2.5 %); P21-2 held (z-info -1.4 %); P21-3 (the 99th percentile of the per-step KL) was **not measured** (the pilot does not log it); **P21-4 missed** (21d moved the open-loop error by 11 to 15 %, not under 5 %, and the z-info by -19 %).

**WP-22 (exit 1; no gated arm passed; the falsifier did not collapse).**

| Arm | open-loop (x base) | reconstruction (x base) | z-info | embedding rank (of 128) | probe accuracy | s per step (x) | VRAM (x) | gates failed |
|---|---|---|---|---|---|---|---|---|
| base | 0.0381 | 0.0182 | 21.2 | 76.3 | 0.105 | 1.00 | 1.00 | |
| 22aux | 0.886 | 0.971 | 28.0 (+32 %) | 75.7 | 0.095 | 1.277 | 1.147 | W3 (probe 0.095 < 0.0998), W4 |
| 22lead3 | 0.948 | 0.965 | 26.7 (+26 %) | 77.2 | 0.086 | 1.277 | 1.146 | W4 (W3 probe, pixels not gated) |
| 22lead1 | 0.896 | 0.979 | 24.0 (+13 %) | 77.3 | 0.105 | 1.279 | 1.147 | W4 |
| 22free | 0.965 | 1.586 | 10.9 (-49 %) | 105.0 | 0.133 | 1.237 | 1.367 | W4 (VRAM) |
| 22free_nog (falsifier) | 1.00 | 1.76 | 11.6 | 102.5 | 0.101 | 1.230 | n/a | not gated |

Reading. (1) **Every arm fails W4 (cost)**: the extra target-encoder pass and the rollouts cost 24 to 28 % in step time, just over the 25 % limit, and `free` also needs 37 % more memory; acting time is unchanged. (2) **The decision rule of ASS-023 section 4 fired: the guard-off arm did NOT collapse** (effective rank 102.5 of 128, above base's 76.3), so either the guard is not what protects the model at this size and length or collapse is not what the rank measures; per the rule the package stops until a dated amendment revises the protocol, and **no claim is made**. (3) The inverse-dynamics probe has almost no resolution: every accuracy is 0.086 to 0.133 against 0.0625 chance and 0.073 majority, and the one threshold miss (aux, 0.095 against 0.0998) is a difference of 0.005; the probe cannot decide W3. (4) Descriptively, the latent-prediction term raises the information in the latent (z-info +13 to +32 % in `aux` and `lead`, outside the noise) while keeping the pixel metrics, and in `free` the latent holds half the information, the probe decoder's reconstruction is 59 % worse and the open-loop error equal to base's, with a much more spread embedding (rank 105). Predictions: P22-1 held (aux pixels within 10 %, better); P22-2 **wrong** (no collapse without the guard); P22-3 not decidable (probe too weak); P22-5 held (free: open-loop within noise of base, no collapse); P22-4 not measured.

**WP-29 (four arms ran, the fifth crashed).** `29back` and `29cyc` passed every gate. Cost: `29cyc` +9.4 % step time, `29back` +2.6 %, parameters +2.3 %. Benefit report for `29cyc`: open-loop error +7.3 % (inside the noise), last-step sampled error -5.8 % (smaller than the -7.3 % the no-op control `29back` moved by), drift ratio -1.8 %, `cy_ratio` 1.35 (the loop through the forward prediction is 35 % worse than from truth), `cy_back` 1.96. The unfrozen falsifier reached a lower cycle loss (0.93 x the frozen loop's) with an open-loop error 0.95 x the frozen loop's (not clearly better, given the noise). **No effect of the loop is distinguishable from rerun noise.** Predictions: P29-1 missed numerically on one metric (7.3 % against 5 %), which is the noise measurement above; P29-2 held on the sampled metric but not outside the noise; P29-3 held; P29-4 not run; P29-5 not measurable (only the last value is logged).

**The crash (a defect of mine).** `wm29_pilot` stopped at arm 5 (`29noinv`): `rssm_size_experiment.build` already passed `inverse_dynamics` explicitly, and the arm's overlay added it a second time ("multiple values for keyword argument"). No test had built the arms. Fixed (an overlay now overrides the composed setting), a check added to `_wm_objective_smoke` that **every one of the 18 pilot arms builds** and that `29noinv` has no inverse head while base has one, and the missing arms re-queued as `wm29_tests3` and `wm29_pilot2` (base, `29noinv`, `29cyc_noinv`; about 1.6 host-hours), staged 2026-10-30 19:08 UTC (snapshot `fe9e75344a66`). The first four arms and their numbers above stay on record.

**What the owner now has to decide** (section 9 of this plan, updated): which WP-21 arm(s), if any, go to an A/B (21d is the one with a measurable effect; a replicate run of 21c and 21d would show whether the rest is noise); whether WP-22 is amended (a cost limit that 3 to 28 % over, a stronger collapse falsifier, a better probe) or paused; whether WP-29 is worth its 9 % cost given no visible benefit at this size; and the larger point recorded in ASS-013 section 10, that no T1 or T2 result is scorable.

### 11i. Code review of the reports and reproduced defects, 2026-10-30

**Authority:** the owner requested review of recent reports, correction of code and learning-process errors, replacement of earlier fixes where necessary, and documentation. Review covers the current working tree, including earlier uncommitted changes. Earlier numerical results remain historical evidence.

**Before correction:** `tests/world_model/_wm_report_regressions_smoke.py` fails all eight targeted checks locally (2.59 s wall; 1.00 s test time, CPU). Causes: (1) stop-gradient confidence and reverse-only losses still join the learner's global gradient norm and non-finite guard, so they rescale real learning and can stop it; (2) their random initialization consumes the learner's RNG stream; (3) the detached decoder in WP-22 `free` bypasses non-reentrant checkpointing because the input requires no gradient, although decoder parameters still train; (4) the verdict counts WP-22 arms as approved even if the collapse falsifier did not collapse or is absent, contrary to ASS-023. The baseline-equal reverse control is therefore not guaranteed to remain equal after optimization, and raw gradient-equality checks did not cover that claim. Local reproduction is pre-flight, not pilot evidence. 
**Corrections implemented:**

| Item | Cause and correction | Verification |
|---|---|---|
| WM-R1: diagnostics affect learning | `WorldModel.train_step` previously clipped all parameters together. Learner, confidence heads, reverse model and (only in `free`) detached decoder now have separate norm/finite guards within the existing Adam optimizer. An invalid probe gets `grad=None`, so its parameters and Adam state are skipped without vetoing finite learner gradients. Invalid learner gradients still refuse the complete step. | Amplifying confidence/reverse losses by 1,000,000 leaves learner gradients/updates equal to base; amplifying the free decoder loss leaves latent gradients equal; injected NaN diagnostic gradients do not stop a finite learner; a NaN learner still leaves parameters unchanged. |
| WM-R2: control consumes learner RNG | Constructing reverse/confidence networks advanced the global CPU generator after constructing shared weights. Their initialization now runs in a saved/restored RNG context, retaining seeded probe weights without consuming the learner stream. | Construction RNG equality and identical seeded reverse-only learner updates. |
| WM-R3: detached decoder loses memory policy | Checkpoint admission required a gradient-bearing input. Non-reentrant checkpointing can train decoder parameters with a detached input; it now runs whenever configured, in training mode and with gradients enabled. | Real tiny `free` train step invokes checkpointing and trains decoder parameters. GPU peak-memory improvement remains unmeasured. |
| WM-R4: protocol stop ignored by verdict | Numeric WP-22 gates could approve arms while the required falsifier failed, was missing, or had no collapse measurement; an incomplete falsifier could itself be counted as passing. Verdicts now retain numeric `eligible_arms`, expose `package_stops`, and remove WP-22 from `passed_arms` unless a finite, completed guard-off arm actually collapsed. An invalid baseline cannot approve any arm. | Failed/missing/incomplete/NaN falsifier and NaN baseline fixtures reject; valid-collapse fixture allows numeric gates to decide; unrelated WP-21 pass remains valid. |
| EV-R1: missing report treated as successful analysis | The campaign caught missing/malformed JSON and silently retained successful command status. It now requires consistent `seeds`/`per_seed` lists, marks invalid reports failed with nonzero rc and records the error. A valid empty record keeps the earlier `done` plus explicit `empty` behavior, preserving the completed-run history. | Fake analysis commands with missing/malformed/mismatched reports fail; valid empty and scored reports remain distinguishable. ASS-024 records the evaluation finding. |

**Earlier changes reviewed:** the WP-29 overlay-keyword repair in `rssm_size_experiment.build` is retained; all 18 arms still build. The earlier test-only repairs do not establish optimizer isolation, so the new regression suite tests actual updates as well as gradients. No research option is enabled by default.

**Verification:** local CPU pre-flight on 2026-10-30: the new world-model regression suite passes 13 tests (2.33 s wall), the campaign report suite passes 5 tests (0.06 s); both are registered in `tests/run_all.py contract`. Existing objective (52 checks), latent-target (44), anchored-cycle (31), confidence (38), posterior-collapse (11), growth (38), non-finite guards, campaign and descriptive-count suites all pass. Commands, wall times and intermediate failures are in ASS-013 section 9. These checks start no trainer, pilot, engine or paid provider. Documentation validation passes (`tools/check_docs.py`: 94 controlled documents, 96 Markdown files); reciprocal references were regenerated and `git diff --check` is clean. Corrected files have not been staged to `main` and no queued or live run was modified.

**Effect on the earlier readings:** the old reverse-only control was not protected against clipping/RNG interference, so its variation cannot be attributed solely to rerun noise. The recorded base-run spread remains observed; the control's interpretation needs a new host run with the corrected code. WP-22's memory result may include disabled decoder checkpointing; its GPU cost needs remeasurement. The guard-off arm's lack of collapse remains an observed failed prediction and still stops WP-22. The prior's one-step bias, weak inverse probe, under-dispersion and absence of a visible behavioral benefit are unresolved research findings, not errors these local fixes establish as solved.

**Next validation:** stage the corrected code and both short suites in a new immutable host snapshot under new stage IDs, execute the short checks first, and obtain new host control/cost evidence before reconsidering any package. Keep previous reports intact. The evaluation instrument and baseline design in ASS-024 still require a dated protocol decision before a new behavioral comparison; no metric, threshold, live queue or default was changed here.

### 11j. Host verification and longer learning scheduled, 2026-10-30

**Authority:** the owner's follow-up authorizes staging the fixes and scheduling host tests, including longer learning time when needed. Prospective design and gates: ASS-023 Amendment 7; the two-hour proxy exception is recorded in ASS-007. New machinery: `tools/wm_followup.py`, explicit pilot `--seed` and `--eval-windows` options, and `tests/campaign/_wm_followup_smoke.py`. Default seed 0 / 64 evaluation windows preserve earlier command behavior. The host snapshot retains the host's existing flat test tree and adds only the specific grouped corrective suites; no global layout migration is performed.

**Staging design:** create a new `wmfix_20261030_code` snapshot from the existing host PC tree, apply the reviewed corrective files there, and record a per-file manifest plus the fixed dataset hash. Keep both the old frozen campaign `code/` and the running `pc_code/` unchanged. Move the operational driver to a separate versioned directory, with a systemd override for boot persistence, so adding stages no longer requires rewriting old evaluator hashes. The driver retains the host's old stage definitions and adds this branch; its analysis method includes EV-R1. Only the driver process is restarted (`KillMode=process`); a running stage is reattached before new work.

**Schedule:** `wmfix_20261030_tests` -> `controls` -> `model_s1`..`model_s5` and `free_long` -> `model_summary` -> `candidate` -> `instrument` -> `instrument_check` -> `aa` -> `aa_check` -> per-arm `licence_21d` / `licence_29cyc` -> `ab_21d` / `ab_29cyc` -> each `analysis_*`. Every name after the first carries the same `wmfix_20261030_` prefix. Roughly 15 host-hours of model work plus up to 84 conditional evaluation hours; estimates are not execution evidence. All existing work/results and defaults are retained. This is scheduled evidence generation, not a claim of better learning.

**Staged and activated, 2026-10-30 20:21:54 UTC.** New snapshot `/workspace/experiments/campaign_20261022/wmfix_20261030_code`: manifest digest `68de61ddf74c723c8042970d3b5e380ab941c4a7ae35ddd8867cb8e2310fb2d9` over 948 regular source/support files; fixed pilot dataset SHA256 `3a45cf068355a6e56f11d994574a4d387a244131f3b34d45142147eb91343f57`. The manifest is `WMFIX_MANIFEST.json`; the follow-up checks it before each command and checks the dataset before each pilot. The host's prior PC tree is the base; selected corrective files plus the previously built confidence readout are applied only in this new tree. Both arm overlays are outside it and frozen separately by the evaluator.

Operational driver: `driver_wmfix_20261030/tools/campaign.py` (SHA256 `148ac06c73a01ce7033ab12e8716e50d4fcad79ca941bbe9ea792beb261d43d1`), preserving existing host stage definitions plus the 20 new stages and EV-R1. The separate driver/config/startup directory is used by `/etc/systemd/system/skybot-campaign.service.d/wmfix-driver.conf`. Systemd is active after restart. Queue read-back confirms **all 20 new stage IDs persisted**; `wm29_pilot2` was reattached with the same attempt and live child, and the `ATTACH` line is in `campaign.out`. The old frozen code hash remains `3b0feec593409488f420b71e433ce4be020d92599a4c1e2accf8dec4c2976582`; no evaluator frozen hash was rewritten. Disk read before staging: about 166 GB available. `wmfix_20261030_plan.json` keeps the exact stage definitions/commands on the host.

**Current evidence status:** queued, awaiting the running diagnostic. Neither the new short host checks nor the new learning comparisons have completed in this record. New candidate, instrument, calibration and per-arm licence gates are queued prerequisites, not open gates. Estimate is 98.9 host-hours if all branches become admissible: 14.9 of model/tests/analysis work plus 84 conditional evaluation hours. The two-hour feasibility failure stops before the 40-hour A/A and 40 hours of potential A/Bs. No schedule guarantees favorable results.

**Local pre-flight before staging:** the new scheduling/gate suite passes seven checks (1.75 s wall), including real reproducible/different seeded initializations, stage graph/budgets, corrupted snapshot, missing/short/mismatched replicas, control interference, and failed numeric gates. The 52-check objective suite passes with the added seed interface (7.60 s), the report suite passes five checks, the corrective suite passes 13 (2.16 s), and the campaign suite passes on its isolated rerun (4.61 s). One parallel pre-flight had OpenMP shared-memory setup failures inside the sandbox and a transient fast fake-stage completion failure (`rc=None`); neither was reported as a code pass. The torch checks passed outside the sandbox and the campaign rerun passed; both initial failures are retained in ASS-013 section 9. No real local learner/pilot was run.

### 11k. Prospective interpretation correction and additional experiments, 2026-10-30

RES-011 section 9c corrects the claim that removing the dynamics floor is a repair required by DreamerV3. The official implementation floors both KL terms; the unchanged local clamp has the stated gradient behavior, but its removal is a hypothesis needing comparison. Historical WP-21 definitions/results are retained. The new adaptive-capacity experiment does not remove either floor.

The owner separately authorized implementation and isolated comparisons of every recommendation from two RSSM review lists. Their 15-package registry, plan and exact prospective decision rules are [GOV-020](gov-020-rssm-experiment-program.md) and [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md). They use a new snapshot and stage family; the existing `wmfix_20261030_*` run is preserved. No default is promoted and no existing result is replaced.

## 12. Related records

[RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md), [ADR-009](../decisions/adr-009-world-model-changes-are-selectable-options.md),
[ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md), [GOV-016](gov-016-predictive-coding-core-plan.md), [RES-010](../research/res-010-predictive-coding-core.md),
[ADR-007](../decisions/adr-007-two-selectable-world-model-cores.md), [ASS-019](../assurance/ass-019-predictive-coding-core-comparison-protocol.md),
[GOV-008](gov-008-human-like-learning-motivation.md), [GOV-009](gov-009-implementation-plan.md), [RES-005](../research/res-005-skill-discovery.md),
[RES-007](../research/res-007-hard-and-deferred-differences.md), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md),
[ASS-013](../assurance/ass-013-unattended-test-campaign.md), [ADR-005](../decisions/adr-005-compute-pressure-order.md), [ADR-002](../decisions/adr-002-evaluator-state-is-not-a-learning-input.md).

### 11l. Results of the corrective model replicas, read 2026-10-31

Stages `wmfix_20261030_*`, completed 2026-10-30 21:07 to 2026-10-31 05:30 UTC on `main`. Fixed-data model learning, 9,000 steps, five paired replicas, 256 held-out windows. **No behavioural claim.** The no-feedback controls passed (`controls_ok`).

| Arm | Sampled error, ratio to base, per replica | Mean | Paired bootstrap 95 % | Eligible for behaviour |
|---|---|---|---|---|
| WP-21 `21d` | 1.015, 1.005, 1.023, 1.092, 0.997 | **1.026** | 1.004 to 1.059 | no: worse |
| WP-29 `29cyc` | 1.021, 1.015, 1.010, 0.991, 1.009 | **1.009** | 0.9998 to 1.017 | no: no effect |

`wmfix_20261030_candidate` ended rc=3 with no candidate, which is the gate working, and the ten stages behind it stay blocked. **So the earlier pilot reading of `21d` (section 11h, the only arm that moved anything) does not hold up as a benefit:** it lowered z-info and, over five longer replicas, slightly raised sampled error.

**WP-22 `free`, 9,000 steps (`wmfix_20261030_free_long`, diagnostic):** finite, z-info 15.4, but reconstruction 1.74 x base, open-loop 1.13 x, seconds per step 1.28 x (limit 1.25). The guard-off arm still did not collapse (z-info 16.6, rank 107 against 111 with the guard, base 84). At a longer budget too, the falsifier the protocol requires does not fire, so the stop stands: either the VICReg guard is not what protects this model, or collapse is not being measured.

**Inverse head removed (`wm29_pilot2`, one seed, 3,000 steps, diagnostic):** `29noinv` open-loop 0.99 x, reconstruction 1.00 x, cost 0.99 x, with the inverse-action probe at 0.111 against 0.079 for base and 0.073 majority. `29cyc_noinv` open-loop 1.07 x, cost 1.09 x. Everything is inside the noise of section 11h except possibly the probe, on one seed: **no sign that the inverse head helps, and no sign that it gets in the way.** The stage reads `failed` only because the pilot exited 1 with no gated arm present; it now reports diagnostic-only runs as such (next runs only).

The base model was again under-dispersed and not drifting in every run. **Nothing here promotes or removes a package; the owner's open questions on WP-21, WP-22 and WP-29 now have this evidence.**

### 11m. Readings qualified by the combined learning review, 2026-11-01

Numbers in 11h and 11l are unchanged. **WP-21:** the floors were mostly inactive (about 1.3 nats per categorical against 0.1), so those arms did not test what the package aimed at. **The mean-over-categoricals choice of section 3** keeps `kl_scale`'s meaning and also sets each nat's price about 53 x below DreamerV3's. **WP-22:** its stop may rest on an ill-posed falsifier ([ASS-023](../assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md) proposed Amendment 8). **The baseline's "not drifting"** sits on a large one-step floor. Rate control is proposed as [GOV-021](gov-021-learning-loop-repair-plan.md) WP-35. Evidence: [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md).

**WP-24 built (2026-11-11, GOV-030 step 0.6):** `world_model.precision`, default off; suite `tests/world_model/_precision_smoke.py` passes locally (P24-1 met on the fixture: 17.6 x); not staged; see [GOV-030](gov-030-affective-learning-implementation-plan.md) section 9.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-024](../assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md): Descriptive re-scoring of the completed A/Bs, and why their checkpoint records are empty
- [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md): Combined catalogue of what to test, explore and fix in SkyBot's learning
<!-- backlinks:end -->
