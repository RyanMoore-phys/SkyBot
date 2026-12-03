# Designs for the learning-loop components: equations, new parts and failure modes

> **Document control:** [RES-013](../README.md#research) · Research / technical design · **State:** Proposed; nothing built, nothing run; every design is untested · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-01. **Authority:** the owner, 2026-11-01. **Catalogue:** [RES-012](res-012-combined-learning-hypotheses-catalogue.md) gives each item's source and basis. **Plan:** [GOV-021](../governance/gov-021-learning-loop-repair-plan.md). **Protocol:** [ASS-027](../assurance/ass-027-learning-ladder-protocol.md). **Structure:** [ARC-010](../architecture/arc-010-target-learning-loop.md).

Code was read for this note; none was changed. Notation follows [RES-011](res-011-world-model-math-critique-and-human-like-options.md): `sg[.]` stop-gradient, `Σ` sum, `E[.]` expectation. Tiny size: `S = 16` categoricals of `C = 16` classes, capacity `S ln C = 44.4` nats, `N = 49,152` pixel values.

## 1. Rate control (LAT-01, WP-35)

**As built** (`world_model/rssm.py`, `compute_kl_loss`, `compute_loss`):

```
L = N * mean_pixels(o - ô)^2 + 0.3 * [ 1.0 * mean_i max(0.1, KL_i(sg q ‖ p)) + 0.1 * mean_i max(0.1, KL_i(q ‖ sg p)) ] + ...
```

The price of one nat of frame information:

| Term | Here (S = 16) | DreamerV3 (official code) | Ratio |
|---|---|---|---|
| Dynamics, trains the prior | 0.3 x 1.0 / 16 = 0.01875 | 1.0 | 53 x |
| Representation, restrains the posterior | 0.3 x 0.1 / 16 = 0.001875 | 0.1 | 53 x |
| Horizon term, trains prior and GRU only | 1.0 / 16 = 0.0625 | none | n/a |

DreamerV3's frame has 12,288 values at 64 px against 49,152 here, so in share-of-frame-error terms the gap is larger. At the last baseline step, reconstruction was 654 of a total of 657.

Reading as a rate-distortion problem: the posterior will buy a nat as long as it lowers the frame's summed squared error by about 0.002, in a frame whose summed error is about 870. That is nearly free. The observation that z-info holds at 44 to 50 % of capacity at every size is what a capacity-limited, price-free code looks like.

**Why Adam does not rescue this.** Adam normalises per parameter, so the prior head (trained only by KL terms) is not starved. The shared GRU, the input projection and the FiLM layers receive both gradients, and there the pixel gradient dominates. `h` is therefore shaped for painting. The global clip at 100 scales both alike. **The size of this effect has not been measured**; E02's audit and WP-30 measure it.

**Design.** A new default-off block `world_model.rate`:

```
mode: off | fixed | target
dyn_scale, rep_scale     nats-scale weights: the mean is multiplied by S so each is a price per nat
free_nats                per-frame floor on BOTH terms, as DreamerV3
target_nats              mode target: a bounded controller on rep_scale only

L_KL = dyn_scale * max(free, Σ_i KL_i(sg q ‖ p)) + rep_scale * max(free, Σ_i KL_i(q ‖ sg p))

controller (target):   log rep_scale += eta * clip( log(raw_KL / target_nats), -c, c ),  rep_scale in [lo, hi]
```

Arms: `fixed` at dyn/rep 1.0/0.1 (DreamerV3 prices), and 0.1/0.01 (ten times below), then `target` at 2, 4, 8 and 16 nats.

**Escape (CLAUDE.md 4.1).** The controller moves in both directions and reports its value. If raw KL falls below 1 nat for N updates it relaxes to `lo`, so a collapse re-opens. The autoscaler's z-info hold still applies.

**Predictions and how each can fail** are in ASS-027 P-35.

**Failure modes.** Collapse of small objects: a rate cut can drop a monster before a wall, because squared error favours the wall. Rung 1 probes per object class watch this. Weight mismatch: the reward and continue heads read the same latent. A resumed checkpoint keeps its weights, since no shape changes.

## 2. Truthful imagination (FIX-01, FIX-02, FIX-03, WP-36)

**Sampling.** `StraightThroughCategorical.forward` samples only when `self.training`. Three consumers call `world_model.eval()` first: `developmental_loop.py` lines 9646 and 10895, and `imagination_curiosity._imagine`. So dream rollouts follow the mode. New: an explicit scoped control, default unchanged.

```
with rssm.sampling("stochastic" | "mode"):   # independent of nn.Module train/eval; restores on exit
    imagine_trajectory(...)
```

Eval-mode batch-normalisation is not involved (the RSSM uses LayerNorm), so sampling in eval mode has no other side effect. `world_model.imagination.sampling: mode | stochastic`; `mode` reproduces today exactly.

**Disagreement.** `_spread` is `latents.std(dim=0).mean()`. Today's K rollouts differ only through sampled actions. New decomposition, all reported, one paid:

```
U_action = spread under different actions, argmax latent         (today's quantity, renamed)
U_outcome = spread under ONE fixed action sequence, sampled latents      (aleatoric in the model)
U_model = disagreement of WP-28 heads at the same h                      (candidate epistemic; not assumed calibrated)
```

**Trust gate.** `trust = kl_ps <= 6.0`, with `kl_ps` summed per frame. The constant dates from the collapsed-latent era and has been effectively shut since z-info rose to 19 to 25 nats. `trust_ema` near 0.02 then gives `eff_w` near 0.02, under `distill_min_weight` 0.05, so no distillation step happens. New: the threshold is a running quantile of the stream's own KL:

```
trust_t = KL_t <= Q_q( KL over the last W steps ),   q = 0.5
```

**Escape.** A quantile opens on a fixed fraction of steps by construction, so it cannot latch. **Caution:** opening the gate restores an effect ASS-003 had measured as harmful (a pull toward a near-uniform teacher). Hence WP-36 opens the gate only in measure mode (the loss is reported, with no step) until WP-41 gives the teacher something to teach.

## 3. Policy signal (POL-01 to POL-04, WP-37)

Today, `A_t = GAE(r, V)`, normalised per batch, with `V` fitted on the same rollout across epochs. Offline (ASS-003), two independent rollouts agree on average preference at r = +0.50 without a critic, +0.13 with a critic fitted on other episodes, and +0.03 with one fitted on the same episodes, the last partly an artefact of sticky actions.

**Arms**, under `policy.advantage.mode`:

| Mode | Definition |
|---|---|
| `current` | today |
| `return_baseline` | `A = G - mean(G)`, no critic in the advantage (POL-02) |
| `lagged` | `V` frozen at the end of the previous update computes this update's `A`; never refit on these rows first (POL-01) |
| `crossfit` | streams split into two folds; each fold's `A` uses a critic fitted only on the other fold's recent rows (POL-01) |
| `mixture` | `A = w A_TD(k) + (1-w) A_G`, with `w` chosen by held-out agreement on the previous update; bounded in [0, 1] (POL-03) |
| `centred` | a Q head: `A(s,a) = Q(s,a) - Σ_a' π(a'|s) Q(s,a')`, trained on real rows. The baseline depends on the state and policy, not the sampled action, so the estimator is unbiased when `Q` is exact (POL-04) |

**Measure.** Split-half preference agreement (ASS-027 M-07), online, each update: rollouts from odd and even streams each give a detached, one-step policy update, and the two are compared on fixed probe states the update did not train on.

**Failure.** A weak critic raises variance. A `crossfit` fold can be much smaller. `centred` shifts the noise into a Q head whose action differences may be just as poor; hence the agreement measure, not value error, is the criterion.

*Note (2026-11-01, appended).* Read from the code, today's advantage already uses values frozen at act time, so `lagged` as defined above is very close to `current`, and the first sentence of this section holds for the critic's fit but not for the advantage ([RES-014](res-014-energy-probes-and-critic-noise.md) section 4). Not tested on `main`.

*Note (2026-11-02, appended).* The measure above, as built, has defects that must be repaired before it judges these arms, and the policy's input and critic have further findings: [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md) PF-01, PF-07, PF-08. New policy items go in that register.

## 4. Action persistence (POL-10, WP-38)

Today one 16-way draw per decision (about 220 ms) at 91 % of uniform entropy. Walked 480 blocks per segment, ends about 16 from the start.

```
new output: hold logit  g(s)                    continue the previous action with probability sigmoid(g(s))
π(a_t | s_t, a_{t-1}) = c(s) * 1[a_t = a_{t-1}] + (1 - c(s)) * π_base(a_t | s_t)
```

The log probability uses the mixture, so PPO stays correct. Two initialisations, both learned afterwards: a fixed bias so the mean hold is about 4 decisions, and a heavy-tailed form where a sampled duration from `P(d) ∝ d^-mu`, mu about 2, sets the commitment at switch time (temporally extended exploration, Dabney et al.). No game meaning enters.

**Escape.** `c(s)` is capped at 0.98, so the agent can always change action within a bounded time; `use` and `attack` are treated like any other action. A held action into a wall should learn a lower `c` there; if it does not, the falsifier fires (wall-hugging share).

**Why it may matter beyond Doom.** Oak by hand takes about three seconds of held attack. A policy at about 1-in-28 per decision will not produce that by chance; a commitment output can. This is the mechanism RES-001 calls for without declaring any skill.

**Relationship to options.** `options.py` is the SMDP layer; `Option offers: 0/49152` in Doom. This is a much smaller primitive-level change and does not touch the option machinery.

## 5. Novelty repair (MOT-01, MOT-02, MOT-09, WP-39)

**As built.** `bonus = sqrt(c) / sqrt(Σ_i eps / (d_i / d_m + eps) + c)`, with `d_m <- 0.99 d_m + 0.01 mean(d_i)`. At `d/d_m = 1`, 2 and 0.5 the bonus is 0.30, 0.41 and 0.22. Since `d_m` tracks `d` with a time constant of 100 steps (about 22 s), `E[d/d_m]` returns to 1 within seconds. So the long-run mean bonus is near-constant by construction. This is consistent with the measured 0.0186 at the start and 0.0183 at the end, though not proof of why.

NGU uses this same running normaliser and relies on a lifelong multiplier and on separate per-mixture value functions. Here there is no multiplier: the additive view novelty is 12 % of income, and the episodic memory clears each life.

**Design**, under `curiosity.episodic`:

```
scale_mode: fast (today) | slow | fixed_after_warmup
   slow: dm_decay 0.9999  (about 40 minutes), per stream, surviving lives
lifelong: off | rnd | hash_count
   r_t = bonus_t * clip( 1 + (L_t - mean L) / std L, 1, m ),  m = 5           (NGU form; L from RND error or view-hash count)
reobservation: off | on
   the episodic key is a learned view embedding where nearby frames (same place, different yaw) map close; trained by temporal adjacency on real frames (MOT-09)
```

**Failure.** A slow scale pays hard for a sudden visual change (a map change or a flash), and farming returns: the farm detector must stay on. `rnd` can be paid by noise, as in the noisy-TV problem. The re-observation key must be learned from adjacency, never from engine position.

## 6. Sleep process and drive head (IMG-02, IMG-03, IMG-04, WP-40, WP-41)

**Process.** See ARC-010. Runs on the inference copy with its own optimiser for the dream actor and drive head; acting never waits.

**Drive head.** The reward head trains on `prim_extrinsic`, which is 0 in Doom, by a deliberate safety design. A drive head `D(s)` gets the value signal without weakening it:

```
L_D = twohot_CE( D( sg[s_t] ), r_int_real_t )       trained only on REAL intrinsic labels; gradient stops at the latent
```

The latent is detached, so `D` cannot shape the model. Imagined bonuses never become targets, so daydreams cannot train themselves. A contract test asserts both (RES-012 IMG-09).

**Dream actor.** Short branches from real posterior states: horizon `H` starts at 3 and grows only while the held-out action-conditioned error at `H+1` stays below the copy-last baseline (MBPO form; escape: it falls back to `H = 1`, never 0). `DreamActorCritic` today uses REINFORCE on imagined advantages at actor learning rate 3e-5; it keeps that form in the first version.

**Failure.** Dream values may exploit model errors; the agent then learns to want imaginary pay. The check: dream-predicted intrinsic against real intrinsic on the following real rows (ASS-027 M-13).

## 7. Counterfactual imagination and the all-action gradient (CAU-01, POL-05, WP-42)

**The structural form.** The sampler is `z = argmax_k(log p_k + g_k)`, with Gumbel noise `g`: the Gumbel-max structural causal model of Oberst and Sontag. Given an observed posterior sample, the noise can be sampled from its conditional distribution:

```
Abduction   given observed class k* under logits l:
              g_k* - top Gumbel: T ~ Gumbel(log Σ exp l), g_k* = T - l_k*
              g_j  ~ truncated Gumbel(l_j) below T                        for j != k*
Action      replace a_t by a'
Prediction  z' = argmax_k( l'_k + g_k )   with l' = prior logits under a'
```

Two choices hold: which model is counterfactual (the prior given `h`, since the action enters `h`), and the noise model. Oberst and Sontag prove that several SCMs fit the same observations with different counterfactuals, so **the output is the model's answer under this noise assumption**, not ground truth. E13's `compare_actions` shares noise from a common origin, without abduction, and is not connected to the policy.

**All-action gradient** (Mean Actor-Critic form):

```
∇J = E_s Σ_a ∇π(a | s) Q(s, a),    with Q(s,a) = r^(s,a) + γ V(s'_a),  s'_a = imagine_step(s, a) under shared noise
```

Summing over all valid actions removes the variance of sampling one action. Cost: one batched `imagine_step` per state for all 16 actions, without a decoder. Shared noise lowers the variance of action differences, as E13 measures.

**Failure.** The gradient is only as good as the model's action sensitivity (M-05). A flat model gives no signal; a wrong one gives a confident wrong signal. So WP-42 requires rung 3 first. Fixture: a small discrete MDP with a known answer, against which abduction is checked by enumeration.

## 8. Search and distillation (IMG-05, IMG-08, IMG-10, IMG-11, WP-43)

From replayed states, during sleep only, with no acting-time search (ADR-005, RES-007 H-12):

```
1. Sample root actions without replacement by Gumbel top-k on the policy logits (Danihelka et al.)
2. Sequential halving over K futures per surviving action; roll H steps with the drive head + V
3. Improved policy π' ∝ exp( log π + σ(Q) );  branch only when H[p(z|h,a)] exceeds its running quantile, else follow the mode
4. Stop early when the top ranking is stable over samples (and samples are diverse)
5. Distil KL(π' ‖ π) only for decisions later supported by real rows
```

**The intuition measure.** Branching index `B_t = H[p(z|h,a)]` per action. **Hypothesis:** in a healthy learner `B` falls in familiar situations and stays high at real forks. Confident action does not require a low `B`; it requires a stable ranking across samples:

```
R_t = P( argmax_a Q^j(s,a) = argmax_a Q^k(s,a) )    over future samples j, k
```

High `R` with diverse samples means act; low `R` means the action is contested. Unanimous agreement among under-dispersed samples is worthless, so `R` is only read with the dispersion C4. WP-43 does not gate acting on `R`: that is IMG-12, deferred with ADR-009.

## 9. Warp-first decoding and motion (LAT-05, LAT-09, WP-44)

**Decoder.** A new `WarpDecoder` wraps the existing CNN decoder and flow head:

```
flow_t, m_t, f_t = heads(h_t, z_t, a_{t-1})
ô_t = m_t * warp( ô_or_o_{t-1}, flow_t ) + (1 - m_t) * f_t
```

During teacher-forced training the source is the real `o_{t-1}`; during imagination it is the previous prediction. Scheduled sampling, starting at low probability, trains on predicted sources so imagination does not fall apart.

**Why.** A static scene costs almost nothing, so `z` is freed to carry news: what moved that ego-motion cannot explain. The residual `1 - m_t` is a natural contingency signal. This is predictive coding in the plain sense: only error passes upward.

**Motion front-end.** Options, smallest first: a frame-difference channel added to the encoder (`in_channels + 3`), or a correlation layer between consecutive feature maps at `min_grid` before the inverse head. Innate motion detection is a capacity, not a meaning (ADR-011).

**Failure.** Warp errors compound in imagination; if the mask collapses to all-warp, static scenes look perfect and the model learns no appearance, which fails when a scene first appears. Rung 3 runs on held-out episodes, including scene entries.

**Prerequisite.** FIX-09: the flow head must actually learn. An automask keeping 35 % of pixels with a flat loss would make this design pointless. WP-30 measures it first.

## 10. Effect-embedded actions, babbling and buttons (CAU-07, POL-13, ENV-02, WP-46)

Today a 48-slot one-hot enters FiLM (`FiLMActionConditioner`) and the policy head; a slot means nothing across games.

**Effect signature.** For each valid action, an online mean of what it does:

```
e_a = EMA[ φ(o_{t+1}) - φ(o_t) | a_t = a ],    φ = flow statistics or the frozen view embedding
```

Actions enter FiLM and the policy as `e_a` through a shared small network, not by index. The policy head scores `score(s, e_a)`, so an unseen action layout can be scored immediately.

**Babbling.** The first minutes in a new game emphasise untried actions until each signature has an effective count above a floor (`n_a` weighted). It is a statistic of the agent's own use, ending by itself; there is no game knowledge. Escape: a time bound, and it resumes only when a new action appears.

**Factored buttons.** The adapter exposes button vectors. `π` factors as independent Bernoullis plus learned chord corrections, so "walk" and "walk + turn" share what they share. This needs `ARC-005`'s adapter contract to expose button structure, which `doom.yaml` already holds.

**Failure.** Signatures may collapse for actions with no visible effect (weapon switching with one weapon). Two different actions with the same signature become indistinguishable, which is correct if they really have the same effect. Doom to Minecraft shares camera and walking motion, but not necessarily their scale.

## 11. Goal play, circular reactions and retrieval (MOT-07, CAU-08, MEM-01, WP-47, WP-50, WP-52)

**Goal play** (LEXA form):

```
goal g = embedding of a past view (recent replay; frontier weighted by novelty)
explorer: as now
achiever π(a | s, g), trained in imagination:   r_g(s) = temporal-distance or cosine reward from a learned reachability head
```

The goal embedding is learned; nothing names a target. Balance: sample goals across the competence frontier (MOT-13), reporting the reach rate per difficulty band. Escape: an unreachable goal times out, and its sampling weight decays.

**Circular reactions.** Trigger from RES-005 (surprise x agency, needs RES-005 step 0 and LAT-01). On fire: goal = the post-event embedding, for a short budget. If reproduced above the base rate (probation, binomial as in RES-005) a skill candidate forms. It pays **no reward**, which keeps RES-005's rule against a new farm.

**Retrieval.** A key-value store of `(embedding, action, next-latent summary)` per stream, with a nearest-neighbour read at each step:

```
m_t = attention over k neighbours of key(h_t, a_{t-1})
p(z_t | h_t, m_t)      prior reads memory; a learned gate starts near closed
```

Keys re-embed from stored frames at encoder refresh (RES-005's drift remedy). WP-18 supplies the store on the policy side. **Test of the claim:** a one-shot prediction test (ASS-027 M-14): after seeing an event once, is it predicted better on the second exposure than by the GRU alone?

## 12. Self-preservation as an earned value (MOT-10, WP-57; owner ruling required, ADR-011)

```
life value  ℓ(s) = E[ steps until a boundary | s ],     from the continue head under the current policy
r_life,t = w * [ log ℓ(s_{t+1}) - log ℓ(s_t) ]
```

The agent learns what shortens life by dying; health pickups and threats gain meaning from experience. It telescopes, so per CLAUDE.md 4.3 it pays for progress and pays nothing while holding still. Its weight has its own arm. **It assumes one built-in drive**: that a longer life is better. Hence the ruling. It could also cause cowardice: hiding pays. Rung 6 watches item and cell rates with survival.

## 13. What these designs do not do

No per-game code. No engine state in any loss or input, apart from the diagnostic-only positive control under ADR-011, which never reaches a kept brain. No named goals, objects, rooms or rules. No default changes. No combined arm except the bundle of WP-60, if the owner allows it (ADR-010).

## 14. Related records

[RES-012](res-012-combined-learning-hypotheses-catalogue.md), [GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [ASS-027](../assurance/ass-027-learning-ladder-protocol.md), [ARC-010](../architecture/arc-010-target-learning-loop.md), [ADR-011](../decisions/adr-011-innate-capacities-and-diagnostic-reward.md), [RES-011](res-011-world-model-math-critique-and-human-like-options.md), [RES-005](res-005-skill-discovery.md), [ASS-003](../assurance/ass-003-policy-learning.md), [ARC-005](../architecture/arc-005-game-onboarding-standard.md).

## 15. Designs of RES-015's first named items, as built (WP-62 to WP-66), 2026-11-02

Each is default off. Register and reasons: [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md); stages: [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 16.

**Repaired M-07 (IMP-01).** `_split_half_repaired`. Each fold's advantages are centred on its own mean. The logit change on the third fold is split into its per-action mean (`sh_mean_r`, "this button everywhere") and the remainder per state (`sh_state_r`, "this button here"). Six stream partitions from a local generator give a median and a range, and `sh_null_state_r` repeats it with advantages shuffled inside each fold, so every reading carries its own noise floor. It uses copies of the actor and draws from no global generator. `split_half_r` and `split_half_mean_pref_r` are kept for comparison with `diag`.

**Honest critic (IMP-02).** `_critic_heldout_stats`. `V` from act time, which is in no earlier fit, against the discounted sum of reward alone, with no value in it. A row counts only if its episode ended inside the rollout or 3 / (1 - gamma) decisions follow, 600 here, so about 424 of 1,024 rows in a stream without a death. `critic_mc_within_r` removes each stream's mean. A random-walk critic that scores above 0.5 on the old reading scores below 0 here.

**Acting input (IMP-04, IMP-10).** `lookahead_latent(..., policy_input)`: `sample` is today's, `mode` the prior's argmax, `probs` its probabilities, `h` zeros in place of z. `h` is the same in all forms. `acting_input_stats` logs prior entropy, how often z is the prior's most likely class, and whether the sampler is drawing, every 1,024 lookaheads, drawing no random numbers. `learning_ladder.py acting` probes all forms against the label of frame t + 1, with the posterior of t and of t + 1 as references.

**Diagnostic arms (IMP-03, 07, 08, 09).** All under `diagnostic`, all refused without `diagnostic.enabled` and a label (`core/diagnostic.py`). `action_weights: {slot: weight}` changes the uniform policy's logits and reports the true log probability; 0 removes a slot. `shuffle_advantages` permutes advantages within each stream, after normalisation and before the measures, from the policy's own generator. `warmup_updates: N` acts uniformly, and each of the first N `train_step` calls clears the rollout and returns without updating, so the count lives in one place and both stepping bodies get it; **its escape is the count itself**, which reaches 0 by itself (CLAUDE.md 4.1).

**Player-only counters and the fire grade (IMP-05, IMP-07).** `HITCOUNT` and `DAMAGECOUNT` reach the evaluator line as running totals. With `game.evaluator_action_grade`, needing `evaluator_labels`, `_grade_decision` counts decisions and fire choices under three conditions of the newest frame: no enemy, enemy in view, enemy whose label box spans the centre column. Evaluator line only (ADR-002). A box over the centre column is not proof of a clear shot, and the grade does not credit turning toward an enemy.

**Reader (IMP-06).** `tools/policy_bench.py`. `read` gives per-map counts within the budget with no margin, income and telemetry from the phase's own rows, and damage by policy age, measured from each run's first real update. `rescore` compares each kept A/B per map against the A/A noise of that map. `check` fails a clean-looking run that did not do what its switches ask, and holds the long stages.

## 16. Designs of IMP-39 to IMP-43, as built (WP-67 to WP-71), 2026-11-02

Owner's request and the comparison of the two kinds of novelty: [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md) section 3.9. Every switch is off by default, and off is the old code path.

- **WP-67, IMP-39, `curiosity.episodic.memory: persistent`** (`curiosity/episodic_novelty.py`). A life boundary keeps the views. Storage is a preallocated ring per stream with each row's squared norm, so the k nearest come from one matrix product: a growing `torch.cat` would copy the whole memory every step at an hour's capacity. Before any boundary it pays what life memory pays, to float rounding. `life` keeps the original code untouched.
- **WP-68, IMP-40, `curiosity.lifelong`** (`curiosity/lifelong_novelty.py`). Target 2 layers, predictor 3 layers, output 64, Adam 1e-4, one step per environment step on that step's views; running mean and spread over every stream with decay 0.999; alpha = clip(1 + (e - mean) / sd, 0.2, 5), 1 for 200 views of warm-up. Built under a forked seeded RNG. The loop computes every stream's view key first, then one multiplier each.
- **WP-69, IMP-41, and WP-70, IMP-42, `explore`** (`core/explore_drive.py`). Boredom: interest = the novelty paid this decision; short mean (30) and long mean (600); stuck when short < 0.5 x long after 300 decisions; boredom +1/60 a decision while stuck, x0.9 otherwise; eps = 0.9 x boredom. Surprise: per stream, a probe of the imagination bonus more than 2.5 sd above its running mean (decay 0.98, after 20 probes) starts 12 decisions at 0.9. Both: a held action drawn uniformly over the primitives for a geometric number of decisions with mean 4; a life end resets boredom, burst and hold. `trigger: shifted` acts the shadow's eps from 300 to 900 decisions earlier. Acting (`policy/actor_critic.py` `_select_exploring`): mu = (1 - eps) pi + eps [a = held], held remapped into the mask; the row stores log pi(a) and is_weight = min(1, pi(a) / mu(a)); `train_step` multiplies the clipped surrogate per row by it only when some row's weight is not 1. Wiring: the option executor's two `select_action` calls and the loop's two, every PPO row builder in both bodies, the credit delay carrying the field; imagination probes of stream 0 and every scout feed it.
- **WP-71, IMP-43, `game.evaluator_life_summary`** (`environments/vizdoom_env.py` `_life_track`): a life starts at the first frame after a death or exit; one `doom life:` line when it ends. `tools/policy_bench.py`: the lives table and the check keys `life`, `persist`, `lifelong`, `explore=`, `drive=`, `trigger=`, `weighted`.
- **Telemetry**, every 2,048 steps: `curiosity/episodic_memory:`, `curiosity/lifelong:`, `explore/drive:` with the PPO rows weighted.

Not done, and why: the reward is never raised by the drive (section 3.9 of RES-015); the drive does not read which game runs; `_run_episode`, the unwired single-environment body (CLAUDE.md 4.2), is not wired.

## 17. Designs of IMP-44 to IMP-46, as built (WP-72 to WP-74), 2026-11-04

Each is default off. Register and reasons: [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md) section 3.11; stages: [GOV-021](../governance/gov-021-learning-loop-repair-plan.md) section 18. Code: `core/life_value.py`, the loop's `_life_value_step` (both stepping bodies, after the observe step), `environments/doom_map.py`.

**Life value (IMP-44).** This is section 12's self-preservation, in the form of a value of remaining life rather than a continue head:

```
v(s) = (1 - g) E[ sum_k g^k alive_{t+k} | s ],   g = 0.998 (a horizon of 500 decisions, about 90 s per stream)
label at a death:  v(s_t) = 1 - g^(decisions left)          otherwise TD(0):  v(s_t) <- (1 - g) + g (1 - died) v_target(s_{t+1})
r_pain,t = w [ log v(s_{t+1}) - log v(s_t) ],    at a death  w [ log(1 - g) - log v(s_t) ]
```

- **The head.** A two-layer MLP of 128 units on the detached post-observe latent, with its own Adam and an EMA target. Its replay holds 20,000 half-precision transitions, with a training batch of 256 every 16 decisions.
- **Warm-up.** It pays nothing for 25,000 trained transitions, about 5 minutes. That escape is a count, so it ends by itself.
- **No payment across a break.** It pays nothing across a break that is not a death, or for being reborn.
- **Validity, measured before the label exists.** Each prediction made during a life is scored when that life ends: r of predicted against true log remaining life, and the AUC of a lower prediction in the last 32 decisions against those more than 160 before.

**Imagined harm (IMP-45).** Every 4 decisions, `imagine_trajectory` runs 4 rollouts of 8 decisions per stream, batched, under the live actor. Each row has its own stream's body sense, and stream 0's knowledge vector (the scouts get the neutral one, as when they act). It runs in eval mode with stochastic sampling, holding the world model's parameter lock.

```
v_imag = (1 - g) sum_{k<H-1} g^k p_k + g^(H-1) p_(H-1) v(s_(H-1)),   p_k = prod_{j<k} c_j   (c: the continue head)
d = log v(now) - mean_m log v_imag ;   fear = max(0, d - EMA_0.99(d)) ;   r_fear = -w_f fear  (held until the next probe)
```

- **Failure.** The head was trained on posterior latents and reads imagined ones, so its reading there is only as good as the prior. The weak one-step prior (CLAUDE.md, about 21 nats) is the reason P-IMP-45 expects little.

**Exit distance (IMP-46).** Evaluator only.
- **Geometry.** The map is read from the game file. Each 32-unit cell takes the highest floor and the lowest ceiling under the player's 32-unit square.
- **Moves.** A one-sided or impassable line blocks a move between neighbours. Otherwise a move needs a step up of at most 24 and at least 56 of headroom, or a cell a line can move (a door's back sector, or any sector tagged by a line special). Teleport lines lead to their destination's cell.
- **Distances.** A breadth-first walk from the cells an exit can be used from gives a distance for every cell.
- **The use test.** USE reaches a switch when a 64-unit ray along the view crosses it from its front.
- **Cost.** MAP01 builds in under a second, once per map per process, before the game clock starts.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-028](../assurance/ass-028-learning-review-findings-and-queue-record.md): Learning review: verified findings, and the queue actions taken
<!-- backlinks:end -->
