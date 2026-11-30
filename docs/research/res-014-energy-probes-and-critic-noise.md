# Energy-based models for SkyBot, and what the local critic probes add

> **Document control:** [RES-014](../README.md#research) · Research note and local pre-flight record · **State:** Record; nothing built or adopted, not evidence for a decision · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-01. **Authority:** the owner, 2026-10-31: read the paper "Scaling Transformer Energy-Based Models for High Quality Image Synthesis", say what SkyBot can use, then run what can be run locally and document it. **Raw figures, plan and scripts:** [`experiments/energy_20261031/`](../../experiments/energy_20261031/RESULTS.md). **Register entry:** [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 9.

This note makes **no behavioural claim**. Under the rule of CLAUDE.md section 0, a local run finds defects and shapes proposals; evidence comes from `main`. Every probe used one dataset of random sticky actions, and the energy probes used a model with only 302 training steps.

## 1. The paper

Lee, Gladstone and Du (MIT, UIUC, Harvard), [arXiv 2610.31889](https://arxiv.org/abs/2610.31889), preprint of 22 October 2026, [code](https://github.com/int-lee/TEM), which declares no licence, so it is read and not copied. A Vision Transformer energy function on Stable Diffusion VAE latents, trained contrastively with Langevin negatives, energy heads at several depths, and alignment to DINOv2 on real samples only. TEM-XL reaches FID 3.82 on ImageNet 256 without guidance (guided SiT+REPA: 1.42) and 8.24 at 512.

## 2. Why it does not fit as SkyBot's world model

| Issue | TEM | SkyBot |
|---|---|---|
| Task | Single images, no time or action | Predicts the next state given an action |
| Prior knowledge | Pretrained VAE and DINOv2 | Learned, not declared: both would need the owner to change the rule. Alignment alone moves TEM-B from FID 42.8 to 19.9, so the result without it is unknown |
| Training cost | About 95 forward passes per step against 3 for diffusion; TEM-XL took 6 days on 4 H200s | One 8 GB GPU shared with the campaign |
| Sampling | 40 to 60 Langevin steps, 2 passes each | Acting limit 1.25 x base; WP-20's 4 settling steps already cost 3.2 to 4.9 x |
| Latent | Continuous | 16 or 32 categoricals: Langevin does not apply directly |
| Diversity | 40 to 80 steps drop recall from 0.65 to 0.51 | Already under-dispersed (0.164) |

The multi-head result is small (20.95 with one head, 19.86 with three). The ablation of the losses is the warning: FID 121 on the contrastive term alone, 46 with the sampler term. Its own proposed next step, a feed-forward proposal refined by energy, is the shape WP-20 already has, and WP-20 failed its gates twice ([GOV-016](../governance/gov-016-predictive-coding-core-plan.md)).

## 3. Results on energy

All three local probes failed their pre-registered rules.

- **P1, familiarity.** An unconditional energy model on the embedding scored AUROC 0.791 (0.749 to 0.829) on familiar episodes against MAP29/30, ahead of reconstruction error at 0.748 (0.664 to 0.839) and kNN at 0.668 (0.579 to 0.752). The intervals overlap, so it fails. **The KL surprise stayed at chance: 0.486 (0.420 to 0.554), and it was lower on the new map (6.68 nats against 7.50).** That concerns SkyBot's existing signals, not energy, and it fits RES-011's finding L-3 that the model can be confidently wrong out of distribution. It needs repeating on a trained host model, because a 302-step model may simply not have learned what is familiar.
- **P2, a cheap energy over the next state.** At or below chance at picking the true action, and at 0.237 against copy-last's 0.548 at retrieving the next frame. Adding other-action negatives gave 0.017, well below chance; the untested explanation is that with 81 % sticky actions it learned "the previous action", which is wrong by definition on the rows scored. The RSSM prior's own ranking was also at chance (0.062), and the inverse classifier only reached 0.105 to 0.122, so these embeddings hold little action information.
- **P3, an energy correction of the prior.** The control that should gain nothing gained 4.2 to 4.7 nats, so the headline gain of 5 to 6 nats is not reliable, and 12-step error did not improve (0.0190 to 0.0196). Fine-tuning the prior itself did more for dispersion (0.0695 to 0.277, against 0.097) at no new machinery, with best-of-8 error down 13 % on familiar rows and 2 % on the new map. This model's prior was under-trained, so it is a lead for a host model, not a finding.

**Position.** Energy-based models are useful as evaluators and poor value as a real-time engine on this machine. No energy component is proposed for the loop. The one thing worth repeating is P1, on a host checkpoint, compared with reconstruction error, as a measurement with no effect on reward.

## 4. Results on the critic

**The reported explained variance says little (P5, passed).** `explained_variance` compares new predictions with `advantage + old_value`, so the target contains the old prediction. In a one-update simulation, a critic scoring -0.285 on fresh returns reported +0.933, and a random critic of small output scale reported +0.911. The live 0.93 therefore does not show a useful critic. FIX-14 of [RES-012](res-012-combined-learning-hypotheses-catalogue.md) calls this in-sample; it is also self-referential, which is a stronger reason to log held-out EV.

**Live advantages already use a frozen critic. This corrects two earlier statements.** `select_action` stores `_value_of(aug)` at act time (`policy/actor_critic.py:1202`, `:1294`), and `train_step` computes the advantages once from those stored values (`:1651`, `:1679`), before any fitting on these rows. So:

- The "critic fit on the same episodes" arm of the Result of 2026-10-31 in [ASS-003](../assurance/ass-003-policy-learning.md) does not describe the live system. The arm "fitted on other episodes" is the closer one.
- [RES-013](res-013-learning-loop-component-designs.md) section 3 says `V` is fitted on the same rollout. The critic is, but the advantage does not use that fit. Read from the code, its `lagged` arm is therefore very close to `current`, so WP-37 may spend about 3 host-hours on a near no-op, and prediction P-37a's expectation for `lagged` has no offline support. Not tested on `main`.

**Removing the critic comes closest, and no arm passes (P4, P4b).** Control against no critic: planted-action logit +.184 against +.327, agreement +.19 against +.44 on the planted reward and +.01 against +.54 on real pay. The rule needed the logit doubled, and no critic reached 1.8 x. Three things limit how far to read it:

1. Removing the critic **lowers** state-specific agreement (+.055 to +.029 planted, +.070 to +.019 real), and state dependence is what a policy needs. Higher average agreement may largely be "keep turning", since the pay rewards view change. This supports `return_baseline` as a control, not as a fix.
2. The critics saw at most about 4,500 rows of random play and scored about -0.3 on fresh rows, and P4c shows no rise over 17 rollouts of 1,024 rows. The live critic may do better with about 139,000 rows per hour. **That one measurement decides how much of this transfers.** Live advantage SD is .17 against a pay window of .068, which, if the errors are independent, implies critic-added noise of about .155; suggestive only.
3. Ensembles and averaged weights did not help, and neither did a larger minibatch. Lambda 1 was clearly worse. Fewer rows were worse (planted logit +.047 at a quarter of the rows). Calibrated scaling with lambda .7 was the best arm that keeps the critic (+.250, agreement +.34 planted, +.26 real), which resembles the `mixture` arm of RES-013.

## 5. What this changes

- Nothing is built, staged or adopted, and no default changes.
- **Proposed for GOV-021, the owner's call:** read held-out EV (already in the WP-30 telemetry) before running WP-37; reconsider the `lagged` arm; consider adding lambda .7 with calibration; expect `return_baseline` to raise average agreement more than state-specific agreement, and read M-07's two parts separately if M-07 can give them.
- **Proposed for the world-model work, the owner's call:** repeat P1 on a host checkpoint, because a KL surprise that cannot see a new map matters to any curiosity or surprise term that reads it, including the surprise-times-agency trigger of [RES-005](res-005-skill-discovery.md).

*Correction (2026-11-02, appended).* "Held-out EV (already in the WP-30 telemetry)" above is wrong: `ev_before_fit` is computed before the fit, but its target is still `A + V_old`, so it stays self-referential. See [RES-015](res-015-ppo-investigation-and-policy-improvement-register.md) PF-08; a real held-out measure is proposed there as IMP-02.

## 6. Sources

Paper and project page: [arXiv 2610.31889](https://arxiv.org/abs/2610.31889), [project page](https://int-lee.github.io/scalable-ebm/). Related, abstracts read only: [Cognitively Inspired Energy-Based World Models](https://arxiv.org/abs/2406.08862), [Contrastive World Models](https://arxiv.org/abs/2609.22175), [EBT-Policy](https://arxiv.org/html/2510.27545v1) (behaviour cloning, so outside this program's rule against demonstrations).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-033](../assurance/ass-033-audit-of-recent-work-2026-11-09.md): Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals
- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [GOV-021](../governance/gov-021-learning-loop-repair-plan.md): Implementation plan: repairing SkyBot's learning loop (WP-30 to WP-61)
- [GOV-029](../governance/gov-029-implementation-plan-from-ass-033.md): Implementation plan from the ASS-033 audit
- [RES-018](res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
