# Energy-based probes and critic-noise remedies: results

**Local pre-flight, never evidence for a decision.** Run 2026-10-31 to 2026-11-01 on the Mac, CPU only; nothing on `main` was touched. Criteria are in [PLAN.md](PLAN.md), written before the runs. Interpretation: [RES-014](../../docs/research/res-014-energy-probes-and-critic-noise.md).

**Limits that apply to everything here.** One real dataset (random sticky actions, 81 % of rows repeat the previous action), one map pair as "unfamiliar". P1 to P3 use one fresh `tiny` RSSM that received only 302 training steps in 30 minutes of CPU. P4 and P5 use a copied live encoder's latents (`entropy/latents.pt`), and the critics saw at most about 4,500 rows. Raw JSON and the base checkpoint stayed in a session scratch directory that no longer exists, so the figures below, copied from the run logs, are the record. The scripts regenerate them.

**Deviations from the plan.** The dataset cannot hold two rollouts at 4x rows, so that comparison ran downward (rows/4 against control), and "ensemble with 4x rows" was dropped. P4b and P4c were added after reading P4 and P5, and are exploratory.

## Verdicts

| Probe | Question | Verdict |
|---|---|---|
| P1 | Energy as a familiarity signal | **Fail by the rule, closest of the energy ideas.** Leads, but its interval overlaps reconstruction error's and, by .003, kNN's |
| P2 | Cheap `E(next, h, z, a)` carries action information | **Fail.** At or below chance, and far worse than copy-last at retrieval |
| P3 | Noise-contrastive correction of the prior | **Fail.** The shuffled control gains 4.2 to 4.7 nats against a limit of 0.2, and 12-step error does not improve |
| P4 | Which change makes PPO updates agree | **No arm passes.** No critic comes closest and fails only on doubling the gain |
| P4b | Calibrating the critic | **Fail.** Best critic-keeping arm, and it fails the same doubling rule |
| P5 | Is reported EV self-referential | **Pass.** A critic at EV -0.285 on fresh rows reports +0.933 |

## P1. Familiar test against MAP29/30, AUROC with a 95 % episode bootstrap

| Signal | AUROC | Interval |
|---|---|---|
| Energy: unconditional EBM, Langevin, on the embedding | 0.791 | 0.749 to 0.829 |
| Existing: reconstruction error | 0.748 | 0.664 to 0.839 |
| Baseline: kNN on the embedding | 0.668 | 0.579 to 0.752 |
| Baseline: random network distillation | 0.665 | 0.578 to 0.748 |
| Baseline: Mahalanobis | 0.616 | 0.528 to 0.703 |
| Energy: conditional, real next pair | 0.586 | 0.542 to 0.627 |
| Existing: KL surprise | 0.486 | 0.420 to 0.554 |

z-info: fit 7.41, familiar 7.50, unfamiliar 6.68 nats. Reconstruction: fit 0.0137, familiar 0.0147, unfamiliar 0.0248.

## P2. `E(e_next, h, z, a)`, changed-action rows (666 familiar, 1,062 unfamiliar)

| Arm | True action, familiar | True action, unfamiliar | Retrieval, familiar | Retrieval, unfamiliar |
|---|---|---|---|---|
| Replay negatives | 0.086 | 0.072 | 0.237 | 0.148 |
| Replay and other-action negatives | 0.017 | 0.024 | 0.216 | 0.146 |
| Shuffled-action control | 0.053 | 0.059 | 0.207 | 0.136 |
| Reference: copy-last | | | 0.548 | 0.460 |
| Reference: RSSM prior's own ranking | 0.062 | 0.059 | | |
| Reference: inverse classifier | 0.105 | 0.122 | | |

Chance 0.0625; the most common action on familiar changed rows is 0.072. The other-action arm is well below chance. Untested explanation: with 81 % sticky actions it learns "the true action is the previous one", which is by definition wrong on changed-action rows. Even the inverse classifier barely clears chance, so these 302-step embeddings hold little action information to find.

## P3. Noise-contrastive prior, K=32 estimate, three classifier seeds

| Rows | z-info | Gain (seeds) | Shuffled-h control | z-info, prior fine-tuned instead |
|---|---|---|---|---|
| Fit | 7.41 | 6.29, 6.38, 6.31 | 4.59 | 2.70 |
| Familiar | 7.50 | 6.15, 6.26, 6.18 | 4.73 | 4.23 |
| Unfamiliar | 6.68 | 5.06, 5.03, 4.98 | 4.21 | 3.99 |

The control's large gain means the gain figure cannot be trusted as nats. The likely causes, untested, are the low bias of a 32-sample log-mean-exp and a real mismatch of marginals.

Imagined rollouts, 48 windows, 8 samples:

| Rows | Arm | MSE h1 | MSE h4 | MSE h12 | Best-of-8 h12 | Dispersion h12 |
|---|---|---|---|---|---|---|
| Familiar | Plain prior | .0162 | .0235 | .0190 | .0166 | .0695 |
| Familiar | Energy correction, K=16 | .0160 | .0235 | .0196 | .0169 | .0970 |
| Familiar | Prior fine-tuned | .0149 | .0222 | .0201 | .0145 | .277 |
| Unfamiliar | Plain prior | .0243 | .0244 | .0267 | .0248 | .0512 |
| Unfamiliar | Energy correction, K=16 | .0242 | .0242 | .0269 | .0243 | .0813 |
| Unfamiliar | Prior fine-tuned | .0237 | .0240 | .0274 | .0243 | .148 |

Simply fine-tuning the prior for the same 3,000 updates raised dispersion more than the energy correction. This model's prior was badly under-trained, so that does not transfer to a host model without a test there.

## P4 and P4b. PPO replica, five splits, critic fitted on other episodes

Figures are means, with planted +0.03 on `walk+R` first and real pay second. "Agree" is the correlation of two independent rollouts' average preference; "state" is the state-specific part. EV is on fresh rows.

| Arm | EV | Adv SD | walk+R logit | Agree | State | KL |
|---|---|---|---|---|---|---|
| **Control, like live** | -.32 / -.30 | .341 / .268 | +.184 / +.056 | +.19 / +.01 | +.055 / +.070 | .037 / .035 |
| No critic (reference) | 0 / 0 | .107 / .070 | +.327 / +.168 | +.44 / +.54 | +.029 / +.019 | .044 / .045 |
| Calibrated, lambda .7 | -.03 / -.03 | .116 / .097 | +.250 / +.062 | +.34 / +.26 | +.056 / +.061 | .028 / .027 |
| Lambda .7 | -.32 / -.30 | .217 / .171 | +.194 / +.086 | +.25 / +.27 | +.071 / +.071 | .027 / .026 |
| Short critic, 100 steps | -.29 / -.27 | .334 / .261 | +.203 / +.061 | +.27 / +.07 | +.068 / +.053 | .037 / .035 |
| Calibrated | -.03 / -.03 | .245 / .197 | +.182 / +.062 | +.24 / +.08 | +.061 / +.062 | .036 / .037 |
| Fixed shrink .25 | -.01 / -.01 | .239 / .191 | +.170 / +.085 | +.14 / +.07 | +.050 / +.066 | .037 / .037 |
| Averaged weights | -.32 / -.30 | .341 / .268 | +.132 / +.018 | +.11 / +.17 | +.057 / +.050 | .037 / .036 |
| Ensemble of 5 | -.28 / -.26 | .329 / .257 | +.170 / -.002 | +.09 / +.20 | +.048 / +.058 | .037 / .037 |
| Minibatch 256 | -.32 / -.30 | .341 / .268 | +.153 / +.027 | +.06 / -.08 | +.095 / +.110 | .012 / .012 |
| Lambda 1 | -.32 / -.30 | .628 / .496 | +.069 / +.022 | -.01 / +.01 | +.031 / +.036 | .044 / .043 |
| Rows / 4 (about 1,018 rows) | -.33 / -.27 | .352 / .277 | +.047 / -.048 | -.04 / .00 | -.027 / -.026 | .023 / .022 |

The pass rule needed a planted walk+R logit of at least +.368. No critic reached +.327 (1.8x).

## P4c. Out-of-sample EV before each update, rollouts of 1,024 rows, live update rule

Mean of three seeds: -.02 +.01 -.05 -.04 -.04 -.10 .00 -.17 .00 -.13 +.02 -.05 -.03 -.12 +.01 -.05 -.01. No upward trend over about 17,000 rows. The live critic sees about 139,000 rows per hour, on play rather than random data.

## P5. Reported EV against real skill, one update by the live rule on one rollout

| Old critic | EV of old critic on fresh returns | Reported EV | New critic, other rows | Adv SD |
|---|---|---|---|---|
| Fitted on other episodes | -0.285 | **0.933** | -0.166 | .275 |
| Random, SD .05 | +0.015 | **0.911** | -0.015 | .078 |
| Random, SD .2 | -0.108 | 0.565 | -0.058 | .191 |
| Random, SD 1 | -5.002 | 0.438 | -0.803 | .936 |

## Scripts

Each takes the scratch directory holding `rssmfast/data.npz` and, for P4 and P5, `entropy/bonus.npz` and `entropy/latents.pt`.

| Script | Probes | Wall time |
|---|---|---|
| `train_base.py SCRATCH 30` | Base model and features | 32 min |
| `p1_p3_energy.py SCRATCH 5` | P1, P2, P3 | about 2 h 45 min, partly alongside other probes |
| `p4_p5_critic.py SCRATCH 2` | P4, P5 | about 30 min |
| `p4b_critic.py SCRATCH 2` | P4b, P4c | about 17 min |
