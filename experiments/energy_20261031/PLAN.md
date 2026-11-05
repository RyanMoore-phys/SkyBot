# Energy-based probes and critic-noise remedies, pre-registered 2026-10-31

**Status: local pre-flight, not evidence** (CLAUDE.md section 0; ASS-013 section 9). Criteria below were written before any probe ran. A pass only licenses a proposal for a run on `main`; nothing here changes SkyBot. CPU only, nothing on `main` is touched.

**Data.** Local copy of the revision 2 collection: `rssmfast/data.npz`, 18,000 real ViZDoom frames, random sticky actions, 6,000 frames per domain (MAP01/02, MAP05/06, MAP29/30). SHA256 starts `12e69cf50a44`.

**Splits.** Episodes of domains 0 and 1 are shuffled once (seed 0): 70 % fit, 30 % familiar test. Domain 2 (MAP29/30) is unfamiliar and is used by no model or detector for fitting. Probe P4 reuses the published replica split instead.

**Base model.** A fresh `tiny` RSSM from the same builder as the program, trained on the fit episodes only, 30 minutes of CPU, longer than a normal pre-flight, at the owner's request of 2026-10-31 to run what can be run locally. One model seed. It is weak compared with a host model, which limits what any result can mean.

## P1. Is an energy score a better familiarity signal?
Score each frame; AUROC of familiar test against unfamiliar, with a 95 % episode-bootstrap interval. Detector fitting repeats over 3 seeds.
- Existing signals: KL(q||p) surprise, reconstruction error.
- Non-energy baselines: kNN distance on the embedding, Mahalanobis distance, random network distillation.
- Candidates: unconditional EBM on the embedding (short-run Langevin, replay buffer, L2 energy penalty); conditional `E(next | h, a)` with data negatives.
**Pass:** the best candidate beats the best existing signal AND the best non-energy baseline, with intervals not overlapping. **Fail:** otherwise. A dead candidate is shown by a mean AUROC within .05 of chance.

## P2. Does a cheap energy over the next state carry action information?
`E(e_next | h, z, a)` trained with replay negatives, no MCMC. On test rows where the action has just changed:
- two arms, set before any run: negatives from replay only, and replay plus the same row under another action;
- rank of the true action among 16 candidates, against chance (6.25 %), a shuffled-action control, an inverse-dynamics classifier on `(e, e_next)`, and the RSSM's own prior ranking;
- retrieval of the true next embedding among 64 negatives from the same episode, against copy-last.
**Pass:** true-action accuracy at least 2x chance and above the RSSM prior's own ranking on both familiar and unfamiliar rows, with the shuffled control at chance. The inverse classifier is reported as the ceiling; it is not a bar.

## P3. Does a learned energy correction improve the one-step prior?
Noise-contrastive prior: a classifier separates posterior samples from prior samples given `h`; its logit is an energy correction that needs no Langevin and works on discrete `z`, by sampling-importance-resampling from K prior samples.
- Estimated nats gained: `E_q[D] - log E_p[exp D]`, on test rows.
- Sampled decoder MSE at horizons 1, 4, 12, and dispersion, plain prior against SIR K=16.
- Controls: same-budget fine-tuning of the prior net itself (does energy add anything a little more prior training would not?), and a shuffled-`h` classifier (must gain about 0).
**Pass:** gain at least 10 % of z-info on test rows, beats the fine-tuned prior, sampled 12-step MSE improves at least 10 % (the noise floor of ASS-023), dispersion does not fall, and the shuffled control gains under 0.2 nats. Otherwise fail.

## P4. Which change makes PPO updates agree? (Critic noise)
`replica3.py` with its alignment, planted +0.03 pay on `walk+R`, five splits, each critic fitted on other episodes. Live advantages use act-time values (`actor_critic.py:1651,1679`), so this is the faithful arm, not the same-episode arm.
Arms: live-like (control); no critic (reference); critic ensemble of 5; averaged-weights critic; lambda 0.7; lambda 1.0; 4x rows per update; minibatch 256; ensemble with 4x rows.
Metrics: walk+R logit change, two-rollout agreement (average and state-specific), KL spent.
**Pass for one arm:** walk+R logit change at least double the control and average agreement at least +.30, on at least 4 of 5 splits better than control; entropy bonus unchanged. Reported as a hypothesis to test on `main`, never as a fix.

## P5. Is the reported explained variance self-referential?
`explained_variance` compares new predictions with `advantage + old_value`, so the target contains the old prediction. From replica3-style data, compare reported EV with the out-of-sample EV `1 - Var(MC return - old value) / Var(MC return)` at critics of no skill. **Pass:** a critic with out-of-sample EV at or below 0 can still report EV above .8. If it does, the live .93 says little about advantage quality, and the out-of-sample number should be logged on `main`.

## P4b. Follow-up added after reading P4 and P5, before running it (exploratory, so weaker than the rest)
P4 showed critics fitted on other episodes with out-of-sample EV about -.3, and no critic doing best. Question: can a critic be calibrated so it stops hurting, without being removed?
Arms: control; no critic; `calibrated` (fit on half of C, scale its deviation from the mean by the regression slope of Monte Carlo return on value, measured on the other half, floored at 0); `calibrated, lambda .7`; `fixed shrink .25`; `short critic, 100 steps`.
**Same pass rule as P4**, and because this was added after seeing results, a pass only earns a place in the proposal to `main`.

## P4c. Does the live update rule ever reach useful out-of-sample EV on this data? (exploratory)
Rollouts of 1,024 rows from a single pass over the shuffled episodes; before each update record out-of-sample EV of the current critic against Monte Carlo returns; then apply the live update (target = advantage + old value, 4 epochs, minibatch 32). Three seeds. No pass rule: this only shows the trend and is limited to about 17 rollouts.
