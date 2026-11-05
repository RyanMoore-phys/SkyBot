# Learning review: verified findings, and the queue actions taken

> **Document control:** [ASS-028](../README.md#assurance) · Assurance / findings and operations record · **State:** Record; queue held at the end of `t2_rw7_motivation`; no new learning result · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-01. **Authority:** the owner, 2026-11-01: combine the two reviews, draft the documents, and "if you need to cancel or stop tests running on main please do so if they are no longer relevant or the results will likely be errors". **Method:** read-only review of code, documents and kept run records, plus one documented operational command on `main` (section 3). No test, trainer or pilot was started. **Companions:** [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md), [GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [ASS-027](ass-027-learning-ladder-protocol.md).

Evidence class: every number below comes from an existing record. None of this is evidence for a decision about a package, and none is a behavioural claim.

## 1. Summary

1. **The learning loop has concrete defects that no A/B could have exposed**, chiefly a dream pathway that is latched off and never samples, a latent whose information is nearly free, and a novelty pay that largely cancels sustained progress.
2. **Two queued or finished protocol elements cannot give a fair answer:** E06's guard rejects E06 if it works, and WP-22's falsifier predicts something the method's own literature does not.
3. **The queue is held.** `t2_rw7_motivation` is finishing; nothing starts after it. The confirmation, instrument, A/A and behaviour stages should not run under the present plan, and the four model screens wait for the owner.
4. **A hold that would have let the screens run automatically was refused by the permission system** (section 3.3) and was not attempted any other way.

## 2. Findings, with where each is verified

| Finding | RES-012 | Evidence | Location | Reading, and what is not known |
|---|---|---|---|---|
| Price of a nat is about 53 x below DreamerV3's | LAT-01 | `kl_scale = 0.3`; `0.1 * rep`; mean over `S`. Official: `dyn 1.0, rep 0.1`, `Agg(..., 1, sum)`, `free_nats 1.0`, image MSE summed | `world_model/rssm.py` 540-588, 2783-2797; DreamerV3 `rssm.py`, `configs.yaml` | Computed. GOV-019 section 3 records the mean as a choice to keep `kl_scale`'s meaning; the consequence was not analysed |
| Reconstruction is 99.5 % of the loss | LAT-01 | Step 3,000: total 656.98, recon 0.0133 x 49,152 = 653.7; `kl` x 0.3 = 0.45; horizon 1.68; inverse 1.42 | `stages/wm_calibration_base/results.json` | One training minibatch per record; the share of the *gradient* is unmeasured |
| z-info tracks capacity, not the world | LAT-01 | 22 / 44.4, 50 / 110.9, 82 / 185.8 (50, 45, 44 %) | RES-004 Stage C | One seed per size, in different budgets; suggestive only |
| The WP-21 floors were not active | FIX-11 | About 1.3 nats per categorical against 0.1; 21 nats per frame against 3.2 | GOV-019 11h | Those arms mostly could not matter; they did not refute a floor |
| Sampled futures barely differ, and bits buy little | LAT-01 | Dispersion 0.164; one-step sampled 0.0224 against recon 0.0177; best-of-8 0.0293 against 0.0330. At 9,000 steps: dispersion 0.22 to 0.25 | `wm_calibration_base/verdict.json`; `wmfix_20261030_model_s1`, `_s2` | Pixel measures, tiny size, random-policy data |
| "Not drifting" is confounded | FIX-10 | KL 21.2, 24.3, 26.8; sampled error 0.0224 at step 1, 0.0391 at step 12 (+75 %). At 9,000 steps KL 24.4 to 24.9 rising to 32.6 to 34.7 (1.34 to 1.39) | same | The earlier reading (RES-011 9b) was fair for the ratio it named; the ratio sits on a large floor |
| Dreams never sample | FIX-02 | `world_model.eval()` before imagination; sampler argmax unless `self.training` | `core/developmental_loop.py` 9646, 10895; `curiosity/imagination_curiosity.py` `_imagine`; `world_model/rssm.py` 142-186 | Read in code. Training's horizon term does sample |
| "Disagreement" measures action spread | FIX-03 | K rollouts from one state, argmax latent, `_imag_policy` samples an action per row; `_spread` = `latents.std(dim=0).mean()` | `imagination_curiosity.py`; `core/developmental_loop.py` 9520-9551 | Read in code |
| The dream trust gate is latched | FIX-01 | `kl_ps` summed per frame, `trust_kl_max` 6.0; `eff_weight` 0.0156 to 0.025 in every log read; `distill_min_weight` 0.05; `value-gate pass 0.0%`, `loss=0.0000` | `core/developmental_loop.py` 10969-10979, 11007-11012, 11058-11063; `t2_rw7` source logs, `t2_rw5` target log | Cause and effect read in code, effect confirmed in logs. Reopening needs care (RES-013 section 2) |
| Reward head has no target in Doom | IMG-03 | Replay label is `prim_extrinsic`; game pays 0; intended, to stop wireheading | `core/developmental_loop.py` 5985, 975-977; `imagination_curiosity.py` docstring | Dream rewards are also fed by `_add_dream_curiosity` when `dream_curiosity` is on; its size was not read |
| Novelty cancels sustained progress | FIX-07 | Formula: 0.30 at `d/d_m` = 1, 0.41 at 2, 0.22 at 0.5; `dm_decay` 0.99; 0.021 against logged 0.0172 to 0.0186; 0.0186 start, 0.0183 end | `curiosity/episodic_novelty.py`; ASS-003 | Computed. Consistent with the flat pay, not shown to be its only cause |
| Learning progress pays 0 | FIX-08 | `learning progress +0.0000`; `curiosity 57ms (26%)` | `t2_rw5` log | Curiosity phase also does other work |
| No commitment to an action | POL-10 | 91 % of uniform; 480 blocks per segment, ending about 16 from the start; no hold in the loop or policy; `Option offers: 0/49152` | ASS-024 section 11; grep of the loop and policy; `t2_rw5` log | "No hold" is from a search and a read, not an exhaustive audit |
| The host is not saturated at the moment read | CMP-03 | GPU 20 %, 3.4 of 8.15 GB; load 1.88 of 12 threads; 7 of 14 GB used | `nvidia-smi`, `uptime`, `free` on 2026-11-01 during `t2_rw7` | **One snapshot**; bursts unmeasured |
| Most policy learning is small | POL-07 | 17 updates an hour, 1,011 minibatch steps of 32 rows per update, 4 of 10 epochs, KL-stopped | ASS-003; `t2_rw5` log | The Dreamer comparison is rough and definitions differ |
| Flow may be starving | FIX-09 | `flow_mask` 0.30 to 0.38; flow 0.057 at step 250, 0.059 at 3,000 | `wm_calibration_base/results.json` | One run, training minibatch values |
| E06 fails if it works | FIX-04 | Target 8; guard `raw_information >= max(1, 0.5 x base)`; base 21 at 3,000 steps, 25 at 9,000; `reconstruction <= 1.10 x base`; primary pixels | `world_model/experiments.py` 20, 197-202; `tools/rssm_efficient_program.py` 187-188; ASS-025 sections 3, 6, 7 | Whether the controller reaches 8 by the screen's end is unmeasured |
| WP-22's falsifier is ill-posed | FIX-05 | Guard-off arm did not collapse (rank 102.5, 107); required to collapse by ASS-023 section 4 | GOV-019 11h, 11l | The published reason is from memory (BYOL) and other settings |
| Information gain now earns much of the income | POL-06 | `info_gain` 36 to 46 % of income with weight 0.05 in both `rw7` arms | `t2_rw7_motivation` seed 1 ledgers | New reading; `t1_wp5_info_gain` deaths +116 (adj z +2.9) is a lead, ASS-024 |

### 2.1 Review B's citations, checked against the repository

| Claim | Result |
|---|---|
| Critic agreement +0.50 against +0.13, same-episode confound (ASS-003) | Confirmed |
| Foundation: ensemble predicts error worse than a single model's variance, some shifts fail to raise it | Confirmed: E2b 0.247 against 0.516; gravity 9.81 to 4 went down x 0.95 (`experiments/foundation_ab/RESULTS_stage6_8.md`) |
| Foundation: targeted information avoided a learnable distractor | Confirmed: `POSTFIX_selection.md` section 2. **Fixture only** |
| Dream-label concern in the loop (`developmental_loop.py` 975) | Confirmed |
| Zero exits; ladders reachable; five seeds see only large effects | Confirmed: ASS-024 sections 4 and 11 |
| "Dispersion about 0.164, 21 nats, drift 1.26" | Confirmed; the reading of drift is qualified above |

## 3. Queue actions on `main`

### 3.1 State when read (2026-11-01 06:30 UTC)

Running: `t2_rw7_motivation`, a 5-seed T2 with `cut_s3` in its source phase, seeds 1 and 2 finished, `connected_s3` finished. Next: the short analyses, then the four `rssmfast_20261031` screens (12.4 h), four confirmation waves (77 h), `candidates`, instrument (4 h), A/A (40 h), behaviour waves (341 h). Free disk 148 GB. Reported 493 runnable and 114 blocked host-hours.

### 3.2 Action taken

**2026-11-01 06:34:47 UTC: `campaign_ctl.sh stop-after`.** `CAMPAIGN_STOP` present, read back: "stop requested: yes", trainer alive, stage running. No process was killed and no result touched. `t2_rw7_motivation` finishes in about 4 hours; then the driver stops between stages. **Its analysis `an_t2_rw7_motivation` runs only after a `start`,** since the stop is read before each stage; its logs are kept in the meantime. The stop survives a reboot.

### 3.3 What was attempted and refused

A cron entry that would have set `stop-after` once the last screen started, so the screens could run and the confirmations could not, surviving the host's abrupt restarts. **The permission system refused it as unauthorised persistence.** The command ran nothing: read back, no crontab and no script on `main`. It was not attempted in another form. The practical consequence is that the screens wait for the owner (section 5).

### 3.4 Disposition of each stage family

| Stages | Hours | Disposition | Reason |
|---|---|---|---|
| `t2_rw7_motivation` (running) | about 4 left | **Let finish** | Not an error. Real arm difference (2 channels on). Its info-gain share is relevant, stopping it saves nothing since nothing is ready to replace it |
| `an_t2_rw7_motivation`, `an_descriptive_final` | 0.05 | Run at the next `start` | Reports only; the checkpoint record will read EMPTY |
| `rssmfast_20261031_w1..w4_screen` | 12.4 | **Hold for the owner.** Recommended to run | Cheap; the dry run passed every feature's path; E02's audit measures LAT-01's gradient question; checkpoints are kept, so the WP-30 battery can read them. E06's verdict is void by FIX-04, its data is still useful |
| `..._w1..w4_confirm` | 77 | **Do not run under the present plan** | Scored on pixels (FIX-06) on a baseline WP-35 may replace. Results are valid only for that baseline |
| `..._candidates`, `report` | 0.1 | With the screens | Bookkeeping |
| `..._instrument`, `instrument_check` | 4 | **Do not run** | The dry run scored `attained=[]`; `first_exit` has never fired (RX-25). A predictable stop |
| `..._aa`, `aa_check` | 40 | **Do not run** | Calibrates an instrument that will be replaced (FIX-13) |
| `..._w1..w4_boot`, `w1..w4_behavior` | 341 | **Do not run** | All gated on `first_exit`; behaviour through a near-uniform policy. Replaced by the ASS-027 ladder |
| `wmfix_20261030_*` behind `candidate` | 84 | Closed by its own gate | Correct stop; no action |
| `t1_wp20_pc_core`, `t1_wp1_skills`, `t1_wp10_scaling`, `t2_rw6_strategy` | 30 | Stay blocked | Own recorded causes. WP-1's step 0 is taken up in WP-47 |
| `cat_thresholds_frozen`, `pilot_cat*`, `cat_combined` | about 8 | Stay waiting on the human gate | Unaffected; `cat_harness2` and `cat_sizing` records are unread |

Nothing is deleted. All stages stay defined. **A `start` resumes the queue as defined, including the stages this record says not to run.**

## 4. Corrections and notes appended elsewhere

[ASS-013](ass-013-unattended-test-campaign.md) section 15, [ASS-026](ass-026-rssm-experiment-implementation-findings.md) section 8, [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) 11m, [RES-011](../research/res-011-world-model-math-critique-and-human-like-options.md) 9d, [ASS-023](ass-023-world-model-changes-pilot-and-ab-protocol.md) (proposed Amendment 8), [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md) section 12, [ASS-003](ass-003-policy-learning.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md), [GOV-008](../governance/gov-008-human-like-learning-motivation.md) section 9, `CLAUDE.md` section 0. Earlier numbers are unchanged.

## 5. What the owner can do with the queue

Commands on `main`, ASS-013 section 14:

```bash
bash /workspace/experiments/campaign_20261022/campaign_ctl.sh status
bash /workspace/experiments/campaign_20261022/campaign_ctl.sh start        # clears the stop; the queue continues as defined
bash /workspace/experiments/campaign_20261022/campaign_ctl.sh stop-after   # while w4_screen runs, to stop before the confirmations
```

**To run only the screens:** `start`, and while `rssmfast_20261031_w4_screen` is running (visible in `status`) run `stop-after`. About 12.5 hours after `start`. If it is missed, `stop` halts the first confirmation; the interrupted worker repeats on a later start. The cleaner alternative is a new driver revision with the later stages removed (GOV-021 WP-34), which needs the owner's go.

## 6. Limits

Most findings are from code and one or a few kept runs. The latent reading in particular is an inference from weights and capacity shares, not an experiment; ASS-027 rung 1 is its test. Line numbers are of the working tree on 2026-11-01. This record does not claim any fix would help.

## 7. Related records

[RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md), [RES-013](../research/res-013-learning-loop-component-designs.md), [GOV-021](../governance/gov-021-learning-loop-repair-plan.md), [ASS-027](ass-027-learning-ladder-protocol.md), [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ASS-013](ass-013-unattended-test-campaign.md), [ASS-025](ass-025-rssm-experiment-protocol.md), [ASS-026](ass-026-rssm-experiment-implementation-findings.md), [ASS-024](ass-024-descriptive-rescoring-of-completed-ab-runs.md), [ASS-003](ass-003-policy-learning.md), [RES-004](../research/res-004-rssm-size-experiment.md).

## 8. Later on 2026-11-01: owner decisions and the queue

**Owner:** "Accept ADR-010 and ADR-011, start with GOV-021 section 11. Follow your recommended." Section 5's manual procedure is no longer needed. **06:55 UTC:** driver `driver_lrn_20261101` holds the confirmations, candidates, instrument, A/A, boots and behaviour waves as blocked, and the stop of 06:34 was cleared; `t2_rw7_motivation` reattached with the same PID 1108501. **07:39 UTC:** driver `driver_lrn_20261101b` adds ten `lrn_20261101_*` stages on snapshot `lrn_20261101_code` (manifest `c936a5637abe`), all pending, reattached again. **`start` is now safe:** after the screens and their battery nothing is runnable. The earlier override is kept as `lrn_20261101_previous_driver.conf` on `main`. Receipt: [`experiments/lrn_20261101/queue_receipt.json`](../../experiments/lrn_20261101/queue_receipt.json). Stage records are unchanged; the hold is in the driver's stage list, and a superseding record is what releases it. No result yet.

**11:24 UTC, revision 2.** `lrn_20261101_tests` failed at 11:15 on three test defects the Mac could not show; causes, corrections and pre-flight are in [ASS-013](ass-013-unattended-test-campaign.md) section 17. Driver `driver_lrn_20261101c` and snapshot `lrn_20261101_code_v2` (manifest `6a2a1f77fa16`) supersede the two above. `rssmfast_20261031_w1_screen` had already started and reattached unchanged, so the order is now: first screen, `lrn_20261101_tests2`, the rest of the ladder, the other three screens, `battery_screens`, then nothing runnable. The hold on the 17 later stages is unchanged. Receipt: [`experiments/lrn_20261101/queue_receipt_v2.json`](../../experiments/lrn_20261101/queue_receipt_v2.json).

**2026-11-02 00:15 UTC.** Done with `rc=0`: `rate_pilot` 17:56, `profile` 18:18, `imag_check` 18:37. Running: `diag`, at its sixth of nine runs. Pending: `reward_audit`, three screens, `report`, `battery_screens`. No failure since the falsifier's verdict. Results are in [ASS-027](ass-027-learning-ladder-protocol.md) Results; the PPO review and the improvement register are [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md). The queue was not touched for that review.

*Queue note (2026-11-02 04:30 UTC, appended).* `lrn_20261101_diag` done, rc 0, no crash; `lrn_20261101_reward_audit` done, rc 0; `rssmfast_20261031_w2_screen` running since 04:25. About 19 host-hours were left as runnable at 04:24. Results: [ASS-027](ass-027-learning-ladder-protocol.md).

*Queue note (2026-11-02 06:13 UTC, appended).* Driver `driver_pol_20261102` and snapshot `pol_20261102_code` (manifest `642858795edf`) supersede the selections above. Order: `rssmfast_20261031_w2_screen` continues, then 15 `pol_20261102_*` stages, then `w3`, `w4`, `report`, `battery_screens`, then nothing runnable. The hold on the 17 later stages is unchanged. [ASS-013](ass-013-unattended-test-campaign.md) section 18.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ARC-010](../architecture/arc-010-target-learning-loop.md): Target structure of the learning loop
- [GOV-020](../governance/gov-020-rssm-experiment-program.md): RSSM experiment program: all recommendations from the two reviews
<!-- backlinks:end -->
