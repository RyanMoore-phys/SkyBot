# Learning forever: the six gaps, plan and record

> **Document control:** [GOV-024](../README.md#governance) · Governance / implementation plan and execution record · **State:** items 1, 3 and 5 built and tested locally on 2026-11-06 behind default-off switches or as tools; nothing staged on `main`; no default changed; items 2 and 6 need owner decisions; item 4 is GOV-023's · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-06. **Owner instructions:**
- "A finalized product it not just an AI that can hit targeted benchmarks, but AI that learns forever at the best possible quality across any environment."
- "Perfect now per your recommended on what we still need to build. Please go down the list and work on each one if they have not been addressed yet. Document, Plan, Implement, Test, Review, Fix/Approve, Repeat."

**The list** (this author's answer to the owner's four questions, same day): (1) a learner that beats random on unseen maps; (2) instruments that measure the agent; (3) statistical power; (4) compute; (5) lifelong mechanisms that hold over a long life (memory, plasticity); (6) the owner's open decisions.

**Related:** [GOV-008](gov-008-human-like-learning-motivation.md) (the program), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) (checkpoints), [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) (policy register), [RES-016](../research/res-016-forgetting-and-lifelong-memory.md) and [ASS-029](../assurance/ass-029-brain-portability-across-environments.md) (portability, plasticity), [ASS-024](../assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md) and [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md) (power), [GOV-023](gov-023-compute-throughput-plan.md) (compute), [ASS-013](../assurance/ass-013-unattended-test-campaign.md) (queue and run register).

## 0. The end goal, as the owner stated it

The finished product is not an agent that reaches a set of benchmarks. It is **an agent that learns forever, at the best possible quality, in any environment.** The checkpoints of ASS-007 stay what they are, instruments that measure this, never the target. Every item below is judged by what it does to four lifelong properties:
- how fast a new environment is learned;
- how much of each old one is kept;
- whether the ability to learn holds up with age (plasticity);
- whether there is a ceiling.

## 1. What was already addressed (found before building)

| Item | Already in place | Gap that remained |
|---|---|---|
| 1 Learner | IMP-08 read (the normal reward hardly separates fixed behaviours, ASS-027); `null` (PPO does no better than with shuffled advantages); the paid stages that test the learner are queued or running (`understand_*`, `bench_*`, IMP-09) | **IMP-21** (why learning progress, the one term tied to understanding, pays on about 1 % of evaluations) was unread and needs no host time |
| 2 Instruments | The `first_exit` replacement is proposed (ASS-024 section 11, ASS-027 section 8) and is the owner's; Minecraft checkpoints are set later by the owner (ASS-007 section 15); KILLCOUNT is known not to measure the agent (PF-18) | No instrument of the lifelong properties at the level of a brain's whole life |
| 3 Power | Rules exist (CLAUDE.md section 0; ASS-025: ten paired seeds, all favourable, Bonferroni) | No tool says before a run what a design can see, how many seeds an effect needs, or what a covariate would save |
| 4 Compute | GOV-023 built CP-1, CP-7, CP-8a and queued them (another session, 2026-11-05) | Nothing added here; owned by GOV-023 and ADR-005 |
| 5 Lifelong | Memory: GOV-022 built and queued. Plasticity: WP-9 (policy dormant units and refresh) and GOV-020 E07 (prior-network units only) | The whole world model (encoder, decoder, where the FrozenLake plateau is) was neither measured nor protected |
| 6 Decisions | Listed in section 6 | The owner's |

## 2. What was built (2026-11-06)

### 2.1 Item 1: the learning-progress gate was inverted (IMP-21)

Full record: RES-015 section 3.12. Read offline against planted improvements, the live significance test paid **0 %** of histories whose error fell 68 % at 5 % noise, and 67 % of those falling 9 %. The cause is that a learning trend inside each half was read as noise, and a smooth trend as near-perfect autocorrelation. That is CLAUDE.md 4.1: the best evidence could not open the guard.

**Fix:** `curiosity.lp_detrend` (default `false`) re-estimates the noise about one fitted quadratic when the plain estimate shows the symptom (r > 0.5).
- Nulls up to rho 0.8 are unchanged (identical on the same draws).
- Fast, clean learning is paid 67 to 100 % instead of 0 to 47 %.
- The one cost is at rho 0.95, beyond the module's own 0.9 clip: 2.7 % against 1.6 %.

**Files:**
- `developmental_ai/curiosity/learning_progress.py` (`_quad_residuals`, `_DETREND_SWITCH`, `_DETREND_BIAS`, the `lp_detrend` branch);
- `developmental_ai/core/developmental_loop.py` (one key, logged);
- `configs/minecraft_skybot.yaml` (`lp_detrend: false`);
- `tools/lp_gate_power.py`.

**Contracts:** `tests/curiosity/_lp_gate_power_smoke.py` (A to F; E runs the whole `_lp_correlated_gate_smoke` with the switch on).

### 2.2 Item 2: a lifelong scorecard, first part

`tools/portability_report.py` gains `plasticity(ts)`, read by position in a tour (medians over seeds). Each position gives:
- the leg's own gain (error after / before);
- the dormant share, the effective rank and the weight RMS after the leg;
- how far the leg moved the weights.

Loss of plasticity reads as later positions gaining less while dormancy rises or rank falls. The report's existing measures already give learning speed (the curve), transfer (P6) and retention (the robust measures of ASS-029 Result 4), so the four properties of section 0 are now all read in one report.

**Contracts:** `_portability_report_smoke` H.

### 2.3 Item 3: power planning

`tools/power_plan.py` covers the program's three rules:
- unanimity with an A/A floor;
- the one-sided paired t-test;
- the exact sign test.

For each rule it gives:
- the minimum detectable effect at 50 and 80 % power;
- the seeds needed for an effect;
- CUPED variance reduction from a pre-change covariate, estimated on kept A/A pairs only so the adjustment is pre-registered.

**Contracts:** `tests/campaign/_power_plan_smoke.py` (A to G, Monte Carlo agreement within 2 points).

**Finding (M, arithmetic, not an experiment): the unanimity rule loses power as seeds are added.** Every extra seed is one more chance to miss. At 80 % power (Bonferroni family 15, A/A floor 1 SD), in A/A standard deviations of a paired difference:

| seeds | unanimity | paired t | sign |
|---|---|---|---|
| 5 | 2.71 | 2.93 | impossible |
| 10 | 3.01 | 1.42 | 2.01 |
| 20 | 3.29 | 0.88 | 1.19 |

With the items ladder's A/A SD of about 6 % (ASS-024 section 11), a 5 % effect can never reach 80 % power under unanimity at five or more seeds, and needs 11 seeds under the paired t-test (alpha 0.05). **This bears on the owner's standing rule** (five seeds, all positive), so nothing is changed; see decision D3.

### 2.4 Item 5: keeping the whole world model able to learn

`developmental_ai/world_model/plasticity_keep.py`, wired as `world_model.plasticity_keep` (absent or `mode: "off"` means no module and no keys: bit-identical, contract B). It has two parts.

**Measurement** (evaluation only):
- **dormant share** over every activation layer of the whole world model. A unit counts as dormant when its output hardly varies over held-out inputs. Mean |activation| (Sokar et al.) cannot see this model's ELUs: a unit stuck at -0.63 has a large |activation| and carries nothing. This was found by contract F3 failing before the change;
- **effective rank** of the encoder's embeddings;
- **weight RMS**;
- **distance moved** from a snapshot.

**Remedies** (one per arm, refused with an experimental package, ADR-009 3):
- `l2_init` (regenerative regularisation, a weak permanent pull toward the initial draw);
- `shrink_perturb` (every N applied steps theta <- alpha theta + sigma eps std(theta0), with Adam's moments rescaled).

Neither is tied to a change of game, because the brain is not told when the game changes (learned, not declared). Nothing is added to the checkpoint.

**Harness:** `tools/brain_portability.py` records readings before and after every leg in every arm, and takes the remedy as the `PORT_PK` overlay.

**Contracts:** `tests/world_model/_plasticity_keep_smoke.py` (A to I).

## 3. Next stages (approved by the owner 2026-11-07, D4; QUEUED on `main` as revision 13, ASS-013 section 23)

Both run on `main` through a new campaign revision (the `stage-campaign-revision` procedure), after the running portability waves.

| Stage | What | Arms, seeds | Estimate | Reads |
|---|---|---|---|---|
| `lpd_dryrun` + `lpd_check` | `lp_detrend` in the real trainer, Doom MAP01, normal reward; the check asks for the EFFECT (the gate's `passed_sig` rate rises), not only its log line | 1 arm, 1 seed, 15 min | 0.3 h | never evidence |
| `lpd` | `lp_detrend` against the unchanged agent | 2 arms x 3 seeds x 40 min | 4 h | gate counters and reward audit first, then income per step and the policy bench, per map |
| `pk_tests` | the new suites in the snapshot's tree | n/a | 0.1 h | pass or fail |
| `pk_wave` | portability tours on the order that showed the plateau (cartpole, acrobot, mountaincar, frozenlake), plus the reverse order | `off`, `l2_init`, `shrink_perturb` (every 50 steps, so it fires within a leg) and, added 2026-11-07, `memory` x 2 orders x 3 seeds = 24 tours, CPU, 3 at a time | about 3.3 h (from the v4 leg times) | own gain by position, FrozenLake end error, plasticity readings, forgetting (the report's robust measures) |

**Predictions, written before any run:**
- **P-LPD-1.** With `lp_detrend` the gate's pass rate (`passed_sig / evaluated`) rises by at least 2 x over the unchanged agent in every seed. If it does not, little in the live game learns fast enough to show the defect, and PF-19's 1 % is mostly honest.
- **P-LPD-2.** Learning progress's share of income rises, but episodic novelty stays the larger term (85 % today). Low confidence on the size.
- **P-PK-1.** In the `off` arm, the dormant share after each leg rises with position, or the effective rank falls, in at least 2 of 3 seeds. If neither moves while FrozenLake still stalls, the plateau is not a loss of plasticity of the kind these readings see.
- **P-PK-2.** `l2_init` or `shrink_perturb` lowers FrozenLake's end error in fourth position below the `off` arm's in 3 of 3 seeds without raising CartPole's end/learned by more than its seed range. Moderate confidence: the effect may be small at these leg lengths.
- **P-PK-3.** Neither remedy changes the first leg's own gain by more than the seed range. Each acts slowly and on a fresh model.
- **P-PK-4 (added 2026-11-07, before any run, after the results-auditor reading of `forget_v4`).** A fourth arm, `memory` (every frame kept in the lifelong store, no remedy), was added because in `forget_v4` every arm that kept the old frames reached FrozenLake 0.009 to 0.026 in third position while `ring` and `ring_full` stalled at 0.040 to 0.072 (18 legs against 6, no overlap). Prediction: in the forward order, `memory`'s FrozenLake end error is below `off`'s in 3 of 3 seeds. If it is, and neither remedy matches it, the plateau is about what the replay holds, not about lost plasticity; if the remedies match it and `memory` does not, the reverse. This replicates an observed pattern (post hoc), so it is labelled as a replication, not a test of a new idea.

## 4. Local pre-flight (development evidence only; recorded in ASS-013 section 9)

| Suite or run | Result |
|---|---|
| `tests/curiosity/_lp_gate_power_smoke.py` | ALL PASS, about 50 s. The first version failed twice, each failure recorded before its fix in RES-015 section 3.12. |
| `tests/curiosity/_lp_correlated_gate_smoke.py`, `tests/infra/_ml_stats_smoke.py`, `tests/run_all.py unit` | ALL PASS |
| `tests/world_model/_plasticity_keep_smoke.py` | ALL PASS. F3 failed first: the activation-size definition is blind to ELUs, so the definition was corrected. |
| `tests/campaign/_power_plan_smoke.py` | ALL PASS |
| `tests/environments/_portability_report_smoke.py` | ALL PASS (H added) |
| A real two-game tour (cartpole, frozenlake) with `PORT_PK` `l2_init`, the 7d sizing | Section 7. |

## 5. Not done, and why

- **No live result:** nothing in this record is evidence of behaviour. Section 3 is how the evidence would be produced.
- **Item 2's owner parts:** the `first_exit` replacement and the Minecraft checkpoints are decisions D1 and D2.
- **Item 4:** GOV-023 owns compute. Nothing in this plan adds load to the acting step except `l2_init`, about one extra pass over the learner's parameters per world-model step, measured by the wave's seconds per leg.
- **CUPED on real data:** this needs the kept A/A pairs on `main` (ASS-016, twenty runs). It is a read-only job for the next host session: `tools/power_plan.py aa`.

## 6. The owner's decisions

- **D1. The development instrument.** Adopt the ASS-027 section 8 proposal (items and kills ladders with survival and deaths, a fresh A/A, graded maps, `first_exit` as a ceiling), or keep `first_exit` as the gate. About 385 queued hours wait on `first_exit`, which has never fired (RX-25).
- **D2. The lifelong scorecard as a program measure.** Should learning speed on a new environment, retention, transfer and plasticity by position (section 2.2) become the program's development measure beside the checkpoints? It fits section 0 better than any single checkpoint.
- **D3. The decision rule.** Keep unanimity (all seeds positive, each beyond the A/A floor) as the bar for a behaviour CLAIM, but screen with the paired t-test or the sign test at the same family alpha, so smaller effects are found and then confirmed? Or keep unanimity for everything, knowing it cannot see effects below about 2.7 A/A SD at any seed count? (At five seeds the paired t is no better, 2.9 SD; the gain comes from ten seeds up.) A CUPED covariate (D3b) would shrink the SD for every rule.
- **D4. Stage section 3** (`lpd_*`, `pk_*`): about 8.5 h in all, after the running portability waves.
**Owner's answers, 2026-11-07:** "Approve D1, D2, and D4, if you want to change the every seed positive rule to at least 80% positive please do so just so we can see clear improvements within reasonable double [doubt]."
- **D1 adopted, D2 adopted, D4 approved.** Recorded as [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) Amendment 9.
- **D3: the rule is now at least 80 % of seeds beyond a calibrated floor, with a positive mean** (section 7.6). Paired-t screening and CUPED were not adopted.

- **Carried over:** the ASS-031 categorical thresholds; reconciling the repo driver with the active one; committing.

## 7. Record

*(Results are appended below; nothing above is edited after a run.)*

### 7.1 CUPED on the kept A/A pairs, 2026-11-06 (item 3; read-only on `main`)

**Data.** The 20 AB-00 A/A runs (`/workspace/experiments/doom_ab00_20261022/runs`, `baseline_a`/`baseline_b`, seeds 11 to 20). Each run's target-phase counts come from the snapshot's own `descriptive_counts.run_counts`. The covariate is the same run's SOURCE-phase counts, counted the same way within `phase_source.json`'s window. Nothing on `main` was written; the script ran from `/tmp`.

**Check.** The raw SDs of the paired differences reproduce ASS-024's A/A floors exactly: kills 108.6, items 17.3, deaths 61.8.

**Result (M, ten pairs).** A run's source phase hardly predicts its target-phase noise:

| outcome (target) | source kills | source items | source deaths |
|---|---|---|---|
| kills (SD 36 % of level) | rho +0.07, var x 1.00 | -0.18, 0.97 | -0.41, 0.83 |
| items (18 %) | +0.09, 0.99 | +0.04, 1.00 | -0.05, 1.00 |
| deaths (12 %) | +0.35, 0.88 | -0.20, 0.96 | -0.18, 0.97 |

**Reading.** The same-measure covariates give nothing. The best of nine combinations removes 17 % of the variance, and choosing it after the fact on ten pairs is itself a selection, so it is not adopted. **CUPED with a source-phase covariate does not buy power on this instrument.** The noise is in the target phase itself (kills are mostly MAP32, PF-15), so per-map measures (ASS-024 section 14) are the better lever. D3b is withdrawn unless a better covariate is found.

### 7.2 Independent review and fixes, 2026-11-06

A read-only reviewer, given the code and not this author's conclusions, found no bug that breaks anything today and four risks. Each was fixed and gained a contract:

1. **`lp_detrend` leaked nulls away from the calibrated point.** Correction (4, 6) paid 2.4 to 3.3 % on partial histories (12 to 20 visits) and random-walk drift, against about 1.5 % for the old gate. The correction is now (6, 9): every such null is at or below the old gate's rate (`_lp_gate_power_smoke` B3). Power at fast learning fell from 78 % to 63 % at the weakest cell, against the old gate's 0 to 24 %. C1's bar was lowered from 70 % to 60 % and the suite says so.
2. **A shrink_perturb arm could silently never fire** (its cadence restarts in every process). `leg()` now records `pk_steps` and `pk_events`, and the report marks an arm whose remedy never fired INVALID (`_portability_report_smoke` I).
3. **The theta0 docstring was wrong.** The loop seeds torch before building the model, so a same-seed relaunch usually redraws the same anchor. A seed change or a growth draws a new one, and the l2_init term then jumps. This is now stated under the module's KNOWN LIMITS.
4. **Untrained legs biased the own-gain median toward "no gain".** They are now excluded (`_portability_report_smoke` I).

**Also fixed:**
- the paired-t power is now the exact noncentral t. The normal approximations were off by 2 to 6 points at five seeds;
- **section 2.3's table was corrected from the first version: at 5 seeds the paired t needs 2.93 SD, not 2.53**;
- CUPED reports a leave-one-out variance ratio, because the in-sample one flatters a small pool;
- the table warns when unanimity's own false-positive rate exceeds alpha;
- the l2_init telemetry no longer forces a device sync each step;
- the distance key is renamed `rel_dist_from_anchor` (the harness's anchor is the start of the leg).

### 7.3 The l2_init pre-flight and its control: a defect of mine, found and fixed, 2026-11-06

Real tours through the trainer (cartpole then frozenlake, seed 1, the 7d sizing, Mac CPU), one seed each, development evidence only:

| arm | CartPole leg | FrozenLake leg | weights moved in the FrozenLake leg | wall time |
|---|---|---|---|---|
| `off` (control) | 1.1385 -> 0.0053 | 0.0698 -> **0.0169** | 0.18 | 12.3 min |
| `l2_init` 1e-4, first version | 1.1385 -> 0.0055 | 0.0642 -> **0.0665** (no learning) | 0.33 | 22.6 min (the Mac was loaded) |

**Cause (read from the code, then confirmed by contract J).** theta0 was the construction-time draw of each process. The loop seeds torch with the run seed before building the world model, and the harness relaunches every leg with seed + i. So each leg pulled the weights toward a NEW random point, not toward the brain's own initial weights. That doubled the distance moved and erased the leg's learning. The independent review (section 7.2, risk 3) had named the mechanism; this run showed its size. The same would happen live at any relaunch with a different seed.

**Fix.** The anchor is now the same architecture built by its own constructor under a fixed seed (`ANCHOR_SEED`, global RNG forked), and a fresh model is set to it. theta0 is therefore the brain's true initial weights in every launch.

**Contract J:**
- the anchor is identical under different seeds;
- a fresh model starts at it;
- the l2 term is unchanged across a relaunch;
- the caller's RNG stream is untouched.

C2 now measures each model from its own start. **The corrected arm's tour: section 7.4.**

### 7.4 The corrected l2_init tour, first attempt: stopped from outside, 2026-11-06

The run was stopped at 6.9 min (`rc=137`). The run log shows `lifelong: signal 15 — requesting graceful stop`, then a SIGKILL: something sent TERM and then KILL. **This was not a memory kill:**
- the macOS kernel log has no memorystatus or jetsam event at that moment;
- the memory-pressure killer sends KILL without a TERM first;
- the reaper in `_incident_bundle_smoke` also sends KILL only, and only to its own temp roots.

The sender is unknown. Another Claude session on the Mac was active the same day. The run is repeated; no result is read from it.

**Repeat, 2026-11-06 (same order, seed and sizing, `PORT_PK` `l2_init` 1e-4, fixed-seed anchor): rc 0, 9.0 min, P4 PASS.**

| leg | l2_init, corrected | control (no remedy, section 7.3) | first l2_init attempt (per-launch anchor) |
|---|---|---|---|
| FrozenLake held-out error | 0.0665 -> **0.0104** | 0.0698 -> 0.0169 | 0.0642 -> 0.0665 (no learning) |
| CartPole on return / when left | 1.18 x | (section 7.3) | n/a |
| distance from anchor, end | 0.17 | n/a | about twice as far |

The defect is fixed: the arm now learns the second game, here a little better than the control. That is one seed on a 512-step leg, inside run-to-run noise, so it is **not** evidence that the remedy helps; it shows only that the remedy no longer harms. Plasticity readings moved as expected (CartPole leg: srank 97 -> 67, dormant 4.5 -> 5.7 %; FrozenLake leg: dormant 5.8 -> 4.3 %). Whether the remedy keeps plasticity over a long tour is the question of the `pk_*` stages (D4), on `main`.

### 7.5 The OOM kills the owner saw, investigated 2026-11-06 (owner: "investigate the sources for these oom errors")

**Where the board gets them.** `tools/campaign_board.py` `ooms()` lists every kernel line `Out of memory: Killed process` of the last 14 days as an "out of memory" crash.

**On `main`, 14 days (kernel log, all boots):** 7 kills, in two episodes, both in the boot of 28 Oct to 6 Nov. None since the restart on 6 Nov.

| when (UTC) | killed | what used the memory | campaign test? |
|---|---|---|---|
| 31 Oct 23:18-23:19 | the user's `systemd` and `sd-pam`, an `hf` process (0.35 GB), two `cc1plus` | a CUDA/C++ build (`cudafe++` invoked the OOM killer) with an `hf` download, started by hand | **No.** The campaign had been stopped by the owner at 22:14 and was idle |
| 5 Nov 14:44 and 15:58 | two `python` tour jobs at 3.7 and 3.8 GB | `port_20261104_replicate_v2` / `forget_v2`, **four** tour jobs at once on the 15 GB host, nothing else running | **Yes, mine** (revision 7b sizing). Already cut to three at a time in 7d |

**Today.** `replicate_v4`, three at a time: 0 kills in 25 jobs. Live jobs hold 1.6, 2.4 and 2.7 GB, growing with tour age. At the `_v2` peak of about 3.8 GB, three jobs are about 11.4 GB of 15.3, so it fits with little room.

**Fixed for every later wave** (`tools/portability_wave.py`, local, enters with the next revision; the running snapshot is not edited):
- each progress line now records the job's peak memory (`maxrss=`, from `os.wait4`);
- a job starts only when MemAvailable is at least `PORT_JOB_MB` (4,000) or no other job of the wave is running. That escape means a wave can always make progress, so it cannot latch;
- contract J of `_portability_report_smoke`.

**Not changed.** The board keeps listing the 31 Oct kills as crashes for 14 days because they are real kernel OOMs; they will age out on 14 Nov. A hand-run build on `main` while waves run would cause them again.

### 7.7 A finding that bears on the queued `pk` stages, 2026-11-07

A local 2 x 2 ([GOV-025](gov-025-human-like-long-term-memory-plan.md) section 2.3, 2 seeds) found that a toured brain's slower learning of FrozenLake comes from the replay holding the old games, not from its weights: toured weights without the old replay learn as well as a fresh brain, and a fresh brain given the old replay stalls like the toured one; the plasticity readings do not differ. Written before the `pk` wave runs: **P-PK-1 is now expected not to be met at this scale**, and P-PK-4 (more old data helps) conflicts with this reading; the wave will show which holds in four-game tours. No stage was changed.

### 7.8 The IMP-21 dry-run check failed falsely; the A/B is released (2026-11-07, revision 15)

`gap_20261107_lpd_dryrun_check` failed with "no run log" on both arms and held the `lpd` A/B. **Cause (recorded before the fix):** the campaign prunes `devai/` from a finished stage's runs and keeps `results/<phase>/` (gzip copies of the run log and `learning.jsonl`); `tools/lp_detrend_check.py` read `devai/runlogs/` only. **The switch had worked:** the kept copies show the detrend branch ran 365 times in 5,856 scored histories in the on arm and 0 times in 6,043 in the control. **Fix:** the check reads the kept copies (`kept_texts`); a re-check with the repaired tool, `gap_20261107_lpd_dryrun_check2`, now gates the unchanged A/B (ASS-013 section 25; it passed in the pre-flight on `main` on the real pruned runs). The `pk` wave's report (`gap_20261107_pk_report`, done 06:56 UTC) is on `main` and not yet audited; GOV-025 section 10 reads the replay, not plasticity, as the cause of slow new-game learning at this scale.

### 7.9 The IMP-21 A/B on `main`: the report failed falsely; re-read, P-LPD-1 NOT met (2026-11-08)

**Owner, 2026-11-08: "What needs to change with SkyBot per recent results?"** `gap_20261107_lpd` finished (6 of 6 runs, 0 crashes, 13:08 UTC) but `gap_20261107_lpd_report` failed and printed 0 evaluated histories everywhere. **Cause (recorded before any fix):** the report stage still runs the ORIGINAL `tools/lp_detrend_check.py` from `gap_20261107_code`, which reads `devai/runlogs/learning.jsonl`; the campaign's prune deletes that copy after a run and keeps `results/<phase>/learning.jsonl.gz`. Revision 15 repaired the tool and pointed only the dry-run check (`_dryrun_check2`) at the repaired copy, not the report. The data is intact.

**Re-read** with the repaired tool (`mem_20261107b_code/tools/lp_detrend_check.py --report`, output `/workspace/experiments/lpd_reread_20261108/report.md`; a read of kept files, not a run):

| arm | seed | histories scored | passed | pass rate | detrended | LP share of income |
|---|---|---|---|---|---|---|
| `gap_lpd_on` | 1 / 2 / 3 | 14,882 / 13,366 / 14,586 | 13 / 5 / 4 | 0.09 / 0.04 / 0.03 % | 503 / 575 / 1,267 | 1.6 / 3.2 / 2.0 % |
| `gap_lpd_base` | 1 / 2 / 3 | 14,449 / 13,529 / 14,884 | 23 / 10 / 20 | 0.16 / 0.07 / 0.13 % | 0 | 1.6 / 3.1 / 1.8 % |

- **P-LPD-1 (on/off pass rate at least 2 in every seed): NOT met.** The ratio is 0.55, 0.51 and 0.20: the detrend HALVED the pass rate live, the opposite of the prediction.
- **In both arms the gate passes almost nothing** (0.03 to 0.16 % of scored histories), and learning progress is 2 to 3 % of income. Episodic novelty is 81 to 91 % and imagination 7 to 17 %.
- **So the gate's inversion found in synthetic histories (section 3) is not what keeps learning progress silent live.** In 20-minute MAP01 runs almost no history shows a significant drop either way. Why (too few samples per bucket, the 5 % absolute floor, the z of 2.33) is untested.
- **Next (proposed only):** IMP-21 stays default off; the cause of the silence is the owner's next question.

### 7.10 Why the learning-progress gate is silent live: it cannot see fast learning (2026-11-08)

**Owner instruction (2026-11-08):** "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6. Do all of them, document, create tests and wait" (item 3: find why the gate is silent).

- **Where it stops (from 7.9's counters).** About 10 to 11 % of scored histories clear the absolute floor (a material drop), and only about 1 % of those pass the significance test. The test is the block.
- **Why (the live function, `tools/lp_gate_power.py --by-length`).** Synthetic visit histories with known learning curves were fed through `_lp_from_history`, by history length (4 to 30 visits; live, one entry per visit, scored from 4) and by learning speed:

| history length | worst stationary null | tau 2 | tau 4 | tau 8 | tau 15 | tau 30 |
|---|---|---|---|---|---|---|
| 4 | 1.3 % | 0.0 % | 1.7 % | 2.2 % | 2.4 % | 1.5 % |
| 8 | 2.3 % | 0.0 % | 0.1 % | 5.3 % | 4.9 % | 6.0 % |
| 12 | 2.5 % | 0.0 % | 0.0 % | 4.5 % | 2.9 % | 8.2 % |
| 30 | 2.5 % | 0.0 % | 0.0 % | 0.3 % | 0.0 % | 3.3 % |

(tau = visits per e-fold of an error falling to 10 % of its start; cv 0.05 to 0.2; 1,500 histories a cell; detrend off. With IMP-21's detrend, tau 2 pays 17 % at 6 visits only and about 0 % from 8 on.)

- **The gate pays FAST learning at 0 %, at every history length, with or without the detrend.** An error that reaches its floor within a few visits puts the whole drop inside the OLDER half. The test reads that drop as within-half noise, which inflates the standard error until no drop can pass. Slow learning pays a few percent, barely above the nulls. **So the gate is silent because the learning it is meant to reward is exactly the learning it cannot see.** This is the guard-becomes-latch class (CLAUDE.md 4.1): the escape path is real only for slow, steady improvement.
- **Encoded:** contract G of `tests/curiosity/_lp_gate_power_smoke.py` is a regression witness of this. A gate change that turns it red is the point of the change, and must update the witness with its numbers.
- **A candidate, evaluated offline only (not built):** estimate the noise from the RECENT half alone (the noise around what has been learned).
  - At a t critical value of 0.999 it pays tau 2 to 4 at 83 to 100 % from 12 to 20 visits, with stationary nulls at 0.3 to 4 %.
  - It also pays a random walk that drifts downward at 7 to 12 %, against the old gate's 1.5 to 2.7 %. To this test, a downward drift and real learning look the same.
  - That trade-off, and whether a drift down should count as progress, is a design decision for the owner. Nothing is changed.

### 7.11 PG-4: options for the learning-progress gate, for the owner (GOV-029; 2026-11-10, no code)

Section 7.10 found the gate pays fast learning at 0 %. Options, none built, each to be judged offline by `tools/lp_gate_power.py --by-length` first (nulls, fast and slow learning, downward random walks):

| Option | Pays fast learning | Cost |
|---|---|---|
| L1 Keep the gate (today) | no (0 %) | learning progress stays about 1 to 3 % of pay |
| L2 Noise from the RECENT half only (7.10's candidate) | yes (83 to 100 % from 12 visits) | downward drifts paid 7 to 12 % (old gate 1.5 to 2.7 %) |
| L3 L2 plus a drift test: require the recent half to be flat (no further trend) | expected yes, once learning has finished | pays only after the fall; delays pay by about half a history |
| L4 No significance gate: pay the drop scaled by a running noise estimate | yes | pays noise in proportion; the farm risk of CLAUDE.md 4.4 returns |

Recommendation: L3 measured offline against L1 and L2 before any A/B. Contract G of `_lp_gate_power_smoke` stays the witness until a change updates it with its numbers.

### 7.12 PG-4 step 1: L2 and L3 measured offline (owner, 2026-11-23: "do C"; nothing in `developmental_ai/`, nothing staged)

- **Built (offline only):** `tools/lp_gate_power.py` options `--variant L1|L2|L3` (L1 = the live `_lp_from_history`, unchanged, the default) and a random-walk null on every `--by-length` row.
  - **L2:** same sign test and 5 % absolute floor as L1; the noise (variance and lag-1 r) comes from the RECENT half's residuals about its own straight line, t test at z 5.0. The plain recent-half variance of 7.10's sketch did not reproduce its numbers: the tail of a fall still inside the recent half is read as autocorrelation, r clips at 0.9, and fast learning paid only 9 % at 12 visits.
  - **L3:** L2, and refuse while that line still falls (one-sided slope t > 3.09).
  - Below 8 visits (a line needs two residual degrees of freedom) both defer to L1.
- **Thresholds** were chosen so the worst stationary null at every length stays at or below L1's (sweep: L2 at z 4.0 leaks 5.1 %; L3 at z 3.09 leaks 4.9 to 6.0 %).

Pay rate by history length (1,500 histories a cell, seed 0; the null is the worst of 12 stationary AR(1) cells; "walk" is a random walk that pays only when it went down):

| visits | gate | worst null | walk | tau 2 (5 %) | tau 4 (10 %) | tau 4 (20 %, rho 0.5) | tau 8 | tau 15 | tau 30 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | L1 | 2.3 % | 2.0 % | 0 % | 0.1 % | 1.1 % | 5.6 % | 5.8 % | 5.0 % |
| 8 | L2 | 0.4 % | 0.2 % | 26 % | 10 % | 8 % | 1.3 % | 1.3 % | 0.5 % |
| 8 | L3 | 0.2 % | 0.1 % | 0.2 % | 0.2 % | 0.7 % | 0.3 % | 0.1 % | 0.1 % |
| 12 | L1 | 2.3 % | 2.9 % | 0 % | 0 % | 0.3 % | 5.0 % | 3.1 % | 9.1 % |
| 12 | L2 | 1.2 % | 1.1 % | 56 % | 50 % | 33 % | 13 % | 11 % | 1.7 % |
| 12 | L3 | 0.5 % | 0.4 % | 27 % | 3.6 % | 8.9 % | 4.7 % | 1.9 % | 0.8 % |
| 20 | L1 | 2.1 % | 1.6 % | 0 % | 0 % | 0 % | 1.6 % | 0.2 % | 7.1 % |
| 20 | L2 | 1.9 % | 2.8 % | 98 % | 83 % | 60 % | 44 % | 45 % | 18 % |
| 20 | L3 | 0.8 % | 1.0 % | 95 % | 34 % | 39 % | 15 % | 4.9 % | 6.2 % |
| 30 | L1 | 2.0 % | 1.7 % | 0 % | 0 % | 0 % | 0.2 % | 0 % | 3.8 % |
| 30 | L2 | 2.2 % | 3.3 % | 100 % | 99 % | 73 % | 65 % | 70 % | 45 % |
| 30 | L3 | 0.9 % | 1.5 % | 99 % | 90 % | 66 % | 32 % | 2.2 % | 8.4 % |

At 4 and 6 visits all three are L1 (nulls 1.3 % and 2.4 %).

- **L3 meets "pays fast learning, nulls at or below L1":**
  - tau-2 learning is paid 95 to 99 % at 20 to 30 visits, against L1's 0 %;
  - its nulls and walks are lower than L1's at every length.
- **Its costs:**
  - it pays only once a fall has finished, so slow learning (tau 15 to 30) pays less than under L1 or L2;
  - below about 20 visits it pays little.
- **The drift cost of 7.10 largely disappears with the line-residual noise estimate.** L2 pays the random walk 2.8 to 3.3 % at 20 to 30 visits, against L1's 1.6 to 1.7 % (7.10's sketch: 7 to 12 %). L3 pays it 1.0 to 1.5 %.
- **L2 pays the most learning** at every speed from 12 visits on, at about +1.5 points of walk.
- **Contracts:** `tests/curiosity/_lp_gate_power_smoke.py` H1 to H6 pass:
  - **H1** has a falsifier: L1 pays at most 5 % on the same histories.
  - **H2** fails for a looser L3 (z 3.09: null 4.9 %).
  - **G** stays the witness of the live gate.
- **Not done:** no live gate change, no config key, no A/B. The next step is to choose L2 or L3; it is then built behind a default-off `curiosity` switch with its own A/B.

### 7.13 Audit of 2026-11-26: the plasticity wave `gap_20261107_pk` (owner 2026-11-26: "yes, write all five into the docs")

24 tours. Audited read-only on 2026-11-26 and reproduced from the raw data.

- **P-PK-2:** not met.
- **P-PK-3 and P-PK-4:** met.
- **P-PK-1:** met in the forward tour order only.
- **The remedy doses were weak.**
- **Confound:** every remedy arm starts from one fixed anchor (`ANCHOR_SEED`).
- **The memory arm's win is likely a bypass of the window rule, not plasticity.** The lifelong store samples windows with no episode-end filter (GOV-025).
- **The dynamics-retention measure is unusable.**

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-033](../assurance/ass-033-audit-of-recent-work-2026-11-09.md): Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals
- [ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md): Cold audit of the default path, and the reference test
- [ASS-038](../assurance/ass-038-reward-repair-quick-ab-protocol.md): Reward repair: quick A/B protocol
- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ASS-047](../assurance/ass-047-what-can-change-the-policy.md): What can change SkyBot's policy or rewards: the list before the permanent brain is born
- [GOV-027](gov-027-continuous-run-plan.md): One long continuous run with evaluation-only checkpoints: plan and record
- [GOV-029](gov-029-implementation-plan-from-ass-033.md): Implementation plan from the ASS-033 audit
- [GOV-033](gov-033-training-memory-plan.md): Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
