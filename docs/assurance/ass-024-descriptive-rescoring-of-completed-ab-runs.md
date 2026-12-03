# Descriptive re-scoring of the completed A/Bs, and why their checkpoint records are empty

> **Document control:** [ASS-024](../README.md#assurance) · Assurance / result record · **State:** Record; development evidence, descriptive only; no claim · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-10-30. **Trigger:** the owner's question after the campaign's records were read ("did we just lose 100 hours of work?"). **Method:** read-only on `main`'s stage directories; small result files copied to the development machine; the tool [`tools/descriptive_counts.py`](../../tools/descriptive_counts.py) (suite `tests/campaign/_descriptive_counts_smoke.py`). **Related:** [ASS-013](ass-013-unattended-test-campaign.md) section 10, [ASS-015](ass-015-ab00-interim-analysis.md), [ASS-016](ass-016-ab00-final-and-fresh-control.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md).

## 1. Summary

1. **The runs were not lost.** Every finished run still holds its target-phase run log and learning telemetry in `results/`. What was empty is the campaign's *scorer*: the ASS-007 checkpoint scorer found nothing to score in any of the 14 T1 and 3 finished T2 records. The counts it could not see (kills, items, deaths, exits) are in the logs, and are recovered here.
2. **This was known, and not acted on.** [ASS-015](ass-015-ab00-interim-analysis.md) section 4 (2026-10-22) found the checkpoint metric empty ("any A/B scored on checkpoints would return 'no difference' whatever the change"); [ASS-016](ass-016-ab00-final-and-fresh-control.md) section 1 item 4 repeated it on 2026-10-23; the plan of [GOV-014](../governance/gov-014-corrective-plan-after-ab00.md) declined the rate-based metric and stated that A/B results would be "mechanism measures plus descriptive counts". **Nothing was ever built or scheduled to produce those measures.** The campaign's only analysis was the checkpoint scorer; its stages read `done` while their records were empty; and the records were first opened on 2026-10-30, a week and about 100 host-hours later. The assistant that tended the queue reported stage completions without opening the analysis records; that is a failure of the same kind as the others in this repository (a status that looks healthy and measures nothing), and it is corrected in section 6.
3. **The recovered counts show no effect of any of the 17 changes beyond what chance produces.** Of 108 paired comparisons, 16 reach |z| >= 2 against the A/A noise as scored, but the shared T1 baseline is an unlucky draw (section 4.2); with its offset removed 4 do, against about 5 expected by chance. At five seeds per arm only large effects are visible at all (section 4.1).
4. **What changed:** an empty analysis is now flagged in the campaign log and in `CAMPAIGN_STATUS.md`; the descriptive report is a scheduled stage (`an_descriptive`, `an_descriptive_final`); the tool and its test exist. What did **not** change is the instrument and the protocol: those are the owner's decisions (section 7).

## 2. What each run holds, and how the counts were recovered

`results/target/` of every run keeps `minecraft_skybot_run.log*.gz` (the agent log) and `learning.jsonl.gz`. The agent log carries one status line per stream every ~30 s: `doom stream N: {'map': ..., 'kills_total': ..., 'items_total': ..., 'secrets': ..., 'deaths': ..., 'exits': ..., ...}`. The campaign's prune removes only `devai/` (code copy, checkpoints, replay) and `snap_source_end/logs`; it compresses, and keeps, the logs. The tool sums, per stream, the positive increments of each cumulative counter (a decrease is a restart), over the lines inside the target phase's window (a rotated log can also hold the previous phase's lines), in the order oldest log first.

**Validation before use.** The tool reproduces the figures of [ASS-016](ass-016-ab00-final-and-fresh-control.md) section 3 on its two pools: AB-00 source-trained target phases (20 runs) kills 284.1, items 95.5, deaths 528.3 (reported 284, 95.5, 528); fresh control (10 runs) kills 339.4, items 94.0, deaths 526.8 (reported 339, 94.0, 527). The first draft, without the phase window, gave 617 kills for AB-00; that is the error the window rule and its falsifier test pin.

## 3. Method of the comparison

Paired by seed. T1: `changed` against the shared `ab_baseline` runs (five seeds, run once, earlier). T2: `connected` against `cut` inside the same stage (the cleaner design: same code, same time). The yardstick is the noise of **identical arms**: the 10 pairs of AB-00 (`baseline_a` against `baseline_b`, same seed). The z reported is the mean paired difference divided by the standard error of a 5-seed mean of A/A differences. **No direction is declared favourable** (more kills is activity, not skill; the program's success measure remains the adaptability checkpoints). The evidence class is development evidence ([ASS-007](ass-007-adaptability-evaluation-protocol.md) 14.1); this record is not the five-seed rule and supports no claim.

## 4. Results

### 4.1 The noise, and what five seeds can see

| measure | level in AB-00 | SD of a paired A/A difference | relative | SE of a 5-seed mean difference |
|---|---|---|---|---|
| kills | 301.5 | 108.6 | 36 % | 48.6 (16 %) |
| items | 96 | 17.3 | 18 % | 7.74 (8 %) |
| deaths | 515.9 | 61.77 | 12 % | 27.6 (5 %) |
| action_entropy_bits | 3.889 | 0.03582 | 1 % | 0.016 (0 %) |
| still_frac | 0.2134 | 0.02572 | 12 % | 0.0115 (5 %) |
| unique_cells_total | 2039 | 314.5 | 15 % | 141 (7 %) |

A single comparison of two five-seed means can therefore show an effect only if it is larger than about 2 SE: roughly **30 % of the level in kills, 15 % in items, 10 % in deaths**. Smaller changes are invisible at this design, whatever they do.

### 4.2 The shared T1 baseline is an unlucky draw

The 14 T1 stages are each compared with the same five baseline runs. Those five runs differ from the 69 T1 `changed` runs, which ran under the same frozen code:

| measure | shared baseline (5 runs) | pooled T1 runs (69) | z of the baseline against the pool |
|---|---|---|---|
| kills | 267.6 | 293.9 | -0.8 |
| items | 87.8 | 94.48 | -1.2 |
| deaths | 507.2 | 548.8 | -1.9 |
| action_entropy_bits | 3.863 | 3.893 | -2.5 |
| still_frac | 0.2028 | 0.2165 | -2.0 |
| unique_cells_total | 2076 | 2041 | +0.3 |

Action entropy (z -2.5), standing still (z -2.0) and deaths (z -1.9) of the baseline are low against the pool, so **every T1 inherits that offset**: that is why action entropy is higher than baseline in 13 of 14 T1 rows, the standing-still fraction in 14 of 14 and deaths in 13 of 14, which looks like fourteen effects and is one baseline. The table below therefore also gives each T1 difference with the median T1 difference removed ("adj", a robustness view, not a test). The median offsets are: kills +27, items +7.7, deaths +37. The AB-00 pool cannot be used as the level reference for the campaign runs: its code copy differs from the campaign's frozen code (235 differing lines in `configs/universal.yaml`, planning, uncertainty, consolidation, the scorer and others), so it is used **only for noise**, on the assumption that the noise of identical arms is similar across the two code versions.

### 4.3 The comparisons

Mean paired difference (changed minus baseline, or connected minus cut), as a share of the A/A level, and z against the A/A noise of a 5-seed mean; T1 rows also with the median T1 difference removed.

| comparison | kills | items | deaths |
|---|---|---|---|
| t1_wp11_risk | +84 (+28 %) z +1.7 / adj +1.2 | +10 (+10 %) z +1.3 / adj +0.3 | +31 (+6 %) z +1.1 / adj -0.2 |
| t1_wp12_peers | +45 (+15 %) z +0.8 / adj +0.3 | +8 (+9 %) z +1.0 / adj +0.1 | +62 (+12 %) z +2.0 / adj +0.8 |
| t1_wp13_meta | -16 (-5 %) z -0.3 / adj -0.9 | +9 (+9 %) z +1.1 / adj +0.1 | +35 (+7 %) z +1.3 / adj -0.1 |
| t1_wp18_memory | +84 (+28 %) z +1.7 / adj +1.2 | +21 (+22 %) z +2.7 / adj +1.7 | +63 (+12 %) z +2.3 / adj +0.9 |
| t1_wp19_representation | +33 (+11 %) z +0.7 / adj +0.1 | +14 (+15 %) z +1.9 / adj +0.9 | +36 (+7 %) z +1.3 / adj -0.0 |
| t1_wp2_consolidation | +3 (+1 %) z +0.1 / adj -0.5 | +0 (+0 %) z +0.1 / adj -0.9 | +53 (+10 %) z +1.9 / adj +0.6 |
| t1_wp3_curriculum | +32 (+11 %) z +0.7 / adj +0.1 | -1 (-1 %) z -0.1 / adj -1.1 | +1 (+0 %) z +0.0 / adj -1.3 |
| t1_wp4_planning | +17 (+6 %) z +0.4 / adj -0.2 | +6 (+6 %) z +0.7 / adj -0.3 | +80 (+15 %) z +2.9 / adj +1.5 |
| t1_wp5_info_gain | +0 (+0 %) z +0.0 / adj -0.6 | +11 (+11 %) z +1.4 / adj +0.4 | +116 (+23 %) z +4.2 / adj +2.9 |
| t1_wp5_threshold | -9 (-3 %) z -0.2 / adj -0.7 | +3 (+3 %) z +0.4 / adj -0.6 | +19 (+4 %) z +0.7 / adj -0.7 |
| t1_wp6_diversity | +40 (+13 %) z +0.8 / adj +0.3 | -2 (-2 %) z -0.3 / adj -1.2 | -17 (-3 %) z -0.6 / adj -2.0 |
| t1_wp7_attention | +22 (+7 %) z +0.5 / adj -0.1 | -4 (-4 %) z -0.5 / adj -1.5 | +25 (+5 %) z +0.9 / adj -0.4 |
| t1_wp8_competence | +59 (+19 %) z +1.2 / adj +0.6 | +13 (+14 %) z +1.7 / adj +0.7 | +51 (+10 %) z +1.8 / adj +0.5 |
| t1_wp9_adaptive_optim | -6 (-2 %) z -0.1 / adj -0.7 | +7 (+7 %) z +0.9 / adj -0.1 | +37 (+7 %) z +1.4 / adj +0.0 |
| t2_rw1_modulation | +21 (+7 %) z +0.4 | -1 (-1 %) z -0.2 | -8 (-2 %) z -0.3 |
| t2_rw2_attention | +111 (+37 %) z +2.3 | +2 (+2 %) z +0.3 | +1 (+0 %) z +0.0 |
| t2_rw3_consolidation | +62 (+21 %) z +1.3 | +12 (+13 %) z +1.6 | +22 (+4 %) z +0.8 |
| t2_rw4_semantic | +34 (+11 %) z +0.6 | -4 (-4 %) z -0.5 | +60 (+12 %) z +1.9 |

### 4.4 Reading

- Of 108 z values, 16 reach |z| >= 2 as scored and 4 after the shared-baseline offset is removed; about 5 would be expected from chance alone. Exits are zero in every run of every stage, as the checkpoint scorer found.
- The rows that stand out after adjustment are `t1_wp5_info_gain` deaths (adj z +2.9, three seeds up and none down), `t2_rw2_attention` kills (z +2.3, three seeds up, none down, a within-stage pair and so free of the baseline problem), `t1_wp6_diversity` deaths (adj z -2.0) and `t1_wp9_adaptive_optim` action entropy (adj z -2.1). With 108 comparisons four such rows are what chance produces. They are leads to look at, not findings.
- **Multiple comparisons:** 17 stages x 6 measures; any single |z| of 2 to 3 here means little. A claim would need a pre-registered measure and the five-seed rule, which these runs were not designed for.

## 5. What this does and does not rescue

It rescues the *data*: about 100 host-hours of runs have usable counts and mechanism telemetry, and the tool re-scores any future stage the same way. It does **not** rescue a conclusion: at five seeds and with the measured noise, the 17 changes are indistinguishable from no change on kills, items and deaths unless they are larger than 10 to 30 %. The honest summary of the A/B program to date is "no visible effect at this resolution, and a design (shared baseline, empty checkpoints) that could not have shown a small one".

## 6. Corrections made

1. `tools/campaign.py`: an analysis record with no scored seed is logged `EMPTY: no seed scored, so no claim is possible from this record` and listed under **EMPTY ANALYSES** in `CAMPAIGN_STATUS.md`. The stage stays `done` (the runs are intact); it is no longer silent.
2. Stages `an_descriptive` (now) and `an_descriptive_final` (after the last T2 analysis) write `analysis/descriptive/report.md` and `report.json` on `main`. Reports only; nothing requires them.
3. The tool `tools/descriptive_counts.py` and its suite (19 checks, with falsifiers for the phase window, restarts and the pairing). Staged 2026-10-30 19:52 UTC (snapshot `90f8f0f6ff75`).
4. Records corrected: [ASS-013](ass-013-unattended-test-campaign.md) section 10 ("no scorable result" is true of the *scorer*, not of the runs), CLAUDE.md, [GOV-008](../governance/gov-008-human-like-learning-motivation.md).

## 7. Open decisions (the owner's)

1. **The instrument.** Options already named in ASS-015 section 8: an intermediate checkpoint between "held at entry" and "never reached" (learned or measured from the player's own view); rate and survival measures on held-out maps (the count measures here, with the noise floors of section 4.1); a longer budget or a cheaper checkpoint map. Adopting any of them as the A/B instrument is a protocol amendment to ASS-007 and needs a pre-registered measure.
2. **The design.** T1 should run its baseline inside the stage (as T2 and the WP-20 A/B do) instead of against one shared set of five runs.
3. **The remaining queue.** `t2_rw5_executive` and `t2_rw7_motivation` (10 host-hours each) are queued; `t2_rw6_strategy` is blocked by a recorded defect (ASS-014 F-24). The runs now yield usable counts, so continuing is no longer pure waste, but at this power they can only show large effects. Whether they are worth 20 host-hours against the alternatives (replicates of the WP-21 arms, a redesigned T1) is for the owner to decide; nothing was paused.

## 8. Related records

[ASS-013](ass-013-unattended-test-campaign.md), [ASS-015](ass-015-ab00-interim-analysis.md), [ASS-016](ass-016-ab00-final-and-fresh-control.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md), [GOV-014](../governance/gov-014-corrective-plan-after-ab00.md), [GOV-008](../governance/gov-008-human-like-learning-motivation.md), [FND-001](../foundation/fnd-001-ab-protocol.md).

## 9. Corrective code review, 2026-10-30

The owner's request to review the findings and associated code uncovered EV-R1: `Campaign.analyze` treated a missing/malformed result JSON as a successful analysis when the comparison command exited zero. Two of four initial local reproduction tests failed. The campaign now validates that the structured record exists, contains `seeds` and `per_seed` lists and agrees on their seed identifiers; an invalid record is a failed analysis with a nonzero return code and a recorded `record_error`. The earlier EMPTY correction is retained: a valid empty record remains `done` plus `empty=true`, preserving completed runs while exposing that they yielded no scored checkpoint. A zero-valued paired difference is valid data, not an empty result.

Five local regression tests now pass (0.06 s wall); the existing campaign and descriptive-count suites also pass. The new suite `tests/campaign/_campaign_report_smoke.py` is registered in the contract tier. The local run register is [ASS-013](ass-013-unattended-test-campaign.md) section 9; associated world-model fixes and remaining limitations are [GOV-019](../governance/gov-019-world-model-objective-and-structure-plan.md) section 11i. No report was rescored and no host queue or historical result was changed. The empty-checkpoint instrument and shared-baseline design remain unresolved protocol issues; this change does not make the completed runs support a behavioral claim.

## 10. Later runs, and the unscored seed, 2026-10-31

**`t2_rw5_executive`** (finished 2026-10-31 16:59 UTC; record EMPTY as expected, and flagged). Connected minus cut, mean of five paired seeds, z against the A/A noise: kills +14.2 (+5 %, z +0.3), items +9.2 (+10 %, z +1.2), deaths -16 (-3 %, z -0.6), action entropy -0.009 bits (z -0.6), unique cells +212 (+10 %, z +1.5), exits 0. **Nothing beyond chance.** No traceback and no crash file in any of its ten runs (the gzipped run logs were searched). This was computed locally from a copy of its kept logs with `tools/descriptive_counts.py`; `an_descriptive_final` repeats it on `main` after `rw7`.

**`t1_wp12_peers` `changed_s5`** is why `an_t1_wp12_peers` read `failed`: its logs and target phase record are zero bytes, from a power cut 2 s after the compressor removed the originals (ASS-026 RX-21). That seed's data is lost; the comparison stands on four seeds, and the loss has no bearing on the other 16 changes.

The decisions in section 7 are still open. `rw5` was run and `rw7` is running because neither was paused.

## 11. Why the evaluation is gated on exits, and what could replace it, 2026-10-31

**How it got here.** ASS-007 scores checkpoints and removes any already held at target entry, which suits a change of game. The proxy stays in Doom, so `first_kill` and `first_pickup` are always held at entry and only `first_exit` is left. The metric change proposed in ASS-015 was declined by the owner on 2026-10-22 (GOV-014). ASS-023 Amendment 7 and ASS-025 then required `first_exit` so that no more hours went to empty records. **The gate protected against the right failure with the wrong criterion.**

**Lowering the exit bar cannot work.** The real adapter counts a real level exit in both clock modes (engine test, `exit_test.py`), so the zero is real: 0 exits in all 174 kept source phases and all 159 target phases, about 1,350 stream-hours, including easy maps. An easier target map does not help. Agents walk about 480 blocks per segment and end about 16 from where they started.

**Reachable criteria, from the 20 A/A runs only**, so no arm's result chose them (20-minute target, 10 pairs, counted from target entry across streams):

| Measure | Reached | A/A SD | Smallest effect detectable, 5 / 10 seeds | Effect for a 50 % chance that all 10 seeds are positive |
|---|---|---|---|---|
| Items ladder 5, 10, 25, 50 (attainment-curve area, the ASS-007 form) | 100 % | 6 % | 7 % / 5 % | about 9 % |
| Items and kills ladders together | 100 % | 9 % | 11 % / 8 % | about 13 % |
| Kills ladder 10, 25, 50, 100 | 100 % | 14 % | 18 % / 13 % | about 21 % |
| Deaths (count) | - | 11 % | 14 % / 10 % | about 16 % |
| Items (count) | - | 16 % | 20 % / 14 % | about 24 % |
| Kills (count) | - | 36 % | 46 % / 32 % | about 54 % |

**Limits.** The ladders were chosen from the same runs that give their noise, so the figures are optimistic and a fresh A/A is still required. Thresholds need scaling for the program's 40-minute target. Collecting items partly rewards wandering, so it is not skill by itself, which is why deaths should sit beside it. The all-seeds column ignores the extra A/A-floor condition, so the real bar is higher. **A quieter instrument does not create an effect:** if the policy barely learns (ASS-003, Result of 2026-10-31), the online waves can still return nothing.

**Not adopted.** This is a proposal. Adopting it is an ASS-007 amendment and the owner's decision.

## 12. Proposed replacement instrument, 2026-11-01

The options of sections 7 and 11 are taken up in [ASS-027](ass-027-learning-ladder-protocol.md) section 8, as a proposal: ladders with survival, cells and deaths, a fresh A/A, graded target maps, `first_exit` as a ceiling only. **Not adopted**; ASS-007 and the owner decide. The in-stage baseline of section 7 item 2 is a rule of ASS-027. Queue state: [ASS-028](ass-028-learning-review-findings-and-queue-record.md).

## 13. `t2_rw7_motivation`, the last relational run, 2026-11-01

Finished before `an_descriptive_final` ended at 11:14 UTC; ten runs, no crash in either arm, record EMPTY as expected (seeds scored: none). Connected minus cut, mean of five paired seeds, z against the A/A noise: kills -10.8 (-4 %, z -0.2), items +7.8 (+8 %, z +1.0), deaths -10.6 (-2 %, z -0.4), action entropy -0.0099 bits (z -0.6), unique cells -66 (-3 %, z -0.5), exits 0. **Nothing beyond chance.** Read this as one more row in the table of section 4, under that section's power limits: it does not show the relationship has no effect.

## 14. What the pooled counts actually read, 2026-11-02

Found while reading `lrn_20261101_diag` ([RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) PF-15, PF-17). Nothing above is changed.

- **Target kills are mostly one map.** Streams 3 and 7 play MAP32, and it holds 86 to 98 % of target kills in the 24 older runs checked across 12 stages, including A/A, T1 and sensitivity runs. A uniform random policy alone spans 228 to 401 kills there. So the "kills" column is effectively two streams on one map, which helps explain why section 4 could only detect kill effects above about 30 %. Half of target deaths come from MAP31, where a life lasts about 9 s and nothing can be collected, and items come from MAP29 and MAP30.
- **The mechanism columns are whole-run.** `mechanism` reads all of `results/target/learning.jsonl.gz`, which also holds the source segments (17 rows, two run ids, on both a baseline and a T1 run checked). Entropy, standing still and cells are therefore not target-only.
- **What stands.** Counts are windowed by the phase start and are unaffected, and "nothing beyond chance" stands. It now reads as "nothing beyond chance on a noisy, single-map measure", so it is weak evidence that the 17 changes had no effect. A per-map re-reading of the kept runs is proposed as IMP-06, not done, and is a question for section 12's instrument.

## 15. Kills are not the agent's, and the kept A/Bs per map, 2026-11-02

Nothing above is changed. Both results go to the same point: this record's "nothing beyond chance" was read mostly on a count that does not measure the agent.

**Kills.** A uniform policy with firing removed scores kills on every map tested, and more on MAP32 than with firing ([RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) PF-18; [local tables](../../experiments/pol_20261102/RESULTS.md); `pol_20261102_kills` repeats it on `main`). Every kill column in this record therefore reads activity in the map at best, including activity the agent did not cause. Runs before `pol_20261102_code` did not log hits or damage, so they cannot be re-read on those.

**The kept A/Bs, per map and within the budget** (`tools/policy_bench.py rescore`, 20 comparisons, 10 A/A pairs; [report](../../experiments/pol_20261102/rescore.md)):

| Measure | A/A level | SD of a paired difference | Relative | Comparisons at |z| >= 2 |
|---|---|---|---|---|
| Pooled kills | 269 | 92 | 34 % | 1 of 20 |
| MAP32 kills | 252 | 88 | 35 % | 1 of 20 |
| Pooled items | 84 | 13 | 16 % | 1 of 20 |
| Items outside MAP32 | 78 | 14 | 17 % | **0 of 20** |
| Deaths outside MAP32 | 295 | 44 | 15 % | 2 of 20 |
| MAP32 deaths | 164 | 14 | 8 % | 7 of 20 |
| MAP32 items | 5 | 4 | 84 % | 5 of 20 |
| MAP31 deaths | 227 | 43 | 19 % | 3 of 20 |

**Reading.** No change raised items on the maps that have items, a measure with half the relative noise of kills, and only the player can collect items. So the null now rests on a better measure, though items partly count lives on MAP29. The largest cluster, MAP32 deaths and items, is all positive and all but one is a T1; it matches the shared-baseline offset of section 4.2 and is read as that. Of the 18 measures over 20 comparisons, 360 readings, about 18 would reach |z| >= 2 by chance, and they overlap. With their own baseline, only `t2_rw3_consolidation` (MAP32 items +4.0) and `t2_rw4_semantic` (MAP31 deaths +39.8) reach it, each just above 2. More deaths on MAP31, a nine-second map, is not a gain. `tools/descriptive_counts.py` now limits its mechanism columns to the phase; reports made earlier keep whole-run values.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-026](ass-026-rssm-experiment-implementation-findings.md): RSSM experiment implementation: findings and outstanding host evidence
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md): Learning evidence is read bottom-up, and behaviour hours follow lower evidence
- [GOV-021](../governance/gov-021-learning-loop-repair-plan.md): Implementation plan: repairing SkyBot's learning loop (WP-30 to WP-61)
- [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md): Learning forever: the six gaps, plan and record
- [RES-012](../research/res-012-combined-learning-hypotheses-catalogue.md): Combined catalogue of what to test, explore and fix in SkyBot's learning
<!-- backlinks:end -->
