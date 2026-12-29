# SkyBot audit of sight, lesson stability and the curiosity tests

> **Document control:** [ASS-048](../README.md#assurance-and-evidence) · Assurance / audit · **State:** Scoring and replay checks passed 2026-12-28, learning studies pending · **Custodian:** Repository maintainer · Revision history: Git.

**Current status.** Sections 1–4 preserve the original audit. Sections 5–7 cover the repairs and replacement queue. Jobs 1391 and 1401 supersede 1363 and 1373.

**Original decision.** Review the easy-world score before relying on it to release rich play. The scorer can accept an inactive control and reject an exact pass. Keep the reach investigation separate from the long-study collapse trials. The watched brain that missed the ball showed no collapse at any point in its recorded training.

## 1. Evidence and limits

Reviewed revision `3e4c420` against [ASS-047 §5.3](ass-047-what-can-change-the-policy.md), [GOV-038 §§3.10.5–3.11](../governance/gov-038-learning-efficiency-plan.md) and [GOV-039 §8.22](../governance/gov-039-looking-back-plan.md). Paths to evidence below are relative to the homelab reference run's `runs/`. No specific exception trace was supplied. This audit covers the latest WM2 and play results, the evaluation path and the queued follow-up. It changes no training settings, jobs or results.

At 17:56 UTC on December 28, `q_20261228_play_ids.txt` and Slurm agreed on dry run 1353, easy lives 1354–1362, gate 1363, rich lives 1364–1372 and score 1373. These were pending. Job 1364 requires success of 1363. The older held jobs are a separate series. The SHA-256 of `play_life.py` in `play_20261228_code` matched the checkout. The findings below describe risks to upcoming decisions. No counted result from that series was available to overturn.

## 2. What happened in the retained runs

### High impact — reaching can fail without a gradient collapse

I read the 21 snapshot JSON files per life, checked both reach exams and both play summaries, and ran `lesson_watch.collapsed` on each full `lessons.npz` push array. Each had 20,352 entries, no NaNs and no detected collapse. Snapshot sight below is measured at lesson 20,000. The exam comes from the finished life.

| Evidence directory | Peak sight | Sight at 20,000 | Finished result |
|---|---:|---:|---|
| `watched_reach/plain_s6` | 0.0000 | 0.0000 | 0.1608 m mean final distance, 18/120 within 0.10 m |
| `watched_reach/plain_s9` | 0.7538 | 0.7391 | 0.0780 m, 90/120 within 0.10 m |
| `watched_play/progress_s11` | 0.0177 | 0.0068 | 94.79% lawful goals, 0.8607 lawful prediction score |
| `watched_play/random_s11` | 0.0087 | 0.0040 | 34.33% lawful goals, 0.8760 lawful prediction score |

The reach contrast is consistent with a failure to acquire visual information. No sampled checkpoint shows seed 6 first seeing the ball and then losing it. GOV-038 §3.10.6 attributes over half its residual drawing error to the ball. Whether learning stalls or simply takes longer remains open. Read the continued studies against the sight-acquiring control under §3.10.7 before changing the optimizer. Preserve the original versus reset optimizer distinction.

In play, progress gained 60.46 percentage points of lawful goals while scoring 0.0153 lower on prediction. The documented dark-lamp intervention explains why low visual sensitivity can coexist with good prediction from arm position. Keep lamp sight descriptive under the December 28 amendment. These are excluded exploratory lives from one seed without a level control. They cannot establish steering or learning benefit.

### High impact — long studies have a separate, reproducible instability

I recovered the recorded rises in the CPU trials using `lesson_watch.collapsed` with its default 20 consecutive pushes above five times the preceding 300-lesson median. The untreated study rose at 15,734 and epsilon 1e-6 at 16,787. Cap 3 and learning rate 1e-4 showed no rise through the 17,000-entry records. This confirms the fourth-start table in GOV-039 §8.22. The mechanism initiating the rise remains unresolved. The five full cap trials still need lamp sight of at least 0.8 in all five and link of at least 0.5 in seeds 6 and 7.

**Medium severity — replay files are easy to misread.** `tools/devworld/lesson_watch.py:51–61,79–81,156` pads skipped lessons with NaNs. Its summary filters them, while the detector interprets 20 nonfinite values as collapse. All four raw replay arrays therefore report collapse at zero. Simply trimming the prefix misses the untreated rise only 234 lessons after restart. Job 1352's early NaN lines alone do not demonstrate failed training.

Reproduce for each `lesson_watch/rem_C15500_*_s5/lessons.npz` using the corresponding parent. Both arrays below are the `push` field.

```python
parent = np.load("lesson_watch/snapcpu_s5/lessons.npz")["push"]
replay = np.load(trial_path)["push"]
assert np.isnan(replay[:15500]).all()
at = lesson_watch.collapsed(np.concatenate((parent[:15500], replay[15500:])))
```

Record parent and resume index in each archive. Test the four expected outcomes above and retain the nonfinite guard for real lessons. Never strip arbitrary NaNs from a lived run.

## 3. Scoring defects and missing safeguards

### High — a control that never used pay can open the gate

`tools/devworld/play_life.py:74–83,103–108` requires positive paid choices only for progress. It prints the level count. `tools/devworld/gates.py:57–61` accepts valid and steers alone. With zero paid level choices in all three seeds the scorer still returned both true. ASS-047 explicitly identifies this as a second random arm. The document asks for disclosure but leaves the minimum usable count unspecified.

Before release, inspect paid counts for every level life. Record an explicit rule for an inactive control before reading counted outcomes. Recommended regression test — a zero-paid level arm makes the comparison inconclusive, with the affected seed identified. Do not invent a higher minimum after seeing results.

### High — rich play can appear successful on an exam that is too easy

GOV-038 §3.11 says neither answer counts when random already predicts 0.9. The score branch at `play_life.py:96–111` ignores `--toys`. With random at 0.95 on every seed it returned valid, steers and pays_off all true. Those comparisons are mathematically correct, but the output gives no indication that the registered conclusion is unavailable. The easy-world gate does not assess this rich-world criterion.

Keep raw comparisons and add an explicit rich-world disposition for the ceiling. Test all seeds at 0.90, above it and below it. Register how to handle mixed seeds before reading them. A successful score process indicates that the file was produced, not that the experiment passed.

### High — a mislabeled life can count as an independent replicate

The score loader keys records by directory. It checks settings equality but ignores embedded seed and world. In the rich fixture, changing only `level_s13/play.json` to seed 11 and world lamps still returned valid. The reader at lines 112–114 also lacks an arm field. No evidence of an actual swap was found.

Validate seed, world and arm against the generated game config and expected directory. Require the registered seeds or explicitly recorded replacements. Reject a copied record, a wrong-world record and an arm swap in separate tests. Preserve the existing checks for mixed settings and incomplete lessons.

### Medium — an exact 0.10 lead fails

At `play_life.py:35,54,79–81` the reader rounds before judging and the gate compares a binary floating-point mean against 0.10. With 30/100 lawful goals against 20/100 in each seed, the score printed 0.1 but returned steers false. The subtraction yields 0.09999999999999998. This can block rich play despite meeting the inclusive bar.

Keep integer zone counts and compare the mean of per-seed fractions exactly. Preserve unrounded prediction metrics for strict wins. Test exact equality, either side of the threshold, unequal denominators and ties. Round only for display.

### Low — the hand report includes 100 early decisions

`tools/devworld/reach_body.py:122–136` increments the episode before writing. `play_life.py:49` selects episodes ending at or after decision 4,000. Episode 40 in each stream therefore contributes its full 50 earlier decisions. Recounting `returns.jsonl` from episode 41 changes the denominator from 6,300 to 6,200 complete logged moments. Progress changes from 0.8076 to 0.8058 and random from 0.3770 to 0.3779. The final partial episodes are absent. Hand occupancy does not decide steering.

Use episode start offsets for complete episodes or record per-decision positions for an exact window. Test both streams at episodes 40 and 41 and disclose any omitted tail.

## 4. Verification and next review

The existing `PYTHONPATH=.:tools:tools/devworld venv/bin/python tests/devworld/_play_life_smoke.py` passed A–E. Its positive fixture omits seed and world and gives every arm paid choices. It exercises collapse, missing logs, mixed settings and requeues, leaving the cases above uncovered.

For repeatable probes use seeds 11, 12 and 13, 10,240 decisions each, 100 goals, 10 paid choices for progress and level and zero for random unless overridden. Values below are in progress, random, level order. Repeat each triple for every seed.

| Probe | Lawful goals | Lawful prediction | Observed |
|---|---|---|---|
| `judge`, level paid zero | .80, .20, .30 | .99, .50, .40 | valid and steers |
| `judge`, boundary | .30, .10, .20 | .99, .50, .40 | valid, lead .10, steers false |
| `score --toys rich`, then repeat with the mislabeled record | .80, .20, .30 | .99, .95, .40 | all three flags true both times |

For the score probe use the smoke test directory layout, 2,000 unit pushes per file, matching lesson counts, identical settings (limit 100, record true, cap null, tree audit), hand equal to goal share and noisy goals zero. These are synthetic checks only.

**Review order.** Check identity, control participation and exact arithmetic before accepting gate 1363. Apply the ceiling separately when reading 1373. Re-score preserved lives if the reader changes, retaining the original outputs for comparison. Read the continued sight studies and cap trials against their separate registered criteria before proposing a training change.

## 5. Implementation and test plan registered before the replacement lives (2026-12-28)

1. Reproduce §3 in the score CLI and the downstream gate. Require exactly seeds 11–13 and all three arms, verified against their generated configs. Require at least one paid goal in each progress and level life and zero in random. A failed control leaves the comparison inconclusive. Keep the observed counts. Repeat a void triplet together, preserving the first attempt.
2. Compare integer fractions per seed, average with equal weights, and retain prediction precision. For rich play flag each random score at or above 0.90. Even one such seed makes the required three informative wins unavailable. Report raw comparisons alongside the inconclusive disposition. This conservative mixed-seed interpretation is fixed before data. Use complete episodes starting after 4,000 decisions for hand occupancy.
3. Restore actual parent pushes at replay boundaries and record provenance. Exercise the 234-lesson onset, real nonfinite pushes, and insufficient context. Keep real lives separate from resumed studies.
4. Run the changed contracts locally and on the lab, compare with the immutable parent, then put positive control and a short end-to-end dry run before the registered nine easy lives. Only an eligible steering result releases the nine rich lives. Preserve all old outputs.
5. Sight acquisition and long-study instability have separate ongoing interventions in GOV-038 §3.10.7 and GOV-039 §8.22. Keep jobs 1340–1348 and their criteria. No training default changes on replay evidence alone.

### Preflight findings

Preflight finding, before staging — a fixture edit also inserted an indented config writer into the archived-life helper. The independent read caught the syntax error and missing coverage of legacy restart files.

Independent review also found that a nonfinite descriptive sight value or truncated archived requeue could prevent writing a valid comparison. Preserve those diagnostics without letting them decide the experiment.

Stage lint stopped on the replay summary opening its own just-written compressed NPZ. This file is produced and read in the same process before pruning. Use the documented plain-log annotation at that read only.

Slurm 1374 failed in six seconds before suites started. The main preflight filesystem rejected permission preservation by cp -a. Use a fresh local copy with ordinary recursive copying, keeping the original job output.

Retained-data check 1376 reproduced both hand shares then stopped. The historical short level run paid for 0 of 50 goals. Inspect the paid history and exercise the replay check separately. An inactive control must never release counted runs on its own.

Job 1378 exhausted its 2,500 MB allocation when the pay suite sized its worker pool from host CPU count. Limit Python to the allocated two CPUs and request 4,000 MB. No change to cases, seeds or thresholds.

## 6. Implementation and verification (2026-12-28)

The scoring and replay changes are in `c46eff4` and the lint clarification in `f198352`. The lab tree `playfix_20261228_code` starts from `play_20261228_code`. Its eight-file delta passed stage lint, SHA-256 verification and a parent comparison. Only the snapshot note and those eight files differed. The real-time campaign and learner are unchanged.

| Finding | Change and test |
|---|---|
| Control participation and identity | The reader saves the configured arm, seed and world. The scorer checks all three against both the directory request and generated game config. Contract F swaps each field, replaces a config and disables level choices. Ineligible triplets appear in `void`. |
| Exact lead and strict prediction wins | Save integer lawful counts and full prediction scores. Contract G varies denominators, tests the exact bar and its neighbours, a tie and a 0.000001 advantage. |
| Rich ceiling | Invoke the scorer explicitly with `--toys rich`. Contract G tests 0.89999, 0.90 and 0.95 in one seed. Inspect `disposition`, `ceiling` and `wins`. The release command accepts only a version 2 easy score with both eligibility and steering. |
| Occupancy | Contract H checks both streams. Slurm 1377 re-counted 6,200 complete moments each and reproduced 0.805806 for progress and 0.377903 for random. |
| Missing diagnostics | Contract I retains an unreadable archived attempt and emits null for nonfinite sight. Active incomplete lesson records still void their entire seed. |
| Restart history | New snapshots carry their push prefix. The recorder uses the adjacent original log for older snapshots, rejects too little history and saves the parent path and resume index. Slurm 1377 exercised the actual loader and writer on the four retained CPU tails. |

**Reading the files.** Use fresh output folders. Preserve old reports. Version 1 summaries cannot establish precise wins. If a read is needed again, use the original checkpoint, configuration and returns with the new reader. The score command can complete successfully for an inconclusive study. Only the separate steering gate authorizes rich play. If a control never chose by pay, diagnose the control before proposing a new experiment. Do not silently repeat a poor result.

**Dry test selection.** Job 1377 found 1,367 nonzero readings among 1,404 in the short level run but 0 paid choices of 50. Progress used pay for 37 of 50. A level transformation can remove every positive advantage. For the 2,048-decision plumbing test use progress and check actual paid choices over the entire checkpoint because the scored window starts at 4,000. Full lives retain the same three arms, configuration and rules. The dry life never enters the comparison.

## 7. Slurm test record and how to read the next results

All checks below ran on `main`. The first seven-suite preflight failed during file copying (1374). Job 1375 finished in 97 seconds, seven passed and zero failed. Job 1377 verified the retained records. The policy pay test passed as job 1379 in 141 seconds with two workers after the 1378 memory failure. In the synthetic positive case the lawful share was 1.00 for progress, 0.45 for random and 0.47 for level. Reversing the pay gave 0.06. These checks verify the instrument. They do not establish a learning improvement.

**Replacement queue, 2026-12-28.** Compared all 22 job names, IDs and dependencies with the controller before release. The old 1353–1373 series matched the old ledger and was entirely pending. Cancelled that series with a pending-state filter after releasing 1380. No running life was replaced. The prior held series and tests 4 and 6 were left alone.

| Slurm job | Required result before proceeding |
|---|---|
| 1380 | Standing 8,192-decision paid hybrid positive control. Stop on failure. |
| 1381 | Progress dry life, seed 11, 2,048 decisions. Check identity, recorded lessons, actual paid choices, sight files and peak RSS. |
| 1382–1390 | Nine easy lives, seeds 11–13 in progress, level, random order per seed. Each needs 10,240 decisions. |
| 1391 | Read `play_lamps3/score.json`. Only valid steering opens the next stage. |
| 1392–1400 | Nine rich lives, same ordering and budget. |
| 1401 | Read `play_rich3/score.json`. Check the ceiling and disposition before interpreting either comparison. |

Scripts and receipts are `rw/q_20261228_playfix.sh`, `runs/q_20261228_playfix_ids.txt` and [the repository queue receipt](../../experiments/play_20261228/queue_receipt_v1.json). At handoff the positive control awaited resources and the other 21 jobs awaited dependencies. A closed gate cancels dependent jobs. Read the failed job's output before replacing any attempt.

**Unresolved learning questions.** The four sight jobs (1340, 1342, 1344, 1346) and five cap jobs (1341, 1343, 1345, 1347, 1348) remain queued. Require the sight control to reach 0.5. At least two of the three affected brains reaching 0.5 would support trying longer study. At least two staying below 0.25 would support investigating a stalled visual representation. Otherwise report uncertainty. For cap, apply §2's five-run criteria before proposing a change. No default changed and neither learning problem is declared solved.

## 8. What came of sections 5 to 7 (2026-12-28)

The scoring repairs were read and tested again and stay. The queue of section 7 was cancelled while waiting: its first gate could not open and its `level` arm would have voided every seed. [GOV-038 §3.15](../governance/gov-038-learning-efficiency-plan.md) gives the reasons, the evidence and what runs instead.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-013](ass-013-unattended-test-campaign.md): Unattended test campaign
- [ASS-049](ass-049-skybot-learning-audit-2026-12-29.md): SkyBot learning audit and proposed experiments, 29 December 2026
<!-- backlinks:end -->
