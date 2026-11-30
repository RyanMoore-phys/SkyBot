# Simple world to Doom: MEM-1 transfer A/B, the replay fix, and MEM-1 on in the continuous run

> **Document control:** [GOV-028](../README.md#governance) · Governance / plan and execution record · **State:** built 2026-11-09; cold-reviewed and corrected (section 8); ACTIVE on `main` as revision 23c (driver `driver_xfer_20261109c`); predictions registered before any run; no result; staging recorded in [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 34 · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-09. **Owner instructions:**
- After the MEM-1 live A/B made no claim ([GOV-025](gov-025-human-like-long-term-memory-plan.md) section 21): "Keep MEM-1 with both changes on. I think part of the issue which we have experienced earlier is that SkyBot just doesn't seem to be learning much in Doom. Perhaps there is too much going on / too much noise for SkyBot to actually learn anything anyway. ... For another experience I want you to set it up as follows. Choose a smaller env to Doom but similar from which SkyBot can learn. Perhaps something with buttons, surviving, fighting, but just less going on. I want you to compare 2 runs (one with both MEM-1 changes starting from the lesser complicated env then moving that brain to doom, then another run with neither MEM-1 change starting on the lesser env then moving that brain to doom) Make sure to keep the seeds the same. Basically I am testing whether or not MEM-1 helps the learning transition from simple env to a more complicated one."
- Asked three questions, the owner answered: "Yes to all three, run it before the seam A/B. Also find a way to fix the replay skipping because I'm not trying to have new data be old, that wouldn't promote active learning, specially if strong progress in seen in those 13 minutes. Please find a fix for this within the given constraints and without blowing up the memory or largely increasing overhead speed. Turn both MEM-1 changes on for the 7 day run. Add a third arm, run these tests before the 7day run".

Related: [GOV-025](gov-025-human-like-long-term-memory-plan.md) (MEM-1, MEM-1b, the margin and the tail guard), [GOV-027](gov-027-continuous-run-plan.md) (the continuous run and its promotion rule), [ASS-029](../assurance/ass-029-brain-portability-across-environments.md) (the portable brain), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) (the claim rule).

## 1. The simpler world: three ViZDoom training scenarios

| Game | Scenario (ViZDoom's own PWAD) | What it asks of the agent | Streams |
|---|---|---|---|
| `doom_center` | `defend_the_center` | fighting: a round arena, monsters close in from every side, limited ammunition | 3 |
| `doom_health` | `health_gathering` | survival: an acid floor drains health; medkits restore it | 3 |
| `doom_corridor` | `deadly_corridor` | fighting while moving: a corridor of shooters with a goal at its end | 2 |

- **Why these.** Same engine, look, body, buttons, audio and real-time clock as full Doom, with one small map and few things happening, so the change to Doom is a step up in difficulty, not a change of world. None has doors or switches; full Doom's USE button is met only in Doom.
- **How.** One new adapter key, `game.scenario` (`environments/vizdoom_env.py`): the scenario's PWAD on top of Freedoom 2. A bare name resolves in the ViZDoom package; an unknown one is refused at start. The scenario's `.cfg` is never read, so its reward, buttons, timeout and skill do not apply: reward is 0 as in every game (learned, not declared). The three configs are generated from `configs/games/doom.yaml` and differ only in name, scenario, map, streams and `requires`.
- **Checked locally** (`tests/environments/_doom_scenario_smoke.py`, real engine): each scenario loads, pays 0, ends episodes, and its frames differ from Freedoom MAP01's (mean absolute difference 0.05 to 0.20); the three compose into one 8-stream source phase.

## 2. Why the replay skipped its newest 13 minutes, and the fix

- **The cause.** `ReplayBuffer._seam_margin = 4096` excludes the newest `seq_len + 64 + 4096` rows of a full ring from every sample. It was sized for a 1M-row ring (0.4 % of starts); a live Doom stream's ring holds about 9,400 rows, so it excludes about 45 %: the newest ~13 minutes of every stream never train the world model ([GOV-025](gov-025-human-like-long-term-memory-plan.md) section 15).
- **Why the margin protects nothing on that side.** A start whose window is already written (`age >= seq_len` behind the write head) holds rows that later writes can never reach: writes land at the head and move AHEAD, over the OLDEST rows. The danger the margin was meant to cover (a cached start reused for up to 64 writes, an unlocked gather) is real only at the TAIL, where a cached start among the oldest rows can be overwritten; that is the splice measured live at 0.71 to 0.80 % of windows ([GOV-025](gov-025-human-like-long-term-memory-plan.md) section 20), which the margin never prevented.
- **The fix, from two existing switches:** `world_model.replay_seam_margin: 0` (the scan still excludes `seq_len + 64`) plus `world_model.replay_tail_guard: true` (refuses cached starts the next writes can overwrite). No new code in the replay; no memory; the guard's filter is a vector comparison inside the existing scan.
- **Checked locally** (contract H of `tests/world_model/_seam_margin_smoke.py`): with a stale cache, no head-side splice at margin 0; the guard removes the tail splice (149 of 25,600 unguarded, 0 of 25,600 guarded); the newest rows train (the youngest sampled start 156 rows old against 4,192); under a writer far faster than live, 0 of 506,624 windows spliced against 4,849 of 576,480 at the default. Falsifier: margin 0 without the guard splices.
- **Limit (measured, not a defect):** the margin and guard act only on a FULL ring. A fresh brain fills its ~9,400-row ring after about 37 minutes; before that nothing is excluded in any arm. After 30 minutes in the simple world a ring holds about 7,500 rows, so in Doom it fills after about 7 to 8 minutes. Dry runs are long enough for a ring to fill (25 + 25 minutes; a 45-minute continuous day).
- **Also left:** the start cache is rebuilt every 64 writes, so the newest 64 to 96 rows (about 20 seconds per stream) are still invisible between rebuilds; MEM-1 computes its pool fresh and is not affected.

## 3. The transfer A/B (`xfer_20261109_*`)

| Arm | Settings |
|---|---|
| `xfer_base` | the replay fix + the portable brain (`loop.portable_brain`, with `curiosity_full` and `dream_actor_full`, so policy, critic, curiosity and dream actor move with the world model and replay) |
| `xfer_base_aa` | the same, an A/A twin (real-time Doom is not deterministic: the same seed does not give the same game, and the twin is how "no effect" is measured) |
| `xfer_mem` | the same + MEM-1 (50 % of every world-model batch from each stream's newest 8,192 rows) + MEM-1b (windows across episode ends) |

- **Seeds 1 to 5 in every arm** (the owner's "keep the seeds the same"). One hour per seed: 30 minutes on the three scenarios, then the SAME root (weights and replay) 30 minutes on Doom's held-out maps MAP29 to MAP32 (the maps every live A/B so far was scored on). About 16.5 h.
- **One difference:** the MEM arm's overlay differs from the control's only in `new_data_share` and `cross_episode_windows` (contract E of the scenario suite).
- **The measure, aligned by segment** (fixing the weakness the MEM-1 live audit found): `fresh=`, the world model's error on each stream's newest window (never trained on), one reading per segment, read by INDEX in the target phase. EARLY = the geometric mean of readings 1 to 8 (about the first 14 minutes in Doom: how fast it adapts); LATE = the mean of readings 15 to 17. A run with fewer than 17 is not scored. Claims: the owner's rule (4 of 5 beyond the A/A floor, positive mean), alpha 0.05 over P-XF-1 and P-XF-2.
- **Stages:** suites in a copy; a dry run (the MEM arm, 25 + 25 minutes, one seed; never evidence) whose check requires the scenarios to have played, the whole brain to have moved (the loader's `RESUMED` line), MEM-1 to have drawn, MEM-1b to have crossed episode ends and the fix to have trained newer windows without splicing; then the A/B and its report (`tools/xfer_report.py --kind xfer`).

### 3.1 Predictions, written 2026-11-09 before any of these stages ran

| ID | Prediction | Kind |
|---|---|---|
| P-XF-1 | PRIMARY. With MEM-1 + MEM-1b the EARLY error in Doom is below the control | claim rule |
| P-XF-2 | The LATE error in Doom is below the control | claim rule |
| P-XF-3 | MEM-1 drew at least half of what it asked and MEM-1b crossed episode ends in the target phase, >= 80 % of seeds | instrument |
| P-XF-4 | The fix's instrument in every arm: newer windows trained, the guard on and refusing, at most one stray splice or 1e-4 of windows, >= 80 % of seeds per arm | instrument |
| P-XF-5 | Every target phase restored the world model, replay, full policy, curiosity and dream actor | instrument |
| P-XF-6 | The MEM arm's acting time is at most 1.1 x the control's | cost |
| P-XF-7 | The world model learns the simple world: source error at readings 15 to 17 below readings 1 to 3 in >= 80 % of runs | descriptive expectation |
| P-XF-8 | My expectation: P-XF-1 claims (right after the change most of the replay is the simple world's, which MEM-1 pushes back) and P-XF-2 does not (by reading 15 the ring is mostly Doom in both arms) | expectation, not a claim |

Descriptive only: behaviour on Doom (damage, hits, deaths, exits per map), and the target curve against the MEM-1 live A/B's Doom-trained control (different runs and days).

## 4. The replay A/B with the fix (Amendment 3 to GOV-025 sections 17 and 18; `seam_20261109_*`)

Made before any of its runs, and recorded as such. The queued replay A/B `mem_20261108c_seam` (control, margin 256, tail guard, A/A) never started; it is marked superseded. The new one replaces the 256-row arm with the fix:

| Arm | Settings |
|---|---|
| `seam_base` | universal.yaml + the splice measurement (`replay_tail_guard: false`, changes no sample) |
| `seam_base_aa` | the same, A/A twin |
| `seam_fix` | margin 0 + tail guard |
| `seam_tail` | the tail guard alone (so fix against tail isolates the margin) |

Doom source maps 30 minutes, then the held-out maps 30 minutes; seeds 1 to 5; about 22 h; measured by segment index as in section 3. It waits for the transfer dry run's check (which also verifies the fix live). Report: `tools/xfer_report.py --kind seam2`.

| ID | Prediction | Kind |
|---|---|---|
| P-SF-1 | The fix's LATE error below the control | claim rule (alpha 0.05 over P-SF-1 and P-TG-1) |
| P-SF-2 | The fix's instrument: newer windows trained and its spliced share at most 1 % of the control's in the same seed, >= 80 % of seeds | instrument |
| P-SF-3 | The fix's acting time at most 1.1 x the control's | cost |
| P-SF-4 | Every fix seed finished its target phase | safety |
| P-TG-1 | The tail guard alone's LATE error below the control | claim rule |
| P-TG-2 | The guard's spliced share at most 1 % of the control's, and the control spliced some, >= 80 % of seeds | instrument |
| P-TG-3 | The guard's acting time at most 1.1 x the control's | cost |
| P-SF-5 | My expectation: P-SF-1 claims (the newest ~13 minutes now train and `fresh=` reads the newest window) and P-TG-1 does not | expectation, not a claim |

## 5. The continuous run with MEM-1 + MEM-1b on (`cont_20261109b_*`)

- **Rule v2** (`tools/promote_rule.py --rule v2`), replacing the pre-registered rule of [GOV-027](gov-027-continuous-run-plan.md) section 2 by the owner's decision: MEM-1 + MEM-1b are ON whatever the reports say ("Turn both MEM-1 changes on for the 7 day run"). The replay fix is on if P-SF-2, P-SF-3 and P-SF-4 pass (a correctness fix, judged like the tail guard: by its effect and by doing no harm); otherwise the tail guard alone by P-TG-2 and P-TG-3, otherwise measuring only. Rule v1 is unchanged and stays in the tool.
- **A new dry run of the promoted overlay** (`cont_20261109b_dryrun2`: one 45-minute day, so a ring fills, and a 10-minute probe; never evidence) whose check derives its needs from the decision: every switch turned on must show its effect. A failure holds the 7-day run.
- **Superseded, never started, records kept:** `cont_20261109_promote`, `cont_20261109_run`, `cont_20261109_report`, `mem_20261108c_seam`, `mem_20261108c_seam_report`.

## 6. Order on `main` (after the continuous run's first dry run and its check)

`xfer_20261109_tests` -> `_dryrun` (about 1 h) -> `_dryrun_check` -> `_ab` (about 16.5 h) -> `_report` -> `seam_20261109_ab` (about 22 h) -> `_report` -> `cont_20261109b_promote` -> `_dryrun2` (about 1 h) -> `_dryrun2_check` -> `_run` (7 days) -> `_report`. The 7-day run starts about 41 h later than before.

## 7. Record

Pre-flight, the cold review and staging: [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 34. Results are appended below, never edited into sections 3 to 5.

## 8. Cold review before staging, and revision 23b (2026-11-09, recorded before the fixes)

Revision 23 was activated at 22:21 UTC before the cold review returned, so the superseded 22 h replay A/B could not start at the end of the running dry run (a deviation from change-preflight rule 7, recorded). The review (a fresh code reviewer, given the code and not my conclusions) found, with my checks:

- **R-1 (HIGH, confirmed on `main`).** A target phase's result folder also holds the SOURCE phase's log, rotated to `.log.1` by the second launch of the root (`scripts/launch_skybot.sh`; `eval_run.sh` copies `minecraft_skybot_run.log*`). `read_phase` reads both, oldest first, so readings 1 to 17 of my index-based measure were mostly SOURCE readings, and the completeness gate was met by the source alone. Measured on the MEM-1 live runs: 9 own readings per target phase (8 in the pair arm's seeds 1 to 4) plus 9 rotated source readings. **The MEM-1 live verdict is not affected** (its "last 3 readings" are always the target's own); the auditor's "17 vs 18 segments" was in fact 8 vs 9 own readings.
- **R-2 (HIGH).** At margin 0 the youngest trainable window ends about 65 rows behind the write head, seconds from the 32-row window `fresh=` scores, so the instrument becomes nearly in-sample, and MEM-1, which samples the newest rows, is favoured by the instrument itself. P-SF-1 and P-XF-1 would partly measure the leak.
- **R-3 (MEDIUM, NOT confirmed).** The reviewer read five suite paths as missing; they are missing in the grouped local tree but present at those flat paths in the snapshot on `main` (its layout is mixed), and the `main` pre-flight ran two of them. Its consequence is real though: a failed requirement blocks dependents, and `cont_20261109b_promote` required only the first dry-run check, so any failure in the transfer chain would have let the 7-day run start BEFORE both A/Bs.
- **R-4 (MEDIUM).** The loader's `RESUMED` line lists `policy_full` even when it fell back to features only; "moved whole" must also see `resume: policy FULL restored`.
- **R-5 (LOW).** `_learns_source` compared `None`; the scenario games keep `log_every` 5000 (source behaviour lines sparse; not scored); without the replay report the 7-day run keeps the old margin.
- **Sound (the reviewer's checks):** the head-side safety of a small margin against the code; the reward fingerprint is unchanged between the scenario and Doom phases under `portable_brain` (only `universal.games` differs); nothing keys on the game name being `doom`.

**Revision 23b** (snapshot `xfer_20261109_code_v2`, driver `driver_xfer_20261109b`; none of revision 23's own stages had started; staged, then superseded before activation by **revision 23c**, `xfer_20261109_code_v3` / `driver_xfer_20261109c`, ACTIVE 22:28 UTC, which adds only a guard on the suite stage's `roms` link; ASS-013 section 34):
- R-1: `tools/xfer_report.py` reads only a phase's OWN log files (first timestamp inside the phase's window from `phase_<name>.json`); the windows are re-indexed to own readings: EARLY = readings 1 to 4 (geometric mean, about the first 14 minutes), LATE = readings 6 to 8; a run with fewer than 8 own readings is not scored; source learning compares own readings 7 to 8 with 1 to 2. Contract with a rotated source log in the target folder (falsifier: the old reader).
- R-2: **the fix becomes margin 256 + tail guard.** The newest `seq_len + 64 + 256` = 352 rows (about 1.4 minutes of a stream) stay out of training as a deliberate measurement reserve, so `fresh=` keeps a gap of about a minute; everything older trains (was: the newest ~13 minutes never trained). The overlays, rule v2's overlay and the contracts follow; contract H runs at both 0 and 256.
- R-3: paths unchanged (correct for the snapshot); `cont_20261109b_promote` now requires `seam_20261109_report`, so no part of the 7-day chain can start before both A/Bs are scored (a failed report holds it).
- R-4, R-5: done as described.
- Sections 2 to 5 above keep their text as registered; where they say margin 0, readings 1 to 8 and 15 to 17, read revision 23b's values, which were set before any A/B run.

## 9. Corrections to sections 2 to 5 (GOV-029 IP-5, ASS-033 A-11; appended 2026-11-10, the old text is kept)

- **Replay fix:** wherever sections 2 to 5 say write-seam margin 0, read **margin 256 + the tail guard** (section 8, cold review R-2): margin 0 made `fresh=` nearly in-sample.
- **Readings:** wherever they say target readings 1 to 8 or 15 to 17, read **own readings 1 to 4 (early, geometric mean) and 6 to 8 (late)**: a live phase prints about 9 `fresh=` readings per 30 minutes, not 18 (`tools/xfer_report.py` `EARLY`, `LATE`).
- **Own logs only:** a target phase's folder also holds the source phase's rotated log; the report reads a phase's own files (R-1).
- **Instrument confounds (ASS-033 A-01, A-02):** in the MEM-1b arm `fresh=` resets the state at episode starts and the control does not; before a ring is full MEM-1 can train on the window `fresh=` scores. P-XF-1/2 and P-SF-1 are read as confounded unless the GOV-029 IP-1 / IP-2 instruments ran (`xfer_report.py report --primary`, its INSTRUMENT line).

## 10. Transfer A/B result (2026-11-10; audited 2026-11-11)

**No claim; confounded (owner D-1).** P-XF-1 and P-XF-2 not met; MEM-1 + MEM-1b sits inside the A/A twin's spread (no effect either way); the instruments, the brain move and the cost held. Details, sensitivity (only effects above about 40 to 50 % were detectable) and the hypotheses are in [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md) Result 9. The replay A/B (`seam_20261109_ab`) is read the same way when it ends.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-033](../assurance/ass-033-audit-of-recent-work-2026-11-09.md): Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals
- [GOV-029](gov-029-implementation-plan-from-ass-033.md): Implementation plan from the ASS-033 audit
<!-- backlinks:end -->
