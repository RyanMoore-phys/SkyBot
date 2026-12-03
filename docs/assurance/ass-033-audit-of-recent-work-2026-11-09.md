# Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals

> **Document control:** [ASS-033](../README.md#assurance) · Assurance / audit record · **State:** Record, 2026-11-09; read-only audit; no code changed, no test run, nothing on `main` touched; findings unverified on `main` where marked · **Custodian:** Repository maintainer · Revision history: Git.

**Owner request (2026-11-09):** "Please audit and review some of the recent work in this project. Don't run any local tests ... include as many suggestions as possible ... without writing any code." The plan that follows from it is [GOV-029](../governance/gov-029-implementation-plan-from-ass-033.md).

**Scope.** Work since the last commit (2026-11-04): [GOV-024](../governance/gov-024-lifelong-learning-gaps-plan.md) to [GOV-028](../governance/gov-028-simple-to-doom-transfer-and-replay-fix.md), [ASS-030](ass-030-lifelong-memory-protocol.md), [ASS-032](ass-032-object-centric-dynamics-protocol.md), [ASS-013](ass-013-unattended-test-campaign.md) sections 23 to 34; `configs/universal.yaml`, `configs/minecraft_skybot.yaml`, `configs/games/doom_{center,health,corridor}.yaml`; `world_model/replay_buffer.py`, `world_model/rssm.py`, `core/developmental_loop.py`, `environments/vizdoom_env.py`, `slots/attention.py`; `tools/xfer_report.py`, `tools/power_plan.py`, `tools/promote_rule.py`, `tools/continuous_run.py`. **Method:** reading only. **Not checked:** the live queue on `main`, run results not yet in the docs, the host's logs.

## 1. Verdict

- **Configuration: sound.** Every new switch is default off or null (`lp_detrend`, `train_overlap`, `new_data_share`, `replay_seam_margin`, `replay_tail_guard`, `cross_episode_windows`, `buffer_growth.compress`, `object_dynamics`); the scenario games differ from `doom.yaml` only in name, scenario, map, streams and `requires`; no reward is declared; nothing keys on a game name. One difference per arm holds.
- **The two queued live A/Bs have instrument confounds that favour the treated arm** (A-01, A-02, A-03). A claim from P-XF-1, P-XF-2 or P-SF-1 as registered cannot be told apart from those confounds.
- **The claim rule is slightly liberal and weak at n = 5** (A-04): MDE about 1.5 A/A SD.
- **The 7-day run is exposed to the host's restarts** (A-06) and cannot attribute anything to MEM-1 / MEM-1b (A-07).
- **Goal drift** (A-08): ten days of replay and instrument work; the behaviour scoreboard is unchanged, and the policy-side gaps already found are untested.

## 2. Findings

| ID | Sev. | Finding | Evidence | Consequence |
|---|---|---|---|---|
| A-01 | HIGH | **`fresh=` is computed differently in a MEM-1b arm.** `compute_loss` resets the state at episode starts only when `cross_episode` is on; the live `fresh=` reading calls it with the arm's own setting. The control rolls its state across a death, the MEM-1b arm resets. `z_info` in the same function never resets. | `rssm.py:2439`; `developmental_loop.py:13749-13762` | Deaths are frequent in Doom (MAP31 lives of about 9 s, [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) PF-15), so many scored windows hold a boundary. The control is scored on a state it was never trained in: a bias toward `xfer_mem` (P-XF-1, P-XF-2), the MEM-1 live pair arm, and every 7-day reading against earlier controls. |
| A-02 | HIGH | **Before a ring is full, no held-out reserve exists.** The normal scan excludes near-head starts only when `size == capacity`; MEM-1's pool sets `lo = seq_len` when not full, so its freshly computed pool contains the exact newest 32-row window that `fresh=` scores. The control's cache holds near-head windows up to 64 writes stale. | `replay_buffer.py:1314`, `1349`; docstring `1163-1170` (claims "held-out by construction", 4096 margin) | Doom's ring fills 7 to 8 min into the target phase ([GOV-028](../governance/gov-028-simple-to-doom-transfer-and-replay-fix.md) section 2), i.e. during EARLY readings 1 to 2 of P-XF-1; the first ~37 min of every fresh brain (seam A/B source phase, day 1) too. Partly in-sample, more for MEM-1. |
| A-03 | MEDIUM | **The measure is aligned with the treatment.** `fresh=` scores the newest window; MEM-1 and the margin fix both move training toward the newest rows, so they lower it partly by recency, not by better generalisation. No fixed held-out set and no retention (old-world) measure in the transfer or seam A/B. | GOV-028 sections 3, 4 | A "claim" can be "more current", not "learns better"; the old world's price, which the gym runs showed (1.0 to 1.33 x), is not read live. |
| A-04 | MEDIUM | **The calibrated floor uses a plug-in A/A SD from the same 5 seeds** (4 df) as if known. My estimate: chance pass rate about 0.035 to 0.04 per comparison against 0.025 nominal (about 1.5 x). At n = 5, k = 4, alpha 0.025 the 80 % MDE is about 1.5 A/A SD. | `power_plan.py:148-176`; `xfer_report.py:207-211` | Some false claims, many missed real effects; matches "effects above about 15 % are unlikely live" ([GOV-025](../governance/gov-025-human-like-long-term-memory-plan.md) section 21). |
| A-05 | MEDIUM | **Same seeds do not pair real-time Doom runs** (GOV-028 says so); about 9 own readings per 30-min phase; map assignment and death timing dominate the variance. | GOV-028 sections 3, 8 | Pairing buys nothing; variance stays high. |
| A-06 | MEDIUM | **The 7-day run stops after two failed attempts on one day** (`tries >= 2`); a host restart that ends a phase non-zero counts like a code crash, and `attempts` is saved only after a phase returns, so an abrupt restart re-runs the day under the same name for the full 1,440 min. Checkpoint cadence (`checkpoint_interval: 25000`) and atomic brain writes under a power cut not verified. | `continuous_run.py:129-150`; `minecraft_skybot.yaml:2901`; five abrupt restarts in ten days (ASS-013 RX-22) | A guard-becomes-latch (CLAUDE.md 4.1): a human must notice; a restart can cost up to a day of learning. |
| A-07 | MEDIUM | **Rule v2 turns MEM-1 + MEM-1b on without evidence in Doom** (owner's decision, recorded). MEM-1b's support is FrozenLake (short episodes); alone it made CliffWalking about 15 % worse; live: no claim. It refuses slots, object dynamics, latent target, confidence and the PC core. | `promote_rule.py:67-98`; `rssm.py:1453` | The run has no control, so it cannot credit MEM-1/1b; the brain is locked out of OC-2 while MEM-1b is on. |
| A-08 | MEDIUM | **Goal drift toward the world model's instruments.** Revisions 14 to 23c are replay mechanics and measures; behaviour is unchanged (0 exits; episodic novelty about 85 % of pay; a uniform policy earns the same, RES-015 section 3.7; the LP gate pays fast learning 0 %, GOV-024 section 7.10; reported EV self-referential, [RES-014](../research/res-014-energy-probes-and-critic-noise.md); IMP-08 untested). No measured link from `fresh=` to behaviour. | CLAUDE.md section 0; RES-015 | Risk of optimising a proxy while the end goal ("learns forever, any environment") waits on the policy. |
| A-09 | LOW | **Scenario games run without their `.cfg`**: the adapter's skill, buttons and no timeout apply; exit distance is off; `log_every` 5000 keeps source behaviour lines sparse. | `vizdoom_env.py` (`_scenario_path`, `_ev_exit_on`); GOV-028 R-5 | Not a defect; read source-phase behaviour as descriptive only. |
| A-10 | LOW | **CUDA runs are not bit-reproducible**: `use_deterministic_algorithms(True, warn_only=True)` and no `CUBLAS_WORKSPACE_CONFIG` in the trainer path (only in one test). | `developmental_loop.py:302` | A likely contributor to P-OC-3 (probe identity on CUDA) not met; needs the planned A/A ([ASS-032](ass-032-object-centric-dynamics-protocol.md)). |
| A-11 | LOW | **Comment and document rot.** `newest_sequence` docstring (4096 margin, "held-out by construction"); `universal.yaml` new-data-share comment assumes the default margin; default `fraction: 0.25` while every arm uses 0.5; GOV-028 sections 2 to 5 keep the superseded values (margin 0, readings 1-8 / 15-17) with the correction only in section 8; CLAUDE.md section 0 is over 300 lines with about 25 "superseding the driver selections above". | `replay_buffer.py:1163`; `universal.yaml:543`; GOV-028 | Misreading and token cost every session; the active driver is found by reading the last of many bullets. |
| A-12 | LOW | **Process cost.** About ten defects of the agent's own found by dry runs in ten days (foreign lines shipped, quota rounding to zero, pruned-log reads, dropped stages, rotated-log reads, the `roms` link). The effect-asking dry-run checks work; the defects are still made. | CLAUDE.md section 0; ASS-013 sections 25 to 34 | Host hours and revisions spent on staging, not learning. |

Positive findings: MEM-1, MEM-1b, the margin and the tail guard read only ages and done/restart flags (universal, learned not declared); the R-1 rotated-log fix and the R-3 dependency fix close real holes; the head-side margin argument in GOV-028 section 2 holds against the code.

## 3. Suggestions (no code written)

**Measurement**
1. Score `fresh=` one way in every arm: log both readings (reset at episode starts, and no reset) in all arms; make "reset" primary for all, since it is a measurement rule, not learning; or skip windows that hold an episode end. Same rule for `z_info`.
2. Make the held-out reserve age-based and independent of fill: no start younger than `seq_len + reserve` at any fill level, in the normal scan and in MEM-1's pool; add a leak counter (sampled windows overlapping the scored window) per arm.
3. Add a **fixed probe bank** per environment: sequences recorded once, never written to replay, scored every segment in every arm. Removes situation variance and recency alignment, and gives transfer (new world) and retention (old world) in the same run.
4. Read per map and per stream; use the source-phase reading as a covariate (CUPED-style) to cut variance.
5. Report retention in the transfer A/B: the simple world's probe error at the end of the Doom phase.
6. Link instruments to behaviour before more world-model A/Bs: does probe error predict HITCOUNT / DAMAGECOUNT / health from the policy's input (linear probes), across runs?

**Statistics** (owner's rule; amendments are the owner's)
7. Estimate the null SD from every A/A twin of the same design pooled (MEM-1 live, transfer, seam), or use a t-adjusted or permutation floor.
8. Print the MDE (in %) in every report and in each prediction table before the run; do not run live where MDE exceeds the expected effect.
9. Prefer fewer arms at 10 seeds over many at 5; add a registered futility stop.

**Experiment design**
10. **Answer sampler questions offline:** record live streams once (scenarios then Doom, 8 streams, several recordings), train world models on the recording with each sampler variant, deterministic, 10+ seeds on node2 or the GPU, scored on the probe bank. Live A/Bs then only confirm no harm and read behaviour.
11. Bring forward the synchronous Doom arm (GOV-023) for world-model-only questions: more frames per hour.
12. For the 7-day run: record it as descriptive; if a control is wanted, train a CPU world model on node2 from the same daily snapshots' replay without MEM-1/1b.

**Policy and the end goal**
13. Run IMP-08 (reward or learner is the first gap) before more replay work.
14. Measure the critic on fresh returns on `main` (RES-014's diagnostic) and the advantage's signal-to-noise per reward term.
15. Measure each pay term's action dependence (how much of its variance the action explains given the state); report which terms carry no action signal (owner decides on weights).
16. Bring the LP-gate design trade-off (GOV-024 section 7.10) to the owner with options: a trend-aware null at several horizons, pay by effect size, or a decaying floor.
17. Read behaviour with `tools/policy_bench.py` per map in every live A/B (HITCOUNT / DAMAGECOUNT).

**Operations**
18. Find the restart cause before the 7-day run: previous-boot kernel log, `last -x`, NVIDIA Xid, EDAC, OOM, thermals, power; a UPS if it is power.
19. `continuous_run.py`: count only code crashes against the retry (boot ID changed = host restart), keep a per-run budget, write the attempt before the phase starts, checkpoint at most every 30 min with atomic writes, alert on the board when the run stops.
20. One machine-readable active-driver file on `main`, read by the skills, the board and CLAUDE.md; compact CLAUDE.md section 0 to the current state plus links (history to ASS-013).
21. Lint every new driver against the active one: refuse a driver that drops a stage not marked superseded.
22. Dry-run checks ask for instrument symmetry too (both `fresh=` readings present in every arm; leak counter as expected).

**Code hygiene**
23. Correct the docstrings and comments of A-11; put corrected values into GOV-028's tables as an appended amendment block so readers do not use the superseded ones.
24. For identity contracts on CUDA: set `CUBLAS_WORKSPACE_CONFIG` and strict determinism in the contract run only, and run a slots-against-slots A/A to set the tolerance.
25. Before OC-2 can join a MEM-1b brain, give the slot and object losses the episode-start mask (or keep the two in separate arms).
26. MEM-1's window could start at the stream's last restart row when one is inside it (still no game label), so "newest" is not partly the previous game's.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-007](ass-007-adaptability-evaluation-protocol.md): Adaptability evaluation protocol (the program's main metric)
- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
<!-- backlinks:end -->
