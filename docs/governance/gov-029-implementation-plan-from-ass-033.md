# Implementation plan from the ASS-033 audit

> **Document control:** [GOV-029](../README.md#governance) · Governance / plan · **State:** Proposed 2026-11-09; part built locally 2026-11-10 (section 5), default off or measurement only; nothing staged or run; owner decisions D-1 to D-5 answered 2026-11-11 (section 6) · **Custodian:** Repository maintainer · Revision history: Git.

Source: [ASS-033](../assurance/ass-033-audit-of-recent-work-2026-11-09.md) (findings A-nn, suggestions 1 to 26). Rules for every package: one difference, default off (or measurement only), contracts with a falsifier, local pre-flight on CPU ([ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 9), the `change-preflight` skill, a dry run whose check asks for the effect itself, evidence from `main` only, results appended, never edited in.

## 1. Owner decisions first

| ID | Question | Recommendation |
|---|---|---|
| D-1 | The transfer and seam A/Bs ([GOV-028](gov-028-simple-to-doom-transfer-and-replay-fix.md)): hold behind IP-1 and IP-2, or let them run and read P-XF-1, P-XF-2 and P-SF-1 as confounded (descriptive)? | Not started: hold the A/B stages behind IP-1 + IP-2. Running or done: finish, mark confounded, re-run later only if the offline bench (OB) says it matters. |
| D-2 | Does the 7-day run wait for OP-1 and OP-2? | Yes; a stop on day 2 wastes the queue behind it. |
| D-3 | Amend the claim rule's floor (pooled A/A SD, or t / permutation floor; [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md))? | Yes, ST-1 to ST-3. |
| D-4 | Policy-gap packages (PG) before more replay A/Bs? | Yes (A-08). |
| D-5 | Keep MEM-1b on in the 7-day run, given it blocks OC-2? | Owner's call; if kept, PR-5 before OC-2. |

## 2. Packages

| ID | From | What | Where | Contract / falsifier | Gate |
|---|---|---|---|---|---|
| IP-5 | A-11, s.23 | Correct docstrings and comments; append a corrections block to GOV-028 sections 2 to 5 | `replay_buffer.py`, `universal.yaml`, GOV-028 | none (text) | none |
| IP-1 | A-01, s.1 | `fresh=` and `z_info` logged both ways (reset at episode starts / no reset) in every arm; report reads the registered primary | `developmental_loop.py` (signal), `rssm.py` (reset as an argument, not the training flag), `tools/xfer_report.py` | a window holding a done scores the same primary in control and MEM-1b arms; old path differs; training byte-identical | measurement only |
| IP-2 | A-02, s.2 | Fill-independent held-out reserve (`world_model.heldout_reserve`, default null = today) and a leak counter per arm | `replay_buffer.py` (`_scan_valid_starts`, `_scan_recent_starts`), segment print | not-full ring: no sampled window overlaps the newest `seq_len + reserve` rows; counter > 0 with it off | its instrument + no harm, like the tail guard |
| IP-3 | A-03, s.3, s.5 | Fixed probe bank per environment, recorded once, never in replay, scored each segment (no grad, own RNG) | new `tools/probe_bank.py`; loop hook | bank never enters replay; training RNG and optimiser state unchanged by scoring (cf. GOV-019 11i) | measurement only |
| IP-4 | s.4, s.8 | Reports read per map and stream, with the source reading as covariate, a retention line and the MDE in % | `tools/xfer_report.py`, `tools/power_plan.py` | synthetic data with a known map effect recovered | none |
| ST-1 | A-04, s.7 | Pooled A/A SD across designs with the same measure | `tools/power_plan.py` | simulated nulls pass at <= alpha; plug-in floor exceeds it | D-3 |
| ST-2 | A-04 | t-adjusted or permutation floor as a selectable rule | `tools/power_plan.py` | as ST-1 | D-3 |
| ST-3 | A-04 | Re-score finished A/Bs under both rules, descriptive | report only | none | D-3 |
| OP-1 | A-06, s.18 | Find the host-restart cause (kernel log of the previous boot, `last -x`, NVIDIA Xid, EDAC, OOM, thermals, power) | host, owner | n/a | D-2 |
| OP-2 | A-06, s.19 | Retry rule: a changed boot ID does not consume a retry; per-run budget; attempt written before the phase; board alert on stop | `tools/continuous_run.py`, board | simulated host restart keeps going; two code crashes stop; old rule stops on the restart | D-2 |
| OP-3 | A-06 | Verify checkpoint cadence (<= 30 min) and atomic brain writes under a power cut; a package only if missing | loop checkpoint code | kill mid-write leaves the previous brain loadable | D-2 |
| OB-1 | s.10 | Recordings for offline work: kept replays of finished live runs, or one recording stage (scenarios then Doom, 8 streams) | campaign stage | recording replays bit-identically | owner |
| OB-2 | s.10 | Deterministic offline world-model bench: trains in time order from a recording with each sampler variant, scored on the probe bank, 10+ seeds | new `tools/offline_wm_bench.py`, node2 queue | same seed = same numbers; MEM-1 off = today's sampler | owner |
| OB-3 | s.10 | MEM-1, MEM-1b, margin + guard re-tested offline, predictions registered first | node2 | as registered | OB-2 |
| PG-1 | A-08, s.13 | IMP-08 (reward or learner is the first gap), as in [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) | as RES-015 | as RES-015 | D-4 |
| PG-2 | s.14 | Critic on fresh returns and the advantage's signal-to-noise per term, on `main` | diagnostic stage ([RES-014](../research/res-014-energy-probes-and-critic-noise.md)) | known-noise synthetic critic recovered | D-4 |
| PG-3 | s.15 | Each pay term's action dependence, from kept logs and replay | new analysis tool | a term built to ignore the action reads 0 | D-4 |
| PG-4 | s.16 | LP-gate options written for the owner (no code) | [GOV-024](gov-024-lifelong-learning-gaps-plan.md) addendum | n/a | owner |
| PG-5 | s.17 | `policy_bench` per map in every live report | report tools | n/a | none |
| PR-1 | A-11, s.20 | One active-driver file on `main`, read by the skills and the board; CLAUDE.md section 0 compacted (history to ASS-013) | `main`, skills, CLAUDE.md | skill reads the file, not the bullets | owner |
| PR-2 | A-12, s.21 | `stage_lint` refuses a driver that drops a non-superseded stage of the active one | `tools/stage_lint.py` | the revision-14 case is refused | none |
| PR-3 | s.22 | Dry-run checks ask for instrument symmetry (IP-1 readings, IP-2 counter) | campaign checks | a missing reading fails the check | after IP-1, IP-2 |
| PR-4 | A-10, s.24 | Strict CUDA determinism in identity contracts only; slots-against-slots A/A sets the P-OC-3 tolerance | contract runner | A/A drift measured before the probe's | owner (OC) |
| PR-5 | A-07, s.25 | Episode-start masks for slot and object losses, so MEM-1b and OC-2 can share a brain | `rssm.py`, `object_dynamics.py` | crossing pair masked; unmasked falsifier leaks | D-5 |
| PR-6 | s.26 | MEM-1 window bounded by the stream's last restart row | `replay_buffer.py` | after a game change the pool holds only new rows | A/B |

## 3. Order

1. D-1 to D-5; IP-5 at once (text only).
2. IP-1, IP-2, PR-3 in one revision (measurement), then IP-3, IP-4; one dry run checks all.
3. OP-1 to OP-3 before `cont_20261109b_dryrun2` (D-2); a new revision must start from the active driver and keep its stages.
4. ST-1 to ST-3 with the owner's amendment (D-3).
5. PG-1 to PG-3 on `main` ahead of further replay A/Bs (D-4); PG-4 and PG-5 alongside.
6. OB-1 to OB-3 on node2 in parallel (CPU; no host time); live replay A/Bs only for variants that pass offline.
7. PR-1, PR-2, PR-4 when convenient; PR-5 and PR-6 only on their gates.

## 4. Cost (host hours, before gates)

IP revision with suites and one dry run about 1.5 h; OP about 1 h plus the owner's hardware time; PG-2 and PG-3 about 2 h; PG-1 per RES-015; OB on node2 only. A re-run of the transfer A/B under the corrected instruments, if D-1 asks for it, about 17.5 h.

## 5. Execution record (2026-11-10; owner: "Using the recently generated audit report and implementation plan ... don't run any tests")

Built on the Mac only. **No test was run**; each edited Python file passed `python3 -m py_compile` and `configs/universal.yaml` one YAML parse (syntax checks, not tests). Nothing staged; no default changed; D-1 to D-5 are not decided by any of this.

| Package | What exists | Contracts (written, NOT run) |
|---|---|---|
| IP-5 | `newest_sequence(s)` and `_autoscale_signals` docstrings; `universal.yaml` MEM-1 comment (default `fraction: 0.25` unchanged; the arms use 0.5); GOV-028 section 9 | text |
| IP-1 | `WorldModel.compute_loss(..., episode_reset=None)` (None = the training flag, training unchanged); `fresh_both_ways()` (no grad, forked RNG, cached statistics restored); `world_model.fresh_both_ways: false` -> segment line `infra/fresh_both: reset= roll= z_reset= z_roll= starts= windows=`; `xfer_report.py report --primary {single,reset,roll}` (default single, the registered reading; an old log falls back and is flagged) and an `instrument` entry with `confounded_a01` | `_cross_episode_smoke` K1-K10; `_xfer_report_smoke` H1-H10 |
| IP-2 | `world_model.heldout_reserve` (null = untouched; false = measure; N = refuse every start whose window touches the newest `seq_len + N` rows, at any fill, in both cached scans and MEM-1's pool, plus the tail guard's rule on a full ring); line `replay/heldout_reserve:`; escape path = the every-start fallback, unchanged | new `tests/world_model/_heldout_reserve_smoke.py` A-H |
| PR-3 | `xfer_report.py` needs `both`, `leak`, `reserve` (reserve: at most max(1, 1e-4 x windows), a ratio, never zero); `needs_from_decision` adds them when a decision names `fresh_both` / `heldout_reserve` | H7-H10 |
| OP-2 | `continuous_run.py --retry-rule v2` (default v1 = today), `--retry-budget 12`, `--boot-id-file`: the attempt is written before the phase; a changed boot id is logged, not counted; two code crashes a day stop; unique names; an `ALERT` file and progress line on stop | `_continuous_run_smoke` R1-R8 (R3 = v1 stops on the restarts) |
| PR-2 | `stage_lint.py stages --active A --new B [--superseded ID]` | `_stage_lint_smoke` G (the revision-14 case) |
| ST-1/ST-2 | `power_plan.pooled_sd`, `kofn_floor_t` (binomial tail averaged over the chi-square law of an estimated SD), `kofn_verdict(floor_rule="plugin"/"t", aa_df=)`; default output unchanged | `_power_plan_smoke` S1-S7 (S3: plug-in passes nulls above alpha) |
| IP-4 (part) | `power_plan.mde_pct` (MDE in % of a log-ratio measure) | S7 |

- **OP-3, read only:** `world_model.pt`, `curiosity.pt` and `policy.pt` are written in place by `torch.save` (`developmental_loop.py` about lines 10740 to 10792); only the sidecars and the policy optimiser use tmp + `os.replace`. A power cut mid-write can tear them, and the resume then starts that module fresh. A package is warranted (gate D-2); not built. Cadence `checkpoint_interval: 25000` was not converted to minutes here.
- **A defect of mine, found by reading before the suite was written:** the first reserve draft ignored the tail splice on a full ring (a stale cached start among the oldest rows is overwritten and then begins in the newest rows). "Row ages only grow" is false on a full ring. Fixed (the tail rule inside the reserve; contract F).
- **Limits.** The reserve covers the replay ring, not the lifelong store; its counter is an upper bound on the leak into `fresh=` (other consumers sample the replay). `fresh_both` runs where `fresh=` runs (the autoscaler); a package that refuses a reset prints `unavailable`. ST-2 assumes the arm's differences are independent of the A/A estimate; in `xfer_report.rule` they share the base arm, so the t floor is approximate there.
- **Unverified expectations (because nothing ran):** K4 (`z_reset != z_roll`) and K7 (cached-statistics identity); S3's plug-in rate above alpha + 3 SE (from A-04's about 1.5 x); S4's coarse grid at df 100,000; the multi-stream sampler's fall-through at batch 8 in `_heldout_reserve_smoke`.
- **Not built:** OP-1, OP-3's package, OB-1 to OB-3, PG-1 to PG-3, PG-5, PR-1, PR-4 to PR-6, IP-3, the rest of IP-4, ST-3, the board's display of the ALERT, and an exact per-row leak counter. PG-4 is written as [GOV-024](gov-024-lifelong-learning-gaps-plan.md) section 7.11.
- **Next:** a local pre-flight of the suites above (recorded in [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 9), the `change-preflight` skill, then one revision per section 3, on the owner's instruction.

## 6. Owner decisions (2026-11-11)

| ID | Owner (verbatim) | What follows |
|---|---|---|
| D-1 | "Let the A/Bs finish mark them as confounded, and re-run if an offline check says so." | The transfer A/B is marked confounded ([ASS-030](../assurance/ass-030-lifelong-memory-protocol.md) Result 9); the replay A/B will be when it ends. OB-1 to OB-3 decide any re-run. |
| D-2 | "The restart problem is solved, if you can reduce the 7-day run to 3 days that would be best incase a reset does occur." | OP-1 closed by the owner. **Revision 24 activated 2026-11-11 05:17 UTC:** driver `driver_cont3_20261111` (a copy of the active driver with `DAYS` 7 -> 3; no snapshot change), so `cont_20261109b_run` is 3 days (about 74 h). The running replay A/B was reattached (same PID and attempt). OP-2 stays built, not staged. The report's checkpoints compare with day 1, so 3 days needs no other change. |
| D-3 | "Follow with your recommended" | ST-1 to ST-3 adopted: [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) Amendment 10. ST-3 (re-scoring finished A/Bs under both rules, descriptive) is still to do. |
| D-4 | "Test policy side gaps before more replay experiments. Behaviour is the most important." | PG-1 to PG-3 come next, before any new replay A/B. The queued replay A/B and the 3-day run go ahead as already queued. |
| D-5 | "Why can't MEM-1b run alongside the object model? I feel like it should be able to, please look into this" | Section 7. |

## 7. D-5: MEM-1b and the object model (read from code, 2026-11-11)

It can; the refusal is a guard of mine from revision 16, not a limit. `WorldModel.set_cross_episode` (`rssm.py` about line 1453) refuses slots and object dynamics because three of their terms pair frame t with frame t + 1 and were never told where an episode starts:

1. **Slot carry-over:** the slot loop (`rssm.py` about line 2905) calls `slot_module.initial` once at frame 0 and then `step` every frame, so slots from a dead life are carried into the next one.
2. **Slot flow loss:** each step scores the predicted motion from frame t to t + 1 (`photometric(src, tgt, fl)`); across a respawn there is no motion to predict, only a cut.
3. **Object dynamics:** `ObjectDynamics.loss` predicts slots at t + 1 from slots at t (and the flow from t + 1 to t + 2); across a respawn that teaches a jump that never happens in play.

**The fix is PR-5, small:** re-initialise the slots of the rows that start an episode (`torch.where` with `initial` on that frame, as the RSSM already does for h and z), and drop the pairs that cross a start from the flow loss and from each object-dynamics term, using the same `_episode_starts` mask MEM-1b already computes. Contracts: a crossing pair masked; the unmasked variant leaks (falsifier); with no episode start, losses bit-identical to today. Not built: it waits for the owner's instruction naming it.


**PR-5 built (2026-11-11, GOV-030 step 0.7, owner: "Please follow through with phase 0"):** see [GOV-030](gov-030-affective-learning-implementation-plan.md) section 9; the section 5 suites were run locally the same day and all pass (ASS-013 section 9).

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-040](../assurance/ass-040-learned-replay-mix-screen.md): Learned replay mix (IMP-50, smallest version): build, pre-flight and screen
- [RES-018](../research/res-018-affective-memory-and-learning.md): Affective memory and learning: what SkyBot has, what is missing, and the system it should become
<!-- backlinks:end -->
