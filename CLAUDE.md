# CLAUDE.md — working notes for agents on this repo

Read this before touching anything. `README.md` tells you where files are; this
tells you how to work here and what has already gone wrong. Nearly every rule
below was paid for by a multi-day run that produced nothing.

---

## 0. BRANCH OVERRIDE (owner, 2026-10-20) — read this first

This branch is a **different program** from the rest of this file's history:
the human-like learning program ([`docs/governance/gov-008-human-like-learning-motivation.md`](docs/governance/gov-008-human-like-learning-motivation.md)).
Where the sections below disagree with this block, **this block wins**. The
sections below stay as history and evidence.

- **LEARNED, NOT DECLARED — ALWAYS.** Meaning, skill, goals and checkpoints are
  earned from experience and never declared, scripted or told to the agent.
  This holds for every change on this branch, with no exception unless the owner
  explicitly changes it.
- **Universal brain only.** There is no legacy Minecraft-only brain on this
  branch ([ADR-004](docs/decisions/adr-004-retire-the-legacy-brain-on-this-branch.md)).
  Statements below that treat the legacy brain, its state, `runlogs/games.enabled`
  absent-means-legacy, "legacy unchanged" or `Minecraft -> legacy` as live no
  longer apply. Minecraft stays a valid *game* for the universal brain; its
  return is deferred until after Doom.
- **Everything is open to change and optimisation.** The standing principles in
  §1 (learned not declared, one universal brain, no engine reads, no steering)
  stay in force unless the owner changes them.
- **Success is adaptability to unfamiliar environments**, measured at
  owner-set checkpoints that are evaluation-only, never rewards
  ([ASS-007](docs/assurance/ass-007-adaptability-evaluation-protocol.md)).
- **A behaviour claim needs five seeds of one hour, at least 80 % of them (4 of 5) favourable beyond a calibrated floor, with a positive mean** (owner, 2026-11-07; was "positive on all five"; ASS-007 Amendment 9, `tools/power_plan.py` `kofn_verdict`). The floor is the smallest one, never below 0, at which a change with no effect passes at most alpha (0.05, split over the stage's registered comparisons). Record null and negative results honestly.
- **When a change needs more compute:** reduce model size, then streams, then
  stepping rate ([ADR-005](docs/decisions/adr-005-compute-pressure-order.md)).
- **Streams may observe one another** within the limits of ADR-001 and ADR-002
  ([ADR-006](docs/decisions/adr-006-streams-may-observe-one-another.md)).
- **Two layers of change:** blocks ([GOV-009](docs/governance/gov-009-implementation-plan.md)) first, then the relationships between them ([GOV-010](docs/governance/gov-010-relational-implementation-plan.md)); a relationship is built once both blocks **exist**, before either is promoted. **Two test types, both A/B:** T1 tests blocks, T2 tests with and without the relationship ([GOV-010](docs/governance/gov-010-relational-implementation-plan.md) §4A).
- **Work one difference at a time** (one package per change; each A/B changes one thing, apart from declared minimal wiring). **The implementation plans now exist** ([GOV-009](docs/governance/gov-009-implementation-plan.md), [GOV-010](docs/governance/gov-010-relational-implementation-plan.md)); their **scope was approved by the owner on 2026-10-21**. **Do not change code until the owner issues the first instruction.** The target game is Minecraft (checkpoints: progress, survivability, thrivability, set later); see ASS-007 §15. Development evidence is not program evidence ([ASS-007](docs/assurance/ass-007-adaptability-evaluation-protocol.md) §14.1).
- **Build status (2026-10-21):** both plans are BUILT BUT UNTESTED in build-only mode. Every new behaviour is behind a default-OFF switch; nothing has been run, tested or promoted. Records: [GOV-011](docs/governance/gov-011-execution-record-gov-009.md), [GOV-012](docs/governance/gov-012-execution-record-gov-010.md) (they list the tests, mock runs and A/Bs still to do). The next step is testing, at the owner's instruction. **Superseded as a status statement** by the Testing-queue bullet below (2026-10-22 onward): the testing phase has begun on `main`, and no behavioural claim exists yet.
- **Testing queue (2026-10-22):** all A/A, T1/T2 and categorical testing is scheduled unattended on `main` by `tools/campaign.py` ([ASS-013](docs/assurance/ass-013-unattended-test-campaign.md)); its own contracts are `tests/campaign/_campaign_smoke.py`. The categorical system tests (CS-0..CS-2, `tests/run_all.py categorical`, [ASS-012](docs/assurance/ass-012-categorical-system-testing-protocol.md) §8) found 28 unfixed defects on their first run ([ASS-014](docs/assurance/ass-014-categorical-harness-first-run-findings.md)); two of them (F-13, F-24) invalidate queued A/Bs until fixed. Add a new test or arm there, not by hand-starting runs. **Tests are queued on `main`, not run on the development machine (owner, 2026-10-23), EXCEPT as local pre-flight (owner, 2026-10-29): see the next bullet.** The 24 corrections to the ASS-014 findings ([GOV-015](docs/governance/gov-015-corrective-plan-categorical-findings.md)) are in the code but unverified until the queued `gov015_tests` stages finish.
- **Local pre-flight runs (owner, 2026-10-29), amending the rule of 2026-10-23.** The owner allows suites to be run on the development machine (a) before a NEW short suite is staged and (b) for any other existing suite that runs fast on CPU (about a minute or less), provided it keeps its accuracy and relevance and the run is recorded. The purpose of the old rule stands: **evidence for a decision, a pilot, an A/B or a behavioural claim comes from `main` only.** A local run is a pre-flight: it finds defects of the test or of the code cheaply before a queue slot is spent, it does not replace the run on `main`, and a local pass is necessary, not sufficient. Conditions: the repo venv with `PYTHONPATH=.`, CPU only (the world model diverged on `mps`, CLAUDE.md section 10); nothing on `main` is started, stopped or touched for a pre-flight; no trainer, no pilot, no long run; known differences between the Mac and the host are respected (no `flock`, so `_incident_bundle_smoke` contract I is red on the Mac; `crafter` and some environments may be absent; the torch build differs), and a result that depends on them is read with that in mind; every run is recorded with its date, command, wall time and outcome in the register of [ASS-013](docs/assurance/ass-013-unattended-test-campaign.md) section 9, and a failure is recorded with its cause before it is fixed. First use 2026-10-29: the four new world-model suites, the registration suite and the unit and contract tiers; they found two test defects (one of them the unstaged layout migration moving `host_hardening.sh`) and showed that the unit tier and the contract tier pass on the grouped layout apart from the known Mac red.
- **Entry point renamed (2026-10-25):** the trainer's entry script is `scripts/run.py` (was `run_minecraft.py` in the repo root; it was never Minecraft-specific). The frozen campaign code on `main` still has the old name and is not changed; `tools/campaign.py` matches both. Older docs and audits keep the old name as history.
- **WP-20, predictive-coding core (2026-10-25):** `world_model.core: pc` swaps the RSSM's amortised posterior for an iteratively settled, precision-weighted one whose prior, posterior and top-down networks learn by LOCAL Hebbian-form updates (`world_model/predictive_coding.py`; the encoder, GRU, decoder and heads still use backprop; `pc_learning: backprop` is the ablation); `rssm` stays the default and **both stay in the tree until the comparison returns** ([ADR-007](docs/decisions/adr-007-two-selectable-world-model-cores.md), [RES-010](docs/research/res-010-predictive-coding-core.md), [GOV-016](docs/governance/gov-016-predictive-coding-core-plan.md), [ASS-019](docs/assurance/ass-019-predictive-coding-core-comparison-protocol.md)). Built; status as of 2026-10-28 (details in GOV-016 sections 11c to 11j): `pc_tests` passed after contract G was corrected (the contract was wrong, not the rule); **the pilot gate FAILED twice** (attempt 1: G2, G3, G4; attempt 2, arms p2a/p2b: G3 reconstruction 2.1-2.2 x the RSSM's and G4 acting time 3.2-4.9 x; the first open-loop failure was largely measurement noise, so the failures that stand are reconstruction and cost); a faster learning rate collapses the latent, so slow learning is not the main problem; the generative head's local rule does not converge (diagnostics `pc_pilot3_diag`, `pc_pilot4_diag`); **the PC arm's boot failures were a launcher defect, not the core** (`tools/eval_run.sh` `alive()` used a basic regex with an alternation and could never match the renamed entry point, so a healthy agent was reported as never coming up; fixed with `grep -E` and `tests/campaign/_launcher_alive_smoke.py`, staged 2026-10-28, GOV-016 11k and 11l; the re-check `pc_boot_check3` and the live-loop test `pc_loop_tests2`, on a CartPole harness because `crafter` is not on the host, both PASSED on 2026-10-29 with `pc_launcher_tests`: the PC core runs in the real loop, the arm boots, and the boot block on the A/B is released, GOV-016 11m); a smaller step clip did not help the head (H-sat rejected, 11k) and a larger one (`pc_pilot5_diag`, 11m) unpins the head and lowers its error but reconstruction does not follow (0.041 against the RSSM's 0.018, KL at its floor), so the gate is unchanged and still failed twice. A pilot pass would only license the five-seed A/B; the RSSM stays the default until that returns (GOV-016 11h). `t1_wp20_pc_core` stays blocked.
- **GOV-015 follow-up (2026-10-26):** the re-run of the red categorical scenarios found one real code defect (WP-8 scored a curriculum context change as lost progress; fixed by `CompetenceController.note_context_change`, [GOV-015](docs/governance/gov-015-corrective-plan-categorical-findings.md) section 9.7) and test defects in the rest; `gov015_verify` confirmed the fix (new green, old red) but five categorical scenarios and a contract-tier traceback stayed red; causes found (macOS `._*` files left in the staged trees by `tar` made a source-walking scenario read a binary stub; two scenarios whose `brk` flag did nothing; two test edits of mine), fixes made and unverified, `gov015_diag2` queued ([GOV-015](docs/governance/gov-015-corrective-plan-categorical-findings.md) sections 9.9 and 9.10). **Staging rule: `COPYFILE_DISABLE=1` for every `tar`, and copying `tools/campaign.py` into the frozen `code/` changes the evaluator's recorded hash (re-sync it).** The telemetry suite was red because two tools shared the name `tools/learning_report.py` (the per-segment one is now `tools/segment_report.py`; GOV-015 section 9.12). **The WP-20 arm did not boot in the real trainer** (`pc_boot_check` ended `done` while its record said `FAIL exit code 3`; GOV-016 section 11g): read a stage's record, not only its status; `pc_boot_check2` is queued with the logs kept. The older failed stages are reviewed in ASS-017 section 8.
- **Cluster and AIOps program (2026-10-28):** containerization, a Kubernetes cluster and a read-only budgeted AIOps observer are PROPOSED and partly scaffolded, not installed ([GOV-017](docs/governance/gov-017-cluster-and-aiops-proposal.md), [GOV-018](docs/governance/gov-018-cluster-and-aiops-implementation-plan.md), [ADR-008](docs/decisions/adr-008-cluster-orchestration-and-observer-boundary.md), [ASS-021](docs/assurance/ass-021-cluster-and-aiops-acceptance-plan.md); what exists and what was checked is the register [ASS-022](docs/assurance/ass-022-cluster-implementation-findings.md), code in `developmental_ai/cluster/`, manifests in `deploy/kubernetes/`, suites `tests/infra/_cluster_*_smoke.py`). It is inactive and opt-in: it touches no live training and the campaign still owns the host (ASS-022 CL-07). The owner installs Kubernetes personally ([OPS-011](docs/operations/ops-011-owner-led-kubernetes-installation.md)). Its short suites are the one exception to "tests run on `main`" (GOV-018 section 9). Paid API use stays off until CL-10.
- **World-model improvement plan (2026-10-28):** a review of the RSSM math ([RES-011](docs/research/res-011-world-model-math-critique-and-human-like-options.md): the dynamics KL term is clamped by free nats against its own docstring, per-variable floor, no uniform mixing, a noisier sampler) and seven switchable packages WP-21 to WP-29 (KL repair, JEPA-style latent target, settling on it, learned precision, time hierarchy, agency and object measurements) are PROPOSED only: [GOV-019](docs/governance/gov-019-world-model-objective-and-structure-plan.md), [ADR-009](docs/decisions/adr-009-world-model-changes-are-selectable-options.md), [ASS-023](docs/assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md). **WP-21 (the KL repair: five default-off `world_model` keys `kl_dyn_floor`, `kl_rep_floor`, `kl_rep_free_nats`, `unimix`, `z_sampler`) and the calibration measurements (`tools/wm_calibration.py`: sampled-versus-argmax error, best-of-N, dispersion, prior drift, reliability) were BUILT 2026-10-29, untested; STAGED 2026-10-29 in the FLAT layout `main` still has (snapshot `72a68ac514f4`, campaign code hash `6617f1eb72b8`) and queued: `wm21_tests` -> `wm_calibration_base` -> `wm21_pilot` (GOV-019 sections 11a and 11b); the grouped test layout is still local.** The open-loop numbers in every pilot so far are argmax rollouts (RES-011 M-9). **Owner decisions 2026-10-29:** keep the RSSM (no TD-MPC2 swap); WP-22 aims at latent-space prediction with NO pixel decoder inside the RSSM (modes `aux`, `lead`, `free`, each gated): BUILT 2026-10-29 behind `world_model.latent_target` (default off; write `mode: "off"` quoted, an unquoted `off` is the boolean False in YAML), untested, staged in the flat layout (snapshot `8f56b64344a9`) and queued as `wm22_tests` -> `wm22_pilot` (GOV-019 section 11c; arms `22aux`, `22lead3`, `22lead1`, `22free`, falsifier `22free_nog`); **The first run of the WP-21/22/29 suites on `main` (2026-10-29) failed on three TEST defects (a bit-exact one-hot, a falsifier margin, a registration check from 28 Oct) while the WP-22 suite passed completely; corrected, new ids `wm21_tests2`/`wm22_tests2`/`wm29_tests2` staged (snapshot `4269eb3be44e`); the pilots wait for them and no pilot has run (GOV-019 11f).** **WP-29 (anchored forward-backward consistency: a reverse model trained from the REAL end state, and a loop from the real start through the prior and back through the FROZEN reverse model, scored against real states; `world_model.anchored_cycle`, default off) was BUILT 2026-10-29, untested, staged (snapshot `2a5e1ee62d07`) and queued as `wm29_tests` -> `wm29_pilot` (GOV-019 section 11d; RES-011 4.7; falsifier arm `29cyc_unfrozen`; inverse-head-removed diagnostics `29noinv`, `29cyc_noinv`).** WP-28 confidence scores are OUTPUTS ONLY (no policy gate, no safety trigger, no imagined-reward penalty; ADR-009 9): BUILT 2026-10-29 behind `world_model.confidence` (default off; stop-gradient everywhere; judged by the measure C7), untested, **NOT staged on `main`** (stages `wm28_tests`, `wm28_pilot` exist only in the local `tools/campaign.py`, about 1.7 host-hours when staged; GOV-019 section 11e). Each package is default-off, one difference per stage, and WP-20 is unchanged.
- **Results read on 2026-10-30 (details: GOV-019 11h, ASS-013 section 10, ASS-023 Result 1 and Amendment 6, GOV-015 9.18).** (1) **Every T1 and T2 checkpoint record is empty** (all 14 T1 and the finished T2 read "Seeds scored: []", "no claim": the checkpoints `first_kill/pickup/exit` are never reached by any A/A run, the rest are true at entry) — **known since 2026-10-22 (ASS-015/016) and never acted on; the records were first opened on 2026-10-30. The runs are NOT lost**: their kills/items/deaths are in the kept run logs, recovered by `tools/descriptive_counts.py` ([ASS-024](docs/assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md)): across 108 comparisons the 17 changes show nothing beyond chance (16 |z|>=2 as scored, 4 after removing the offset of the shared T1 baseline, ~5 expected), and five seeds can only show effects above ~30 % (kills), 15 % (items), 10 % (deaths). An empty analysis is now flagged EMPTY in the campaign log and `CAMPAIGN_STATUS.md`; `an_descriptive` reports on `main`. `rw5`/`rw7` (20 h) remain queued; the owner has not decided whether to keep them. (2) The corrected world-model suites are green. **Baseline calibration of the unchanged model: under-dispersed (dispersion 0.164), not drifting (drift ratio 1.26); the weakness is the one-step prior (about 21 nats of prior-versus-posterior divergence), not compounding error.** (3) **Run-to-run noise is about +-5 % (10 % end to end) in open-loop error and +-1 % in z-info**; pilot differences below about 10 % / 3 % are noise. (4) `wm21_pilot`: all five arms pass the gates; only 21d (st_probs sampler) moves something beyond the noise (z-info -19 %). `wm22_pilot`: no gated arm passes (every arm 24 to 28 % over the cost limit) and **the guard-off falsifier did not collapse, which stops the package until the protocol is amended**. `wm29_pilot`: crashed at the fifth arm on a defect of mine (an overlay key collided with an explicit argument), fixed and re-queued as `wm29_pilot2`; the first four arms show no effect distinguishable from noise at +9 % cost. (5) The CT-03 deliberate break was redefined as "the finiteness guard removed" and verified locally (`gov015_verify4` queued). **Local pre-flight is now routine (ASS-013 section 9): run the fast suites before staging.**
- **Corrective items (2026-10-22):** after the AB-00 interim analysis ([ASS-015](docs/assurance/ass-015-ab00-interim-analysis.md)) the owner chose source diversity (WP-6), the F-13/F-04 repairs and a fresh-control arm; plan, predictions and execution record are [GOV-014](docs/governance/gov-014-corrective-plan-after-ab00.md). The metric change and the random-policy reference were declined.
- **Corrective report review (2026-10-30):** GOV-019 section 11i records optimizer/RNG interference from detached diagnostics, the `free` decoder bypassing checkpointing, a WP-22 verdict ignoring its required falsifier stop, and missing/malformed campaign analysis JSON being marked done. Fixed locally; new suites `tests/world_model/_wm_report_regressions_smoke.py` (13) and `tests/campaign/_campaign_report_smoke.py` (5) pass with the related suites (ASS-013 section 9). Not staged or run on `main`; no default promoted. Earlier reverse-control noise and `free` memory interpretations require new host evidence. ASS-024 section 9 retains the empty-instrument/shared-baseline protocol gaps.
- **Corrective host queue (owner, 2026-10-30):** the fixes of GOV-019 11i are staged in the NEW immutable `wmfix_20261030_code` tree (manifest `68de61ddf74c7`), and 20 `wmfix_20261030_*` stages are persisted on `main` (GOV-019 11j; ASS-013 section 11; ASS-023 Amendment 7). Short CPU/CUDA checks first, then controls and five 9000-step model replicas; two-hour behavioral seeds are conditional on model evidence, instrument feasibility and a new ten-pair A/A. Maximum estimate 98.9 h if every gate opens. The external versioned driver `driver_wmfix_20261030/tools/campaign.py`, selected by a systemd override, preserves old frozen/evaluator hashes and reattaches the running diagnostic. Use that driver for status/resume; no new result or promotion yet.
- **RSSM recommendations program (owner, 2026-10-30):** all 15 recommendations from two reviews are implemented as isolated default-off `world_model.experimental` packages ([GOV-020](docs/governance/gov-020-rssm-experiment-program.md), [ASS-025](docs/assurance/ass-025-rssm-experiment-protocol.md), [ASS-026](docs/assurance/ass-026-rssm-experiment-implementation-findings.md)). New local suites pass 24 + 11 tests; existing fast relevant suites pass (ASS-013 section 9). Snapshot `rssmexp_20261030_code`, manifest `909a910ca794`, has **119 persisted stages, all pending at 23:01:05 UTC**. Latest active driver is **`driver_rssmexp_20261030/tools/campaign.py`**, superseding the operational driver selection in the previous bullet while retaining every earlier stage/snapshot. Restart reattached the same `wmfix_20261030_model_s2` PID/attempt. Exact plan/receipt are `experiments/rssmexp_20261030/`. Fresh per-comparison baselines, ten new confirmation seeds, fixed-family inference, explicit mechanism/cost gates and valid instrument/new A/A precede any design decision. 708.8 h is the fully conditional estimate; no new result or promotion. E13/E15 are engineering-only. Experimental growth/combinations are refused. RES-011 section 9c / GOV-019 11k correct the earlier theory claim: DreamerV3 floors both KL terms; removing the dynamics floor is an ablation, not a required repair.
- **RSSM runtime amendment (owner, 2026-10-30 local):** ASS-025 Amendment 1 / GOV-020 section 5 / ASS-026 section 5 replace the wholly unstarted 119-stage RSSM program with **26 `rssmfast_20261030_*` stages**, preserving all 15 features, ten confirmation seeds and full continuing-run budgets. Shared fresh controls in fixed waves of <=4 features, logical futility, deduplicated checkpoint queries and CPU reporting overlap reduce the conditional estimate **708.8 -> 476.98 h (~32.7%)**; no concurrency speedup is credited before its queued benchmark. Timing/VRAM decisions use discarded isolated cost probes; real-time agents stay serial. Latest selected snapshot is `rssmfast_20261030_code_v2` (manifest `499c709d78b1`); **active driver is `driver_rssmfast_20261030_v2/tools/campaign.py`**, superseding operational selections above. Read-back 2026-10-31 01:42:12 UTC: 26 pending, original 119 retained as superseded, same corrective S4 PID/attempt reattached. A deliberate scoring failure initially aborted peers; fixed per-arm, preserving strict instrument/A/A gates, in immutable revision 2. Final new suite: 19 PASS; original program/mechanism/campaign suites PASS (ASS-013 section 9). Ten-seed power wiring fixed. No new learning result or promotion. Plans/receipts including revision 1 are in `experiments/rssmfast_20261030/`. CPU-node aliases unavailable; no Kubernetes/remote worker deployment performed.
- **Revision 3 and owner stop/start (owner, 2026-10-31):** the `rssmfast_20261030` program stopped at `data_check` on a false alarm before any comparison: ViZDoom rewrites `_vizdoom.ini` in its working directory when it closes, and that file was on the snapshot checksum list (ASS-026 RX-20). **Active: snapshot `rssmfast_20261031_code` (manifest `05dad1a6d092`), driver `driver_rssmfast_20261031/tools/campaign.py`, 27 stages pending, superseding the driver selections above.** New stage `rssmfast_20261031_dryrun` runs the real path before any screen and is never evidence (ASS-025 Amendment 2). **Stop and start the tests with `bash /workspace/experiments/campaign_20261022/campaign_ctl.sh status|stop|start|stop-after`** (ASS-013 section 14): `stop` costs only the interrupted seed's progress, and survives a reboot. Both have now run live (ASS-013 section 14; stop took 35 s). Results read: `21d` 1.026 x base sampled error (worse), `29cyc` 1.009 x (no effect), WP-22 still stopped (GOV-019 11l); `rw5` nothing beyond chance (ASS-024 section 10). Also fixed: logs destroyed by a power cut 2 s after compression (RX-21), command stages failing permanently after a host restart (RX-22; the host has had five abrupt restarts in ten days, cause unknown), supervisors stranded in deleted directories (RX-23), a status report that hid all of this (RX-24), and the categorical chain still waiting on a test from 23 Oct (GOV-015 9.19). **Open, for the owner:** about 385 of the 478 h need `first_exit`, which has never fired (RX-25), (replacement criteria measured from A/A runs: ASS-024 section 11, not adopted). **Policy entropy (corrected 2026-10-31):** about 90 to 91 % of uniform, not 97 % (that was the action histogram). It falls steadily but does not build up or earn more; the reward does hold an action signal, and the leading hypothesis is critic noise in the advantage, untested on `main`; the reward itself pays for turning, not play (ASS-003, Result of 2026-10-31). On `main`, `/tmp` is a small tmpfs, so run staged suites there too: it found two test defects the Mac could not.
- **Combined learning review and queue hold (owner, 2026-11-01):** two independent reviews merged into one catalogue ([RES-012](docs/research/res-012-combined-learning-hypotheses-catalogue.md)), designs ([RES-013](docs/research/res-013-learning-loop-component-designs.md)), plan WP-30 to WP-61 ([GOV-021](docs/governance/gov-021-learning-loop-repair-plan.md)), ladder protocol ([ASS-027](docs/assurance/ass-027-learning-ladder-protocol.md)), findings and queue record ([ASS-028](docs/assurance/ass-028-learning-review-findings-and-queue-record.md)), proposed decisions ([ADR-010](docs/decisions/adr-010-learning-evidence-is-read-bottom-up.md), [ADR-011](docs/decisions/adr-011-innate-capacities-and-diagnostic-reward.md)), target structure ([ARC-010](docs/architecture/arc-010-target-learning-loop.md)). **ADR-010 and ADR-011 Accepted (owner, 2026-11-01); GOV-021 section 11 is built behind default-off switches, pre-flighted (ASS-013 section 16) and queued; no result yet and no default changed; every later package waits for the owner's instruction naming it.** Read from code and logs, not yet tested: dreams and the "disagreement" bonus run the sampler in eval mode (argmax), the dream trust gate is latched closed (6 nats against 19 to 25), each KL nat costs about 53 x less than in DreamerV3, the episodic scale cancels sustained pay, and E06 fails its own guard if it works. **Queue: active driver `driver_lrn_20261101c/tools/campaign.py`, snapshot `lrn_20261101_code_v2` (manifest `6a2a1f77fa16`), superseding the driver selections above; the first test stage failed on three test defects the Mac could not show (ASS-013 section 17). Order: first RSSM screen, `lrn_20261101_tests2`, the rest of `lrn_20261101_*`, the other three screens, the battery on their checkpoints, then the queue stops itself. A new driver directory must repoint its `scripts/campaign_start.sh`, which carries the driver's path. `t2_rw7_motivation` read nothing beyond chance (ASS-024 section 13). **Read 2026-11-01 (one seed; ASS-023, Result of Amendment 8): effective rank cannot see a complete collapse (rank 118 at 0.003 nats, std 0.0028), so watch z-info and spread; open-loop error is lowest in the arms with the least information, so it is not evidence of a better model.** Confirmations, instrument, A/A and behaviour waves are blocked in the driver (ASS-028 section 8), so `start` is safe.** A persistent cron hold was refused by the permission system earlier and is not needed now.
- **Energy-based models and critic probes (owner, 2026-11-01):** the TEM paper does not fit as a world model (images only, pretrained VAE and DINOv2, Langevin cost, continuous latents); no energy component is proposed. Local probes, not evidence, in [RES-014](docs/research/res-014-energy-probes-and-critic-noise.md): three energy probes failed; **reported EV is self-referential (a critic at -0.285 on fresh returns reported +0.933), so the live 0.93 proves nothing**; **live advantages already use values frozen at act time, so WP-37's `lagged` is close to `current`**; KL surprise was at chance on a new map (AUROC 0.486) on a weak 302-step model, to repeat on a host checkpoint.
- **PPO review and first online results (owner, 2026-11-02): [RES-015](docs/research/res-015-ppo-investigation-and-policy-improvement-register.md) is the central list of policy-learning improvements (IMP-nn); add there, nothing there is built or run.** Final `diag`, three seeds (ASS-027 Results; **an earlier partial reading that "the reward is the first gap" is withdrawn**): paid beats random on the trained map (score +20 %, items +40 %, kills +16 %, all seeds) and not on unseen maps (target kills 404, 516, 243 against 247, 408, 323); P-33a not met. **The normal agent's income is flat and equals a random policy's** though its action mix shifts, so whether the reward or the learner is the first gap is open (proposed test IMP-08). **Pooled target kills are 86 to 98 % one map (MAP32, 2 streams; random alone 228 to 401), half of deaths are MAP31 (9 s lives), and `descriptive_counts` mechanism columns include source rows, so read behaviour per map and within the budget (PF-15, PF-17, ASS-024 section 14).** Entropy and I(S;A) move the same in paid and normal arms, so **they are not signs of learning**. Read from code, not confirmed live: the policy acts on a sample from a 34-nat prior (`lookahead_latent`), and the battery probes the posterior, not that input. M-07 and `ev_before_fit` have defects (PF-07, PF-08). Rate pilot results and scored predictions: ASS-027 Results; sensitivity to the action tripled and follows `dyn_scale`, nothing else improved, and low rates were not reached by the controller.
- **RES-015 first named items (owner, 2026-11-02):** IMP-01 to 10, including the new IMP-09, are BUILT behind default-off switches and QUEUED as `pol_20261102_*` ([GOV-021](docs/governance/gov-021-learning-loop-repair-plan.md) section 16, [ASS-013](docs/assurance/ass-013-unattended-test-campaign.md) section 18): **active driver `driver_pol_20261102/tools/campaign.py`, snapshot `pol_20261102_code` (manifest `642858795edf`), superseding the driver selections above;** order: `w2` screen, the 15 stages, `w3`, `w4`, `report`, `battery_screens`. A 14-minute dry run holds every long stage. No learning result yet. **KILLCOUNT does not measure the agent: a uniform policy with firing removed scores kills on every map tested, and more on MAP32; HITCOUNT and DAMAGECOUNT read 0 without firing, so read and pay those (RES-015 PF-18; local, repeated on `main` by `pol_20261102_kills`).** Read behaviour with `tools/policy_bench.py`. Per map, no kept A/B raised items on the maps that have items (ASS-024 section 15). **The normal agent is taught by one term: episodic novelty 85 % of pay, imagination 13 %, learning progress 1 %, and a uniform policy earns the same (RES-015 section 3.7).** The owner's hypothesis that curiosity cannot help before the agent understands is tested by IMP-09 (RES-015 section 3.8). **Revision 2 (owner, 2026-11-02, 08:04 UTC): the dry run passed but showed the fire grade's aim bin reading the screen's left edge (RGB24 width taken from the colour axis), so the graded stages (`input`, `bench_*`, `understand_*`) now run from snapshot `pol_20261102_code_v2` (manifest `19c0011d31cf`) behind a new `pol_20261102_tests_v2`; active driver `driver_pol_20261102b/tools/campaign.py`, superseding the one named above (ASS-013 section 18).** **Lives that build on each other (owner, 2026-11-02): IMP-39 to IMP-43 BUILT behind default-off switches (persistent episodic memory, a lifetime familiarity multiplier, a boredom and a surprise explore drive with time-shifted controls, a per-life evaluator line) and QUEUED as `pol_20261102_nov_*` from snapshot revision 3 (`pol_20261102_code_v3`, manifest `72fdc31ceb45`), after `null`; **active driver `driver_pol_20261102c/tools/campaign.py`, activated 16:42 UTC, superseding the driver selections above** (RES-015 section 3.9, GOV-021 section 17, ASS-027 Amendment 3). **Revision 4, same day:** two staging and telemetry defects of mine were found by the dry run (the overlays were never written; the summary lines were keyed on a counter reset every segment). Both are fixed, and `novelty` now runs from `pol_20261102_code_v4` (manifest `34077fc86990`) behind `nov_dryrun_check_v4`. **Revision 5 (22:58 UTC):** that dry run showed the surprise rule firing on 0 of about 1,000 probes, because it read the clipped imagination bonus. It now reads the unclipped uncertainty ratio, with the reward unchanged. `novelty` restarts from `pol_20261102_code_v5` (manifest `31e5173c0a73`) behind a 20-minute surprise dry run that must spike. **Active driver `driver_pol_20261102e/tools/campaign.py`, superseding the ones above** (ASS-013 section 18). A dry-run check must ask for the effect itself, not only its log line. **`novelty` read 2026-11-04 (three seeds, all on MAP01, no exits; ASS-027 Results):** only the lifetime multiplier moves behaviour: it covers the map faster and deals two to three times the damage, but dies about twice as often. Persistent memory changes neither pay nor reach. Neither explore drive beats its time-shifted control. Lives do not build. P-IMP-42 met, P-IMP-39 to 41 not. **Revision 6 (owner, 2026-11-04): IMP-44 to IMP-46 BUILT behind default-off switches and QUEUED after `report`.** These are the agent's own predicted remaining life (`life_value`, `core/life_value.py`), pain as the plain difference of its log, and fear: a drop foreseen in the world model's imagined futures. All of it is universal. A death is the game's own end-of-life flag, and nothing names a cue. Also queued: the walking distance to the exit and whether USE could reach the switch, on each `doom life:` line (`environments/doom_map.py`, evaluator only). They run from `pol_20261102_code_v6` (manifest `6dcb959c95d5`). **Active driver `driver_pol_20261102f/tools/campaign.py`, superseding the ones above** (RES-015 sections 3.10 and 3.11, GOV-021 section 18, ASS-027 Amendment 4, ASS-013 section 18). **Owner ruling: no surprise-times-agency drive and no hard-wired cue (such as "red flash = pain"); only universal, learned signals.** MAP01's exit is one switch, about a 38-cell walk from the start, 4.5 cells in a straight line. The drive never raises the reward; it changes what the agent tries, and PPO rows carry an importance weight.** **IMP-04 read: the policy's sampled input is noisy (a sampled class is the prior's most likely 31 % of the time) but probes lose nothing on it, on 3,000-step models, so PF-01 reads smaller than first claimed (ASS-027 Results).**
- **Brain portability across games (owner, 2026-11-04; [ASS-029](docs/assurance/ass-029-brain-portability-across-environments.md)).** Run on an owner-provided VM for at most three hours (an exception to "evidence from `main`"). The container had 6.8 cores and 47 GB, not the host's 256 cores and 1.5 TB; that cost wave 2 to the OOM killer.
  - **What was tested.** One saved brain carried across six small gym games, each played from its picture only through a files-only game interface (`environments/gym_pixels.py`, `configs/games/gym/`), with the harness `tools/brain_portability.py` and the regression suite `tests/environments/_brain_portability_smoke.py`.
  - **Proved for those games.**
    - The composed learning config is identical in every game (P1).
    - The brain has one shape in every game, at tiny and at small (P2).
  - **Found and fixed.** F-1: a template (WP-16) game could not start the real trainer.
  - **F-2: by default the brain does not move whole.**
    - At every relaunch, in the same game too, the reward-fitted parts are reset: the world model's reward head, the curiosity model and the dream actor.
    - At a change of game, the policy's head, critic and optimiser are reset too, because the reward fingerprint lists the games.
  - **The fix.** A default-off switch, `loop.portable_brain`, plus the gated resume components `curiosity_full` and `dream_actor_full`. With them, every learned entry moves bit for bit (P3), and a changed reward still drops those parts.
  - **Growth.** Growth to a larger size is exact (P5, 4 of 4). G-1, cause open: after a growth, the Adam moments of three grown tensors do not survive the resume.
  - **Learning continues and forgets.** The brain keeps learning after every move except FrozenLake's short leg, and forgets the first game by a factor of 2 to 3.5 (P4).
  - **Transfer.** A toured brain predicts an unseen game 6 to 12 times better from its first frames (P6, one seed, descriptive).
  - **Not done.** No default changed. Results are in ASS-029.
  - **Result 3 (local follow-up, 2026-11-04; [RES-016](docs/research/res-016-forgetting-and-lifelong-memory.md)).**
    - **G-1 is a harness reading, not a loss.** After a growth with `expand_optim`, the policy's Adam moments are widened at resume by design, and they equal that widening exactly. P5 passes re-read.
    - **The FrozenLake leg is under-trained:** 1 to 2 world-model blocks per leg, and the shortest leg.
    - **P6's FrozenLake end favours the fresh brain,** whose first leg trains 5 to 7 x more for a reason not yet found.
    - **Forgetting is far worse than the VM showed:** CartPole's error rises 33 to 60 x after one dark game. Carrying the replay roughly halves that.
- **Lifelong memory (owner, 2026-11-04; [GOV-022](docs/governance/gov-022-lifelong-memory-plan.md), [ASS-030](docs/assurance/ass-030-lifelong-memory-protocol.md)).**
  - **The problem.** The replay on `main` is a RAM ring of about 45 minutes per stream, overwritten oldest-first, so an old game is gone within the hour.
  - **Built.** `world_model.lifelong_memory` (default off; `world_model/lifelong_memory.py`) adds the owner's five parts, each its own switch:
    1. a lossless compressed disk store (14 to 95 x on gym frames);
    2. tiers, with 25 % of every world-model batch drawn from the store;
    3. reservoir retention (fifo is the control);
    4. informative retention: repeats refused at the door, and same-age eviction by uniqueness x surprise with a noise guard;
    5. a latent archive of evicted chunks as posterior codes, rehearsing the dynamics only, retired as the codes drift.
  - **The one hook** is a tap in `ReplayBuffer.add`, so every stepping body feeds it.
  - **Tested.** Suites `tests/world_model/_lifelong_memory_smoke.py` (26 contracts) and `_lifelong_memory_loop_smoke.py` (the real trainer). Four code defects were found by the contracts while building (GOV-022 section 4).
  - **Queued on `main`.** Revision 7: active driver `driver_port_20261104/tools/campaign.py`, snapshot `port_20261104_code` (manifest `7fbd0b772484`), superseding the driver selections above.
    - Stages `port_20261104_tests`, `_replicate` (ASS-029 on `main`), `_forget` (eight arms x three seeds) and `_report`, right after `bench_paid`.
    - About 4 CPU hours (ASS-013 section 19).
  - **Young models' codes drift fast** (12.5 % agreement within one leg), so the archive is expected to matter only later in life.
- **STEPPING-BODY DEFECT, found and fixed locally 2026-11-04 ([RES-016](docs/research/res-016-forgetting-and-lifelong-memory.md) section 3.5; ASS-029 Result 3, addendum).**
  - **Cause.** IMP-39 to IMP-42 reused `self._lifelong`, the lifelong-mode flag `run()` reads to choose the body, for the IMP-40 novelty object, and set it to `None`.
  - **Effect.** Every run with IMP-40 off stepped the EPISODIC body `_run_episode_parallel`, plus a world-model block per episode on the acting thread.
  - **Where.**
    - On `main`: snapshots `pol_20261102_code_v3` to `_v6`, and `port_20261104_code`.
    - Not revisions 1 and 2 (`input`, `bench_*`, `understand_*`, `kills`, `mixes`, `null` are unaffected).
    - The `pain` arms all have IMP-40 on.
  - **What it confounds.** The `novelty` P-IMP-40 comparison (ASS-027, note of 2026-11-04), and every ASS-029 learning signal.
  - **The fix.** The object is now `self._lifelong_novelty`. `tests/loop/_lifelong_body_smoke.py` has a falsifier. **`self._lifelong` must only ever be the bool.**
  - **On `main`.** The v1 waves finished on the defective body. The corrected `port_20261104_*_v2` waves are **ACTIVE and queued (revision 7c, 2026-11-05 08:43 UTC)**: driver `driver_port_20261104c`, snapshot `port_20261104_code_v3` (manifest `9eddff083467`; v2 plus the robust report only), superseding the driver selections above. Order: `tests_v3`, `rereport_v1`, `tests_v2`, `replicate_v2` (8.6 h), `forget_v2` (3.9 h), `report_v2`, after `bench_floor` (ASS-013 section 19).
  - **The `_v2` waves TRAINED NOTHING (2026-11-05; ASS-029 Result 5).** Every leg's held-out error was exactly unchanged: a 256-iteration test leg queued ONE background world-model block at the composed cadence (250) and was measured before the async trainer published. Plus two OOM kills at four jobs. **Revision 7d is ACTIVE (19:56 UTC):** driver `driver_port_20261104d`, snapshot `port_20261104_code_v4` (manifest `53c8071a4eaf`), superseding the driver selections above; the harness trains synchronously every 32 iterations (`PORT_WM_EVERY`, `PORT_ASYNC_WM`), waits for a background trainer (`settle_wm`), flags `trained` per leg, the report marks any arm with an unchanged leg INVALID, three jobs at a time. `tests_v4`, `replicate_v4` (6 h), `forget_v4` (2.5 h), `report_v4` run after `understand_first`. **Lesson: a measurement that does not move at all is a broken instrument, not a result; check that a leg changed anything before reading it.**
- **Portability results on `main` (read 2026-11-05; ASS-029 Result 4, ASS-030 Result 2; v1 = the episodic body).**
  - **Mechanical: holds.** P1, P2 pass; portable shifts 30/30 + 6/6 lossless, falsifier 36/36; growth P5 5/5 (≤ 2e-6). The default arm fails P3/P5 exactly as F-2 predicts.
  - **The body shows in the numbers:** one world-model block per EPISODE, so FrozenLake legs trained 133k frames and Acrobot 4k (32 x). Read every cross-game learning number against the report's budget table.
  - **Open (H, untested): loss of plasticity.** A toured brain stalls on FrozenLake at ~0.06 (fresh: 0.001) and ends worse than a fresh brain on 4 of 6 unseen games despite starting better.
  - **Forgetting arms cannot be told apart:** CartPole ends 2.4 to 3.0 x worse than after its own leg in EVERY arm, including the ones that keep every frame. F-P2/F-P3 not met as scored, but the scored measure is unusable.
  - **Measure fix:** the harness's `mean_retention` explodes on small gains and scored the last game as 1.0. `tools/portability_report.py` adds robust measures (≥ 10 % gain, never the last game, end / learned, budget), with contracts `tests/environments/_portability_report_smoke.py`. Predictions for `_v2` are written in ASS-029 Result 4 and ASS-030 Result 2.
- **Test-campaign board (owner, 2026-11-04; [ASS-013](docs/assurance/ass-013-unattended-test-campaign.md) section 20, [OPS-004](docs/operations/ops-004-monitoring.md)).** Grafana **SkyBot Tests** (uid `skybot-tests`) on the monitor host shows the campaign ONLY from the driver's own records.
  - **Sources.** The queue, order and estimates come from the active driver's `build_stages` and state. The history is runs reconstructed from `campaign.log` plus the journal's boot list.
  - **Only the driver's own data.** Past runs come from the log; future windows are laid out from the driver's order and estimates (ASS-013 section 20.2), never written by hand; "running" requires the state file, a live pid and the active service to agree.
  - **Permanent history.** `/data/campaign_history.db` on the monitor host is never deleted from. The calendar draws non-overlapping blocks (the plugin's side-by-side rule).
  - **Unavailable mode.** A stopped or paused campaign, or a snapshot older than 15 min, empties the calendar and shows UNAVAILABLE while keeping the counts.
  - **Refresh.** `main`'s cron pushes every 5 min and at boot.
  - **Code.** `tools/campaign_board.py`, `tools/campaign_history_merge.py`, `tools/campaign_board_dashboard.py` (generates the JSON), `scripts/campaign_board_push.sh`. Contracts: `tests/campaign/_campaign_board_smoke.py`.
  - **Address.** The monitor host's address is only in `observer/board.env` on `main` and in `CLAUDE.local.md`.
  - **No task time limits (owner, 2026-11-04).** Never add a per-task timeout. `est_hours` is a planning estimate only, and calendar windows are plans that stretch when a task runs long (ASS-013 section 20.3; contract F in `_campaign_driver_release_smoke`).
  - **Categorical gate (2026-11-04).** `cat_thresholds_frozen` stays closed. The sizing pilot and the proposed thresholds are in ASS-031: four of seven thresholds cannot be set, and the baseline misses its 114 ms decision interval. The owner decides.
  - **Planned queue (2026-11-04).** The calendar also draws the running task's allotted window and every queued task back to back over its driver estimate (gold), rebuilt from the active driver at each 5-minute merge; no hand upkeep (ASS-013 section 20.2). **An overrun pushes the whole queue back at once (2026-11-05):** a running task's own wave `progress.txt` gives a forecast end (remaining jobs x mean job time / parallel); its block ends at the latest of estimate, now and forecast. Without a record, the block stretches to now (contract M).
  - **Buttons (2026-11-04).** Start, Pause and Stop now go through `scripts/campaign_control.py` (service `skybot-campaign-control` on `main`, token in `observer/control.env`, never in the repo). The dashboard JSON in the repo has placeholders; deploy it only with `scripts/campaign_board_deploy.sh`. The buttons have not yet been pressed live (ASS-013 section 20.1).
- **Driver releases from the repo (2026-11-04; ASS-013 section 21).** `.github/workflows/campaign-driver.yml` -> `tools/campaign_driver_release.py` on `main`. A pushed driver is staged as `driver_git_<sha12>` and activated ONLY if the queue is unchanged; queuing from CI/CD is deliberately not built. Today the repo's driver differs from the active one (6 added, 10 redefined stages), so it would be refused until the owner reconciles them. Not live until on the default branch. Kill switch: repo variable `CAMPAIGN_DRIVER_AUTODEPLOY=off`.
- **Agent aids (2026-11-05).** Project skills `.claude/skills/campaign-status/` (read the campaign on `main`, read-only) and `.claude/skills/stage-campaign-revision/` (the snapshot / driver / activation / record checklist every revision follows), and the read-only subagent `.claude/agents/results-auditor.md` (provenance, budgets, measures, noise, scoring as written). Use them instead of re-deriving the procedure; host values stay in `CLAUDE.local.md`.
- **Compute throughput (owner, 2026-11-05; [GOV-023](docs/governance/gov-023-compute-throughput-plan.md)).** Packages CP-1 to CP-11 make each decision and world-model update cheaper; same-learning changes are judged by equivalence checks, learning changes (V-trace IMP-47, wider imagination IMP-48, a synchronous Doom arm) by A/B. **Already true, do not re-add:** world-model training runs bf16 autocast, gradient checkpointing and fused Adam on `main`; the VLM is off (the step timer's `vlm` phase is knowledge-graph bookkeeping). **Real time is not what limits experience, compute is** (synchronous mode at today's step cost runs the game slower than real time). Real time stays the default; synchronous Doom is an arm after the process split (owner). The world model's structure is not changed for speed (parallel-in-time models drop context-dependent perception). **Built 2026-11-05, default off, QUEUED as revision 11b** (`cmp_20261105_*`, about 1.3 h, right after `understand_first`; ASS-013 section 22): CP-1 `tools/compute_bench.py`; CP-7 `world_model.buffer_growth.compress` (`world_model/compressed_rows.py`, lossless, 2.24x less RAM on real Doom frames but sampling ~10x slower per batch on CPU at nice 19, measured by the bench stage); CP-8a `curiosity.train_overlap` (`curiosity/train_overlap.py`): the curiosity gradient step overlaps the acting step and the next weight read waits, so the reward is unchanged (a LATE reward was ruled out: four act-time decisions read it in the same step, GOV-023 section 3.1). CP-2 deferred. Revision 11 (`cmp_20261105_code`) was staged and never activated (its replay bench fed `add()` 0..255 frames; `add()` takes [0, 1]). **Active driver on `main`: `driver_cmp_20261105b/tools/campaign.py`, snapshot `cmp_20261105_code_v2` (manifest `166b2078f8aa`), superseding the driver selections above.** `_scout_reward_smoke` contract 3 fails on the untouched last commit too (pre-existing).
- **Object-centric dynamics alongside the latent (owner, 2026-11-07; [GOV-026](docs/governance/gov-026-object-centric-latent-dynamics-plan.md), [RES-017](docs/research/res-017-object-centric-latent-dynamics.md), [ASS-032](docs/assurance/ass-032-object-centric-dynamics-protocol.md)).** End state: the RSSM latent keeps the scene and its uncertainty, SAVi slots (decoding optical flow, so objects are what moves together) carry individual things; both learned, neither declared. **OC-1 BUILT, default off, QUEUED as revision 14** (`obj_20261107_*`, about 3 h, after GOV-024's stages; ASS-013 section 24): `world_model.object_dynamics` (`world_model/object_dynamics.py`), a transformer over the slots plus an `h` token and an action token predicts the next slots; needs `slots.enabled` (it refuses to build without). `mode: probe` leaves everything else the world model learns bit-identical (contract C); `joint` shapes the slots (A/B only). The slots had never run and are unseeded in training (OC-2 seeds them from the mover residual). Slots cost about 2.8x a world-model step on CPU, the dynamics 1.34x more; the GPU cost is the bench stage. **Active driver on `main`: `driver_obj_20261107/tools/campaign.py`, snapshot `obj_20261107_code` (manifest `d998faad0910`), built on `gap_20261107_code`; a later revision must start from it or the obj stages leave the plan.**
- **THE END GOAL (owner, 2026-11-06): an agent that LEARNS FOREVER, at the best possible quality, in ANY environment** — not one that hits benchmarks; ASS-007 checkpoints measure it, they are not the target. Judge a change by learning speed on a new environment, retention, plasticity with age, and the absence of a ceiling. The remaining gaps are worked in [GOV-024](docs/governance/gov-024-lifelong-learning-gaps-plan.md) (built 2026-11-06, local only, nothing staged, no default changed):
  - **IMP-21: the learning-progress gate was INVERTED** — a 68 % error drop at 5 % noise paid 0 % of histories, a 9 % drop 67 % (a learning trend read as autocorrelated noise; CLAUDE.md 4.1). Fix behind `curiosity.lp_detrend` (default false); nulls at or below the old gate's rate, partial histories and random walks included (correction (6, 9), after an independent review). RES-015 section 3.12, `tools/lp_gate_power.py`, `_lp_gate_power_smoke`.
  - **Whole-world-model plasticity:** `world_model.plasticity_keep` (`l2_init` | `shrink_perturb`, default off) and `measure()` (dormant = output that does not VARY: mean |activation| is blind to this model's ELUs). The portability harness records readings per leg (`PORT_PK` = the remedy); the report reads plasticity by tour position.
  - **Power:** `tools/power_plan.py`. **The unanimity rule (all seeds positive beyond the A/A floor) loses power as seeds are added** (80 % MDE about 2.7 A/A SD at 5 seeds, 3.0 at 10; exact paired t 2.9 and 1.4). The rule is the owner's; GOV-024 D3 asks.
  - **Owner decisions 2026-11-07:** D1 adopted (ASS-027 section 8 instrument; kills from HITCOUNT/DAMAGECOUNT; `first_exit` a ceiling), D2 adopted (the lifelong scorecard is a development measure), D3 replaced by the 80 % rule above, D4 approved (queue `lpd_*`, `pk_*`). ASS-007 Amendment 9. **Queued as revision 13 (activated 2026-11-07 01:35 UTC): active driver `driver_gap_20261107/tools/campaign.py`, snapshot `gap_20261107_code` (manifest `23a961657473`), superseding the driver selections above;** seven `gap_20261107_*` stages (about 7.9 h) right after the compute stages, including a `memory` arm added to the `pk` wave because the audited `forget_v4` showed kept frames going with learning FrozenLake (ASS-030 Result 4; ASS-013 section 23). Audited 7d results: moving the brain is lossless, but **a toured brain ends worse than a fresh one on all six unseen games (18/18)** and the FrozenLake plateau replicates (ASS-029 Result 6).
- **Why a toured brain learns new games worse (owner's question, 2026-11-07; [GOV-025](docs/governance/gov-025-human-like-long-term-memory-plan.md), PLAN ONLY, nothing built).** A local 2 x 2 (2 seeds): **the replay, not the weights.** Toured weights with the old games' replay removed learn FrozenLake as well as a fresh brain (0.0035-0.0038 against 0.0040-0.0045); a fresh brain given that replay stalls like the toured one (0.064-0.065); plasticity readings alike. Uniform sampling over a replay of every game makes the new game a minority of each batch. Ruled out from the code: stale optimiser state (the world model's optimiser is not checkpointed), schedules, prioritised replay (off). GOV-025 plans the human-like memory (instruments, a new-data share, sleep on rising error, synaptic consolidation, fast and slow learners, kept skills gated on P-33a) and asks the owner M1 to M4. **Owner approved M1 and M2 (2026-11-07): step 1 QUEUED as revision 14 (activated 03:38 UTC): active driver `driver_mem_20261107/tools/campaign.py`, snapshot `mem_20261107_code` (manifest `c9cf1ac1a444`), superseding the driver selections above;** `mem_20261107_*` (about 4.1 h, measurement only) after the GOV-024 stages repeats the 2 x 2 at five seeds with an A/A twin, CliffWalking and a longer leg, and records the old games' price; MEM-1 (a new-data share) is built next only if its gate opens (GOV-025 section 8; ASS-013 section 24).
- **Step 1 read and MEM-1 staged (owner, 2026-11-07: "Stage the next revision"; [GOV-025](docs/governance/gov-025-human-like-long-term-memory-plan.md) sections 10 to 12, ASS-013 section 25, ASS-030 Result 5).**
  - **Step 1 on `main` (5 seeds): the old replay, not the weights.** The held-out game ends 10 to 15 x worse with the old games' replay; toured weights without it learn like a fresh brain; without it the old games end about 8 x above what they had learned (the price). M2 gate open.
  - **Two mechanisms.** CliffWalking: proportion (its rows are 18 % of each batch). FrozenLake: the window rule. A 32-step training window with an episode end before its last step is never sampled (`ReplayBuffer._scan_valid_starts`), FrozenLake's episodes are shorter than that, so with any long-episode data present its rows are almost never usable (0.7 % of batches). With NO usable window the sampler falls back to every start. The lifelong store samples windows with no episode-end filter, the likely reason kept frames "helped" FrozenLake (ASS-030 Result 4; a code reading).
  - **MEM-1 BUILT, default off:** `world_model.new_data_share` (`fraction`, `window_rows`): up to `fraction` of every world-model batch from usable windows that start in the newest rows of each stream, by age only. Predicted to help CliffWalking, NOT FrozenLake (P-NS-5 is the falsifier). A live window must exceed the write-seam margin (`seq_len + 64 + 4096` newest rows of a full ring are never sampled). **The usable-window list is a cache rebuilt every 64 writes, so the newest 64 to 96 rows of every stream are invisible to all training at any moment;** MEM-1 computes its pool fresh (`_scan_recent_starts`), found by the end-to-end check, which saw a 64-row leg never sampled. MEM-1b (windows across episode ends with the state reset at the boundary) is the owner's decision M5, not built.
  - **Repaired (my defects):** wave jobs are restart-safe (3 long seeds were lost to the 07:10 host restart); `lp_detrend_check` and `compute_bench --check-stage` read the gzip copies the prune keeps (both dry-run checks had failed falsely; IMP-21 is released by `gap_20261107_lpd_dryrun_check2`; CP-7 stays unverified, its census was not kept, `eval_run.sh` now keeps it); **revision 14 had dropped the `obj_20261107_*` stages from the plan** (driver copied from the GOV-024 driver, not the GOV-026 one), restored. **A new driver must start from the ACTIVE driver.**
  - **Revision 15 ACTIVE (23:00 UTC): active driver `driver_mem_20261107b/tools/campaign.py`, snapshot `mem_20261107b_code` (manifest `568d08448156`), superseding the driver selections above;** it carries the GOV-026 hook too. Queue after `pol_20261102_pain`: the IMP-21 A/B, GOV-026, then `mem_20261107b_*` (about 4 h) (ASS-013 section 25).
- **Revision 16 ACTIVE (owner, 2026-11-08 01:20 UTC: "Approve M5, build and queue it. Can you move the MEM-1 tests all 10 jobs up to first priority and push all of the other tests back?"; [GOV-025](docs/governance/gov-025-human-like-long-term-memory-plan.md) section 13, ASS-013 section 26).** Active driver `driver_mem_20261108/tools/campaign.py`, snapshot `mem_20261108_code` (manifest `b0d288a3de71`), superseding the driver selections above. After the running `pol_20261102_pain`: MEM-1's suite, 10-job wave and report FIRST, then MEM-1b, then everything else in its old order. **MEM-1b BUILT, default off:** `world_model.cross_episode_windows` admits training windows with an episode end inside; the world model resets h, z and the carried action where a new episode starts (read from the window's own done flags) and masks every two-step term across it (flow, smoothness, residual weights, inverse dynamics, horizons, reward/continue at the first frame); it refuses slots, object dynamics, latent target, anchored cycle, confidence, representation, the PC core and experimental packages. Suite `tests/world_model/_cross_episode_smoke.py` (falsifier D). The held-out batch now carries its episode ends (`HeldOut.cont`); MEM-1b arms are also read without the reset. **Staging lessons:** a `test ! -e A && test ! -e B` guard does not stop a `set -e` script; no real job on `main` beside a real-time stage. **MEM-1 read and audited 2026-11-08 (GOV-025 section 14, ASS-030 Result 6):**
  - **CliffWalking: a claim.** The 50 % share cuts the end error 0.0069 to 0.0028 (5 of 5 seeds) and closes 35 to 48 % of the gap to no old replay. The owner: "40-48% is solid right now, we can fix this later."
  - **The old games pay a little.** Old games end 1.0 to 1.33 x the control's.
  - **FrozenLake: unchanged, as predicted.** Its falsifier fails as written (noise; the draws came from the previous game's tail), but the window-rule reading stands.
  - **"Newest rows" are selected by age, not game,** so just after a game change they are partly the old game's.
  - **The candidate gate is open;** a live A/B is the owner's call.
  - **Operations that day:** `pain` was paused before its last seed, the owner's `apt upgrade` left a driver mismatch, the NVIDIA packages are now held, the old 610 driver was purged, `kubelet` was disabled, and the host was rebooted after the wave (ASS-013 section 26).
- **Revision 17 ACTIVE (owner, 2026-11-08 18:17 UTC: "Queue a live A/B of MEM-1 on main", then "2", MEM-1 live as it is; [GOV-025](docs/governance/gov-025-human-like-long-term-memory-plan.md) section 15, ASS-013 section 27).** Active driver `driver_mem_20261108b/tools/campaign.py`, snapshot `mem_20261108b_code` (manifest `557acfeec60b`), superseding the driver selections above. After the running `rssmfast_20261031_w3_screen`: `mem_20261108b_tests`, a 20-minute dry run whose check holds the A/B unless MEM-1 DREW rows, then `mem_20261108b_live` (control, MEM-1 at 50 % over 8,192 rows, A/A twin; 5 seeds x 1 h, 30 min source maps then 30 min held-out; about 16.5 h) and its report. Measure: target-phase `fresh=` world-model error (last 3 readings). **Found: on a full ring the replay never samples the newest `seq_len + 64 + 4096` rows of a stream (`ReplayBuffer._seam_margin`, sized for a 1M-row ring); a live Doom ring is ~9,400 rows, so the newest ~13 minutes of every stream never train the world model.** Not changed (owner's choice); P-ML-4 records my expectation of no claim because of it. MEM-1 prints `replay/new_data_share:` per segment when on.
- **Revision 17b ACTIVE (2026-11-08 19:03 UTC; ASS-013 section 27):** revision 17's dry run crashed at start-up because I shipped my whole local loop (two unstaged GOV-026 `object_dynamics` lines). Corrected snapshot `mem_20261108b_code_v2` (manifest `c105caa2cbf1`), **active driver `driver_mem_20261108c/tools/campaign.py`, superseding the driver selections above**. New `_tests_v2`, `_live_dryrun_v2`, `_live_dryrun_check_v2`; the live A/B waits for them. **Build a shipped shared file as parent + this revision's hunk, and diff both directions.**
- **Read 2026-11-08:**
  - **MEM-1b: a large claim on FrozenLake** (0.059 to 0.0076, 5 of 5; with MEM-1's share 0.0049), at no price to the old games. CliffWalking is about 15 % worse alone, 2.2 x better with the pair. GOV-025 section 16, ASS-030 Result 7.
  - **IMP-21 live: P-LPD-1 NOT met.** The detrend halved the gate's pass rate. Both arms pass 0.03 to 0.16 % of histories, and learning progress is 2 to 3 % of income, so the gate is silent live for another reason (GOV-024 section 7.9; its report stage had read the pruned log copy).
  - **`obj_20261107_dryrun_check` failed falsely** (also the pruned copy); the object dynamics did train.
- **Revision 18 ACTIVE (owner, 2026-11-08 19:42 UTC: "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6. Do all of them, document, create tests and wait"; GOV-025 section 17, ASS-013 section 28).** Active driver `driver_mem_20261108d/tools/campaign.py`, snapshot `mem_20261108c_code` (manifest `4be4ab78554c`), superseding the driver selections above.
  - **Queue:** the repaired object check and IMP-21 report, then two dry runs whose checks ask for each switch's effect, then `mem_20261108b_live` (4 arms incl. the MEM-1 + MEM-1b pair, about 22 h), then the margin A/B `mem_20261108c_seam` (about 16.5 h).
  - **New, default off:** `world_model.replay_seam_margin`.
  - **Found:**
    - **The replay's TAIL-side seam splice:** a cached start among the oldest rows, overwritten since the scan, glues new rows onto old ones; about 0.3 to 0.9 % of windows live, at any margin. Not fixed; proposed.
    - **The learning-progress gate pays FAST learning at 0 % at every history length** (GOV-024 section 7.10). That is why learning progress is silent live; the fix is a design trade-off for the owner.
    - **Pain/fear (3 seeds):** P-IMP-44a/b not met, 44c/45/46 met. Damage falls with policy age in every arm; still 0 exits.
    - **Object model:** P-OC-2, 4 to 7 met; P-OC-3 (probe identity on CUDA) not met, cause open; the OC-2 gate is open.
- **Revision 19 ACTIVE (owner, 2026-11-08 20:40 UTC: "Build the tail guard and queue its A/B. Follow what you think is best"; GOV-025 section 18, ASS-013 section 29).** Active driver `driver_mem_20261108e/tools/campaign.py`, snapshot `mem_20261108d_code` (manifest `b09b325f15e7`), superseding the driver selections above.
  - **New, default off:** `world_model.replay_tail_guard` (null; false = measure the tail splice only, sampling unchanged; true = refuse cached starts the next writes overwrite).
  - **The replay A/B** `mem_20261108c_seam` has 4 arms (control, margin 256, tail guard, A/A; every arm measures splices), behind `mem_20261108d_dryrun`, which now runs BEFORE the 22 h MEM-1 A/B.
- **Revision 20 ACTIVE (2026-11-08 21:43 UTC; GOV-025 section 19, ASS-013 section 30).** Active driver `driver_mem_20261108f/tools/campaign.py`, snapshot `mem_20261108e_code` (manifest `b1c7e9a8292f`), superseding the driver selections above.
  - **MEM-1 never fired live:** one window per stream per call, and `int(1 x 0.5) = 0`. The quota is now rounded stochastically.
  - The MEM-1 live A/B waits for `mem_20261108e_live_dryrun_check`.
  - **Lesson:** a harness with whole per-stream quotas cannot test a fractional share; the live dry run's effect check found it.
- **Revision 21 ACTIVE (2026-11-08 23:16 UTC; GOV-025 section 20, ASS-013 section 31).** Active driver `driver_mem_20261108g/tools/campaign.py`, snapshot `mem_20261108f_code` (manifest `13b1f03014cd`), superseding the driver selections above.
  - **The tail splice, measured live:** 0.71 to 0.80 % of world-model windows unguarded; 1 of 57,431 with the guard (about 460 x less).
  - The guard's check now asks for a 99 % cut, not zero (Amendment 2, made after the dry run and before the A/B); the kept dry run is re-read.
- **Revision 22 ACTIVE (owner, 2026-11-09 02:32 UTC: "please pursue option 1, one long continuous run with lots of checkpoints set up"; [GOV-027](docs/governance/gov-027-continuous-run-plan.md), ASS-013 section 32).** Active driver `driver_cont_20261109/tools/campaign.py`, snapshot `cont_20261109_code` (manifest `eafdc527e00b`), superseding the driver selections above.
  - **Order:** after the MEM-1 live report, the continuous run's dry run; after the replay report, the pre-registered promotion rule (`tools/promote_rule.py`), the 7-day run (`tools/continuous_run.py`: daily `cont_dNN` phases of one brain, a 30-min held-out probe of a brain copy each day, weight snapshots to node2) and its report (checkpoints C1 to C9 and I1, evaluation only).
  - **Before staging anything, run the `change-preflight` skill** (`tools/stage_lint.py` against the parent's copies). node2 has a CPU venv at `~/skybot_cpu/venv`; reach node1/node2 through `main`.
- **node2's week of CPU tests (owner, 2026-11-09: "Build all four node2 blocks and queue them"; [GOV-027](docs/governance/gov-027-continuous-run-plan.md) section 7, ASS-013 section 33).** Not the campaign: a separate queue on node2 (`tools/node_queue.py`, `~/skybot_cpu/queue`, cron every 10 min; `touch ~/skybot_cpu/queue/PAUSE` to pause). Blocks: A, MEM-1 and MEM-1b harness jobs at seeds 6-15 from copies of the trees that ran seeds 1-5 (about 2 h a job, 40 jobs); B, an offline sweep of candidate learning-progress gate tests; C and D, each daily snapshot of the continuous run scored on fixed Doom frames and carried into CartPole and FrozenLake (`tools/snapshot_watch.py`). A cold review found 10 defects in my tools before activation and the new contracts two more; all fixed with falsifiers. Python 3.14 on node2 (3.10 on `main`): node2's numbers are a replication on another machine. Off the LAN the Mac reaches `main` at its Tailscale address with `-o HostKeyAlias=main`.
- **MEM-1 live A/B read and audited (2026-11-09; [GOV-025](docs/governance/gov-025-human-like-long-term-memory-plan.md) section 21, ASS-030 Result 8): NO claim.** MEM-1 at 50 % and MEM-1 + MEM-1b each pass 2 of 5 seeds on the held-out maps' fresh error, and so does the A/A twin (the favourable seeds are the control's own spread); both mechanisms fired as configured, cost 1 to 2 %. Effects above about 15 % are unlikely live; the gym claims stand; nothing promoted. Whether the write-seam margin hides it is open (the seam A/B). **Live A/B measure weakness:** a phase stops at the first segment boundary after 30 min, so a 2 % slower arm can run one segment fewer and its "last 3 readings" come earlier; align by segment index in future reports.
- **Revision 23c ACTIVE (owner, 2026-11-09 22:28 UTC: "Keep MEM-1 with both changes on ... Choose a smaller env to Doom but similar ... compare 2 runs ... keep the seeds the same", then "Yes to all three, run it before the seam A/B. Also find a way to fix the replay skipping ... Turn both MEM-1 changes on for the 7 day run. Add a third arm"; [GOV-028](docs/governance/gov-028-simple-to-doom-transfer-and-replay-fix.md), ASS-013 section 34).** Active driver `driver_xfer_20261109c/tools/campaign.py`, snapshot `xfer_20261109_code_v3` (manifest `6664f82198da`), superseding the driver selections above.
  - **Simpler world:** three ViZDoom training scenarios as games (`doom_center`, `doom_health`, `doom_corridor`; new adapter key `game.scenario`, the scenario's .cfg never read, reward 0).
  - **Order:** transfer A/B (`xfer_20261109_*`: control, MEM-1 + MEM-1b, A/A twin; same seeds 1-5; 30 min scenarios then 30 min Doom held-out maps; about 17.5 h with its dry run), then the replay A/B (`seam_20261109_*`, about 22 h), then the 7-day run with MEM-1 + MEM-1b ON by the owner (`cont_20261109b_*`, rule v2, behind a dry run of its promoted overlay). The old replay A/B and 7-day stages are blocked as superseded.
  - **The replay fix:** the write-seam margin protected nothing on the head side (later writes land among the OLDEST rows); the splice risk is the tail, which the tail guard covers. Fix = margin 256 + tail guard: the newest ~1.4 min (not 13) stay out of training, kept as a reserve so `fresh=` stays held out (margin 0 made it nearly in-sample: cold review R-2). Margins and guard act only on a FULL ring (~37 min from a fresh brain).
  - **Measurement lesson (R-1):** a target phase's results folder also holds the SOURCE phase's log (rotated to `.log.1`); read only a phase's own logs (`tools/xfer_report.py read_phase`). Live phases print about 9 `fresh=` readings per 30 minutes, not 18.
  - **Staging lesson:** every snapshot already carries a `roms` link; `ln -s` into a copy of one writes a link INSIDE `/workspace/devai/roms` (it happened once, removed).
- **Audit of revisions 14 to 23c (2026-11-09; [ASS-033](docs/assurance/ass-033-audit-of-recent-work-2026-11-09.md), plan [GOV-029](docs/governance/gov-029-implementation-plan-from-ass-033.md), nothing built).** `fresh=` resets at episode starts only in MEM-1b arms, and before a ring fills MEM-1 can train on the window `fresh=` scores: both favour the treated arm of the transfer and seam A/Bs. The A/A floor from 5 seeds is about 1.5 x liberal. The 7-day run stops after two failed attempts in a day, host restarts included. Owner decisions D-1 to D-5 come first.
- **GOV-029 part built locally (2026-11-10; [GOV-029](docs/governance/gov-029-implementation-plan-from-ass-033.md) section 5): NOTHING RUN OR STAGED.** Default off / measurement only: IP-1 (`world_model.fresh_both_ways`, `xfer_report.py --primary`, default `single`), IP-2 (`world_model.heldout_reserve`, null = today), PR-3 needs, OP-2 (`continuous_run.py --retry-rule v2`, default v1), PR-2 (`stage_lint.py stages`), ST-1/2 (`kofn_verdict(floor_rule="t")`, default plug-in). OP-3 read: the main weight files are written in place (not atomic).
- **Owner decisions D-1 to D-5 (2026-11-11; GOV-029 sections 6 and 7):** the replay A/Bs finish and are read as confounded; **the continuous run is 3 days (revision 24 ACTIVE 05:17 UTC: driver `driver_cont3_20261111/tools/campaign.py`, superseding the driver selections above; ASS-013 section 35)**; the claim floor is t-adjusted with a pooled A/A SD (ASS-007 Amendment 10); **policy-side gaps (PG-1 to PG-3) come before any new replay experiment: behaviour is the priority**; MEM-1b's refusal of slots and object dynamics is a missing episode-start mask, not a limit (PR-5, not built). **Transfer A/B: no claim, confounded; MEM-1 + MEM-1b sits inside the A/A twin's spread (ASS-030 Result 9).**
- **Affective memory and learning program (owner, 2026-11-11; PROPOSED, nothing built):** theory [RES-018](docs/research/res-018-affective-memory-and-learning.md), principles [ADR-012](docs/decisions/adr-012-affective-memory-principles.md), teacher [ADR-013](docs/decisions/adr-013-teacher-help-path.md), structure [ARC-011](docs/architecture/arc-011-affective-learning-architecture.md), plan [GOV-030](docs/governance/gov-030-affective-learning-implementation-plan.md), protocol [ASS-034](docs/assurance/ass-034-affective-learning-evaluation-protocol.md). Core idea: remember where expectations broke and the future changed, tagged backwards, kept while it teaches, carried across lives; memory = cause/context/effect/feeling, never frames; recall by objects; working memory survives death; curriculum from the simplest worlds; helplessness -> think, backtrack, ask; the teacher only suggests and points, natively, with a time-based wait, tapering, learned asking, no paid API. Phase 0 = GOV-029's policy-side gaps first.
- **GOV-030 Phase 0 (2026-11-11; GOV-030 section 9): local builds, NOTHING STAGED.** Read from runs already on `main`: **the learner climbs a reward that separates behaviours (`bench_paid`: damage per 15 min 584 -> 5,643, income +33 %, 3/3 seeds) and stays flat on the ordinary reward, so the REWARD is the first gap**; the critic is weak (fresh EV 0.0 to 0.36) but did not block learning (ASS-027, Result of 2026-11-11). Built behind default-off switches, suites pass locally: PR-5 (MEM-1b with slots and object dynamics), OC-2 (`slots.seed: mover`), WP-24 (`world_model.precision`), IP-3 (`world_model.probe_bank`, `tools/probe_bank.py`). Owner answered Q-3 (2026-11-11): **SkyBot's own emotion becomes the reward** (ADR-012 clause 16; channels pay only after validation, replacement by A/B).
- **IMP-49 and the Slurm cluster (owner, 2026-11-21; [OPS-012](docs/operations/ops-012-slurm-cluster.md), GOV-021 section 19, ASS-013 section 40, ASS-027 Amendment 5).**
  - **IMP-49 (TA-GRPO adapted), BUILT, default off:** `policy.advantage.source: segment_group`: the actor's advantage from 8-decision segments scored against segments of the same life age, no critic in the actor's update; the critic still trains (the appraisal's V channel reads it). Suite `tests/policy/_ta_grpo_smoke.py`, report `tools/ta_grpo_report.py`. **Read 2026-11-23 (10 seeds, audited; ASS-027 Result): it learns (beats its shuffled null 10/10) but is not shown equal to PPO (worse in 8 of 10 seeds); no claim, not promoted, the critic stays.**
  - **PF-20:** a within-stream shuffled-advantage null still learns (stream means keep the pay); new nulls use `diagnostic.shuffle_scope: all` (default `stream`, IMP-03 unchanged).
  - **CPU harness waves now run on Slurm** (`ssh <login>@skybot`; nodes `skybot`, `node1`, `node2`, 4 CPUs and 6 GB each; `main` joins after the owner's steps, OPS-012 section 5). Shared NFS `/srv/openmc/skybot/` (venv, code trees, runs). `tools/slurm_wave.py`: one Slurm job per seed so every pair shares a machine, `--time` the partition maximum (its 1-hour default kills a group), a pre-flight job pinned to each node first. GPU and real-time Doom stay in `main`'s campaign. Copy large trees on `skybot`'s own disk or node to node with `srun ... tar`, never file by file over the mount.
  - **The `tagrpo` wave (40 jobs, seeds 21-30) is queued on Slurm** from tree `tagrpo_20261121_code_v2` (groups 43-52 behind pre-flights 40-42). The v1 tree's parent (`ft_20261120_code_v2`) lacked the `pain_total` fix, which lives only in `lf_20261119_code`: **a parent is the newest snapshot holding every fix the test reads, not the newest by date.**
  - **`main` joins Slurm UNCAPPED (owner, 2026-11-21)** with `MemSpecLimit=2048` and its GPU as `gpu:rtx5050:1`; it is the lab's gateway. The owner's `homelab-infra` repo (Ansible) holds the runbook `docs/runbooks/add-gateway-to-slurm.md` and ADR-0007; the owner runs it. Slurm cannot see the campaign's memory: drain `main` before a large GPU or real-time stage.
  - **The SkyBot Tests board has a System menu** (`main`, `skybot`, `node1`, `node2`): per-machine Slurm jobs (history kept) and, on `main`, the campaign's tasks; node1's crontab runs `tools/slurm_board_collect.py` and `scripts/slurm_board_push.sh` every 2 minutes (OPS-012 section 7).
- **Reference test and cold audit FIRST (owner, 2026-11-23: "do the reference test and the code audit and then go back to the reward. Please prioritize this, place it before everything else. Make sure all current and future jobs run using the Slurm"; [ASS-037](docs/assurance/ass-037-default-path-audit-and-reference-test.md)).** The campaign is held after FL-3a (`stop-after`). **Audit: the PPO update, credit pairing and replay alignment are correct; the reward is not** (episodic novelty is at its ceiling under random play, AU-01; the imagination bonus pays indecision, AU-02); **the continue head never sees a death (AU-03) and the terminal and reward strata are never drawn (AU-04)**, so dreams, life value and fear were all measured with that defect. Reference test: SB3 PPO vs SkyBot on ViZDoom `basic`, `defend_the_center`, `health_gathering`, on Slurm (`/srv/openmc/skybot/reftest_20261123/`). No fix built yet. **Read 2026-11-25 (`basic`, 3 seeds, 32,768 decisions): SB3 goes from about -170 to -5..-17 in that budget; SkyBot's arm stays at -85..-168 with no trend: the pipeline does not learn a task a standard PPO learns, so a defect between pixels and the PPO update comes before any reward work (ASS-037 section 3.1).**
- **Revision 41 ACTIVE (owner, 2026-11-23: "yes, build it and queue it after the seeds. Care not to schedule certain tasks to node2"; 06:53 UTC; ASS-013 section 41, OPS-012 section 8):** active driver `driver_slurm_20261123/tools/campaign.py`, superseding the driver selections below. The FL-3b, AF-16, AF-17 and AF-20 waves run on the Slurm cluster through `tools/slurm_wave.py campaign` (one Slurm job per seed group, node2 excluded, a per-node pre-flight inside each group, one whole-group retry, resume and cancel on halt); FL-3a was already running and stays local. About 2.7 x the throughput of a local wave. **`main`'s NFS client can miss a file another node just wrote for up to a minute: read anything a decision rests on through `skybot`.** **`portability_wave.py --only` matches by prefix (`tour_s1` takes `tour_s10`).** A cold review found 15 defects before activation (ASS-013 section 41).
- **Revision 40 (superseded by 41) (owner, 2026-11-20: retire register; 23:33 UTC; ASS-013 section 39):** active driver `driver_ft_20261120c/tools/campaign.py` (revision 39b's queue plus the retire hunk), superseding the driver selections below.
  - **The owner's retire register:** `retired_stages.json` in the campaign root, `tools/campaign_retire.py`. The driver never starts a retired task; the board shows it `retired`, outside the queue and every counter, with what can only follow it. Nothing is deleted; `restore` brings it back.
  - **Use:** the Grafana **Retire a task** / **Restore a retired task** forms, or `campaign_ctl.sh retired | retire 'ID_OR_PREFIX*' "reason" | restore 'ID_OR_PREFIX*'`.
  - **97 stale tasks retired** (25 patterns, each with its reason); the board now reads 0 waiting, 0 blocked, 0 failed. The held 3-day run is among them: restore `cont_20261109b_*` to release it.
  - **Retire, never edit the driver's state file:** the driver rewrites it from memory.
- **Revision 39b (superseded by 40) (owner, 2026-11-20: "build the trust and key fixes and queue them"; 21:28 UTC; GOV-032 section 7, ASS-036 Result 1 and Amendment 5, ASS-013 section 38):** active driver `driver_ft_20261120b/tools/campaign.py`, snapshot `ft_20261120_code_v2` (manifest `5be22badb262`), superseding the driver selections above.
  - **Read 2026-11-20, audited:**
    - **FL-1:** only P-FL-1 met (fewer late deaths in hazard). Its mechanism is untested, and trust was earned even in `static` (38 to 64 % acted).
    - **Fix 6 re-run:** pain and fear as reward die less, 8 of 10 fresh seeds; one claim, not two; the mechanism (learning from pain, or reward scale) is untested (ASS-035 Result 2).
  - **Built default off:** `fast_learner.trust: situation` (act only where, HERE, the best and worst remembered actions differ beyond their pooled noise: Student's t, Bonferroni, alpha 0.01 a decision); `key: frame` (encoder view, re-keyed every 512 writes and after a load); `act: random` (the falsifier); deaths split by who chose.
  - **Queued:** `ft_20261120_*` after `lf_20261119_report` (70 jobs, about 46 h), before FL-3a.
  - **Lessons:**
    - A golden digest of float work is per machine.
    - A wall-clock contract in a gating suite fails on a loaded host, and a failed tests stage holds its dependents.
    - Check a CLI flag by running it, not by grepping for it.
    - A per-decision test is a sequential test: an early false pass condemns an action that is never retried.
- **Revision 38 (superseded by 39b) (owner, 2026-11-19: "yes, build the fix and queue the re-run"; 20:43 UTC; GOV-031 fix 6, ASS-035 Result 1 and Amendment 2, ASS-013 section 38):** active driver `driver_lf_20261119/tools/campaign.py`, snapshot `lf_20261119_code` (manifest `5dd005365d21`), superseding the driver selections above. **GOV-031 read 2026-11-19: fixes 1-5 no claim; fix 6 no verdict** because `LifeValue.summary()` resets its counters at every call and the loop's last report emptied the window the harness read (`pain_sum 0`); descriptively pain/fear died less (0.8 vs 2.1 per 1,000), not a claim. Fix: leg totals no report resets (`pain_total`), read by `pain_was_paid`; the emotion wave runs again on FRESH seeds 11-20 right after FL-1's report (`lf_20261119_*`, about 16 h). **A CPU tour is deterministic, so a re-run on the same seeds replays the same behaviour: confirm on fresh seeds. A counter that resets on read must not be read at the end of a run.**
- **Revision 37 (superseded by 38) (owner, 2026-11-18: "start building the next phase and queue it"; 23:10 UTC; GOV-030 AF-20, ASS-034 Amendment 14, ASS-013 section 38):** active driver `driver_af20_20261118/tools/campaign.py`, snapshot `af20_20261118_code` (manifest `2067025c3ff0`), superseding the driver selections above. Dreams from important failures (`dream_training.failure_dreams`, default off; needs `affect.events` and `affect.appraisal`): a share of each dream batch starts `lead` decisions before an event SkyBot recorded, drawn by salience x relevance to now. Stages `af20_20261118_*` after AF-17's report. **A prediction read only over valid seeds cannot fail when validity already demands it: read mechanism and instrument checks over every seed that ran.**
- **Revision 36 (superseded by 37) (owner, 2026-11-18: "start building the next phase and queue it"; 05:53 UTC; GOV-030 AF-17, ASS-034 Amendment 13, ASS-013 section 38):** active driver `driver_af17_20261118/tools/campaign.py`, snapshot `af17_20261118_code` (manifest `ef157cfc0066`), superseding the driver selections above. Working memory across death (`world_model.carry_across_death`, default off): ONE switch; acting keeps h, z at a death and **re-observes the respawn frame (the frame the replay stores; the terminal frame is never stored)**; training samples windows across deaths and trains through them. Refused with MEM-1b and in the episodic body. Stages `af17_20261118_*` after AF-16's report; AF-18 waits for Gate G5 and owner decision Q-6.
- **Revision 35 (superseded by 36) (2026-11-18 05:34 UTC; ASS-013 section 38):** active driver `driver_aa_20261118/tools/campaign.py`, superseding the driver selections above. **A CPU tour is deterministic (same seed, bit-identical curves), so an A/A twin with its control's seed is an exact copy: A/A SD 0, no verdict possible.** Five queued waves had that; their `*_aa` twins now run at seed + 1000 (`AA_SEED_OFFSET`, snapshots `lf_..._v7`, `fl_..._v5`, `fl3_..._v4`, `fl3b_..._v4`). **An A/A twin must differ from its control in the noise the floor measures.**
- **Revision 34 (superseded by 35) (owner, 2026-11-18: "start building the next phase and queue it"; 05:08 UTC; GOV-030 AF-16, ASS-034 Amendment 12, ASS-013 section 38):** active driver `driver_af16_20261118/tools/campaign.py`, snapshot `af16_20261118_code` (manifest `3102f02e6405`), superseding the driver selections above. Channel R (`affect.anticipation`, default off, measured only): what SkyBot's own stored event records say followed situations like this one, **never its own records from the current life** (else R would only echo the last few seconds). Stages `af16_20261118_*` after the FL-3b report. Every Phase 4 item is now built; FL-4 waits for AF-16's result.
- **Revision 33c (superseded by 34) (2026-11-18 02:23 UTC; ASS-013 section 38):** active driver `driver_fl3b_20261117c/tools/campaign.py`, superseding the driver selections above; snapshots `lf_20261117_code_v6`, `fl_20261117_code_v4`, `fl3_20261117_code_v3`, `fl3b_20261117_code_v3`. **The emotion, FL-1 and FL-3a waves set `PORT_TRAIN_ITERS="0"`, which means the base config's 384 world-model steps every 32 decisions (a GPU sizing) on CPU: about 750 h of queue against 50 h estimated.** Now 16, as every other wave (ASS-035 5c, ASS-036 Amendment 3). **A dry run must run at its wave's exact shape.**
- **Revision 33b (superseded by 33c) (owner, 2026-11-17: "start building the next phase and queue it"; activated 2026-11-18 01:59 UTC; GOV-032 FL-3b, ASS-036 Amendment 2, ASS-013 section 38):** active driver `driver_fl3b_20261117b/tools/campaign.py`, snapshots `fl3b_20261117_code_v2` (manifest `4f01e3024cf2`) and `lf_20261117_code_v5` (manifest `3e0def89deae`), superseding the driver selections above. FL-3b, event rehearsal (`world_model.event_rehearsal`, default off): when SkyBot writes an event record, the newest replay row of that stream becomes an anchor and a share of world-model batches comes from windows holding it; anchors saved with the replay; the gym-tour wave after the FL-3a report. **Also found: the GOV-031 dry run FAILED on 2026-11-17 12:18 UTC and held 11 stages (the queue idle ~14 h) because its check read `pain_paid`, a key `LifeValue.summary()` never returns; pain WAS paid.** Fixed (`pain_sum`, contract E on a real summary), `lf_20261117_dryrun2` running. **A check must be tested against what the producer returns, not a dict the test writes.**
- **Revision 32b (superseded by 33b) (owner, 2026-11-17 07:17 UTC: "start building the next phase and queue it"; GOV-032 FL-3a, ASS-036 Amendment 1, ASS-013 section 38):** active driver `driver_fl3_20261117b/tools/campaign.py`, snapshot `fl3_20261117_code_v2` (manifest `54e0f6fae867`), superseding the driver selections above. FL-3a: the fast learner's trusted choice rides with each PPO row and a separate imitation term (`fast_learner.distill`, default 0) teaches it to the slow policy; the hot-stove wave (third leg with the fast learner off) after the FL-1 report. **Also fixed: the queued GOV-031 and FL-1 waves raised NameError in their wave builder (`seeds`, `held_seeds`) and would have failed at start; they now run `lf_20261117_code_v4` and `fl_20261117_code_v3`. A pre-flight must run the stage's own entry point (the wave builder), not only the tour.**
- **Revision 31b (superseded by 32b) (owner, 2026-11-17 06:23 UTC: "start building the next phase and queue it"; GOV-030 section 12, ASS-034 Amendment 11, ASS-013 section 38):** active driver `driver_p3_20261117b/tools/campaign.py`, snapshot `p3_20261117_code_v2` (manifest `d814761f2078`), superseding the driver selections above. AF-13: the event store saved with the brain and carried across lives, relaunches and games (`affect.events_store`, default null; atomic save; another latent width refused cleanly). Stages `p3_20261117_tests`, `_carry` after `p3_20261116d_recall`, before GOV-031's stages. Revision 31 was never activated (its carry check asked the first leg for a record).
- **Revision 30b (superseded by 31b) (owner, 2026-11-17 04:34 UTC: "go with your recommendations, build it in parallel"; GOV-032, ASS-036, ADR-014, ASS-013 section 38):** active driver `driver_fl_20261117b/tools/campaign.py`, snapshot `fl_20261117_code_v2` (manifest `177510c1bd9e`), superseding the driver selections above. The fast learner (`fast_learner.enabled`, default off): an episodic controller keyed on h, values from experienced changes of predicted life, earned trust, acting through the explore channel. After `lf_20261117_report`: `fl_20261117_tests`, `_dryrun`, `_wave`, `_report`. Revision 30 was never activated (config-keys contract).
- **Revision 29c (superseded by 30b) (owner, 2026-11-17 04:29 UTC: "yes, build fixes 1-6 and queue them"; GOV-031, ASS-035, ASS-013 section 38):** active driver `driver_lf_20261117c/tools/campaign.py`, snapshot `lf_20261117_code_v3` (manifest `2ee34b008ea8`), superseding the driver selections above. After `p3_20261116d_recall`: `lf_20261117_tests`, `_dryrun`, `_lifelong_wave`, `_emotion_wave`, `_report`. Revisions 29 and 29b were never activated (snapshot `power_plan.py` without `floor_rule`; `BackgroundSampler` without `look_strata`; strata bypassed by PER). Pre-flight: fear summed 0 over 256 probes in a short run.
- **Revision 28d (superseded by 29c) (owner, 2026-11-16 23:41 UTC: "start building AF-12 recall and queue it"; ASS-013 section 38, ASS-034 Amendment 10):** active driver `driver_p3_20261116d/tools/campaign.py`, snapshot `p3_20261116d_code` (manifest `a6d5e9fc63cd`), superseding the driver selections above. Adds `p3_20261116d_tests`, `_recall` after `p3_20261116b_consolidate`: AF-12 recall by latent situation, salience and recency, offline. The plan's recall by OBJECTS (slot sets) against a pixel baseline is not possible yet: slots are not in the event hook and their binding is unmeasured.
- **Revision 28c (superseded by 28d) (owner, 2026-11-16 21:18 UTC: "start building AF-11 consolidation and queue it"; ASS-013 section 38, ASS-034 Amendment 9):** active driver `driver_p3_20261116c/tools/campaign.py`, snapshot `p3_20261116b_code` (manifest `b6b2f46eebee`), superseding the driver selections above. Adds `p3_20261116b_tests` and `_consolidate` after `p3_20261116_score`: AF-11 consolidation run offline over the AF-10 event records (`developmental_ai/memory/consolidate.py`, `tools/consolidate_records.py`). This form judges a memory by whether its predicted effect is confirmed when its context recurs (kept, folded into a kind, demoted, faded); the world-model judge of GOV-030 3.2 is a later form.
- **Revision 28b (superseded by 28c) (2026-11-16 20:46 UTC; ASS-013 section 38, ASS-034 Amendment 8):** active driver `driver_p3_20261116b/tools/campaign.py`, snapshot `p3_20261116_code_v2` (manifest `306d74984fd2`), superseding the driver selections above. After 27e's Phase 2 stages: `p3_20261116_tests`, `_records` (AF-10 event records live in hazard, chaser, door, gift; about 6 h), `_score`. Revision 28 (`driver_p3_20261116`) was never activated: its pre-flight found the scorers writing numpy booleans to JSON (also in 27e's queued segment/helpless scorers, which now run the fixed tool). **Lesson: a pre-flight must reach the line that writes the report on data long enough to produce readings.**
- **Revision 27e (superseded by 28b) (owner, 2026-11-16 19:52 UTC: "queue the longer gift and door run ... Please start working on the next phase, and queueing up tasks behind this current one"; ASS-013 section 38, ASS-034 Amendments 6 and 7):** active driver `driver_p2_20261116e/tools/campaign.py`, snapshot `p2_20261116e_code` (manifest `fd41a7cdc477`), superseding the driver selections above. Queue: `p2_20261116e_tests`, `_gift` (36 segments), `_door`, `_validate` (P-AF07-3), `_segment` (AF-08), `_helpless` (AF-09), `_report` (Gate G2). Phase 3 step 1 (AF-10 event records, `affect.events`, default off) is built and staged next as revision 28. **Owner: complete every GOV-030 phase first; leave the 3-day run out of plans and reports.**
- **Revision 27d (superseded by 27e) (owner, 2026-11-16 07:08 UTC: "fix the life-value boundary defect and queue it"; ASS-013 section 38, ASS-034 Amendment 5):** active driver `driver_p2_20261116/tools/campaign.py`, snapshot `p2_20261116_code` (manifest `1539b93af8e3`), superseding the driver selections above. The appraisal's consequence channel C had scored a death as a RISE (it compared the respawn frame with the dying frame); it is now scored as the life-value module pays a death. `p2_20261116c_tests`, `_lifefix` (hazard and chaser, about 3 h), `_validate` run after `p2_20261115b_validate`. Step 1 read: ASS-034 Result 3 (7/7 legs trained, no forgetting seen, one seed). **Step 3 read (2026-11-16, ASS-034 Result 4, one seed):** surprise marks deaths (0.97) and being stuck (0.91), P-AF07-1/-2 MET, -3 unmeasurable (4 pickups), -4 NOT MET (the defect), -4b MET after the fix; control is LOW where control is lost and HIGH at a door SkyBot opens (0.76); in hazard predicted life falls in the 10 steps before a death (0.71, beyond chance), not seen in chaser. The single-shuffle instrument check was too tight; Amendment 6 replaces it with a circular-shift null (`tools/appraisal_validate.py`; anticipation: `tools/appraisal_anticipation.py`), post hoc, no verdict changed. The queue is idle at the 3-day run's hold; nothing new staged.
- **Revision 27c (superseded by 27d) (2026-11-16 00:14 UTC; ASS-013 section 38):** active driver `driver_p2_20261115c/tools/campaign.py`, superseding the driver selections above. Queue: `p2_20261115_tour` (step 1, snapshot `p2_20261115_code`, running), then step 3 from snapshot `p2_20261115_code_v2` (manifest `082efe2eef76`): `p2_20261115b_tests`, `_truth` (the appraisal channels S, K, C, N measured in the truth worlds, 12 segments a leg), `_validate` (ASS-034 Amendment 4). The appraisal is `affect.appraisal` (default off, measurement only; `developmental_ai/affect/appraisal.py`). Before it, revision 26b: driver `driver_p1_20261111b`, snapshot `p1_20261111_code_v2`: the Phase 1 rerun (`p1_20261111b_*`) after the first run's instrument defect (ASS-034 Result 1, Amendment 2). Revision 26 (driver `driver_p1_20261111`, snapshot `p1_20261111_code`, manifest `efe0e9f5efac`) ran the first ladder. **Phase 1 COMPLETE (2026-11-12, ASS-034 Result 2): all 5 seeds climbed the ladder; G1 met; forgetting in every seed.** The queue is idle (3-day run paused). **If the tailnet path to `main` times out, `main` may still be up on the LAN (2026-11-12).** Phase 0 ran (GOV-030 section 9.0). Before it, revision 25c: driver `driver_p0_20261111c`, snapshot `p0_20261111_code_v2` (manifest `bd21309ad7c0`). After the replay A/B's report: `p0_20261111_tests`, `_probe_bank`, `_pilot` (WP-24, OC-2). **The 3-day run (`cont_20261109b_*`) is PAUSED by the owner** until Phase 0 is read (`HOLD` in `tools/phase0_program.py`). **Docs: append above the `backlinks:start` marker, never above "Referenced by" (that heading is inside the regenerated block).**
- **Training-memory package, deferred (owner, 2026-11-27; [GOV-033](docs/governance/gov-033-training-memory-plan.md), RES-015 Tier 3):** IMP-50 (learned replay mix: a bandit over replay sources by observed held-out error drop; data selection only, never reward), IMP-51 (that history carried with the brain), IMP-52 (held-out error by learned situation kind), IMP-53 (a training ledger: every training choice judged by its predicted effect), from arXiv 2611.18856. Order: IMP-52 and IMP-53, then IMP-50, then IMP-51; gym tour on Slurm, judged by world-model measures (behaviour waits on ASS-037 3.3). **PROPOSED, nothing built; starts after the reward issue (ASS-037 3.4-3.5) is read and the owner names it.**
- **Reward repair, BUILT NOT RUN (owner, 2026-11-27; [ASS-038](docs/assurance/ass-038-reward-repair-quick-ab-protocol.md), [ASS-037](docs/assurance/ass-037-default-path-audit-and-reference-test.md) 2.4):** all default off. `reward_fixes.rf0` turns on seven fixes (AU-01 to AU-06 and the shaping hazards). The terms are `curiosity.e3b` (E3B novelty, replaces episodic pay), `affect.pay` (emotion pay: channel C only, the validated one, so life_value pain stays 0), and `curiosity.control_progress` (the RISE of action influence per learned kind of effect; `shift` is its falsifier). They run in one helper, `_reward_terms_step` (count 2). Suites `tests/curiosity/_reward_fixes_rf0_smoke.py` and `_reward_terms_rw_smoke.py` run on the cluster first, then the 8-arm conv-policy A/B (`my_way_home`, `health_gathering`, 5 seeds, score never paid).
- **CURRENT STATE, READ FIRST (owner, 2026-11-29). Full records: [ASS-037](docs/assurance/ass-037-default-path-audit-and-reference-test.md) sections 3.2 to 3.6, [ASS-038](docs/assurance/ass-038-reward-repair-quick-ab-protocol.md) section 4.**
  - **The default policy cannot learn.**
    - `policy.arch: rssm` reads the world model's latent and never learns ViZDoom `basic`, even when paid the score.
    - Every arm that reads FIXED features failed: a frozen random world model, the encoder alone, 4x world-model training, 4x time, no dreams, and SB3 with a frozen random CNN.
    - Only a policy that trains its own encoder learns (`conv`, SB3).
    - So every behaviour result before 2026-11-26 measured a learner that could not learn: read them as "unmeasurable", not "the change failed".
    - **FIXED by `policy.arch: hybrid`** (its own CNN beside the detached latent; ASS-037 3.6): it learns `basic` like `conv` (last tenth +72 to +78, 3 of 3, 2026-11-29). Whether the latent adds memory is untested. Use `hybrid` for every later rung. It is not the default (the owner's decision).
  - **Success was labelled death.** `environments/gym_pixels.py` marks every TERMINATED gym episode "died", and `_life_events` treats a game with no `world.died` flag the same way. A kill in `basic`, a maze goal, the FrozenLake goal and a landing all count as deaths. FIXED 2026-11-29 (ASS-038 4.3): `game.death` (`terminal` | `info` | `never` | `{reward_below: X}`, set per gym YAML), ViZDoom's own `is_player_dead()` in the reftest env, `life_value.death_without_flag`; suite `tests/environments/_death_label_smoke.py`. Contaminated: only the `emo`/`both` arms of ASS-038 (P-RW-3, P-RW-4 void) and the labels of `fl3b_20261117_wave` (no result read from them). Minimal worlds (GOV-031 fix 6's hazard claim stands) and real Doom were always correct.
  - **Reward A/B (ASS-038 4.2), on the `conv` learner, score never paid:**
    - RF-0 is safe.
    - E3B and control progress are no better than the fixed default.
    - Emotion pay made learning worse, because of the death label.
    - `my_way_home` is out of reach at 32,768 decisions.
    - `basic` is learned by any reward that ends episodes fast, so it cannot separate reward terms. Use `defend_the_center` (kills do not end an episode; death does).
  - **Owner rules from 2026-11-29:**
    - **No real Doom until the base works again.**
    - **Test bottom-up (ADR-010): a layer is added only after the layer below passes a reference.**
    - **Testing economy:**
      - a dry run whose check asks for each switch's EFFECT counter;
      - then a 3-seed screen;
      - add seeds 4 and 5 only for an arm that leans favourably (the claim rule still needs 5);
      - stop for futility;
      - one question per wave;
      - no arm before its prerequisite has passed;
      - budget sized to where learning shows;
      - fast nodes only.
  - **Reference-test harness (Slurm; see [OPS-012](docs/operations/ops-012-slurm-cluster.md)):**
    - Root: `/srv/openmc/skybot/reftest_20261123/`.
    - Waves: `rw/*.sbatch`, one JSON overlay per arm in `rw/*arms.txt`.
    - Environments: `tools/reftest/vizdoom_scenario_env.py` (the SAME env for SB3 and SkyBot) and `tools/reftest/ref_gym_adapter.py`.
    - Driver: `tools/brain_portability.py tour`, with `PORT_LOG_LEVEL=INFO`. Each leg's result carries `effect_counters` (`run()` runs with its progress printer off, so those counters never print).
    - Code trees: `/srv/openmc/skybot/code/<name>_code`, recorded in its `SNAPSHOT_NOTE`.
  - **Exclude `node1`** (about 9x slower; one run took 11 h). `node2` stays off torch jobs.
  - **Slurm here schedules in submission order:** `nice` and `scontrol top` do not reorder it. To run a short job first, `scontrol hold` the long array and release it afterwards.
  - **Staging pitfalls met on 2026-11-27 and 28:**
    - zsh does not split an unquoted `$VAR` list, which gave an EMPTY tar. Check every ship on arrival (grep for the new symbol).
    - Do not copy `--nodelist` lines between job scripts.
    - The game's controller needs slot 0 plus one entry per NATIVE action, no-op included.
    - A long ssh chain drops: use `ssh -o BatchMode=yes` with `timeout` on the inner hop, and `nohup` for anything that must outlive the connection.
- **Review of November (owner, 2026-11-29; [ASS-039](docs/assurance/ass-039-progress-and-error-review-2026-11.md)):** progress this month was in understanding, not capability. The main cause of the month's defects was that there was no positive control until 26 November. Proposals R-1 to R-6 (a standing "hybrid learns `basic`" check per snapshot, snapshots from commits, recurring lessons turned into checks, a scope hold) are NOT built; the owner decides.
- **Documentation protocol:** follow `docs/README.md` (IDs, naming, register,
  `tools/check_docs.py`). **Cross-references are reciprocal**: after changing links run
  `python3 tools/doc_backlinks.py`; never edit a generated "Referenced by" block. Retired files live in `legacy/`
  and `docs/legacy/` (nothing there is a current instruction). Results are appended, never edited into a protocol.
- **One hour = one complete seed run** (source training, target exposure and
  everything), so each seed gives enough data to judge a change on short
  segments and to promote changes that make SkyBot learn quicker
  ([ASS-007](docs/assurance/ass-007-adaptability-evaluation-protocol.md) §12).
- **Minecraft-only code is removed** unless it is literally the game interface
  (the per-game scripts and configuration every game needs). Anything else that
  cannot be made universal is removed on judgement; what can be is translated
  ([ADR-004 Amendment 1](docs/decisions/adr-004-retire-the-legacy-brain-on-this-branch.md)).
- **Streams may observe a peer's frames, sound and chosen actions**, never its
  engine state (ADR-006 Amendment 1).
- **Adding a game must be easy** (GOV-008 WP-16): only a game interface and a
  checkpoint detector, with no change to the learning code.
- §3 still applies: no commits, branches or deployment unless the owner asks.

---

## 1. What this is

A curiosity-driven neurosymbolic RL agent ("SkyBot") that learns Minecraft
**from scratch — no demos, no videos, no recipes**. The stack:

| Piece | Where | Role |
|---|---|---|
| DreamerV3-style RSSM world model | `world_model/rssm.py` | predicts latents; the dream substrate |
| PPO actor-critic | `policy/actor_critic.py` | the shared policy all skills copy from |
| Options / SMDP | `policy/options.py` | skills as temporally-extended actions |
| ICM + learning-progress curiosity | `curiosity/` | the intrinsic drive |
| Vision magnet + fovea | `llm/vision_scaffold.py` | curiosity-ranked visual seeking |
| Local VLM (qwen2.5vl:7b via Ollama) | `llm/vlm_symbolizer.py` | symbol grounding, unstuck advice |
| Knowledge graph | `knowledge_graph/` | asserted/retracted facts |
| General infrastructure | `infra/` (wired by `infra/stack.py`) | gates, ledger, signal health, empowerment, episodic, affordance, advisor |
| The loop that owns all of it | `core/developmental_loop.py` (**9.4k lines**) | reward assembly, stepping, training |

**The second standing principle (user, 2026-10-17): ONE LEARNING PROCESS FOR
EVERY GAME.** Every learning component — each curiosity and reward term, every
world-model loss, every infra drive — runs identically in every game and ROM
the universal brain plays. No per-game omissions, no `if game == ...` reward
forks. When a term only works in one game because it reads that game's engine
(position, pitch, RAM), the fix is to re-derive it from what any player has —
pixels, sound, own-body senses, buttons — so it runs everywhere, NOT to switch
it off per game. The composer's "coverage/gaze = 0 outside Minecraft"
stopgap (2026-10-17) violated this and is gone: coverage and gaze are off for
the whole universal brain and episodic novelty pays every game (§10). The rule
covers TELEMETRY too: a Minecraft-only `if` around shared income lines hid
them, and broke the ledger, in every other game (§10, 2026-10-18).

**The standing principle:** meaning and skill are *earned from experience, never
declared*. The agent gets pixels and buttons and has to find out what they do.
This is enforced by `tests/policy/_no_scripted_skills_smoke.py`, which fails the build
if a scripted option reappears in the config. If you think you need a scripted
macro — you don't; see §4.1.

---

## 2. Running things

**Always use the repo venv.** System `python3` lacks `yaml`, `torch`, everything.

```bash
cd <repo root>                                     # your local checkout
./venv/bin/python tests/curiosity/_gui_farm_smoke.py        # Python 3.10 (was 3.9.6; measured 3.10.22 on 2026-10-14)
```

**Known Mac-only red:** `_incident_bundle_smoke` contract I (singleton
supervisor) times out on macOS because there is no `flock`; it fails the same
way on an untouched HEAD. It is meant to pass on Linux. It used to leave its
fake `scripts/run.py` agent running even when it PASSED (contract I's
`release` file was deleted with the temp dir before the agent saw it): three
such stubs sat on `main` (2026-10-18), and any one makes `launch_skybot.sh`
refuse a real launch with "run alive". It now reaps every process in its temp
roots (`/proc` cwd on Linux, `lsof` on macOS); verified clean on `main`.
If in doubt: `pgrep -fa "incident_smoke|supervise_skybot"`.

Tests are **standalone `__main__` scripts**, not pytest. Each prints numbered
contract lines and ends with `[name] ALL PASS`. Since 2026-09-19 there IS a
runner, `tests/run_all.py`, in three tiers — but it only shells out to those
same scripts, so running one directly still works and is still the right move
when you are iterating:

```bash
PYTHONPATH=. python tests/run_all.py unit       # parts: shapes, bounds, ~3s
PYTHONPATH=. python tests/run_all.py contract   # design arguments, ~10s
PYTHONPATH=. python tests/run_all.py legacy     # needs gymnasium -> host only
PYTHONPATH=. python tests/run_all.py all        # exit code = failing suites
```

**Layout (2026-10-28).** Suites live in `tests/<group>/` (grouped by subsystem; `tests/README.md` lists the groups) and the offline tools in `scripts/<group>/` (`scripts/README.md`); operational entry points stay at the top of `scripts/`. File names did not change. A suite finds the repo root with three `dirname`s, so move one only together with that line. The campaign runs the frozen `code/` copy (flat layout) and the staged copies (grouped layout): `tools/campaign.py` accepts both for `cat_harness`, and staging the grouped layout must replace `tests/` and `scripts/` in the staged tree with `rsync --delete`, not copy files over it. **Pre-flight 2026-10-29: the unit tier and the contract tier were run on the grouped layout locally for the first time (unit: all pass; contract: 82 pass, one red = the known Mac `flock` red after a path error in `_incident_bundle_smoke` was fixed); the layout is still NOT staged on `main`.**

**The two tiers mean different things.** A `unit` failure is a bug in a
function. A `contract` failure means a DESIGN CLAIM stopped holding — those
docstrings name the live incident and the measured numbers, and one going red
is a finding, not a chore. A `.pth` file in the venv makes `import developmental_ai`
work from any cwd, but prefix `PYTHONPATH=.` anyway — that's the documented form
in every test docstring, and it's what works on the training host.

Training does **not** run on the Mac. It runs on the owned host `main` (not a rented pod)
(`scripts/launch_skybot.sh`, kept alive by `scripts/supervise_skybot.sh`).
See [`docs/operations/ops-005-operations.md`](docs/operations/ops-005-operations.md).

### Stopping a run

`touch runlogs/STOP` — graceful, and the supervisor won't restart it. Do **not**
`kill` the python process: the supervisor treats that as a crash and relaunches.
Also note `pkill -f "tailscale nc <ip>"` will kill the **socat bridge** too
(socat's cmdline contains that string) — this has stranded a run before.

---

## 3. Standing user instructions

- **No git commits, no branches, no deployment ceremony** unless explicitly
  asked. Work and edit in place. (The repo has exactly one commit by design.)
- **Only commit training host-proven changes** — if it hasn't run live, it isn't proven.
- **Never wipe `skill_bank_mc_curiosity/`** on the training host. It is the agent's
  accumulated developmental memory.
- Peer learning between SkyBots is a *feature*, not contamination. Multiple
  agents on one server is a deliberate social-learning experiment.

---

## 4. The recurring bug classes

These have each bitten multiple times. Check for them **by name** in review.

### 4.1 Guard-becomes-latch (≥9 occurrences)

A guard added to stop a bad behaviour becomes a permanent trap because nothing
can ever satisfy it again.

- The competence gate froze at an inherited bias of −5.68 → **all 16 skills, 0
  invocations, forever**.
- `disable_macros: [10]` removed `inventory` — the *only* GUI exit — while
  `use` (which opens villager/chest screens) stayed enabled. SkyBot sat in a
  wandering villager's trade menu for **10,149 consecutive steps**.
- The magnet's cold-start BUDGET latch caused **19 hours of zero reward**.
- The degenerate-signal gate counted *labels* instead of *positives* and
  disabled the magnet live.

- **(2026-10-14, four more, all in the universal-games / Actions work):**
  - A SIGKILLed trainer left its seats' Xvfb running; `seat.py` refused any
    locked display, so after one hard crash **both doom_player seats refused
    on every relaunch**. Fixed: each Xvfb carries `SKYBOT_SEAT_OWNER=<trainer
    pid>` and `Seat.clear_stale_display()` clears dead/orphaned/own locks,
    refusing only another live trainer's or a non-SkyBot X server.
  - A Doom/Player engine or screen capture that died left its stream **dead
    for the whole run** (frozen frame + restart flag every step): the
    lifelong body assumed every env "rebuilds its own world" — MineRL only.
    Fixed: `_maybe_heal_stream` (see §4.2).
  - A failed game `install` with `restart` on stopped training and then
    skipped the relaunch: **training stayed off until a human noticed.**
    Fixed: relaunch runs when stop + sync succeeded, whatever the action did.
  - The opposite edge: the stop step succeeds instantly when nothing runs, so
    any game action with `restart` on **started training on a host someone
    had stopped on purpose.** Fixed: only a run that was live is relaunched.

**Rule:** every guard needs an escape path that the agent can actually reach,
and you must state what re-opens it. If the answer is "a human notices," it's a
latch.

### 4.2 Duplicated-body drift

`developmental_loop.py` steps the environment in **two places**:

- `_run_episode_parallel` (~line 3382)
- `_collect_segment` (~line 4282) ← this is the one SkyBot actually runs

Reward logic is duplicated between them. An edit that lands in one and not the
other is silent — it just doesn't apply live. Use `replace_all: true`, then
**grep to confirm the count is 2**. Several tests assert exactly this, e.g.
`assert src.count("_gui_now2 = bool(") == 2`.

**A body can also share a wrong ASSUMPTION (2026-10-14).** The lifelong body
treated every raised step as "the wrapper rebuilt its own world" — true for
MineRL only. A ViZDoom or Player stream whose engine died raised forever and
was never reset. Now `_collect_segment` counts raised steps per stream
(`_stream_fails`) and calls `_maybe_heal_stream` (bounded rebuild, sliding
`parallel_envs.heal_max_per_hour`, default 6) after
`heal_after_failures` (default 3) or at once when a reset raises. The
episodic body already heals at its boundary via `_parallel_reset`.
`tests/environments/_dead_stream_smoke.py` asserts the wiring.

**A Minecraft-only gate around SHARED code (2026-10-18).** In the progress
printer, every per-term income line AND the per-segment reset of its sum
(coverage, novelty, episodic, imagination) sat inside `if _nb or _bbt:` —
the chop diagnosis, true only when Minecraft break counters exist. In Doom
none of it ran: no line, and the sums were never reset, so the ledger read
lifetime totals as one segment's. Now its own block, outside the gate
(`_no_engine_reward_smoke` H). When you indent new code, check what the
enclosing `if` is actually about.

**There is a THIRD body, and it is unwired** (found 2026-09-22): `_run_episode`
(~line 3645), the single-env path. It has **none** of Waves 1–2 or Phases 1–7 —
no `info["sensors"]`, no `_augment_proprio`, no `_wm_proprio_batch`, no
`_flow_senses`, no `_spatial_step`, no `_phase_mark`. Reaching it is easy and
silent: `parallel_envs.num_envs <= 1` sets `_use_parallel_envs = False`, which
raises if `lifelong.enabled` is true and otherwise drops straight into it.
**So `num_envs: 1` is not "the same agent with one client"** — it is the
pre-Wave-1 agent. Keep `num_envs: 2`, or port the wiring first.

### 4.3 The γ-discounting defect in state costs

A potential written the textbook way, `F = w(γΦ′ − Φ)`, pays **`−w(1−γ)Φ` every
step Φ is held constant**. For a *cost* potential (Φ < 0) that flips the sign:
sitting still becomes a **wage**.

This shipped once and the log showed it: `Gaze level: +0.00014/step` — the agent
was being *paid* to stare at the pitch clamp.

**Rule:** telescoping potentials are for *progress*. A **state cost** must use
the **plain difference** (`γ = 1`), so it charges on entry, refunds on exit, and
pays exactly **0** while pinned. `tests/curiosity/_gui_farm_smoke.py` encodes both forms —
the flawed one is kept as a regression witness.

Corollary: a telescoping potential **structurally cannot discourage dwelling**.
If you want dwelling to hurt, you need a genuine per-step cost, not a potential.

### 4.4 Reward-channel confusion

`intrinsic` is **zeroed while a GUI is open**. Any penalty you put there is
erased exactly when you need it. GUI/dwell costs must land in `prim_extrinsic`,
*before* the zeroing line. Meanwhile the magnet's shaping was added to
`prim_extrinsic` and so kept paying through an occluded camera — that leak was
77% of all income during the villager incident.

**Before adding any reward term, answer:** which channel, is it gated, does it
survive occlusion, and what does it pay while the agent does nothing?

### 4.5 One-way doors in the action space

Never offer an action that *opens* a state without the action that *closes* it.
Enforced by `test_no_one_way_doors` in `_gui_farm_smoke.py`.

### 4.6 Skills are copies, not memories

A minted skill is a **byte copy of the shared policy** (measured cosine
0.869–1.000; three pairs bit-identical; slot signal attenuated 20×). So:

- **Never key effects on a skill's `name`** — the name carries no weight.
- Merging the skill bank **does not stick**; skills re-derive from goal
  `slot_keys`.
- "Mastery" is currently unmeasurable (3 of its 4 ingredients don't exist).

---

## 5. Debugging discipline

**Measure before theorizing.** This project has burned days on plausible
theories. Two examples worth internalizing:

- The 19-hour zero-reward stall "was curiosity exhaustion." It was a cold-start
  budget latch.
- The `places` counter looked like it proved wasted no-ops. It lists
  `iron_axe: 2281` and `acacia_door: 3004` — the heuristic is **garbage**. Don't
  build an argument on a counter you haven't validated.

**Falsify your own fix.** The gaze-level potential above was caught by a test
written for a *different* bug. Write the test that would catch you being wrong,
not the one that confirms you're right.

**When you find a real failure, encode it as a test.** The convention here is a
long docstring naming the live incident, the measured numbers, and the contracts
— see `_gui_farm_smoke.py` and `_no_scripted_skills_smoke.py`. That's why
reversing a principle requires deleting a test that explains itself, rather than
quietly appending four lines of YAML.

**Don't trust `STATE.md`.** It has been stale and sent a session chasing a
terminated host while the live one ran elsewhere. Verify against the running
system.

---

## 6. Live infrastructure

- **HOST ACCESS: read [OPS-008](docs/operations/ops-008-host-access.md) before connecting to anything. Never guess a login, key, address or port; the real values are only in the untracked CLAUDE.local.md and the runner `.env`. Everything below that mentions `root@`, a rented pod, `POD_*` or a rotating port is history.**
- **Training host (since 2026-09-22): the user's own main computer**, not a
  rented training host. Ubuntu Server at its LAN address (`MAIN_HOST` in the runner `.env`;
  real IPs live in the untracked `CLAUDE.local.md`, never in this public repo), on the **LAN and the tailnet
  at once**. RTX 5050 (8 GB), Ryzen 5 5500 (6c/12t), **16 GB RAM**, 256 GB NVMe
  — far tighter than the training host it replaced (16 GB VRAM, 128 cores, 125 GB RAM),
  and several config values were cut to fit (see below). Everything still
  installs at `/workspace/devai` and deploys as `MAIN_USER` (the login recorded in CLAUDE.local.md; never assume `root` or `skybot`, see OPS-008), deliberately: the box
  is shaped like a training host so almost nothing needed changing. **One thing did, and
  it cost a failed deploy (2026-09-22): `/workspace` itself.** On a rented GPU host that
  was the platform-mounted network volume, present before any script ran —
  nothing in this repo has ever created it, and `provision_host.sh` opens with
  `cd /workspace/devai || exit 1`, so it cannot be what makes it either. On an
  owned box nobody mounts it, and `rsync` creates only the LAST path component,
  so the deploy died on `mkdir "/workspace/devai" failed: No such file or
  directory (2)` — **exit code 11, which reads like a permissions problem and
  is not one.** `deploy_skybot.sh` now creates it and prints the filesystem and
  free space, because a silently-created `/workspace` on the root disk is also
  how you would learn far too late that a data volume failed to mount.
  The former rented GPU host is off. Its IPs, once listed in an external
  runbook, are **stale**.
- **Everything targets the host via the runner's `.env`**, never a value in the
  tree: `MAIN_HOST`, `MAIN_SSH_PORT`, `MAIN_SSH_KEYFILE`, `MAIN_USER`,
  `MC_SERVER_TS_IP`. To
  move hosts again, edit `.env` — not the repo. See `docs/operations/ops-001-ci-setup.md`.
  **These were `POD_*` until 2026-09-22** (138 occurrences across 14 files).
  Renamed because the name had stopped describing the thing: there is no training host,
  the target is the owned box `main`, and the port no longer rotates. There is
  deliberately **no `POD_*` fallback** — every consumer guards with `:?` and
  names the missing variable, so a stale `.env` fails loudly at the preflight
  instead of expanding to an empty-user `@host` and reporting `Could not resolve hostname`.
- **`MAIN_USER` (added 2026-09-22) — the login account, was hardcoded `root`.**
  a rented GPU host only ever gave you root; `main` is a normal Ubuntu box, so it is
  `skybot`. Default stays `root`, so a root host is unchanged. **A non-root
  `MAIN_USER` REQUIRES PASSWORDLESS SUDO on the target** — provisioning installs
  apt packages and creates `/workspace` under `/`. `provision_host.sh` now routes
  every privileged command through `$SUDO` (empty when already root) and aborts
  at the top with a `sudoers.d` recipe if `sudo -n true` fails; it runs detached
  under `nohup` with no tty, so a password prompt would not block visibly — it
  would just fail stages silently amid `set -x` noise.
- **Keep `MAIN_HOST` an IP, not the name `main`.** The runner on `node1` is
  **dockerized**, and `docker/runner/docker-compose.yml` sets no `extra_hosts`
  and no `dns`. A container does not inherit `node1`'s `/etc/hosts`, and mDNS
  (`main.local`) needs an avahi client it does not have — so a name that
  resolves perfectly in your shell fails inside the container as `Could not
  resolve hostname`. Use `<login>@main` (login in CLAUDE.local.md) in hand-typed commands; leave
  the `.env` on the address. To use the name there too, add
  `extra_hosts: ["main:${MAIN_HOST}"]` to the runner service first.
- **`podlogs/` is now `runlogs/`, and every `pod_*` file is `host_*` (2026-09-22).**
  267 references across 61 files; `host.yml` became `host.yml` (safe — `deploy.yml`
  triggers on `workflows: ["ci"]`, never on this one). **THE TRAP IS BRAIN STATE,
  NOT CODE.** `break_memory_path` lives under that directory, so any backup taken
  before this rename carries `podlogs/` paths: restoring one onto a renamed tree
  silently starts the break memory EMPTY rather than erroring, and the agent
  re-opens every mastered block tier at full worth. On restore, `mv podlogs
  runlogs` FIRST. This was safe to do now only because `main` was unprovisioned
  and the old host was already off — there was no live state to orphan.
- **`workflow_run` RUNS THE WORKFLOW FILE FROM THE DEFAULT BRANCH (2026-09-22).**
  `deploy.yml` triggers on `workflow_run: workflows: ["ci"]`, so GitHub executes
  **`main`'s copy of `deploy.yml`**, never the branch you pushed. Its
  `actions/checkout` still pins the CODE to the triggering sha — so you get the
  new scripts running under the OLD workflow, which is a genuinely confusing
  split. It cost a red deploy right after the `POD_*`->`MAIN_*` rename: `main`
  still demanded `POD_HOST`, and the error text was the pre-rename wording,
  which is the tell. **Editing `deploy.yml` on a feature branch does nothing
  until it lands on the default branch.** The stopgap is putting BOTH old and
  new names in the runner `.env`; the fix is merging the workflow to `main`.
- **The runner lives on `node1`, a DIFFERENT machine from the training host.**
  `node1` runs the self-hosted Actions runner and holds the only `.env`; `main`
  (address: runner `.env`) is the box everything deploys to. Its `hostname` really does
  print `main`, which is the quickest way to tell which one you are sitting on.
- **Game server:** the user's own Paper server, on **another LAN machine**,
  reached through `socat` → `127.0.0.1:25565` exactly as before. The bridge now
  has **two far sides** and picks by address family: RFC1918 goes over plain
  TCP on the LAN, everything else (tailnet 100.x, MagicDNS names) keeps
  `tailscale nc` untouched. **Tailscale is fully retained** — it is the path
  again as soon as ethernet is back, via one `.env` value. The endpoint the
  agent sees is `127.0.0.1:25565` either way, which is why
  `environment.remote_server` never changes. The *server* is the client-count
  bottleneck, not the host: 4 MineRL clients produced 0 segments in 17 minutes.
  2 is the proven number, and `remote_server_scope: all` puts **both** streams
  on the Paper server (no stream runs a local generated world).
- **What the 16 GB box forced (2026-09-22).** `buffer_growth` was capped at
  **2 GB** (`hard_max_gb` 16 → 2, `max_ram_frac` 0.6 → 0.15) and
  `block_transitions` 25000 → **5000**. That last one is not cosmetic: the
  **initial block is allocated per stream WITHOUT a budget request** —
  `ReplayBuffer.__init__` allocates outright and only `maybe_grow()` calls
  `MEMORY_BUDGET.request()` — so real RSS exceeds `hard_max_gb` by
  `num_streams × block_transitions` always. At 25k blocks a "2 GB" ceiling
  measured **3.70 GB**. Revisit `block_transitions` whenever `hard_max_gb`
  moves. `OMP_NUM_THREADS` is 6, not 16.
  **FIXED 2026-10-18 (mock deploy):** 8 Doom streams held **5.6 GB under a
  "2.0 GB" budget** — the first blocks AND the proprio column (30 % of a
  row, missing from every grow request). The budget now counts both
  (`MEMORY_BUDGET.charge`, `bytes_per_row`) and N streams' first blocks are
  shrunk to fit it, so `hard_max_gb` is the real ceiling
  (`_replay_budget_smoke`, census contract C). The legacy brain's replay is
  now a true 2 GB; the universal brain sets 5.5 GB (§10).
- **Ollama** serves the VLM on the same GPU. `fovea_interval: 12` cost **28% of
  the step rate**; 30 is the tuned value. VLM frequency trades directly against
  training throughput.
- **Backups:** brain state (`world_model.pt`, `symbolizer.pt`, `familiarity.pt`,
  `magnet.pt`, `knowledge_graph.json`, `options_state.json`, break memory, skill
  bank) lives **only on the training host**. A training host died with ~11 days of
  unbacked state. Moving to owned hardware removes the *training host-terminated* risk
  and replaces it with *disk failure* — 256 GB, one NVMe, no redundancy — so
  the habit still stands: **rsync the brain host→Mac periodically during long
  runs.** Code always flows Mac→host, so code is never at risk.
  **`pull_brain.sh` does not exist** despite `deploy_host.sh`'s header citing
  it; nothing automates this yet.

---

## 7. MineRL / environment gotchas

- `mine_block` stats **restart at 0 on every reset** — a new world per mission.
  Use per-episode marks; never baseline against a running total.
- `FlatInventoryObservation` gives item→count with **no slot indices**. There is
  no equip action and `equipped_items` is dead in MineRL 1.0 — mainhand must be
  derived from evidence (see `_last_placed_item` in `minerl_env.py`).
- World persistence is **impossible in this fork** (measured). Each episode is a
  fresh world; anything that must persist has to live in the brain, not the map.
- Multi-agent usernames go through `handlers.MultiplayerUsername` on a
  **per-instance** spec. Slot 0 keeps the bare name `SkyBot` (the offline UUID
  owns that player's data).
- Boot hangs are solved by **VirtualGL EGL + per-core `taskset`** (an NVIDIA/AMD
  memcpy race); this is baked into `provision_host.sh`.

---

## 8. Where to look

| Question | File |
|---|---|
| Why isn't it acting? | `docs/assurance/ass-002-action-stall-audit.md` — 30+ ranked issues |
| Domain-independent redesign | `docs/architecture/arc-003-general-infrastructure.md` — 57 changes |
| Open findings | `docs/governance/gov-003-audit-findings.md` |
| Depth/flow from motion | `docs/research/res-002-perspective-learning.md` — waves 1-2 |
| Sensors, slots, action space | `docs/research/res-003-plurality-roadmap.md` — phases 1-7 |
| How any of it gets proven | `docs/assurance/ass-005-testing-plan.md` — stages 0-5 |
| What's next | `docs/governance/gov-002-next-objectives.md`, `docs/governance/gov-001-research-roadmap.md` |
| Host ops | `host_repository/docs/{RUNNING,PROVISIONING,TRANSFER,RECREATE}.md` |
| Live config | `configs/minecraft_skybot.yaml` (the only one that matters) |
| One brain, many games (Doom, …) | `docs/architecture/arc-004-universal-games.md`; `configs/universal.yaml` + `configs/games/*.yaml` |
| Steam / browser / exec launchers | `docs/architecture/arc-004-universal-games.md` §11.1; `developmental_ai/environments/player/launchers.py`; examples in `configs/games/examples/` |
| Installing a game, the game depot | `docs/architecture/arc-004-universal-games.md` §12, `docs/operations/ops-005-operations.md` "Game depot"; `tools/game_install.py`, `scripts/depot_sync.sh` |
| Which Actions workflow does what | §10 below |
| Skill discovery (surprise x agency, effect keys, probation) | `docs/research/res-005-skill-discovery.md` |
| World-model size, the pyramid, growth | `docs/research/res-004-rssm-size-experiment.md` |

---

## 9. The honest scoreboard

Keep this in view; it's the point of the project.

- **399 blocks broken in host history → exactly 1 log, ever.** Later runs reached
  13,305 breaks with **35 logs**; all log skills sit at **0/20**.
- Chopping a tree — the original objective — **has never been learned**.
- Most historical "progress" was the agent finding a way to get paid for doing
  nothing: staring at the sky (96% of drive), sitting in a menu (77% of income),
  holding attack against an unreachable trunk (96% of option activity, 0 logs).

When you evaluate a change, ask what it does to *that* scoreboard — not to the
reward number. The reward number has been wrong every single time.

---

## 10. GitHub Actions, games and installs (2026-10-14)

### The five workflows

| Workflow | Trigger | Runs on | What it does |
|---|---|---|---|
| `ci` | every push / PR | GitHub-hosted | the test gate. Since 2026-10-14 it also runs the universal suites (`_universal*`, `_vizdoom`, `_rewind`, `_player_adapter`, `_launchers`, `_game_install`, `_dead_stream`) — before that NONE ran on Linux, though CI installed vizdoom "for" them. |
| `deploy` | after `ci` passes, or by hand | node1 runner | sync code + 4 host-side smokes. **Refuses while training is live** (a red `deploy` after a push during a run is that guard working). |
| `host` | by hand | node1 runner | `status` / `connect` / `launch` / `stop` / `provision`. |
| `Doom` | by hand | node1 runner | `engine`: `vizdoom` (game `doom`) or `player` (game `doom_player`, real Chocolate Doom). `status` / `install` / `enable` / `disable`. |
| `Minecraft` | by hand | node1 runner | `status` / `enable` / `disable` / `legacy`. |

Removed on 2026-10-14: `pipeline` (stop→deploy→connect→launch + a daily
cron health check — it duplicated `host` + `deploy`), and `game-doom` +
`game-doom_player` (merged into `Doom`); `game-minecraft` became
`Minecraft`. The "Dependency graph" run by `dependabot[bot]` is **not a file
in this repo** — it is GitHub's *Automatic dependency submission* setting
(Settings → Code security), and can only be turned off there.

**Order:** once per bare box `host → provision`; once per game `Doom →
install` (**install never stops a run** since 2026-10-16: it uses the code the
last `deploy` put on the host; only `enable`/`disable` stop + relaunch,
because the games file is read at launch); per code change `host → stop` (if live) → push (`ci` → `deploy`) →
`host → connect` (if Minecraft is enabled) → `host → launch`. A game action
with `restart` on does stop → sync → change → relaunch itself, and relaunches
**only if training was running**. Before enabling Minecraft, `host → connect`.

### Legacy vs universal brain

`runlogs/games.enabled` decides at every launch. **Absent** = the legacy
Minecraft-only brain (`configs/minecraft_skybot.yaml`, its accumulated state).
**Present** = the universal brain under `brain_universal/`, which **starts
fresh**. The first `enable` of any game creates the file; `Minecraft →
legacy` deletes it (kept as `.bak`) and is the only way back. Enabling Doom
from a legacy host gives a Doom-only universal brain — Minecraft is not added
for you. `host → launch` always starts ONE trainer; which games it plays is
that file.

**The legacy brain's STATE IS NO LONGER ON `main` (owner, 2026-10-18).**
Archived to the Mac (`~/SkyBot_archive/legacy_brain_main_2026-10-18/`,
2,939 files, sha256-verified on both machines, `RESTORE.txt` inside), then
removed: `logs/checkpoints/`, `skill_bank_mc_rssm/`,
`runlogs/foundation_shadow/`, `runlogs/breaks_by_type.json` and the legacy
infra files in `runlogs/` (anticipation/consequence state, decision traces,
help requests) — 4.2 GB, nothing the universal brain reads. So `Minecraft →
legacy` now starts an EMPTY legacy brain unless the archive is restored
first. `configs/minecraft_skybot.yaml` stays: it is the BASE the universal
config is composed on top of, and `mc-build/` stays: every brain needs it
to play Minecraft. Also deleted: `logs/mc_928.log` + `mc_929.log`, 6.1 GB of
MineRL client stdout (2026-10-08, before the stat-name filter loaded);
`logs/mc_*.log` is now capped at 500 MB each by `scripts/cap_log.sh` (glob
mode) whenever Minecraft is enabled (`_cap_log_smoke`).

### Installing games: `tools/game_install.py` and the depot

- What a game needs lives in its YAML `game.install` (`apt`, `apt_optional`,
  `debs`, `pip`, `roms`, `files`, `note`); `game_ctl.sh <game> install` and
  provisioning STAGE 4d/4e both call the installer — **one install path**.
- **The failure that started this:** `Doom → player → install` on `main`
  fetched 79/83 packages at ~127 kB/s, then four from `esm.ubuntu.com`
  (Ubuntu Pro) timed out **over IPv6** (`Could not wait for server fd`).
  Commit 11277c6 "IPv6 fix" only added retries — and its run on 2026-10-15
  failed **identically** (same four packages, same IPv6 address, 12 min with
  5 retries): the failure is DETERMINISTIC, `main` cannot reach esm.ubuntu.com
  over IPv6. Now: `Acquire::ForceIPv4` (`SKYBOT_APT_IPV4=0` disables), short
  timeouts, 3 retries, one `apt-get update` + `--fix-missing` retry, then a
  last install **without the Ubuntu Pro (ESM) sources** — those four are ESM
  security rebuilds of archive packages, so the archive versions satisfy it
  (loud WARN; ESM builds return on the next `apt upgrade` that reaches ESM;
  `SKYBOT_APT_ESM_FALLBACK=0` disables). Already-installed packages are
  skipped before apt runs. Host-level fix worth doing once on `main`:
  `curl -6 -sI https://esm.ubuntu.com` vs `curl -4 ...` — if only -6 fails,
  `echo 'Acquire::ForceIPv4 "true";' | sudo tee /etc/apt/apt.conf.d/99force-ipv4`.
- **Why a stop is slow (~13 min measured on the old host; on `main`,
  tiny x 8 Doom, 196 s incl. an 11 s save of 80k transitions — 2026-10-18):** `touch runlogs/STOP` is read only BETWEEN segments
  (`segment_steps: 1024`), then `close()` writes the checkpoint and the replay
  buffer (`buffer_persist_max_gb: 8`). Never `kill` it — the supervisor
  relaunches a killed run.
- **HOST-PROVEN (2026-10-15):** that same failed run relaunched training
  afterwards (`run pid: 347953 (LIVE)`) — relaunch-after-a-failed-action works
  on `main`.
- **Deploys never re-download games.** `deploy_skybot.sh` rsyncs named
  folders without `--delete`; apt packages and `roms/` survive every deploy.
- **The game depot:** `<repo>/depot/` on the host (gitignored, never synced
  by deploy) = apt's download cache, pip wheels, hand-dropped `.deb`s, game
  files. The runner keeps the LAN copy at `/home/runner/_work/depot` (zero
  setup) and `scripts/depot_sync.sh` syncs it to the host before an install
  and back after, so a rebuilt host installs over the LAN. Neither sync can
  fail an install. Optional visible folder: `docs/operations/ops-005-operations.md` "Game depot".
- `fetch_roms.sh` takes the first source whose sha256 matches (depot →
  vizdoom wheel → apt `freedoom` → GitHub zip via Python `zipfile`). It used to
  need `unzip`, which nothing installs.

### Launchers: exec, Steam, browser

`game.launcher` (`launchers.py`; old `launch:` = exec, unchanged).
- **Steam client mode** (`steam -applaunch`): ONE per Linux user — a second
  launch is forwarded to the running client and opens on ITS screen. So
  streams must be 1 (compose refuses more), and a seat refuses — without
  crashing, re-checked every restart — while a Steam client it did not start
  runs. Needs a one-time human login on the host. **Direct mode** (`exe:`):
  any streams, DRM-free only.
- **Browser** (Chrome/Chromium/Firefox, kiosk app, private profile per seat):
  Ctrl/Alt chords and F-keys are browser shortcuts that leave the game — a
  one-way door (§4.5), refused unless in `launcher.allow_keys`.
- Every game process carries `SKYBOT_SEAT=<display>`; teardown kills by that
  marker because Steam and browsers re-parent children out of the seat's
  process group.
- `game.requires:` lists files the game cannot start without; the launch
  preflight refuses if one is missing (doom_player without its WAD otherwise
  trained on a black screen). The preflight now fails CLOSED.

### Rewards: no engine reads outside Minecraft (2026-10-17)

User rule for the universal brain: rewards only as a player could get them.
A live Doom run had `coverage` at **85 % of income** (ledger ALARM 52
segments, a farmed strafe/walk/run loop, still MAP01 / 0 exits) — computed
from the engine's player position; `gaze` from its pitch. **The RED sensor
guard only covers INPUTS; a reward computed in an env adapter never passes
through the sensor bus.** `compose_run_config.py` now forces
~~`curiosity.coverage_weight` and `gaze_weight` to 0 whenever a non-Minecraft
game is stream 0~~ — **replaced the same day** under the one-learning-process
rule (§1): coverage and gaze are OFF for the whole universal brain
(Minecraft included; the composer's per-game branch is DELETED), and
**episodic novelty** (`curiosity/episodic_novelty.py`, NGU-style kNN over the
agent's own view, memory per stream per life) pays EVERY stream of EVERY
game, from one helper in both stepping bodies. Chosen by the user from a
graded comparison on real Doom (`docs/research/res-004-rssm-size-experiment.md`, "Replacing
coverage"): 0.375x on the farm loop vs 0.96x for the old coverage-era view
term. `tests/curiosity/_no_engine_reward_smoke.py` asserts every game composes the
IDENTICAL curiosity block. The legacy Minecraft-only brain is unchanged.
Before adding ANY reward term, ask: could a player see this, in every game?
- **Dead reckoning was integrating sideways motion BACKWARDS — fixed
  2026-10-17, in BOTH games.** Both adapters wrote `lat = dx*fz - dz*fx`
  (LEFT-positive) while DeadReckoner and the occupancy map
  (`spatial/memory.py`: "strafe right l -> dx = +l") read it RIGHT-positive.
  Measured in Doom: strafing right moved the agent -3.95 blocks, the
  estimate +3.94; graded, the dead-reckoned place was at chance (AUC 0.49),
  and the occupancy map smeared the same way. Now ONE projection,
  `sensors/heading.body_components`, feeds both adapters, and a round-trip
  unit case pins it (every older test moved straight ahead, lat = 0, which
  is how the sign survived). Real-engine contract: `_vizdoom_smoke` K, worst
  error 0.000 blocks over walk/turn/strafe both ways. The lateral SENSE
  changed sign: the legacy Minecraft world model sees one input flip.
- **Experiment scripts on `main` must NOT `sys.path.insert(0, ".")`** from
  `/workspace/devai`: that imports the DEPLOYED code ahead of the staged
  `~/size_exp/code`. It silently graded one comparison with an old encoder.
- **Off the LAN, reach `main` over Tailscale** (`ssh <host-login>@main` via
  MagicDNS; the login is in CLAUDE.local.md); the LAN address times out.

### World-model size experiment (2026-10-17)

`tools/rssm_size_experiment.py`, plan in `docs/research/res-004-rssm-size-experiment.md`
(pre-registered decision rules; stages A-D toward a growing RSSM). **Do not
trust Apple-GPU (MPS) runs of the world model:** tiny and small diverged to
NaN by step ~107-200 on MPS while the same batches stayed finite on CPU;
MPS also cannot run the flow head at all. The live world model is **129 M
parameters**. The real sweep needs `main` (`--device cuda`) with training
paused.

### THE WORLD MODEL'S LATENT WAS COLLAPSED (2026-10-17) — a bug class

Measured on `main`, same data: the posterior carried **0.00-0.06 nats per
frame** (z-info = unclamped KL(post||prior) summed over latents), KL sat at
its free-nats floor (`kl 0.110` in every log) and imagination barely beat
"the frame never changes" (0.94x). Every world-model size scored the same,
because none was using its latent. **Cause: reconstruction was a MEAN over
49,152 pixel values** — too weak a gradient to pay z for carrying anything.
Summing it (DreamerV3) gave 19.9 nats and 0.764x at step 3,000; inverse-head
off or DreamerV3-KL alone changed nothing. Also: the inverse-dynamics head
read `[h, z]` and `h_{t+1}` is built FROM `a_t`, so its 0.000 loss was the
answer read off its own input. Fixes are config keys set only in
`configs/universal.yaml` (`world_model.recon_reduction: sum`,
`inverse_input: embed`); the legacy Minecraft brain is unchanged.
`tests/world_model/_posterior_collapse_smoke.py`. **Lesson: `kl 0.110` is not a healthy
number — it is the floor. Watch z-info, not the clamped KL.** The autoscaler
logs z-info every segment and holds while it is below 1 nat.

- **Resume pre-flight now checks tensor SHAPES, not only keys.** A checkpoint
  with the same key names but a different width used to pass, then torch
  copied every matching tensor and raised at the end — the "FAILED mid-load
  ... partial hybrid" line in the deploy smoke log. Now refused before any
  copy; the module starts cleanly fresh (`_resume_smoke` 3c). The first
  universal launch after the fix therefore starts a FRESH world model.
- **The autoscaler** (`developmental_ai/infra/autoscaler.py`, universal brain
  only, `infra.autoscaler` in `configs/universal.yaml`): world-model size x
  stream count, **recommendations only** — an `infra/autoscale:` line per
  segment and `brain_universal/infra/autoscale.json`; nothing grows or shrinks
  the model yet (stage D). Signals: fresh-data loss on each stream's newest
  window (never sampled for training — `replay_buffer.newest_sequence`),
  training loss, z-info, replay ratio, seconds per decision, VRAM.
  `tests/infra/_autoscaler_smoke.py`.
- **Overhead, measured:** world-model training is kernel-launch-bound at the
  live batch 8 (batch 16 = +57 % frames trained/s for live, 4.9 GB; batch 32
  OOM) — not changed, the live process was at 5.7 GB of 8. The acting loop's
  biggest cost is ICM training every step (27 %, deliberate — see
  `curiosity.train_every`). The viewer composed its panel every step (9 %); it
  now composes at <= 10 Hz while watched, every 2 s otherwise.
- **Size sweep, valid (with the fix):** tiny 0.758x / small 0.781x / medium
  0.773x / live 0.798x open-loop at 5,000 steps — **size does not matter at
  this stage** (pre-registered rule 1); tiny trains 1.38x faster. Start small,
  more streams; grow later (`docs/research/res-004-rssm-size-experiment.md`).
- **Stage D is built, actuation OFF** (`infra.autoscaler.actuate: false`):
  `world_model/growth.py` grows the RSSM function-preservingly (verified to
  ~3e-7), `tools/grow_brain.py` grows exactly or shrinks by relearning (only
  within tolerance), `brain_universal/scale.json` is what the composer builds
  at every launch, `runlogs/SCALE_RESTART` + supervisor `kind=scale` relaunch
  without counting a crash. Checkpoints now carry `world_model_arch.json` —
  a brain saved before this cannot be resized until it has run once.
  `tests/world_model/_growth_smoke.py`.
- **Growth bug found on CUDA:** growing a model built on the GPU mixed GPU
  and CPU tensors and raised; the tool and the Mac tests ran on CPU only.
  Fixed (both sides moved to CPU); verified on main's GPU (max diff 1.9e-7).
- **Fused Adam** (`world_model.fused_adam`, universal brain): +11 % frames
  trained/s, same memory. torch.compile / CUDA graphs were SLOWER (0.242 vs
  0.204 s/step). Batch 12 = +46 % but ~1 GB more — measure in the full loop.
- **PPO warm start, built (2026-10-17, universal brain):** resume component
  `policy_features` restores the policy's FEATURE layers (`actor.shared`,
  the knowledge conditioner, a conv encoder) and leaves the action head and
  critic FRESH, then boosts the entropy coefficient (x3, decaying linearly
  to x1 over 20 PPO updates; `loop.policy_features_boost`). The whole
  `policy` is still refused by name. GATED on world_model restoring (the
  features read its latent): the first launch after the inverse-head change
  starts a fresh world model, so it is correctly SKIPPED then and first
  applies the launch after. A reshaped stored policy (stage D growth, sensor
  change) is refused before any copy. Verified in the real Doom loop both
  ways. `tests/policy/_policy_features_smoke.py`. Kickstarting (a KL pull toward the
  old policy) remains an untested alternative.
- **KICKSTARTING, built as the comparison arm (2026-10-17, OFF):** resume
  component `policy_kickstart` makes the stored actor a FROZEN TEACHER; the
  policy starts fresh and PPO adds w x KL(teacher || student), w decaying
  linearly to 0 over `loop.policy_kickstart.updates`, then the teacher is
  dropped. Gated on world_model like policy_features. Not in any resume list
  until the live comparison (fresh vs features vs kickstart) decides.
  Contracts in `_policy_features_smoke` F.
- **`GATE OVERDUE: 'learned_options'` on Doom — investigated (2026-10-17):
  Doom can NEVER mint a learned skill.** Goal discovery triggers only on
  spikes of the game's EXTRINSIC reward (`achievement_goals._is_spike`), and
  Doom pays 0 by design; and a slot without a Minecraft effect key
  (`break_<blk>`, from `mine_*` counters) is refused at mint time as a
  `discovered_N` fossil. So the whole skill/option system is Minecraft-only
  — a violation of the one-learning-process rule (§1). The alarm itself was
  false: it fired on an EMPTY bank, pointing at competence/probation gates.
  Fixed so far (telemetry only): an empty bank now reports a separate
  `skills_minted` gate, `learned_options` closes only when skills exist; and
  the learned-slot index is recomputed every decision (it was cached at the
  first act(), so skills bound later were never counted — also in Minecraft).
  `tests/policy/_skills_gate_smoke.py`.
  **CHOSEN DESIGN (user, 2026-10-18), NOT built yet — full plan with
  pre-registered decision rules in `docs/research/res-005-skill-discovery.md`. Minecraft uses
  the SAME trigger and keys in the universal brain (owner's choice); its
  `mine_*` counters become the evaluation answer key. Step 0 (measure the
  trigger on recorded Doom play) runs with training PAUSED:**
  - **Trigger = surprise x agency**, identical in every game: a spike of
    world-model surprise (unclamped KL(posterior || prior), z-scored against
    the stream's running baseline) that the agent's OWN action caused (the
    action-conditioned prior differs from the action-averaged one). Life
    boundaries, respawns and rewinds excluded. Replaces the extrinsic-reward
    spike (`achievement_goals._is_spike`), which never fires in Doom.
  - **Acceptance = both:** (1) a game-agnostic LATENT EFFECT KEY — a
    cluster of the before->after latent change at the trigger, `effect_N`,
    replacing `break_<blk>`; the fossil guard keeps refusing `discovered_N`
    but admits `effect_*`; `required_effects` derived from the keys seen
    instead of hard-coded "break". (2) PROBATION for every learned skill:
    keep it only if invoking it reproduces its effect above chance within K
    attempts, else retire the slot (so junk cannot fossilise).
  - **Order:** measure first — grade the trigger on recorded Doom play against
    an engine answer key (kills, pickups, doors/switches, damage, exits;
    evaluation only) vs noise (flicker, monsters moving) — then build behind a
    config switch, both stepping bodies via one helper, contracts, and a live
    run on main in Doom AND Minecraft.

### Stage C, batch 12 and the warm-start comparison (main, 2026-10-18)

Full tables in `docs/research/res-004-rssm-size-experiment.md`. One seed each, real-time Doom.
- **Stage C (40 min each, fresh brains):** tiny x 8 collected **2.4x** the
  experience of live x 2 at 3.4 vs 5.6 GB, and its world model generalised
  (fresh/train 1.18) where live x 2 memorised (2.32); medium x 4 had the
  lowest fresh-data loss (0.0091). Behaviour did NOT separate: 0 exits
  anywhere, ~55 deaths per stream-hour in every arm. Cost of 8 streams:
  7 decisions/s per stream instead of 12.
- **Batch 12 at live x 2: NOT adopted.** +70 % frames trained per frame
  collected, but WORSE on fresh data (0.0178 vs 0.0141 over the same 9
  segments), more memorising, +24 % acting latency, +0.4 GB. With 2 streams
  the bottleneck is data, not training compute.
- **Warm start (30 min each from the same brain, reward changed at the
  resume):** policy_features died 2.5x less (52 vs 128 / 123 deaths/h) and
  farmed less (11 FARM? flags vs 54 / 20); its feature layers stayed near
  the source (0.375 vs ~1.41 for a fresh init) with a fresh head. Kickstart =
  fresh, because the 40-minute teacher was itself near uniform (KL 0.02
  nats) — it needs a long-trained teacher to be judged. Kept: policy_features
  ON, kickstart OFF. One seed.
- **A NEW universal brain starts at tiny x 8** (owner, 2026-10-18):
  `universal.initial_scale` in `configs/universal.yaml`, applied only at the
  launch (`compose_run_config.py --record-scale`) when there is no scale file
  and no saved world model, then recorded in `brain_universal/scale.json` —
  editing it never resizes an existing brain. The scale record now carries
  the ENCODER width too (without it "tiny" built live's 768-wide encoder, ~6x
  the measured tiny), and `grow_brain.py` keeps it. `main` already had a
  (live-size, pre-fix) brain, so its `scale.json` was written by hand at
  tiny x 8; the old world model is refused at resume and a fresh tiny one
  starts. **Deploy before launching**: the old composer ignores the encoder
  width. `_growth_smoke` I.
- **Three bugs this run found, all fixed:**
  1. **Episodic novelty paid EXACTLY 0 on the GPU** — `_view_key` called
     `np.asarray` on a CUDA tensor row inside a bare `except`, returning
     None. Every Stage C arm ran without it (imagination took 84-91 %). It had
     only ever run on CPU. Now takes tensors and warns once
     (`_no_engine_reward_smoke` G uses a tensor that refuses `np.asarray`).
  2. **The income lines/resets were Minecraft-gated** (§4.2 above).
  3. **The autoscaler advanced its own state in advice mode**, so a live x 2
     run logged "live x 3 -> live x 4". Only an actuated change moves it now
     (`_autoscaler_smoke` G2).
- **With episodic working, it is 66-96 % of Doom income** at
  `episodic_weight: 0.07` (Mac repro 94-96 % in the first segments; main
  W_fresh 66-74 %, measured before the ledger fix) and the farm detector
  flagged loops at +0.03/step. Dominant, not proven farmed — watch it on
  the first live run before trusting the weight.

### Mock deployment on `main` (2026-10-18)

The whole Actions path, run by hand against a SEPARATE root
(`~/mock_deploy/devai` on `main`, venv symlinked, a copy of the real brain),
so `/workspace/devai` is never touched: `ci` on Linux in a fresh python3.10
venv built exactly as `ci.yml` does, from a git commit of the files a push
would carry (`git ls-files -co --exclude-standard`); `deploy` =
`scripts/deploy_skybot.sh` with only the root path swapped, run from that
checkout; `host` launch / stop / status = the workflow step bodies, root
swapped (`SKYBOT_ROOT` for launcher + supervisor). The scripts live in the
session scratchpad, not the repo. Measured: CI tiers 452-465 s of the
1800 s step limit, core smokes ~60 s; deploy 19-21 s; launch to a live agent
26 s; stop 196 s; RSS 9.2-9.6 GB steady (peak 11.2 GB at a resume), 4.2 GB
minimum free; 5.4 steps/s per stream (43.7 transitions/s, vs 57.1 in the
Stage C harness).
Found and fixed:
- **Replay budget undercount** (§6): 5.6 GB held under "2.0 GB". The
  universal brain now sets `world_model.buffer_growth` to 5.5 GB / 0.35 so
  it keeps the replay every Stage C arm trained with, truthfully (verified
  live: reserved == held == 5.25 GB). **Enabling Minecraft in the universal
  brain adds two Java clients (~5 GB): lower it to 2 first.**
- **`launch_skybot.sh` restarted `ollama serve`** right after stopping it
  for a VLM-off config (0 procs before, 1 after); also printed a stray `0`
  (`pgrep -c ... || echo 0`).
- **`deploy_skybot.sh` printed `MAIN_USER`'s real value** (the host login)
  into the public Actions log; now prints the variable's name.
- **`host → status`** said `socat bridge DOWN` and `java clients: 0 (want
  2)` for a Doom-only brain, counted 2 "restarts" per launch, and printed
  nothing (not even its fallback) when crashes.log / dmesg were clean.
- **`_brain_mirror_smoke` 17 depended on the test machine's free disk**
  (`main`'s /tmp is a 7.5 GB tmpfs < MIN_FREE_GB 20); free space is now
  injected unless a contract asks for the real guard (G).
Seen, NOT changed: the ledger ALARMs `DOMINANT source=episodic` (80-89 %)
from segment 3 on — the episodic weight is the owner's call;
`_foundation_ab_verify_smoke` asserts runtime < 60 s (31.7 s on `main`,
58.7 s on an idle Mac, red when the Mac runs two suites at once); CI pins
torch 2.6.0 CPU while `venv_mc` runs 2.11.0+cu128 (the "mirrors the host"
comment in `ci.yml` is only true for numpy); the autoscaler's fresh-loss
window is not persisted, so every relaunch waits 8 segments (~27 min) for a
verdict; the progress block still prints Minecraft-only lines (`Chop
budget`, `Reach`, `Pitch`) in Doom.

### Stage D actuation, run for real (mock root on `main`, 2026-10-18)

Fresh brain (seeded tiny x 8 from `universal.initial_scale`, verified),
`infra.autoscaler.actuate: true` in the mock config only. Live it stays OFF.
- **The actuated path works end to end:** 40 min in, the loop wrote
  `runlogs/SCALE_RESTART` and stopped (replay 71k saved in 10 s), the
  supervisor logged `kind=scale` and relaunched 2 s later, `grow_brain
  --apply-pending` ran, `scale.json` and the composed config followed, and
  the brain resumed (world model, familiarity, replay, policy features).
- **A real tiny -> small grow** (request written by hand, same format,
  through the real launcher): verified function-preserving (max |diff|
  6.6e-7 recon, 2.9e-6 continue), backups kept, resumed at small x 7 with no
  loss spike (fresh 0.0073-0.011 vs ~0.015 before), z-info 26 -> 36 nats,
  same 5.4-5.6 decisions/s per stream, 3.4 GB VRAM, 9.2 GB RSS. The encoder
  stays 128 wide (growth resizes the RSSM only; the ladder's small is 256).
- **What a resize COSTS (by design, not fixed):** after a GROW the whole
  policy restarts fresh — `policy_features` is refused because the latent
  widened (512 -> 1088). After ANY relaunch the action head + critic are
  fresh. A stream cut drops the removed stream's saved replay (5k of 71k).
- **Fixed (autoscaler.py, `_autoscaler_smoke` E + G3, all three red on the
  old code):** (1) the cooldown did not survive the restart that applied the
  change — every launch reset it, so a verdict could follow after 8
  segments, not 16; `autoscale.json` state is now read back at launch.
  (2) "memorising at the max stream count" at the smallest model asked for
  FEWER streams (the VRAM/latency fallback) — less data, more memorising;
  live it turned tiny x 8 into tiny x 7. Now: shrink, or hold at the
  smallest. (3) the gap was ONE segment's (it swung 0.62 -> 1.72 between
  neighbours); now the window's average.
- **Not fixed:** `total_timesteps` restarts at 0 on every launch (the run
  after a 106k-step brain checkpointed "at 7168 timesteps");
  `progress_curiosity` works around it, but the spatial-memory validity
  `age = max(0, total_timesteps - rec["step"])` (loop ~11927) makes old
  records look new if they outlive the run.

### Why the policy was near random, and the fixes (2026-10-18/19)

Full diagnosis and the pre-registered live test: `docs/assurance/ass-003-policy-learning.md`
(ASS-003). Doom entropy of 2.7 "of 3.87" was **97-98 % of uniform** over the
16 real actions (the readout divided by ln 48). Causes, all fixed behind
switches (off = old behaviour; Minecraft and every synchronous game
byte-identical), all built and tested on the Mac, **none yet confirmed on a
live run**:
- **Real-time action lag (the main cause).** ViZDoom and Player return the
  frame the PREVIOUS action produced, so replay, the world model, inverse
  dynamics, curiosity's action gate (attribution 0.0076) and PPO all paired
  each interval with the wrong action. `realtime_credit.*` +
  `core/realtime_credit.py`: executed-action labels, the policy sees the
  state its action will start in, PPO is paid one interval later
  (`_realtime_credit_smoke`; `tools/replay_lag_probe.py` finds the shift in
  any saved replay).
- **PPO:** the KL stop is judged on the whole rollout (it fired on the first
  noisy 32 rows); masked logits no longer count toward the logit cap; the
  bootstrap value gets proprio; distillation is skipped when its weight is
  negligible (Adam cancels the scale) and masked to executable actions
  (`_ppo_fixes_smoke`). New telemetry: I(S;A) on a fixed probe, KL from the
  first policy, actor grad norm over applied updates, freeze trip point.
- **Reward:** the intrinsic weight no longer anneals toward an extrinsic
  reward the game never pays; the 7 scout streams use stream 0's reward
  function; the farm damp keys on the view, not the engine position.
- **Persistence:** `policy_full` restores the whole policy when the reward
  fingerprint is unchanged; a grow carries the policy; `lifetime_timesteps`
  survives relaunches; a stream cut keeps its replay; one replay write per
  stop; the entropy readout uses the valid-action maximum.
**Live result (2026-10-20, `main`, 5 runs of 120 min; full table in ASS-003):**
the lag probe finds -1 on 8/8 streams with the fixes off and 0 on 8/8 with
them on, in two seeds; action attribution 0.15-0.20 vs 0.02; state
dependence I(S;A) 0.23-0.32 vs 0.14-0.19; entropy over valid actions 0.87
vs 0.92-0.94; the intrinsic weight stays 0.7 (OFF fell to 0.53); the
policy survives a relaunch. **Behaviour did NOT improve consistently** (ON
better in seed 1, not in seed 0; no exits, still MAP01), so do not claim
better play. The first ON run also exposed a scout-imagination crash
(9,515 tracebacks, bonus silently 0), fixed and tested. Next question:
whether the objective rewards anything action-dependent enough (episodic
novelty is still 80-90 % of income).

### Still unproven on `main` (do these before trusting the player path)

~~`tools/player_spike.py`~~ **PASSED on main 2026-10-17** (grab 10,212/s,
key latency 27 ms, mouse 8.9 px, audio non-silent, 26 % CPU / 172 MB per
game; run from a login shell, so audio under the supervisor is still
unverified); openbox decorations cropping the 640×480 grab; PulseAudio for
a non-root `skybot` after ssh exits (`loginctl show-user skybot -p Linger`);
`/usr/games` on the supervisor's PATH; RAM/VRAM for 2 MC + 2 Doom streams on
16 GB / 8 GB; the dead-stream heal against a real engine death; Steam and
browser launchers have only been tested against fakes.

### Other operational facts from this work

- **Actions logs are public and `.env` values are NOT masked** (only GitHub
  secrets are). Two leaks fixed: (1) `host_exec.sh`, `deploy_skybot.sh`,
  `deploy.yml`, `host.yml` pass `-o LogLevel=ERROR`, because with
  `UserKnownHostsFile=/dev/null` every call printed `Permanently added
  '<address>'`; (2) `deploy_skybot.sh` / `deploy.yml` echoed `$HOST` /
  `$MAIN_HOST` in five messages (`launch with: ... <address> ...`) — they now
  print the variable's NAME. Never `echo` a host value in anything a workflow
  runs. Old run logs that show it can be deleted from the Actions tab.
- A failed Actions run cannot be read from the Mac (no `gh` CLI): ask for
  the step log. **`main` is reachable from the Mac as `<host-login>@<MAIN_HOST>` (login in CLAUDE.local.md)
  only when the user has added the Mac's key** (temporary, 2026-10-17);
  the old `skybot@` login is refused. Deploy does NOT manage `authorized_keys` — a removed
  node1 key must be re-added by hand, or deploy fails at "host reachable".
- **Experiments on `main` run from an isolated copy** (`~/size_exp/code`,
  rsynced from the Mac), never by editing `/workspace/devai` outside deploy.
- `_incident_bundle_smoke` **passes on `main`** (Linux `flock`), confirming
  the Mac failure is the missing `flock` only.
