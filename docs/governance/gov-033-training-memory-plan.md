# Training memory: a world-model trainer that remembers what helped (IMP-50 to IMP-53)

> **Document control:** [GOV-033](../README.md#governance) · Governance / plan · **State:** Proposed; designed, nothing built or run; deferred until the reward issue is resolved · **Custodian:** Repository maintainer · Revision history: Git.

**Status: PROPOSED, nothing built. Deferred: starts only after the reward issue ([ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md) sections 3.4 and 3.5) is read and the owner names it.**

**Date:** 2026-11-27. **Authority:** the owner, 2026-11-27: "Yes please add these four to our improvement register but please also build them out with the right docs and put them on our list of things to do once we get the reward issues sorted out." Register entries: [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) Tier 3, IMP-50 to IMP-53. "Build them out" is read here as build out the DOCUMENTS (design, order, tests, predictions); no code is written until the owner names a package.

**Scope and evidence basis.** Design intent only. The motivation is audit evidence already recorded elsewhere (cited per item); the source paper's gains are from another setting and mostly single runs. Nothing in this plan is a claim about SkyBot.

## 1. Why

**The paper.** Self-Improvement Memory Enables Continual Recursive Self-Improvement ([arXiv 2611.18856](https://arxiv.org/html/2611.18856v1), Google Cloud AI with two DeepMind co-authors, 13 Nov 2026). Its memory belongs to the optimiser, not to the model: every change is stored with its rationale, its predicted and observed outcome and its provenance, grouped by root-cause hypothesis, and re-read every round before the next change. It reports +2 to 4 points, mostly from single runs. The idea carried over is narrow: **SkyBot's world-model TRAINER should keep a record of what each training choice was expected to do and what it did, and choose from that record.** What the world model learns is unchanged in kind; how its data and settings are chosen becomes learned.

**The audit evidence that hand-set training choices fail here.**

| Finding | Where |
|---|---|
| The 32-step episode-window rule left FrozenLake's rows almost never sampled (0.7 % of batches); MEM-1b was needed to fix it | [GOV-025](gov-025-human-like-long-term-memory-plan.md) sections 10 to 16 |
| The same window rule starved world-model training in the gift and chaser worlds | [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md) Result 6 |
| MEM-1's new-data share is a hand-set 50 %; it helped CliffWalking, not FrozenLake, and showed nothing live | GOV-025 sections 14 and 21 |
| A toured brain learns a new game worse because of the replay's mix of old games, not its weights | [ASS-029](../assurance/ass-029-brain-portability-across-environments.md) Result 6, GOV-025 sections 1 and 10 |
| Switches that did nothing: E07's detector can never fire; consolidation was mostly inert | [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md) Result 1, ASS-034 Result 6 |
| One `fresh=` mean cannot show which situations were forgotten or have stopped improving | [GOV-024](gov-024-lifelong-learning-gaps-plan.md) (plasticity readings), [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md) |

**What this is not.** Learning progress is used here to SELECT DATA for the world model only. It is never paid as reward. The reward-side learning-progress gate is a separate thing and is inverted, then silent ([GOV-024](gov-024-lifelong-learning-gaps-plan.md) sections 7.9 and 7.10); nothing here touches it. Every source and cluster is defined by replay mechanics or learned from the model's own signals, never by a game name or a declared label (GOV-008, ADR-001, ADR-002).

## 2. Design of each package

All switches are default off; with them off, behaviour is bit-identical to today. One difference per package. Paths below were checked to exist on 2026-11-27; function names are those found in the tree on that date.

### IMP-52 Held-out error by learned situation kind (instrument)

- **Switch:** `world_model.heldout_by_kind: {enabled: false, kinds: 16, refit_every: 4096, min_rows: 32}`.
- **What:** every held-out window scored for `fresh=` is also assigned to a learned kind: an online k-means over a short signature built from the model's own signals at that window (unclamped KL surprise, latent change |z_t+1 - z_t|, and the AF-10 event salience when `affect.events` is on). Kinds are refitted on a fixed cadence with a label-matching step so a kind's history survives a refit. Held-out error is kept per kind as a running mean with a count.
- **Readings:** forgetting = a kind whose error rises beyond its own noise while the overall mean holds; plasticity = kinds first seen late that stop improving. One `replay/heldout_by_kind:` line per report.
- **Hooks:** the held-out read in `developmental_ai/core/developmental_loop.py` (`_autoscale_signals`, which calls `newest_sequences` on the replay); `MultiStreamReplayBuffer.newest_sequences` and `ReplayBuffer.newest_sequence` in `developmental_ai/world_model/replay_buffer.py` (no change to which rows are held out; `heldout_reserve` keeps its meaning).
- **Measurement only.** Also the per-source outcome IMP-50 reads.

### IMP-53 Every training choice judged by its predicted effect (instrument)

- **Switch:** `training_ledger: {enabled: false, path: null, window_blocks: 32}` (top level of the composed config, beside `world_model`).
- **What:** an append-only record, one line per world-model training block: which training options were on (the existing `world_model` switches such as `new_data_share`, `cross_episode_windows`, `event_rehearsal`, `lifelong_memory`, `replay_tail_guard`, and the IMP-50 mix), each option's DECLARED predicted effect (a named measure and a direction, written once per option in the ledger's option table, e.g. "share of batches from newest rows > 0"; "held-out error of the newest kind falls"), and the observed values of those measures. An option is scored on whether its effect appeared over `window_blocks`; one whose effect never appears is flagged `INERT` in the report.
- **The rule** is the one AF-11 uses for memories (kept only if their predicted effect is confirmed when the context recurs; `developmental_ai/memory/consolidate.py`), applied to training settings.
- **Hooks:** `_train_world_model` in `developmental_ai/core/developmental_loop.py` (append after each block); `pop_sample_stats` on the replay buffers already returns per-call sampling counts and is the first source of observed values.
- **Measurement and reporting only; no behaviour change.** Provenance per line: code snapshot, config hash, seed.

### IMP-50 Learned replay mix

- **Switch:** `world_model.replay_mix: {mode: fixed, sources: [newest, old, events, short_windows, cross_episode, lifelong], explore: 0.1, window_blocks: 8, min_share: 0.05}`. `mode: fixed` = today's sampling exactly. `mode: bandit` = the mix below. A source whose machinery is off (e.g. `lifelong` without `world_model.lifelong_memory`) is dropped from the arm list, never faked.
- **Sources** (defined by replay mechanics only): `newest` = MEM-1's pool of recent usable windows (`_scan_recent_starts`); `old` = uniform over the rest (`_scan_valid_starts`); `events` = windows holding an FL-3b event anchor (`set_event_share`, `note_event`, `_event_pool`); `short_windows` and `cross_episode` = windows admitted with an episode end inside (MEM-1b, `cross_episode_windows`); `lifelong` = the disk store's tier share (`developmental_ai/world_model/lifelong_memory.py`).
- **The bandit:** before each world-model block it predicts, per source, the held-out error drop that source's share will buy (a running mean over the source's history); after the block it observes the drop, attributed to sources by their share of the batch and read on the IMP-52 kinds the source's rows fall in. The next mix is a softmax over predicted drops per row of training compute, with `explore` mixed in and a floor `min_share` per source (no source can be starved to zero: §4.1 guard-becomes-latch; the floor is the escape). Predicted and observed drops go to the IMP-53 ledger.
- **Hooks:** `ReplayBuffer.sample_sequences` and `MultiStreamReplayBuffer.sample_sequences` (and the `BackgroundSampler` that calls them) take the mix as per-source quotas, rounded stochastically as MEM-1's quota is since revision 20; `_train_world_model` in the loop reads and updates the bandit.
- **Not reward.** Nothing here enters the policy's income.

### IMP-51 Training memory that travels

- **Switch:** `world_model.replay_mix.carry: false`.
- **What:** the IMP-50 history (per-source predicted and observed drops, counts, the current mix) and the IMP-52 kinds' centres are saved with the brain and loaded at start, so a new game or a grown model starts from what helped before. A shape change (another latent width after growth) keeps the per-source history and refits the kinds.
- **Hooks:** `_save_checkpoint` and `load_checkpoint` in `developmental_ai/core/developmental_loop.py`, resumed through `_resume_components` under `loop.portable_brain` like the other gated components (ASS-029 F-2); atomic write.

## 3. Order

1. **IMP-52** and **IMP-53** together: instruments, no behaviour change. Their instrument checks must pass before anything reads them.
2. **IMP-50**, judged on the IMP-52 readings and recorded in the IMP-53 ledger.
3. **IMP-51**, only if IMP-50 earns a claim.

## 4. Test plan

- **Harness:** the gym tour, `tools/brain_portability.py` driven by `tools/portability_wave.py`, on the Slurm cluster through `tools/slurm_wave.py` ([OPS-012](../operations/ops-012-slurm-cluster.md)); report `tools/portability_report.py` (robust measures). Same wave shape as the dry run (`PORT_TRAIN_ITERS` 16, `PORT_WM_EVERY` 32, synchronous).
- **Measures (world model only):** held-out error at each leg's end; forgetting of earlier games (end / learned, per ASS-029's robust measures); speed of learning a new game (held-out error after the first quarter of its leg); per-kind readings from IMP-52 as secondary.
- **Seeds and controls:** five seeds; an A/A twin at seed + 1000 (`AA_SEED_OFFSET`); every leg checked to have trained (an unchanged leg makes the arm INVALID, ASS-029 Result 5).
- **Claim rule:** at least 4 of 5 seeds favourable beyond a t-adjusted floor from the pooled A/A SD, with a positive mean ([ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) Amendment 10; `tools/power_plan.py` `kofn_verdict(floor_rule="t")`), alpha split over this stage's registered comparisons.
- **Caveat:** world-model gains will not show in behaviour until the latent-reading policy defect (ASS-037 section 3.3: every policy reading fixed features fails `basic`) is resolved. Judge these packages by world-model measures only; no behavioural prediction is made.

## 5. Pre-registered predictions and falsifiers

Written before any build. Copied to a protocol amendment when a package is staged.

- **P-TM-1 (IMP-52 instrument).** A planted forgetting (one game's rows withheld for a leg) raises that game's dominant kind's error beyond its noise in 5 of 5 seeds while the overall mean moves less than the A/A floor. *Falsifier:* the same run with kind labels shuffled shows no kind beyond its noise.
- **P-TM-2 (IMP-53 instrument).** A planted inert switch (an option whose effect measure cannot move) is flagged `INERT` in 5 of 5 seeds; a planted working one (MEM-1 at 50 %, whose share is directly observed) is never flagged.
- **P-TM-3 (IMP-50).** The bandit ends with lower held-out error than `fixed` on the last leg, 4 of 5 beyond the floor. Low-to-moderate confidence: the paper's gains were small.
- **P-TM-4 (IMP-50).** On the short-episode leg (FrozenLake), the bandit learns faster than `fixed` without MEM-1b. Moderate: the window rule is the known starvation.
- **P-TM-5 (IMP-50).** Forgetting of earlier games is no worse than `fixed` (not 4 of 5 worse beyond the floor).
- **P-TM-6 (IMP-50 falsifier).** A shuffled-outcome bandit (observed drops permuted across sources each block) does NOT meet P-TM-3. If it does, the gain is from mixing, not from the record.
- **P-TM-7 (IMP-51).** With `carry` on, the held-out error after the first quarter of each new game's leg is lower than with a fresh history, 4 of 5 beyond the floor.
- **P-TM-8 (IMP-51 falsifier).** Carrying a history from a different seed's tour shuffled across sources does not meet P-TM-7.

## 6. Deferred until the reward issue is resolved: to-do list

Nothing here starts until the reward tests (ASS-037 sections 3.4 and 3.5) are read and the owner names a package. Then, in order:

1. IMP-52: held-out error by learned situation kind (instrument).
2. IMP-53: training ledger, every training choice judged by its predicted effect (instrument).
3. IMP-50: learned replay mix (after 1 and 2 pass their instrument checks).
4. IMP-51: training memory that travels (only if IMP-50 earns a claim).

## 7. Related records

[RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md), [ASS-037](../assurance/ass-037-default-path-audit-and-reference-test.md), [GOV-024](gov-024-lifelong-learning-gaps-plan.md), [GOV-025](gov-025-human-like-long-term-memory-plan.md), [ASS-025](../assurance/ass-025-rssm-experiment-protocol.md), [ASS-029](../assurance/ass-029-brain-portability-across-environments.md), [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md), [ASS-034](../assurance/ass-034-affective-learning-evaluation-protocol.md), [ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md), [OPS-012](../operations/ops-012-slurm-cluster.md), [GOV-008](gov-008-human-like-learning-motivation.md).

**2026-11-30, owner: "go with the small IMP-50, build it".** IMP-50 was built in its smallest form ahead of IMP-52 and IMP-53: two sources (MEM-1's newest rows and the rest), the outcome the overall held-out loss of one untrainable window per block, no per-kind attribution. Protocol, predictions and pre-flight: [ASS-040](../assurance/ass-040-learned-replay-mix-screen.md). If its gain proves to be noise, IMP-52 comes before any further IMP-50 work.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
<!-- backlinks:end -->
