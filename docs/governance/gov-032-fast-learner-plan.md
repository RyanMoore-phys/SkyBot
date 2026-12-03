# The fast learner: an episodic controller that acts directly, in front of the slow learner

> **Document control:** [GOV-032](../README.md#governance) · Governance / plan · **State:** FL-1, FL-3a and FL-3b built 2026-11-17 behind default-off switches and queued on `main` (revisions 30b, 32b, 33); FL-2 and FL-4 planned · **Custodian:** Repository maintainer · Revision history: Git.

Decision: [ADR-014](../decisions/adr-014-two-learning-systems.md). Protocol and predictions: [ASS-036](../assurance/ass-036-fast-learner-protocol.md). Owner, 2026-11-17: "This fast learner should act directly ... go with your recommendations, build it in parallel. Make sure to build out the docs. I want this fast learner to draw its values in the same way that humans do (from their experiences ...)."

## 1. The design

| Part | What | Where |
|---|---|---|
| Memory | One entry per decision once its outcome is known: (key, action, value). Near-identical moments merge and count. Bounded (50,000), oldest out until consolidation (FL-3) decides. | `developmental_ai/memory/fast_learner.py` |
| Key | The world model's deterministic state h at the decision: the slow learner's belief, without the sampling noise of z. | loop, `_appraisal_step` |
| Value (from experience) | The felt change of log v (predicted remaining life) from the decision to 16 decisions later: what happened, completed at the horizon by the slow learner's prediction. A death ends it at once with the life-value module's own price (log v_min minus log v at the decision), written immediately for the action that led there and the pending ones before it. | `observe` |
| Recall | Per action, the k = 8 nearest memories, weighted by closeness relative to the closest memory of all; a situation is unfamiliar (no estimate) when its best match is more than 2 SD below the running record of best matches. | `estimates` |
| Acting | Only with earned trust: its predictions of outcomes, scored on every decision it had an estimate for, must beat the slow expectation (no change in log v) over at least 20 outcomes. Then the action with the best remembered outcome (an action never tried here counts as 0), except with probability 0.1, when the slow policy decides (curiosity). | `decide` |
| To PPO | Through the explore channel, (1.0, action): the policy takes it with its own log-probability and the importance weight min(1, pi(a)) (RES-015 IMP-41/42). One provider, `_act_provider`, serves the option executor and both stepping bodies. | loop |
| Persistence | Memory, trust record and familiarity record saved at every report and at the end of a leg, loaded at start (GOV-030 AF-13 for this store). | `save`, `load` |

Switch: `fast_learner.enabled` (default false). It refuses to start without `affect.appraisal` and `life_value.enabled`, and acts on discrete actions only.

## 2. PPO's place

PPO stays, as the slow habit learner: it generalises to situations with no memory, and Phase 0 showed it climbs a reward that separates behaviours. The fast learner does not replace it; it acts where it has earned trust, and its choices reach PPO with correct importance weights. Whether the slow policy should learn only by consolidation (no PPO) is a later arm (FL-3), not a default.

## 3. Defects found while building FL-1 (recorded before their fixes)

- The first key was a block average of the latent (64 means): in the real trainer it found a similar memory on 114 of 1,024 decisions in one leg and 2 in the next, and never earned trust (prediction error 0.98 against the slow 0.24).
- The full latent with the first similarity rule (absolute cosine near 1) found none at all: in the full, noisy latent nothing is that close.
- Fix: the key is h; recall is relative to the closest memory; unfamiliarity is learned from the running record of best matches.
- The first wiring missed the options path: the universal brain acts through the option executor; the provider now serves it too.
- With h keys and relative recall (real trainer, two hazard legs): it recalled on 990 and 961 of 1,024 decisions and scored 795 and 1,573 predictions, but never earned trust (absolute error 1.42 against 0.81, then 0.57 against 0.16). Two design defects of mine: (1) trust compared ABSOLUTE errors, where "no change" sits at the median of outcomes that are mostly 0 with rare deaths, so a mean predictor could almost never win; it now compares squared errors, which a mean minimises; (2) a death blamed all 16 preceding actions equally, spreading death values over safe situations; the blame now fades by 0.8 a step back from the death, as AF-10's tags do. The noise-world falsifier (contract D) still never earns trust.
- **Revision 30's pre-flight on `main` (2026-11-17):** the config-keys contract failed: the loop reads the top-level `fast_learner` block, which exists only in `configs/universal.yaml`, and I had not declared it in the contract's `OPTIONAL` list as every other universal-only block is (`affect`, `life_value`). No behaviour defect; the contract did its job. Fixed in revision 30b (snapshot `fl_20261117_code_v2`, the test file and the stages only). The same pre-flight's real run (two hazard legs, 222 s): every leg trained; the fast learner recalled on 990 and 1,016 of 1,024 decisions, wrote 96 and 67 deaths, held 1,888 memories, acted on 0 and 32 decisions, and ended with its squared error above the slow expectation's (0.717 against 0.41, then 1.286 against 1.213): trust is earned only briefly in short legs.
- **FL-3b cold review (2026-11-17, before staging):** approved, two low findings. (1) The loop's appraisal runs before that step's replay row is written, so an anchor is the row just BEFORE the event; a window ending on it missed the event's own row (about 1 in 32 of the anchored windows). Fixed: an anchored window must hold the anchor and the row after it (contract B checks both). (2) An anchor whose row was overwritten could revive if the ring then grew before a sample pruned it (growth is flagged at 85 % fill, so this needs a wrapped ring that later grows); recorded, not fixed. Also fixed: a load from a save with no anchors now clears anchors that pointed at the replaced rows (contract F). One test defect of mine, before the review: the multi-stream and PER contracts anchored the NEWEST row, which no usable window reaches yet; the anchor becomes drawable after about seq_len + 64 writes (contract J).
- **FL-3a cold review (2026-11-17, before staging; two defects of mine):** (1) the fast learner does not know the action mask, so its advice can name an action masked in that row; the term then reads about 1e9 (the masked logit), which bounds the gradient but makes `distill_stats` and the report read nonsense; fixed: rows whose advice is masked are dropped from the term (contract G). (2) The episodic body's env-swap flush clears a hand-written list of rollout columns that misses the new `rollout_advice` (it already missed `rollout_stream`, `rollout_feats`, `rollout_is_w`, a pre-existing gap left as it is: one difference per change); the length guard made the term skip silently; fixed for `rollout_advice` only. Defect (1) happens in real play: a local hot-stove run started before the fix (hazard, seed 1) read a summed cross-entropy of 2,014 over 3 updates (about 670 each, the masked logit's mark), against 0.947 for one update on `main` with the fix. The review found the advice on the right row on every path (CreditDelay, options, scouts) and no change with distill 0.

## 4. Packages

| Package | What | State |
|---|---|---|
| FL-1 | The fast learner acting directly, values from experience, earned trust, persistence; the truth-world behaviour wave | Built; QUEUED as revision 30b (`fl_20261117_*`, after GOV-031's report) |
| FL-2 | Keys that survive the slow learner's change: measure key drift across legs; re-key memories during consolidation | Planned |
| FL-3a | Consolidation into the slow POLICY: the fast learner's trusted choice rides with each PPO row; a separate imitation term (`fast_learner.distill`, default 0) pulls the slow policy toward it; the hot-stove wave (third leg with the fast learner off) | Built 2026-11-17; QUEUED as revision 32b (`fl3_20261117_*`, after the FL-1 report; ASS-036 Amendment 1) |
| FL-3b | Consolidation into the slow WORLD MODEL: event rehearsal; when SkyBot writes an event record, the newest replay row of that stream is an anchor, and a share of world-model batches (`world_model.event_rehearsal`, default off) comes from windows holding an anchor; anchors saved with the replay; the gym-tour wave | Built 2026-11-17; QUEUED as revision 33 (`fl3b_20261117_*`, after the FL-3a report; ASS-036 Amendment 2) |
| FL-3 | Consolidation, fast into slow: replay of memories that teach into the world model, and the fast learner's choices distilled into the slow policy (a separate imitation term, not PPO); the hot-stove test; a no-PPO arm | Planned |
| FL-4 | Richer values: other appraisal channels join after each is validated (ADR-012 clause 16) | Planned |

## 5. Effect on GOV-030

AF-14 (advisory memory read) is replaced by FL-1; AF-15 (rehearsal) becomes FL-3; AF-16 (anticipation) feeds FL-4. Phase 3 (AF-10 to AF-13) is the fast learner's memory machinery; AF-11's demotion is its defence against superstition.

## 7. FL-1 read, and the fixes FT-1 and FT-2 (2026-11-20)

FL-1's wave was scored and audited (ASS-036 Result 1). The fast learner's 16-step death memory, fading backwards from the death, kept it away from the hazard late in its first visit (8 of 10 seeds). Every other prediction failed. Read from the code:

- **Trust was earned against "no change"** (`_score`: base error = realized squared). Any predictable drift of predicted life beats that, and the noise on `static`'s screen moves log v. So it trusted, and acted, in a world where no action matters (38 to 64 % of decisions). Trust measured "I can predict the outcome", not "the choice of action matters here". It was also one global flag, carried from hazard into static.
- **Keys drifted.** The key h comes from a world model that trains through the gift and static legs, so the same hazard place stored on leg 1 is unfamiliar on leg 4 (young models' codes agree 12.5 % within one leg: ASS-030).
- **The gift world cannot pay it.** Its only currency is the change of predicted life, and a pickup never changes survival there. P-FL-3 was mis-specified, not failed by the learner.
- **One-shot was too thin to see:** one death is about 1 per 1,000 in a quarter, and the floor was 1.8.

Owner, 2026-11-20: "build the trust and key fixes and queue them". Built behind default-off switches, with the falsifier the audit asked for (ASS-036 Amendment 5):

| Package | Switch | What changes |
|---|---|---|
| FT-1 | `fast_learner.trust: situation` | trust when the per-action record beats the situation's own action-averaged prediction, and act only where, here, the best and worst remembered actions differ beyond their pooled noise (Student's t, Bonferroni, alpha 0.01 a decision); untried actions count as the situation's average |
| FT-2 | `fast_learner.key: frame` | key = the encoder's view of the frame (+ body); memories keep their frames and are re-keyed with the current encoder every 512 writes and after a load |
| falsifier | `fast_learner.act: random` | FL-1's override at a matched share with random actions |
| instrument | (always) | deaths split by who chose the action |

Suites: `tests/memory/_fast_fixes_smoke.py` (A to J, falsifiers in A, B, D, E) and `tests/environments/_fast_fix_report_smoke.py` (A to D). FL-2 (key quality beyond re-keying) and FL-4 (values beyond predicted life, which the gift world needs) stay open.

## 6. Related records

[ADR-014](../decisions/adr-014-two-learning-systems.md), [ASS-036](../assurance/ass-036-fast-learner-protocol.md), [GOV-030](gov-030-affective-learning-implementation-plan.md), [GOV-031](gov-031-lifelong-learning-fixes.md), [ASS-013](../assurance/ass-013-unattended-test-campaign.md).
