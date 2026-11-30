# Protocol and predictions for the fast learner

> **Document control:** [ASS-036](../README.md#assurance) · Assurance / protocol · **State:** Written 2026-11-17, before any wave ran · **Custodian:** Repository maintainer · Revision history: Git.

The design is [GOV-032](../governance/gov-032-fast-learner-plan.md); the decision [ADR-014](../decisions/adr-014-two-learning-systems.md). Results are appended in section 6, never edited into the protocol.

## 1. Layer 1: contracts (`tests/memory/_fast_learner_smoke.py`)

A no gradients; B values exactly from experience (horizon and immediate death writes); C one-shot avoidance once trusted, with an empty-memory falsifier; D earned trust (none before enough scored outcomes; a pure-noise world never earns it, the falsifier); E no action in an unfamiliar situation; F the decision channel (fast first, then the explore drive, then the policy; unchanged with both off), with the policy side covered by contract G of `tests/curiosity/_novelty_drive_smoke.py`; G persistence; H cost (8 streams, 50,000 memories, under 50 ms on CPU); I wiring (both bodies and the option executor, off by default, refuses without its inputs).

## 2. Layer 2: the truth-world wave

Arms: `slow` (the appraisal and the life value measured, fast learner off), `slow_aa` (its A/A twin), `fast` (fast learner on). Tour per seed: hazard, gift, static, hazard again (8 segments of 256 decisions a leg, 2 streams); the fast learner's memory persists across legs. Seeds 1 to 10. Behaviour from the appraisal dump's truth; the fast learner's own counters from each leg's result.

| Test | Measure (per seed) | Prediction |
|---|---|---|
| T-1 avoidance | hazard (first visit): deaths per 1,000 decisions in the last third (lower = better) | **P-FL-1:** fast below slow (claim rule) |
| T-1b one-shot signature | hazard (first visit): deaths per 1,000 in the 2nd quarter minus the 1st quarter (more negative = faster learning) | **P-FL-2:** fast below slow (claim rule) |
| T-2 approach | gift: pickups per 1,000 in the last third (higher = better) | **P-FL-3:** fast above slow (claim rule) |
| T-4 revisit | hazard (second visit): deaths per 1,000 in the 1st quarter, fast arm, against the fast arm's own first visit 1st quarter (savings) | **P-FL-4:** lower on return (claim rule against the A/A spread of the same difference in the slow arms) |
| T-6 superstition | static world: the fast learner's acted share of decisions | **P-FL-5:** below 5 % in every seed (no outcomes to learn; it should not earn trust there) |
| T-9 handover | acted share per leg | descriptive |
| T-10 cost | seconds per leg, fast over slow | **P-FL-6:** at most 1.15 in the median |

The claim rule: `kofn_verdict`, `floor_rule="t"`, A/A SD from slow against slow_aa, alpha 0.05 split over the 4 claim-rule comparisons. The **dry run** holds the wave unless, in a short hazard run, the fast learner earned trust and acted at least once.

## 3. What a pass means

P-FL-1 to P-FL-4 together are the first behaviour claim of "lives build on each other" in a truth world. A pass licenses the Doom version (5 seeds x 1 h, lives by life number) and FL-3 (consolidation). A fail with the instrument valid is a finding about the design (key quality first: GOV-032 section 3).

## 4. Pre-flight record

The real trainer locally (2026-11-17, hazard, 4 segments of 128 a leg): with the first key the learner wrote 960 memories a leg, 135 death writes, carried its memory to the second leg, and never earned trust (GOV-032 section 3). With h keys, relative recall and absolute-error trust: it recalled on 990 and 961 of 1,024 decisions and never earned trust (GOV-032 section 3). With squared-error trust and fading death blame (local, seed 1, two hazard legs of 4 x 128): acted on 78 and 290 of 1,024 decisions, 142 and 153 death writes, 1,934 memories; trust intermittent (end error 0.511 against the slow expectation's 0.158); deaths 10 against 10. On `main` (revision 30's pre-flight, same settings): acted on 0 and 32, 96 and 67 death writes, 1,888 memories, end error 1.286 against 1.213. Pre-flight evidence only: the fast learner acts in the real trainer, but in legs this short it rarely predicts better than "no change"; the wave's P-FL predictions stand as written.

## 5. Not tested yet

Consolidation (T-7 handover into the slow learner, T-8 hot stove), key drift (FL-2), richer values (FL-4), Doom.

## Amendment 1 (2026-11-17, before any stage was built on `main` and before any wave run): FL-3a, consolidation fast into slow

Owner, 2026-11-17: "start building the next phase and queue it". Phase 4 of GOV-030; AF-15 becomes FL-3 (GOV-032 section 5). FL-3a is the policy half: the slow policy learns the fast learner's choices, so they can outlast the fast memory. Replaying memories into the world model is FL-3b, not built.

**What is built (default off):** `fast_learner.distill` (weight; 0 = off). At each decision the fast learner records its trusted choice (`last_advice`: the action it took, or under its curiosity draw its best remembered action; None with no estimate or no trust; it draws no random number, so its decisions are unchanged). The choice rides with that decision's PPO row (`advice`, used once), and PPO adds `distill x cross-entropy(policy, advice)` on the advised rows, a separate term from PPO's own. Harness: `PORT_LEG_OVERLAYS` (a per-leg overlay), leg info `fast_off` and `resumed`. Contracts: `tests/memory/_fast_consolidation_smoke.py` A to F (decisions identical to FL-1; weight 0, or no advice, bit-identical to the plain update; the term raises pi of the advised action where PPO alone does not, falsifier; ragged column ignored), `tests/environments/_fast_consolidation_report_smoke.py` A to C.

**The hot-stove wave (`consol`):** arms `fast` (distill 0), `fast_aa` (its A/A twin), `distill` (1.0); seeds 1-10; hazard twice with the fast learner acting, then a third hazard leg with the fast learner OFF (its memory not read), 8 segments of 256 a leg. A job is invalid when the third leg kept the fast learner, did not restore the whole policy (`policy_full`), or a leg did not train.

**Predictions (scored as written, `tools/fast_consolidation_report.py`; claim rule ASS-007 Amendments 9 and 10, family of 2):**
- **P-FL3-1:** in the third leg, deaths per 1,000 decisions are lower in `distill` than in `fast` beyond the A/A floor.
- **P-FL3-2:** the same over the third leg's first half (what was consolidated shows before the slow policy relearns).
- **P-FL3-3 (mechanism):** the imitation term ran in every valid `distill` job.

**My expectation, written now:** a null on P-FL3-1 and P-FL3-2 is likely. The term can only teach what the fast learner trusts, and in short real legs it earned trust rarely (ASS-036 section 4: acted on 0 and 32 of 1,024 decisions on `main`). The FL-1 wave, which runs first, shows how often it is trusted at this length; if almost never, this wave measures nothing and says so through the descriptive advised-row counts.

**Pre-flight of Amendment 1 on `main` (revision 32, 2026-11-17; not evidence):** three real hazard legs of 4 x 128 with distill 1.0: the fast learner acted on 0 and 32 of 1,024 decisions in the two acting legs; the imitation term trained once on 38 advised rows (cross-entropy 0.947); the third leg ran with the fast learner off and restored the whole policy. The term runs; how much it can teach depends on how often the fast learner is trusted.

## Amendment 2 (2026-11-17, before any stage was built on `main` and before any wave run): FL-3b, event rehearsal

Owner, 2026-11-17: "start building the next phase and queue it". FL-3b is the world-model half of FL-3 (AF-15, GOV-030 4.2): the moments SkyBot's own appraisal marked are rehearsed in the slow world model while the broad stream keeps training.

**What is built (default off):** `world_model.event_rehearsal` (`enabled`, `fraction`, `keep`). When an event record is written (AF-10: SkyBot's own surprise spiked), the newest replay row of that stream becomes an ANCHOR. Up to `fraction` of each world-model batch (stochastically rounded: one window per stream per call live) is drawn from usable windows that hold an anchor row and the row after it (the appraisal runs before the event's own row is written; found by the cold review). Anchors are dropped when their rows are overwritten, are saved beside the replay (`event_anchors.json`) and restored with it, so they cross legs and games. No game label, no engine read. Not built: keeping only memories that still teach (AF-11's judgement), and rehearsal beyond the ring (the lifelong store). Counters `replay/event_rehearsal:` (noted, asked, drawn, pool, live, restored). Contracts: `tests/world_model/_event_rehearsal_smoke.py` A to J (off byte-identical; the live shape at batch 1; a falsifier pool that ignores anchors fails; quota shrinks; overwritten anchors drop; save/load and a cut save; multi-stream and the background sampler; PER weights; the newest row waits; wiring), `tests/environments/_rehearsal_report_smoke.py` A to C.

**The wave (`rehearse`):** GOV-031's gym tour and its revisits (`LIFELONG_ORDER`, the forgetting matrix), the appraisal and its event records on in every arm; arms `control`, `control_aa` (its A/A twin), `rehearse` (fraction 0.25); seeds 1-10. A seed is invalid when a leg is untrained, when no leg wrote an event record, or (rehearse) when no anchored window was drawn.

**Predictions (scored as written, `tools/rehearsal_report.py`; GOV-031's measures, lower = better; claim rule ASS-007 Amendments 9 and 10, family of 4):**
- **P-FL3b-1:** `retain` (error on each earlier game after the last leg over its error when learned) is better in `rehearse` than in `control` beyond the A/A floor.
- **P-FL3b-2 (descriptive):** `learn` (a new game's end error) is not clearly worse: the price in plasticity, read from the per-seed differences.
- **P-FL3b-3 (mechanism):** anchored windows were drawn in every valid `rehearse` seed.

**My expectation, written now:** a null on P-FL3b-1 is likely. Anchors live only as long as their rows stay in the ring, and GOV-031's tour keeps the whole replay, so an old game's rows are already present; rehearsal changes only how often the marked moments among them are drawn. Its effect may show first on `return` (the error on coming back to a game), which is scored but not predicted.

**Pre-flight of Amendment 2 on `main` (revision 33c, 2026-11-18; not evidence):** the FL-3b dry-run stage's own command and check, at its wave's shape (cartpole, acrobot, cartpole; 128 x 2 a leg; 16 iterations), passed in 580 s: every leg trained; event records 0, 70 and 3 per leg (the first leg's appraisal is still building its baseline); anchored windows drawn 0, 104 and 280 (of 248, 280 and 280 asked); the 70 anchors of leg 2 were restored in leg 3 from the saved replay. The seven FL-3b suites pass in the snapshot. An earlier local tour with the dry run's first shape (384 iterations a block) was killed after 7 hours with no result: that is the training-rate defect of Amendment 3, not FL-3b.

## Amendment 3 (2026-11-18, before any FL wave ran): the waves' training rate

The `fast` (FL-1) and `consol` (FL-3a) waves set `PORT_TRAIN_ITERS="0"`, which the harness reads as "no override": the base config's 384 world-model steps every 32 decisions, a GPU sizing, projected at about 300 h and 225 h on `main`'s CPU against estimates of 20 h and 15 h (ASS-013 section 38, recorded before the fix). They now train at `BASE`'s 16 iterations per block, as every other wave. Their dry runs used 4 and now use 16, their waves' rate; the FL-3b dry run left it unset (384) while its wave uses `BASE`, and now runs at its wave's exact shape (128 x 2 a leg, 16 iterations). Arms, seeds, leg shapes and predictions are unchanged. The world model now trains 4 x more per decision than in the FL pre-flights (16 iterations, not 4), so trust in the fast learner, which is earned against the slow expectation, may come earlier or later than the pre-flights showed; I make no prediction about it.

## Amendment (2026-11-18, before any affected wave ran): the A/A twin runs at seed + 1000

A CPU tour is deterministic (two same-seed hazard tours on `main` gave bit-identical curves), so a twin with its control's seed is an exact copy: every twin difference 0, the A/A SD 0, and the claim rule answers "no A/A SD" for every measure. The twin now runs at seed + 1000 under the same job name (paired by seed), as the replay-mix twins already did (revision 35; ASS-013 section 38). The floor is now between-seed noise, wider than a same-seed treatment's own divergence, so it is conservative. Arms, seeds, shapes and predictions are otherwise unchanged.

## Amendment 5 (2026-11-20, after Result 1, before any stage of it was built on `main`): FT-1, FT-2 and the falsifier of P-FL-1

Owner, 2026-11-20: "build the trust and key fixes and queue them". Result 1 shows two design faults (GOV-032 section 7) and one pass whose mechanism cannot be told from the override itself.

**What is built (default off, `fast_learner`):**
- `trust: situation` (FT-1), two gates:
  - **Global:** the per-action predictions must beat the situation's own action-averaged prediction (the k nearest memories of any action, same kernel) on the running record. The paired gain in standard errors is reported as `trust_margin`, not required (see the pre-flight below).
  - **Local, at every decision:** it acts only where, HERE, the best and the worst remembered actions differ beyond their pooled noise. Merged memories carry their counts and spread (Welford). The threshold is Student's t at the test's degrees of freedom, Bonferroni-corrected over the pairs at `local_alpha` 0.01 a decision.
  - An untried action counts as the situation's average, not 0. `zero` is FL-1's rule.
- `key: frame` (FT-2). The key is the world model's encoder embedding of the frame (+ body), not h. Every memory keeps its frame (uint8), and the whole memory is re-keyed with the current encoder every `rekey_every` (512) writes and at the first step after a load (a new leg). `rekey_cos` reports the mean cosine between old and new keys (the drift). `h` is FL-1's key.
- `act: random` (falsifier). It acts on exactly the decisions FL-1's rule acts on, with a uniformly random action (its own random stream), so it is the override at a matched share with no values in it.
- Every arm counts deaths by who chose the action that led to them (`deaths_acted`, `deaths_slow`).
- With every switch at its default, a scripted two-stream run is bit-identical to the FL-1 code (contract A of `tests/memory/_fast_fixes_smoke.py`, digest from the parent snapshot).

**How the trust rule was settled, before staging (local, not evidence; my defects, recorded before each fix):**
1. **The first form** required a global gain of 2 standard errors. In a real two-leg pre-flight (hazard, static; 4 x 256 a leg) it never acted in either leg: in hazard its error beat the situation's (0.474 against 0.545), but by only 0.13 SE, because the gain sits in rare deadly moments. Clearing 2 SE would take on the order of 2,800 independent outcomes. Owner, 2026-11-20, asked: "Per-situation test". The other mechanisms worked in that run: re-keys 3 and 4 (one at the load), old/new key cosine 0.976 and 0.989, deaths split 0 by the fast learner and 11 by the slow policy.
2. **The per-situation test never acted in the kill world.** The memory merges near-identical moments into one entry with a count, so each action looked like one observation. Fixed: merged memories keep their spread, and the statistics weight by counts.
3. **At alpha 0.05 a drift world was acted on 4 %;** alpha is now 0.01 a decision (a parameter).
4. **An early false pass locked in:** the condemned action is never tried again. One drift seed in five reached 87 to 311 acts. Fixed with Student's t at the test's degrees of freedom: 0 to 3 acts in 1,500 over 10 seeds. In the kill world 98.6 to 100 % of its acts fall in the deadly situation, and it never takes the deadly action.
5. Also fixed while building: `rekey` sliced past the memory when the frame store was larger than it.

**The wave (`fastfix`):** FL-1's tour and sizing exactly (hazard, gift, static, hazard; 8 x 256 decisions a leg; 16 iterations). Arms: `slow`, `slow_aa` (seed + 1000), `fast` (FL-1's rule, the control of the fixes), `fast_trust`, `fast_key`, `fast_both`, `fast_random`. Seeds are FRESH, 11-20: a CPU tour is deterministic, so seeds 1-10 would replay FL-1. A dry run (hazard then static with both fixes, at the leg's exact shape) holds the wave unless both legs re-key, a key drift and a trust margin are read, and deaths are split by who chose.

**Predictions (scored as written, `tools/fast_fix_report.py`; claim rule ASS-007 Amendments 9 and 10 with the slow arms' A/A SD of the same measure, family of 5):**
- **P-FL-1r:** `fast` below `slow` on deaths (leg 0, last third): FL-1's pass, replicated on fresh seeds. Claim rule.
- **P-FR-1:** `fast` below `fast_random` on deaths: the pass comes from the values, not from overriding the policy. Claim rule.
- **P-FT-1:** `fast_trust` acts on under 5 % of decisions in `static` in at least 8 of 10 seeds.
- **P-FT-2:** `fast_trust` still acts where actions matter: median acted share in leg 0 (hazard) at least 5 %.
- **P-FT-3:** `fast_trust` below `slow` on deaths. Claim rule.
- **P-FK-1 (mechanism):** `fast_key` finds more on the return: its share of decisions with an estimate in leg 3 is above `fast`'s in at least 8 of 10 seeds, with a positive mean. A sign rule: the slow arms have no fast learner, so there is no A/A floor for it.
- **P-FK-2:** `fast_key` below `fast` on return (leg 3, first-quarter deaths). Claim rule.
- **P-FB-1:** `fast_both` meets P-FT-1's rule and is below `slow` on deaths. Claim rule.
- **P-FT-6:** cost: `fast_key` and `fast_both` at most 1.3 x `fast`'s seconds per leg, median.
- Descriptive: deaths per 1,000 decisions the fast learner chose, against per 1,000 the slow policy chose (the split the audit asked for), `rekey_cos`, and the static-leg trust margin.

**Limits, written now:**
- One death is about 0.7 per 1,000 decisions in a third of a leg, and FL-1's A/A floor was about one event, so the deaths comparisons are close to a sign test on counts of 0 to 10 (Result 1).
- The fast-against-fast comparisons (P-FR-1, P-FK-2) use the SLOW arms' A/A spread; the fast arms' own spread may be larger.
- `frame` keys lose what h carried beyond the current frame (history, motion). In these grid worlds the frame shows the whole state; in Doom it does not, so a pass here does not license the key for Doom.
- Gift (P-FL-3) is not repeated: a pickup does not change predicted life, so the fast learner's currency cannot value it (Result 1). Values beyond predicted life are FL-4.

**My expectation, written now:**
- P-FT-1 is likely: a drift world was acted on at most 0.2 % in the contracts.
- P-FT-2 is uncertain: the hazard is one cell, so the deadly situations are a small share of decisions; 5 % of a leg may be more than the local test opens for.
- P-FR-1 decides how P-FL-1 is read. A null there means FL-1's pass came from the override.
- P-FK-1 is likely, P-FK-2 unlikely: the return's first quarter holds few deaths.

**Pre-flight (not evidence):**
- **Local, the real trainer, final rule** (hazard then static, 4 x 256 a leg): acted 16 of 2,048 in hazard and 2 of 2,048 in static; re-keys 3 and 4; key cosine 0.974 and 0.986; deaths 0 after its own choices, 8 after the slow policy's.
- **On `main`, the dry-run stage's own command at the wave's leg shape** (8 x 256) PASSED in 4,220 s: re-keys 7 and 8, key cosine 0.982 and 0.996, acted 106 of 4,096 in hazard (2.6 %) and 6 of 4,096 in static (0.15 %).
- Revision 39b (ASS-013 section 38) is active from 2026-11-20 21:28 UTC.

## 6. Results

### Result 1 (2026-11-20): the FL-1 wave, scored as written and audited

Stage `fl_20261117_wave` (snapshot `fl_20261117_code_v5`; seeds 1-10; arms `slow`, `slow_aa` at seed + 1000, `fast`), interrupted by the host restart of 2026-11-19 09:35 UTC and resumed. Report `fl_20261117_report` (`fast_learner.json`). Independent audit by the results auditor, read-only.

**Provenance (audited):**
- All 30 jobs left a result, every leg trained (about 258k to 262k world-model frames a leg), and nothing was invalid.
- Each leg's dump holds exactly 4 x 4,096 rows, with no duplicates or mixing after the restart (the slow s4 to s6 jobs reran whole).
- `fast/s8 rc=1` is the harness's own pass rule, not a crash.
- The A/A twin differs from its control (SDs: deaths 2.61, oneshot 6.69, pickups 0.92, savings 8.26).
- The slow arms carry no fast-learner counters, and the fast arm acted in every leg.

| Prediction | As scored | Raw events |
|---|---|---|
| P-FL-1 fewer deaths, hazard first visit, last third | **met**, 8 of 10 beyond the floor, mean 2.78 per 1,000 | fast 13, slow 51, slow_aa 37 deaths over 13,660 decisions each |
| P-FL-2 one-shot (2nd minus 1st quarter) | not met, 3 of 10 | 0 to 17 deaths a quarter |
| P-FL-3 more pickups in gift | not met, 3 of 10 | last third: fast 18, slow 17, slow_aa 20 |
| P-FL-4 savings on the return | not met | see the scoring defect below |
| P-FL-5 static acted share below 5 % | **not met in all 10 seeds** (0.38 to 0.64) | |
| P-FL-6 cost at most 1.15 | met, median 1.017 | wall time with 3 jobs at once |

**Instrument and scoring (audit):**
- The deaths floor (0.70 per 1,000) sits below one event (0.73), so "beyond the floor" means one death fewer: in practice a sign test on counts of 0 to 10.
- **Scoring defect:** P-FL-4 is written as the fast arm's own savings judged against the A/A spread, but `tools/fast_learner_report.py` compares fast savings with slow savings.
  - Re-read as written, 7 of 10 seeds are favourable (floor 2.22): still not met.
  - The slow arms also show savings (summed -30 and -10).
  - The verdict is unchanged; the code is recorded as defective for this measure. The FT wave scores the return directly (P-FK-2).

**Confounds (audit):**
- Trust does not tell worlds with outcomes from worlds without. Every seed ends the static leg trusted, because a baseline of "no change" is easy to beat where nothing happens. In hazard it acted on 22 to 50 % of decisions while its error ended worse than the baseline in 5 of 10 seeds.
- The fast arm did not start lower: first-quarter deaths were fast 89, slow 69, slow_aa 80; last quarter fast 8, slow 44. That is a real descriptive drop, but it may come from overriding a large share of decisions with any fixed choices, not from values learned from deaths. The dump does not record who chose, and no arm overrode at a matched share without values.

**What is claimed:**
- In this wave the fast arm died less late in its first hazard visit, by the pre-registered rule.
- **Not claimed:** that this is learned avoidance (no falsifier). Nor any one-shot, approach or savings effect.
- P-FL-1 to P-FL-4 did not pass together, so the Doom version and FL-3 are not licensed by FL-1.

**Why the predictions failed (GOV-032 section 7; code readings, tested by Amendment 5):**
- P-FL-5: trust compared against "no change".
- P-FL-4: keys from a world model that keeps training.
- P-FL-3: a currency that cannot value a pickup (a mis-specified prediction).
- P-FL-2: resolution: a one-shot difference in one leg is about one event against a floor of 1.8.

## 7. Related records

[GOV-032](../governance/gov-032-fast-learner-plan.md), [ADR-014](../decisions/adr-014-two-learning-systems.md), [ASS-034](ass-034-affective-learning-evaluation-protocol.md), [ASS-035](ass-035-lifelong-fixes-protocol.md), [ASS-007](ass-007-adaptability-evaluation-protocol.md).

### Result 2 (audit of 2026-11-26) (owner 2026-11-26: "yes, write all five into the docs"): the FT-1/FT-2 wave, `ft_20261120_*`

Stages `ft_20261120_*`, 70 jobs. Audited read-only on 2026-11-26 and reproduced from the raw data.

| Prediction | Reading |
|---|---|
| P-FT-1 | **met** |
| P-FB-1, both-fixes arm fewer deaths than `slow` | **met**, 8 of 10 seeds, but fragile (below) |
| P-FT-6 | **met** |
| P-FL-1r | not met, 6 of 10 |
| P-FR-1 | not met |
| P-FT-2 | not met: situation trust almost never acts; the frame and h keys never merge |
| P-FT-3 | not met |
| P-FK-1 | not met, reversed |
| P-FK-2 | not met |

- **P-FB-1 is fragile.** Two of its eight seeds clear the floor by exactly 2 deaths. No falsifier arm covers the situation-trust rule.
- **The cost measure is confounded by host load.**
- **Report-tool defects:** the lists in `fast_fix.json` are not keyed by seed; `_load` skips a missing `result.json` without saying so.

**Patterns seen across the five audits of 2026-11-26** (this block, Result 3 below, ASS-034 Result 6, GOV-024 section 7.13 and ASS-025 Result 1):
- the window rule (GOV-025) confounds results: it starves world-model training on short episodes, and the lifelong store bypasses it;
- death floors sit below one event, so they cannot resolve anything;
- the latent is used as an input or a key (the fast learner's keys, the policy), while the world model keeps training;
- noise floors are set too tight;
- five results had not been recorded before.

### Result 3 (audit of 2026-11-26) (owner 2026-11-26: "yes, write all five into the docs"): the FL-3a wave, `fl3_20261117_wave`

Stage `fl3_20261117_wave`, 30 jobs. Its report stage, `fl3_20261117_report`, never ran. Audited read-only on 2026-11-26 and reproduced from the raw data.

| Prediction | Reading |
|---|---|
| P-FL3-1 | not met, 5 of 10 |
| P-FL3-2 | not met, 6 of 10 |
| P-FL3-3 | **met** |

- The imitation (`distill`) term ran, but there was no lesson to consolidate: the fast learner rarely had a trusted choice that differed from the slow policy's.
- The death floors are below one death, so they cannot resolve anything.
- **Report-tool defects:** the report tool checks leg 1 only, and drops of masked advice are not counted.

**Note (2026-11-29): the death-label defect** ([ASS-038](ass-038-reward-repair-quick-ab-protocol.md) section 4.3). FL-1, FT and FL-3a ran in the minimal worlds and are not affected. In the FL-3b gym-tour wave (`fl3b_20261117_wave`), goal ends were tagged "died" in the appraisal dump and the event records. Its anchors and the forgetting measure do not depend on the label, but any death count read from that dump is wrong.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-039](ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
<!-- backlinks:end -->
