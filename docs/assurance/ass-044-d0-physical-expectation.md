# D0: does SkyBot's world model come to expect physics by watching?

> **Document control:** [ASS-044](../README.md#assurance-and-evidence) · Assurance / experiment protocol · **State:** Registered 2026-12-06 before any run; dry run passed (section 5); read 2026-12-07: incomplete as registered, 1 valid seed passing (section 6) · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:**
- [ADR-015](../decisions/adr-015-human-artificial-intelligence-developmental-path.md): the developmental path, first
  person only;
- [GOV-035](../governance/gov-035-developmental-curriculum.md) stage D0;
- the owner, 2026-12-06: "yes download MIMo and keep building D0".

## 1. Question

Infants are more surprised (they look longer) when an event breaks physics:
- a ball vanishes behind a screen;
- a ball passes through a wall;
- a block floats unsupported;
- a ball crosses a gap without being seen in it;
- a released ball rises.

After WATCHING only possible events through its own eyes, is SkyBot's world model more surprised by the impossible
version of a held-out event than by the possible one?

This tests the world model, not the policy, so it does not wait for stage S0 (GOV-035 section 2).

## 2. Setup

**The world.** `tools/devworld/voe_scenes.py` (MuJoCo 3.17.0) renders the five events as matched pairs:
- 64 x 64 at 10 frames a second, 40 frames per clip;
- seen through SkyBot's own eye at a seated infant's eye height (first person; nothing shows SkyBot);
- each pair the same until its onset, then one minimal violation;
- contracts in `tests/devworld/_voe_scenes_smoke.py`, inspected by eye.

**The clip set,** rendered once (EGL is not bit-exact) by `tools/devworld/make_voe_dataset.py`:
- `/srv/openmc/skybot/devworld/d0_clips_20261206.npz`, SHA-256 `d20c01005c0bf29d47d1e92d010160bc06dcaa9542e8020007020a45a7a66c19`;
- 500 possible training clips, 100 per event, seeds from 100000;
- 100 held-out pairs, 20 per event, seeds from 900000, never watched.

**Watching.** `tools/devworld/watch_env.py` plays the training clips through SkyBot's normal gym adapter. There is one
do-nothing action and no reward, and each clip is an episode that ends without a death (contracts
`tests/devworld/_watch_env_smoke.py`). Its world model trains on what it sees exactly as in any game.
- Wave `tools/devworld/d0_watch.sbatch`, tree `rf_20261206_code` (its positive control passed, job 530; switches at
  their defaults).
- `hybrid` policy (it has nothing to choose).
- 2 streams, 64 segments = 16,384 decisions per stream (about 820 clips watched), the brain kept.
- Seeds 1-3, on `main`.

**The probe** (`tools/devworld/voe_probe.py`, scoring contracts `tests/devworld/_voe_probe_smoke.py`):
- The kept brain is rebuilt as the maze probe rebuilds one, and plays every held-out pair through the same adapter.
- Surprise per frame = KL(posterior || prior), summed over the RSSM's categorical groups.
- A pair's GAP = mean surprise over the 10 frames from the onset, impossible minus possible.

**References beside it:**
- the same architecture and seed, untrained (`--untrained`);
- a pixel-change baseline computed from the clips with no model.

## 3. Registered reading (`tools/devworld/d0_check.py`, contracts `tests/devworld/_d0_check_smoke.py`)

**Valid** only if:
- both probes read all 100 pairs;
- the trained probe restored the world model;
- the instrument holds: the trained model's mean pre-onset gap is within +-0.02 nats. The pairs are the same until
  the onset, so it should be about 0.

**Dry run** (seed 1, 4 segments, kept, then both probes): the effect is a valid reading end to end. Only then do the 3
seeds run.

**The world model EXPECTS PHYSICS** (D0 met at screen level) if, in at least 2 of 3 seeds:
- the trained VoE rate (share of held-out pairs more surprising when impossible, all events) is at least **0.70**;
  AND
- it beats the same seed's untrained rate by at least **0.20**.

**Descriptive:** per event, trained and untrained rates and gaps, and the pixel baseline's rate. Where the pixel
baseline alone reaches the trained rate, motion can explain the surprise and that event's result is read with care.

**Next steps by outcome:**
- **Met:** a claim at 5 seeds, under the claim rule with an A/A floor, and the event-level picture.
- **Not met:** the world model's objective (small and brief events; ASS-041 section 8.2 found it misses faint cues) is
  the first suspect, before any other change.

## 4. Chain

1. Dry keep (`d0dry`, 4 segments).
2. Dry probes.
3. Dry check.
4. The 3 seeds, kept.
5. Their probes.
6. The reading.

Queued behind GOV-034 R0 (job 547): jobs 552 pre-flight, 553 dry keep, 554 dry probes, 555 dry check (`runs/d0_dispatch/dry.json`),
556 seeds 1-3, 557 their probes, 558 the reading (`runs/d0_dispatch/score.json`). Runs are 2 at a time on `main`, `--mem=6000`.

## 5. Dry run (read 2026-12-06; jobs 552-555, `runs/d0_dispatch/dry.json`)

**Gates:**
- **Pre-flight on `main`:** all four devworld suites passed.
- **Dry keep 553:** 4 segments, peak 3.79 GB.
- **Probes 554:** trained and untrained.
- **Dry check 555: the effect is present.** The run is valid end to end: 100 pairs each, the world model restored, and
  the instrument held. The pre-onset gap was +0.0127 nats, inside +-0.02 but closer to the edge than expected; it is
  watched in the full runs.

**Descriptive only** (a brain trained for 4 segments; not evidence):

| Event | Trained rate | Untrained rate | Pixel-change rate |
|---|---|---|---|
| permanence | 0.20 | 0.45 | 0.00 |
| solidity | 0.25 | 0.50 | 1.00 |
| support | 0.45 | 0.75 | 0.00 |
| continuity | 0.00 | 0.40 | 0.00 |
| gravity | 0.00 (gap -1.29) | 0.40 | 1.00 |
| all | 0.18 | 0.50 | 0.40 |

**A weakness of the measure, recorded before the full results.** Surprise here is KL(posterior || prior), and it grows
with how much the scene changes. In four of the five events, the impossible version has LESS visual change after the
onset:
- permanence: the ball vanishes;
- continuity: nothing is seen in the gap;
- support: the block hangs still;
- gravity: the ball rises out of view.

The pixel baseline confirms it: on permanence, continuity and support the impossible clip has less motion in every pair.
A model can therefore read as "less surprised" by an impossible event only because there is less to see. Infant studies
avoid this by measuring looking time at the outcome display, which is equal in content.

**What follows:**
- **Unchanged:** the registered reading (section 3) applies unchanged to the full runs.
- **If it is not met:** the first suspect is this measure, before the world model. The next protocol would add a
  content-matched measure, for example the surprise at the moment a hidden ball fails to reappear, compared with a
  possible control in which the ball stops behind the screen (equal visual content). It would be registered before
  any run.
- **The gravity violation:** it should also be redesigned so the ball stays in view (for example, rising slowly to rest
  in mid-air).

## 6. Result (read 2026-12-07; jobs 556-558, `runs/d0_dispatch/score.json`)

**Registered reading: INCOMPLETE, not met as registered.** Only seed 2 is valid, and it passes (2 of 3 passing seeds
are needed). Seeds 1 and 3 fail the instrument gate: their trained pre-onset gaps are -0.070 and +0.127 nats, outside
the registered +-0.02.

| Seed | Trained VoE rate | Untrained rate | Mean gap (nats), trained | Pre-onset gap, trained | Valid |
|---|---|---|---|---|---|
| 1 | 1.00 | 0.50 | 17.19 | -0.070 | no (instrument) |
| 2 | **0.99** | 0.48 | 14.22 | -0.005 | **yes, PASS** (lift 0.51) |
| 3 | 0.94 | 0.47 | 9.58 | +0.127 | no (instrument) |

Seed 2 per event (trained / untrained / pixel-change rate):
- permanence 1.00 / 0.35 / 0.00;
- solidity 1.00 / 0.40 / 1.00;
- support 1.00 / 0.45 / 0.00;
- continuity 0.95 / 0.50 / 0.00;
- gravity 1.00 / 0.70 / 1.00.

**Descriptive, not the registered reading:**
- **All three trained brains** are more surprised by the impossible clip in 94-100 % of held-out pairs; untrained
  brains are at chance (0.47-0.50).
- **The measure weakness of section 5 did not bite.** On permanence, support and continuity, the impossible clip has
  LESS motion in every pair (pixel rate 0.00), yet the trained model is more surprised by it in 95-100 % of pairs. Motion
  alone does not explain this result.
- **Why the instrument gate tripped.** The +-0.02 bound was absolute, set from the dry run's scale (a 4-segment brain,
  gaps under 1.3 nats). The full brains' gaps are 10-17 nats. The two out-of-bound pre-onset gaps are 0.4 % and 1.3 % of
  their post-onset gaps. A plausible source is the RSSM's sampled state, but this is not established. The bound did not
  come from the instrument's precision (change-preflight rule 4); this is recorded as a defect of the protocol, and the
  bound is NOT changed after the fact.
- **Not ruled out:** impossible clips are, by construction, unlike anything watched; a brain surprised by ANY novel
  pixel pattern would also score here. A content-matched control (section 5) separates "expects physics" from "notices
  the never-seen".

**Next, the owner's call** (nothing queued):
- **(a) a confirmation at 5 seeds with a registered instrument bound relative to the gap.** For example, the bound
  could be |pre-onset| no more than 2 % of the seed's post-onset mean gap, measured first on an A/A twin probe (the same
  brain probed twice).
- **(b) the content-matched control first** (the ball stops behind the screen versus vanishes; the gravity ball rests
  in view), then (a) on it.

**Chosen: (b)** (owner 2026-12-15: "Okay follow you recommended 1-5 in order"): registered as
[ASS-045](ass-045-d0b-novelty-control.md) before any probe, on these same kept brains.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-016](../decisions/adr-016-no-llm-written-weights-in-skybot.md): No weights written by a language model in a SkyBot brain
- [ADR-017](../decisions/adr-017-world-model-rebuild.md): A new world model for SkyBot: objects, abstract prediction, learned from its own experience
<!-- backlinks:end -->
