# D0: does SkyBot's world model come to expect physics by watching?

> **Document control:** [ASS-044](../README.md#assurance-and-evidence) · Assurance / experiment protocol · **State:** Registered 2026-12-06 before any run; dry chain queued behind GOV-034 R0 · **Custodian:** Repository maintainer · Revision history: Git.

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
