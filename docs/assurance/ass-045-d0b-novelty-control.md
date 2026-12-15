# D0b: is D0's surprise physics, or surprise at the never-seen?

> **Document control:** [ASS-045](../README.md#assurance-and-evidence) · Assurance / experiment protocol · **State:** Registered 2026-12-15 before any probe · **Custodian:** Repository maintainer · Revision history: Git.

**Authority:**
- [ASS-044](ass-044-d0-physical-expectation.md) section 6, option (b): "the content-matched control first";
- [GOV-035](../governance/gov-035-developmental-curriculum.md) stage D0; [ADR-015](../decisions/adr-015-human-artificial-intelligence-developmental-path.md) (first person only);
- the owner, 2026-12-15: "Okay follow you recommended 1-5 in order" (step 4: the D0 control).

## 1. Question

D0's three kept brains were more surprised by the impossible clip in 94-100 % of held-out pairs (untrained: chance).
But every impossible clip is, by construction, unlike anything they watched. A world model surprised by ANY never-seen
pixel pattern would score the same. Does the surprise come from expecting physics, or only from novelty?

## 2. Design

**The control clip.** For three events a NOVEL clip exists that is physically possible, was never watched (no training
clip is like it), and ends looking like its impossible twin (`tools/devworld/voe_scenes.py` variant `novel`; contracts
`tests/devworld/_voe_novel_smoke.py`, run on `main`, all pass):

| Event | Impossible (D0's) | Novel, possible (new) | Matched how |
|---|---|---|---|
| permanence | a ball rolls behind the screen and never comes out | from the same start the ball rolls on a carpet-like floor (rolling resistance, tuned per clip in simulation), visibly slows, reaches the screen's centre on the SAME frame the impossible ball vanishes, and stops hidden behind it | from that frame both clips show the same empty stage (pixel-equal within the renderer's precision, contract B) |
| support | a block let go beyond the table's edge floats | the block rests ON the table near its edge (training only shows blocks let go beyond the edge, which fall) | both blocks stay still all clip |
| gravity | a ball let go in mid-air rises slowly | the same ball thrown upward (1.5 m/s): it rises, then falls (training only shows balls let go at rest) | both rise at first |

Solidity and continuity have no clean possible-and-novel twin and are left out.

A world model that only notices the never-seen should be about as surprised by the novel clip as by the impossible one
(both are novel). One that expects physics should be more surprised by the impossible one (the fast ball must come out;
a slowing ball may stop; a thrown ball rises; a supported block stays).

**The clip sets,** rendered once on `main` (`tools/devworld/make_voe_dataset.py --control`, MuJoCo 3.17.0 under the
Python 3.10 environment that rendered D0's clips; EGL is not bit-exact, so probes read the saved sets):
- `d0b_clips_20261215.npz` (`--control novel`): the possible slot holds the NOVEL clip, the impossible slot the
  impossible one; D0's held-out seeds 900000-900019, 20 per event, 60 triplets; onset = the impossible clip's (the
  builder refuses a novel clip with another onset). SHA-256 `ec35066f1874a24631141af2ebd9f9b5dc989d58d4f7728bef3cd5876aa5c9aa`.
- `d0baa_clips_20261215.npz` (`--control aa`): the novel clip in BOTH slots (an A/A: any gap is the probe's own noise,
  for example the RSSM's sampling). SHA-256 `7865c8bd1d1d091e13c3e5d390a8bb8c07b4d7c733793d618d7b7b0b67405b75`.
- Contract A checks that the possible and impossible clips are unchanged: re-rendered, they match D0's saved pairs.

**The brains and the probe.** D0's three kept brains (`runs/d0_watch_s{1,2,3}`, tree `rf_20261206_code`), no new
training. `tools/devworld/d0_watch.sbatch MODE=probe` with `CLIPS=<set>` and `TAG` (outputs
`voe_probe[_untrained]_<TAG>.json`; D0's own results are never overwritten: the probe refuses an existing tagged file).
The probe is D0's unchanged (`voe_probe.py`): surprise = KL(posterior || prior) per frame; a pair's gap = the mean over
the 10 frames from the onset, impossible slot minus possible slot. Runs: per seed `TAG=d0b` (trained and untrained) and
`TAG=d0baa` (`UNTRAINED=0`). Reader tree `memdef_20261215d_code`.

## 3. Registered reading (`tools/devworld/d0b_check.py`, contracts `tests/devworld/_d0b_check_smoke.py`)

Per seed: P = the trained physics rate (share of the 60 triplets more surprising when impossible than when novel),
U = the same for the untrained brain, A = the trained A/A rate.

**Valid** only if every probe read 60 pairs of its own clip set and each trained probe restored the world model.

- A seed **expects physics** if P >= 0.70 AND P - U >= 0.20 AND P - A >= 0.20.
- A seed shows **novelty only** if P <= 0.60.
- **EXPECTS PHYSICS BEYOND NOVELTY** (D0's result is physics, at screen level) if at least 2 of 3 seeds expect physics.
- **NOVELTY EXPLAINS D0** if at least 2 of 3 seeds show novelty only. Then D0 is not met in substance, and the world
  model's objective is the first suspect (ASS-044 section 3), before more seeds.
- Otherwise **INCONCLUSIVE**.

**Descriptive:** per event P, U, A and the mean gaps, beside D0's own per-event rates for the same brains.

**Next by outcome:** physics: ASS-044 option (a), the 5-seed confirmation, on D0's pairs and these controls together.
Novelty: the objective first. Inconclusive: the owner's call.

## 4. Result

(Appended when read.)
