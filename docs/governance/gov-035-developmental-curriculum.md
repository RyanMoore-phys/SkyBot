# The developmental curriculum: from a physical world to games and robots

> **Document control:** [GOV-035](../README.md#governance) · Governance / plan · **State:** Adopted 2026-12-06 (ADR-015); S0's reliability item closed (GOV-036 7.1); D0 read (ASS-044 to ASS-046); now the body first (section 6; GOV-037 5.4), with reaching under way (GOV-038 3.8 to 3.10); the gate before the permanent brain's birth is GOV-040 · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-12-06. **Authority:** [ADR-015](../decisions/adr-015-human-artificial-intelligence-developmental-path.md),
the owner, 2026-12-06: "We should honestly build worlds on how infants learn (not as a recommended from me but as the
defined path to human-reasoning and intuiton for this project, slowly moving up in complexity until we arrive at games
and potentially robots in the future ... Please follow my choices and make this happen following off from where we
currently are progressing."

## 1. The path

SkyBot is Human Artificial Intelligence (ADR-015): one brain that grows its reasoning the way a human's grows. The stages
follow the order of infant development. **One brain carries through every stage, never reset**, so each stage also
measures what is kept from the one before.

| Stage | World | What grows | How it is measured (as infants are studied) |
|---|---|---|---|
| **S0** foundation (now) | the maze, ViZDoom `basic` ([GOV-034](gov-034-reference-anchored-foundation-ladder.md)) | a policy that learns and holds a choice | GOV-034 R0-R3 beside a reference PPO |
| **D0** physical expectation | a low-resolution MuJoCo stage, watched only | the world model's intuitive physics: permanence, solidity, support, continuity, gravity | surprise (prediction error) at impossible events against matched possible ones |
| **D1** contingency and play | a playroom with a simple hand and a few objects | "my movements cause this"; push, pull, grasp emerge | contingency (activity rises when movement has effects); D0's probes before and after play |
| **D2** an infant body | an infant body with touch, proprioception, balance | self-touch, reaching, grasping | reach success, touch maps, retention of D0-D1 |
| **D3** posture and locomotion | the same body on the floor | sitting, rolling, crawling, standing, walking | motor milestones; falls; distance |
| **D4** objects as means | the playroom, richer | means-end (pull a cloth to reach a toy), stacking, simple tools | success on new arrangements, not memorised ones |
| **D4b** self-recognition | a mirror in the first-person world | does it recognise its own reflection? | the mirror test, and the mark test (a mark visible only in the mirror: does it touch the mark on its own body?) |
| **D5** games | MiniGrid, Crafter, ViZDoom, Minecraft | play and planning in made-up worlds | GOV-034 rungs; retention of D0-D4 |
| **D6** robots (future) | a physical body | the same brain in the real world | to be defined |

**Ages are a guide to ORDER, not targets.** Infant research places, roughly (self-recognition in a mirror, the mark test, around 18 to 24 months):
- solidity and permanence expectations in the first months;
- support and reaching around 3 to 6 months;
- sitting and crawling around 6 to 10 months;
- means-end actions around 8 to 12 months;
- walking around 12 months.

These ages are approximate and vary by child and study. Each stage's protocol cites its sources before it runs.

## 2. Rules every stage follows

- **Learned, not declared.** No stage is passed by a scripted skill. No reward is paid for a milestone: checkpoints
  measure, and drives are universal and learned (CLAUDE.md section 2).
- **Only a human body's senses:** vision (low resolution), sound, touch, proprioception, balance. Never engine state.
- **First person ONLY until D4b** (ADR-015 item 6; owner 2026-12-06: "yes download MIMo and keep building D0. For more context, I think that the first world SkyBot sees should be first person. It shouldn't and wouldnt understand itself immediately, focus on first person ONLY. You can do third person later, only after we do first person + mirror tests like for determining if live creatures can recognize their own reflection. Understand?"):
  - every view is SkyBot's own eyes; on an infant body, the head's eye cameras (MIMo's `eye_left` and `eye_right`);
  - no camera, map or replay shows SkyBot from outside until it has passed the mirror and mark tests in first person;
  - third-person views may be introduced only after that, and only as a new stage;
  - benchmark brains (GOV-034: MiniGrid's and Crafter's views show the agent) are separate and throwaway.
- **Built on what exists, verified first** (ADR-015 item 3). Physics: MuJoCo. Bodies: published infant models (MIMo),
  adapted. Each is checked for licence, versions and running here before use.
- **A reference beside SkyBot on every stage** (GOV-034):
  - D0: an untrained world model and a frame-predicting baseline;
  - D1-D4: a curiosity-driven reference learner, for example PPO with a standard intrinsic reward such as RND.
- **Evidence:**
  - read bottom-up ([ADR-010](../decisions/adr-010-learning-evidence-is-read-bottom-up.md));
  - each stage has a protocol (an ASS document) with its pass rule registered before any run;
  - a 3-seed screen, futility stops, and the claim rule (5 seeds) for a claim.
- **Entry gate:** a stage starts only when the stage below passes its measure. The one exception is D0, which tests the
  world model and not the policy, so it may run alongside S0.

## 3. Build plan, from where the project stands (2026-12-06)

1. **S0, in progress.** RES-019 T-2..T-6 (jobs 537-542), then GOV-034 R0 (jobs 545-547). The PPO fix that holds the maze
   becomes a candidate default (the owner's call), then R2-R3 rungs.
2. **MuJoCo: done and verified** (2026-12-06). MuJoCo 3.17.0 (Google DeepMind, PyPI) is installed with
   `pip --no-deps --target` into the separate `pylib_bench`, beside MiniGrid and Crafter (GOV-034 section 6); `venv_mc` is
   untouched.

   Helpers installed with it: absl-py 2.5.1, etils 1.13.0, glfw 2.11.0, PyOpenGL 3.1.10, fsspec, importlib-resources and
   zipp. numpy is not touched. `mujoco-3.17.0` wheel SHA-256: `0fa2b5731e2bee273e52e93fd3349d0b2651d2cb95ee30da0e7c5c1af1e6f125`. The helpers' SHA-256:
   - absl_py-2.5.1 `721200f2f0e9960f2ca9dc3a2a706b201f5f75d812c158f059cbbe29eeafbdb8`;
   - etils-1.13.0 `d9cd4f40fbe77ad6613b7348a18132cc511237b6c076dbb89105c0b520a4c6bb`;
   - glfw-2.11.0 `76484fae4a4ef0f778a05e02422ecbe6960ae23039087fe2e0ad9742ab8c7bbe`;
   - pyopengl-3.1.10 `794a943daced39300879e4e47bd94525280685f42dbb5a998d336cfff151d74f`;
   - fsspec-2026.9.0 `8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f`;
   - importlib_resources-7.1.0 `1bd7b48b4088eddb2cd16382150bb515af0bd2c70128194392725f82ad2c96a1`;
   - zipp-4.1.2 `b30cb6cd253122169c47de245ca24a86bac2a5d3802ba15bf7ba6414eb9e144d`.

   Wheels in `wheels_mujoco_20261206/`, mirrored to NFS beside `pylib_bench` (112 MB with MiniGrid and Crafter).

   Checked on `main`:
   - a dropped ball falls 0.9 m and rests on the floor in 1 simulated second;
   - a 64 x 64 camera renders headless with `MUJOCO_GL=egl`.

   Close renderers explicitly (`renderer.close()`). Otherwise MuJoCo's EGL context raises harmless errors at interpreter
   exit.
3. **MIMo: verified on paper, not yet downloaded** (2026-12-06, from its repository and documentation):
   - MIT licence; maintained (last commit April 2026);
   - vision, touch, proprioception and vestibular modules;
   - two bodies, the newer one with five-fingered hands;
   - sample tasks: reach, stand up, self-touch, catch;
   - papers: Mattern et al., IEEE TCDS 2024; López et al., ICDL 2025.

   **Its requirements pin older versions** (mujoco 3.3.0, gymnasium 1.2.3, numpy 2.0.2, torch 2.6.0), which conflict
   with the stack here. Plan: use its body model files on the current MuJoCo, not its pinned package.

   **Downloaded and checked 2026-12-06** (owner: "yes download MIMo"):
   - a shallow clone of `v2/main` at commit `040b0ae4914cbfb26afdf830aa81775b90922f3f` (2026-04-04), 132 MB;
   - on `main` at `/workspace/experiments/reftest_20261123/mimo_src_20261206`, mirrored to the NFS reftest root;
   - the `LICENSE` file is MIT (copyright 2025, López, Mattern, Lenz, Schumacher, Raabe, Ernst, Aubret, Triesch);
   - its pinned requirements are NOT installed.

   On MuJoCo 3.17.0, every scene tried loads and simulates 500 steps with finite state: `showroom`, `benchmark_scene`,
   `benchmarkv2_scene` (v2 body: 114 position and 111 velocity coordinates, 90 actuators, 56 sensors), `standup_scene`
   and `selfbody_scene`.

   Every body carries two eye cameras, `eye_left` and `eye_right`, which render 64 x 64 first-person views headless.
   Those are SkyBot's eyes from D2. A scene's free camera shows MIMo from outside and is never given to SkyBot before D4b.
4. **D0, next to build.** A MuJoCo "stage" of short clips at 64 x 64: a ball rolls behind a screen, a block on a table,
   a ball dropped. Each scene has a POSSIBLE version and a matched IMPOSSIBLE one:
   - permanence: the ball vanishes behind the screen;
   - solidity: it passes through a wall;
   - support: the block floats;
   - continuity: it jumps across the gap without crossing it;
   - gravity: it falls upward.

   SkyBot's world model watches possible scenes only (no actions, like an infant watching). It is then probed on held-out
   pairs: is it more surprised by the impossible version? References: the same world model untrained, and a simple
   frame-predicting baseline.

   The protocol, with its pass rule, is written as an ASS document before any run. The scene generator lives outside
   the live package (`tools/devworld/`) until the ladder needs it inside (CLAUDE.md R-4).

   **First person (owner 2026-12-06):** the stage is seen through SkyBot's own eye, at a seated infant's eye height
   (0.45 m), 2.2 m away (camera `eyes`); it replaced a side camera the same day.

   **Renderer precision, measured:** MuJoCo's EGL renderer is not bit-exact. The same clip rendered twice differs by at
   most 1 level in about 8 of 12,288 values. The contracts compare to that precision, and D0's clips are rendered once
   and saved, so every run reads identical data.

   **Scene generator built and verified (2026-12-06):** `tools/devworld/voe_scenes.py`, 40 frames of 64 x 64 at
   10 frames a second, all five events. Contracts `tests/devworld/_voe_scenes_smoke.py` A-D pass on `main` (seeds 1-2
   per event; rerun after the first-person camera):
   - each pair is identical to the frame until its onset and differs after;
   - each possible clip follows the physics, from true positions: the ball comes out past the screen, stops at the
     wall, the block falls to the floor, the ball is seen in the gap, the released ball falls;
   - each impossible clip carries exactly its violation;
   - generation is deterministic per seed.

   A contact sheet of every pair was inspected by eye. The first gravity violation (gravity reversed in full) left the
   view in under 4 frames and read as a vanishing. It now rises at a quarter of g and stays in view for 10 frames.

   **Built 2026-12-06, before any run:**
   - the clip set: 500 possible training clips and 100 held-out pairs, rendered once,
     `/srv/openmc/skybot/devworld/d0_clips_20261206.npz`;
   - the watch world `tools/devworld/watch_env.py`;
   - the surprise probe `tools/devworld/voe_probe.py`;
   - the wave `tools/devworld/d0_watch.sbatch`;
   - the reader `tools/devworld/d0_check.py`.

   Every piece has contracts. The protocol and pass rule are in [ASS-044](../assurance/ass-044-d0-physical-expectation.md).
5. **D1 after S0 holds:** the playroom and a simple hand with discrete joint increments first. The current policy is
   discrete; continuous control is verified against a reference before D2.

## 4. What this changes in practice

- **New work is ordered by this path.** A proposal that does not serve the current stage, or the foundation under it,
  waits.
- **Games are benchmarks of the learner (GOV-034) until stage D5.** They are not the source of SkyBot's reasoning.
- **Every document and plan states which stage it serves.**

## 5. The world model these stages stand on (2026-12-16)

D0b ([ASS-045](../assurance/ass-045-d0b-novelty-control.md)) showed the current world model is surprised by novelty, not
broken physics (permanence 0 of 3). The owner adopted a rebuild ([ADR-017](../decisions/adr-017-world-model-rebuild.md)):
WM2, object slots with abstract multi-step prediction, chosen on a reference bench and grown through these stages. The
plan and timeline are in [GOV-037](gov-037-world-model-rebuild-plan.md):
- D0 is its first gate (P1 bench, [ASS-046](../assurance/ass-046-wm2-reference-bench.md));
- D1 the playroom with the learning-progress drive (P5);
- D2-D3 the body with touch joined to objects (P6).

## 6. Amendment: the body first, kept for life (owner 2026-12-17)

The owner asked for the body to come earlier and to stay with SkyBot through every physical stage, with the world
arranged step by step "the way parents might guide a child". GOV-037 section 5.4 holds the stages (B0 the crib to B5
skilled), how the caregiver guides without scripting, and the hard parts. In short:
- D2 (the infant body) moves up to straight after the world model is built into SkyBot; D1 (the playroom) and D3
  (locomotion) become stages of one body track; D0's watching events live inside its worlds and are probed throughout.
- The continuing brain is born in its body and never reset; games remain benchmarks on separate brains until D5.
- Owner 2026-12-17: the body is **SkyBot's body** (its model files start from MIMo, credited in the files as its MIT
  licence requires), and it has **no built-in reflexes**: gripping and every other movement are learned (GOV-037 5.5).
- Owner 2026-12-24: whether experience helps in worlds never seen is tested from reaching on, not only at D4 (GOV-038 3.10.3).

## 7. The four signs of a growing mind, and self-recognition (owner 2026-12-24: "put the other 3 bullet points ... on the road map for the future")

What would show that the path works, beyond any one skill. All are read on the permanent brain; none is ever a reward. None has been shown yet.

| Sign | Asked as | When it can first be asked | Today |
|---|---|---|---|
| **1. Experience carries over** | In a world it has never seen, does it do better at once, and learn sooner, than a newborn and than a brain from an unrelated world? | from reaching on (GOV-038 3.10.3) | hints only |
| **2. It keeps what it learned, for a long time** | After every later stage, are the earlier stages' skills still there without practising them again? | from B1 on, at each stage (GOV-037 5.4 already asks for it) | the maze is relearned after `basic`, one step only (RES-019 8.5) |
| **3. Each new skill costs less as it grows older** | Do comparable new skills take fewer decisions at a later age than at an earlier one, and fewer than a newborn needs? | from B2 on: it needs several skills to compare | not measured |
| **4. A richer world keeps making it better** | Does the same design, unchanged, go on improving when its world gets richer, without levelling off? | with the richer play world, then at every stage | not measured on WM2 for acting; more of the same watching did not help (GOV-038 3.2.2) |
| **Self-recognition** | the mirror and mark tests, first person | D4b | not started |

- Each gets its own protocol, with bars and controls, before it is read. Throwaway brains try the tests out first.
- One brain is one case. Signs 1 to 4 are claims about the design only if other brains raised the same way show them too.
- **Before the birth stands a gate** (owner 2026-12-24): the permanent brain starts stage B0 only after its safeguards have passed [GOV-040](gov-040-ready-for-birth-plan.md) section 4 and the owner has said yes.
- **These signs also carry its freedom:** wider worlds and longer lives come step by step as they are shown, each step the owner's (GOV-040 section 6).
- What follows when all five are shown, and what they do not prove: [ADR-018](../decisions/adr-018-care-of-the-permanent-brain.md).
- **Beside them stand 14 indicator properties of consciousness** (owner 2026-12-29: the project's largest goal; [GOV-041](gov-041-consciousness-indicator-baselines.md)). The signs ask what it can do over a life; the indicators ask how it works inside. The name of ADR-018 needs both.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-016](../decisions/adr-016-no-llm-written-weights-in-skybot.md): No weights written by a language model in a SkyBot brain
- [GOV-036](gov-036-working-memory-plan.md): Working memory: a policy LSTM trained by reward, from reference to default
<!-- backlinks:end -->
