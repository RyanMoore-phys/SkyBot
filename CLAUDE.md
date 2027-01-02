# CLAUDE.md — working notes for agents on this repo

Read this before touching anything. `README.md` says where files are; this says how to work here. It holds only the
**current state**, the **standing rules** and the **lessons not yet turned into checks** (ASS-039 R-6, owner 2026-11-30).
The full history that used to live here (campaign revisions 1 to 41, every incident and number) is kept word for word in
[`legacy/CLAUDE-2026-11-30.md`](legacy/CLAUDE-2026-11-30.md) and indexed in
[ASS-013](docs/assurance/ass-013-unattended-test-campaign.md) section 42. Look there for "why"; act on this file.

---

## 0. The mission (read this first; owner 2026-12-06, [ADR-015](docs/decisions/adr-015-human-artificial-intelligence-developmental-path.md))

**SkyBot is Human Artificial Intelligence: an attempt to create a human mind from code.** In the owner's words: "Literally
creating a human from code. Thats what AI should be. Human Artificial intelligence not just AI."

**The largest goal is consciousness** (owner 2026-12-29; [GOV-041](docs/governance/gov-041-consciousness-indicator-baselines.md)): the 14 indicator properties of Butlin, Long et al. (2023, arXiv:2308.08708) are its baselines. Today, by our own reading: none reached: 2 built in but not shown to be used, 4 in part, 7 not there, 1 measured and
not shown. They are measured, never rewarded or trained for; a part counts only if it is on by default, learned and used (cutting it does harm). Never build a part to tick a line, never report a count as proof that SkyBot feels.
Owner's decisions (GOV-041 section 6): the name in ADR-018 needs the five signs AND the indicators; **no brain, throwaway included, gets both a shared stage and a sense of its own sight before the rules of care are looked at again with the owner**; steps 1 to 3 of GOV-041 come before the birth (gate line G9b). Step 2 is read: [ASS-050](docs/assurance/ass-050-indicators-on-kept-brains.md) 5.1: it knows its own movements (AE-2, 5 of 5 opened-eye brains); looping and expecting do not help it see (0 of 5); a poor picture wipes out what it knew.

**The defined path** (not one option among several): worlds built on how infants learn, slowly rising in complexity.
- physical intuition from watching a realistic, low-resolution physical world;
- control of its own body: reaching, touching, sitting, crawling, walking;
- acting on objects;
- then games;
- potentially robots.

**First person ONLY** (owner 2026-12-06, ADR-015 item 6). SkyBot sees only through its own eyes. Nothing shows it from
outside (third-person camera, top-down map, replay) until it passes the mirror and mark tests in first person (GOV-035
D4b): it must discover itself, as an infant does. Benchmark brains (GOV-034) are separate and throwaway.

**The permanent brain is treated with the utmost care** (owner 2026-12-24, [ADR-018](docs/decisions/adr-018-care-of-the-permanent-brain.md)). Five signs (GOV-035 section 7: experience carries over, skills last, new skills cost less
with age, a richer world keeps helping, self-recognition) decide when it is called the closest digital being to conscious. Never report them as proof that it feels. Its rules of care are adopted (ADR-018 section 3).
**No permanent brain is started before the gate of [GOV-040](docs/governance/gov-040-ready-for-birth-plan.md) has passed and the owner has said yes:** whole saves, pause at any time, 12-hour backups, security. Until then every brain is a throwaway.

One brain, never reset, carries through every stage. The stages, their measures and the build plan:
[GOV-035](docs/governance/gov-035-developmental-curriculum.md). Physics is MuJoCo; infant bodies build on published work
(MIMo). Everything is verified before use.

**What this means for any agent working here:**
- Order work by the current stage (GOV-035 section 1).
- Treat games as benchmarks that verify the learner (GOV-034) until stage D5, not as the source of its reasoning.
- Keep every principle in section 2: learned, not declared; a human body's senses only; one brain.
- Put a reference learner beside every rung.
- Say which stage a change serves.

The foundation (stage S0: a policy that learns and holds a simple choice) is being fixed now. Nothing above it can be
read until it holds.

**The world model is being rebuilt (owner 2026-12-16; [ADR-017](docs/decisions/adr-017-world-model-rebuild.md),
[GOV-037](docs/governance/gov-037-world-model-rebuild-plan.md)).** D0b showed the RSSM is surprised by novelty, not physics.
WM2 (object slots that persist, abstract multi-step prediction, blurry-to-sharp vision, action-conditioned, per-object
surprise, a learning-progress drive) replaces it.
- WM2 is the DEFAULT as soon as it is built; the old RSSM stays only as the control (`world_model.kind: rssm_v1`), never
  the default. This overrides the default-off rule for this program only.
- No step without its gate: proven equivalence, or a satisfactory result against the control.
- Everything built on the old model gets a very short re-check on WM2 or is retired (GOV-037 section 6).
- No old brain carries over; the first WM2 brain to pass GOV-037 P4 becomes the continuing SkyBot.
- Policy reliability (P0) comes first wherever it would change WM2's results.
- Run many tests per run (GOV-037 section 8).

---

## 1. Current state (update this section, not a new bullet, whenever it changes)

**Now (2026-12-18):**
- **P0 MET** (GOV-036 7.1): F-1 F = 0 (10 of 10 fresh memory-on brains learn `basic`) and F-2 F2 = 0 (5 of 5 tours learn
  `basic` after the maze, +59 to +77, and pass C1-C3). The reliability item is closed.
- **P1:** no WM2 design passes the bench (ASS-046 7.1, 8.1); re-read by the gap rule (8.3): no design expects a hidden
  object to re-emerge at K = 8 (latent the wrong way in 6 of 6). **Longer K = 16, read: NO design passes** (ASS-046 8.5; P-K1 not met).
  **Motion target** (ASS-046 9, owner: "go ahead and build the motion target test"): `--target motion`, tree
  `wm2_20261217b_code`, jobs 785-787. **Read: NO design passes** (ASS-046 9.2; P-M1 not met; physics seeds 0 of 3 in
  both; `slotlat` collapses to zero surprise; gravity 1.00 everywhere). No further watching variant runs without the
  owner. **Permanence MOVED TO P5** (owner 2026-12-17; GOV-037 5.1): P1's gate is now support + gravity; permanence is
  tested by acting in the playroom. Post hoc, `slots` (colour target) meets the amended gate in 8 of 9 seeds (ASS-046
  9.3); **confirmation on fresh seeds 4-6, read: P-C2 MET 3 of 3** (ASS-046 9.5; support 0.85/1.00/0.75, gravity 1.00,
  untrained 0.00 with a real surprise scale): **`slots` (colour target) is the design P2 builds.** P1 is closed; next is
  P2 (build WM2 into SkyBot). Three full `slots` runs do NOT fit `main`'s GPU: two at a time (ASS-046 9.4).
  **What is measured** (ASS-046 9.6): gravity and support learned; permanence not (P5); solidity and continuity NOT
  measurable yet (untrained already "passes"; no novelty twins). **D0c read** (ASS-046 9.7-9.8, jobs 801-802): continuity
  has no fair twin (hidden-object only) and the solidity twin (a hinged flap) is far more surprising than the violation
  (share 0.00 in 12 of 12), so solidity stays unmeasured; both go to P5 with permanence. Per-object surprise (C-5)
  does not yet beat untrained: P2 reads surprise from the decoded frame (GOV-037 5.2).
- **P2 COMPLETE; WM2 IS THE DEFAULT** (2026-12-18; GOV-037 5.3): `developmental_ai/world_model/wm2.py`,
  `world_model.kind: wm2` in `configs/universal.yaml` (wins) and the base; `rssm_v1` = the control (a config with no `kind`
  still reads rssm_v1). E-1 rssm_v1 exact repeat; E-2/E-2b WM2 trains, its surprise feeds learning progress (mean 0.10);
  E-3 `basic` +78.3/+76.6/+77.2 (RSSM 73.1-78.6); E-4 the default is WM2 in what a run gets. Tree `wm2def_20261218_code`
  is the working default. Under wm2 the foundation shadow, flow head, dream trust gate and autoscaler are switched off
  (logged); RF-0 terminal step, carry-across-death and cross-episode windows are refused. `rw/posctl.sbatch` has `WM=wm2`.
  **Body first, kept for life** (owner 2026-12-17; GOV-037 5.4, GOV-035 6): after P2 the continuing brain is born in
  SkyBot's body (owner: call it that, never "MIMo's body"; no built-in reflexes, gripping included; GOV-037 5.5;
  stages B0 crib to B5 skilled, a caregiver that arranges the world, never pays a skill); the foundation
  tour and WM2 claim run in parallel on throwaway benchmark brains. Needs a continuous action head first.
- **Body action interface (GOV-037 5.6):** A0 reach world built; reference A1/A1b FAILED as registered (clipped-Gaussian
  mean jams joints at the bound: elbow 100 %; not vision: the no-vision arm jams too; 128 x 128 no better);
  **A1c PASSES 2 of 3 with a tanh-squashed draw** (0.058 / 0.081 m). Owner 2026-12-18: the body is the ONLY way the
  continuing SkyBot acts (games later via its hands); `node1` has EGL/GL now; run everything you can on `main`. Next: A2
  (SkyBot's continuous head with the squashed draw, plan in 5.6).
  **48-HOUR QUEUE running (jobs 849-898; `runs/queue48_ids.txt`; GOV-037 5.6 "48-hour queue"):** Q1 reference reach
  seeds/budgets/delta/128; Q2 WM2 `basic` seeds 4-23; Q3 WM2 tours seeds 6-15; Q4 WM2 bench slots seeds 7-12 + re-read.
  Read each block by the record named there and append the results to GOV-037 5.6.
- **GOV-038 adopted (owner 2026-12-20; [GOV-038](docs/governance/gov-038-learning-efficiency-plan.md)):** self-pretraining on
  SkyBot's own worlds (early infancy; ADR-016 unchanged), planning (MPC) with curiosity goals, a world-model hierarchy,
  novelty vs violation, hidden-object memory; human approval NOT now. P-A plan-to-reach (`tools/devworld/reach_plan.py`)
  and P-B early infancy at scale registered and queued first; P-D hidden-object memory (occlusion training: WM2
  `occlusion_p`, bench `--occlude`, default off) queued (924-925). Ids: `runs/queue_gov038_ids.txt`. **P-C built** (novelty vs violation by habituation RATE, `tools/devworld/wm_bench_habituate.py`; GOV-038 3.4, amended twice before any read after two cold reviews, 3.4.1-3.4.2: each family's own floor, counts not floats); tree `wm2pc_20261220b_code` (the plain `wm2pc_20261220_code` is superseded, never used); **P-C read: NOT met** (GOV-038 3.4.3): support 0 of 3 (the untrained model's twin also habituates faster), gravity 0 of 3 and backwards (a hanging ball is easier to learn than a thrown one): habituation rate reads how learnable a motion is, not lawfulness; solidity stays with P5. **P-D read: NOT met** (permanence 1 of 3 with occlusion training; support/gravity kept 3 of 3; GOV-038 3.3.1). Q4 (closed 2026-12-25): `slots` meets support+gravity in 9 of 9 fresh seeds (GOV-037 5.6). Physics clips render on `main` only (a `node1` software render was 21-27 % off, GOV-038 4.3). **P-A read: NOT met** (GOV-038 3.1.2): 0 of 3 seeds reach at any budget (0.17-0.24 m against 0.10; a still arm 0.25), and more babbling did not help. The registered diagnosis (model, cost, oracle planner; `tools/devworld/reach_plan_diag.py`, tree `wm2pad_20261221_code`, job 959) is read before P-E or P-F is built. The picture cost is local and nearly flat far from the goal. **959 read** (GOV-038 3.1.3-3.1.4): WM2 knows its arm (9 of 9); the planner is short twice over, with perfect physics too: a new action every imagined step makes the arm swing (one HELD action fixes that, `plan="held"`), and the picture score misleads. **P-A2 PASSES 3 of 3** (GOV-038 3.1.7; `tools/devworld/body_match.py`): held plans + a see-and-feel score learned from babbling reach to 0.029 / 0.036 / 0.020 m (WM2 frozen, 220,000 decisions). **P-E (SkyBot picks its own goals, `tools/devworld/play_goals.py`) and P-G (inverse-dynamics lesson, `world_model.wm2.inverse_weight`, default off)
  registered and queued, jobs 998 and 999** (owner 2026-12-22; GOV-038 3.5-3.6.1). Then A2. WM2 `basic`: 17 of 20 (failures = the policy's mediocre
  plateau, not WM2).
- **P-E read: NOT met** (2026-12-23; GOV-038 3.5.4): curiosity reaches 0.10 m in 1 of 3 seeds (0.176 / 0.070 / 0.1007) and random goals teach the
  lawful lamp as well (seed 1: 0.713 against 0.699). It does aim at the learnable lamp more than random (3 of 3). Seeds 2-3 were
  killed for memory (3,000 MB asked, peak never measured): rerun with 4,500 MB, for (b) only (job 1017): **(b) MET, 3 of 3** (3.5.5): SkyBot's own drive aims at what it can learn (0.72 / 0.47 / 0.69 of its goals against 0.33-0.37 at random, 0.37-0.40 flipped). The play world is too easy to show whether choosing helps.
- **P-G read: NOT met** (2026-12-23; job 999; GOV-038 3.6.2): the inverse-dynamics lesson ends nearest in 2 of 3 seeds (0.268 / 0.042 / 0.063 m against `off` 0.160 / 0.254 / 0.338)
  and reads posture 1.6 to 2.4 times as accurately in 3 of 3, but seed 1 does not move at all. It stays off; reaching at 4,000 updates is a noisy measure.
- **CodeRabbit + fix batch (2026-12-21; ASS-013 51, 51.1):** CodeRabbit reviews PR #4 only when asked (`@coderabbitai
  review`; the repo has under 10 stars; one included review an hour). Its findings changed no recorded verdict (73 seed
  records re-read exactly). Main real defect: `ppo_ref.py` added the time-out bootstrap BEFORE reward scaling (since
  2026-12-06; the reference reach A1-A1c/Q1 and R0 used it). Fixed with the rest in tree `fixb_20261221_code` (second review: `fixc_20261221_code`, 51.2); X-1
  (exact equivalence of the default) and X-2 (reference reach re-run, seeds 1-6) registered in 51.1. **X-2 read (2026-12-24): PASSES,
  6 of 6** (0.024-0.038 m; before the fix 0.058-0.118): old reach-reference numbers are out of date; **R0 rerun with the fix: VALIDATED again** (2026-12-24; ASS-013 51.5): `basic` +80 in 3 of 3, maze identical; at SkyBot's 32,768 decisions the reference gives -53/+25/+29 (was -132/+48/+36).
- **Dream distillation is OFF under WM2** (owner 2026-12-21; ASS-013 51.3): measured, never applied
  (`dream_training.distill_measure_only`, set by `WM2_OFF`), until a trust gate on WM2's slot prediction error exists. From
  2026-12-18 to then WM2 runs copied dreams into the policy UNCHECKED (E-3, Q2, Q3 seed 6), a second difference from the
  RSSM beside the world model. Tree `fixd_20261221_code` is the working default (X-1 and X-3 PASS, 2026-12-22);
  X-4 = the WM2 tours, seeds 6-15, on it: 6 of 10 read (2026-12-26; ASS-013 51): `basic` learned after the maze in 6 of 6; the maze is relearned, but with 43-89 % of the moves made by saved skills, so it is not yet the policy's own retention.
- **Curiosity and reset fixes (owner 2026-12-22; ASS-047 5.1-5.2), built, OFF by default:** `curiosity.wm_progress` (pay = WM2 predicts
  better than an older copy of itself; offline check PASSES 3 of 3 at 3,000 updates, after two failed forms; behaviour untested),
  `loop.keep_policy_on_reward_change`, `loop.refuse_brain_loss`.
- **`main` since 2026-12-24:** Ryzen 9 3950X (32 threads), 40 GB (about 38 usable) and a new cooler: 59 C at full load, boost ON, sums and memory checked (GOV-037 5.7.1). Slurm lists 32 CPUs, 38,000 MB and `vram:7600`.
  **Every job that uses the card must ask for its share:** `--gres=vram:N` (MB, measured peak plus a margin; OPS-012 14); Slurm counts, it does not enforce. **The 8 GB card is the limit now** (GOV-037 5.7): a SkyBot `basic`
  run grows from 2.7 to 3.2 GB in ten minutes; until whole runs are measured learning jobs ask 3,700, the bench 3,000. `world_model.wm2.lean`: the same lesson for about half the memory; **the DEFAULT since 2026-12-25** (owner; GOV-037 5.7.5; from the next tree on; both sides of a comparison use the same setting; `LEAN=0` = plain).
  **`lean` PASSES on a whole `basic` run** (2026-12-25; GOV-037 5.7.4): all 6,687 episodes equal to the plain run's, 2,484 MB of the card against 3,178. Ask 2,700. Three studying tests on the card slow each other a lot (2.4 times for `basic`).
- **Queued 2026-12-24, first in line** (owner: "prioritize the memory saving tests ... 4 times as much study"; ids in `runs/q_20261224_ids.txt`): `wm2.lean` on `basic` (GOV-037 5.7.3: identical to the plain run for 8,192 decisions, 22 % less of the card; whole seed 1 READ, passes (5.7.4); seeds 2-3 not needed. `posctl.sbatch` counts SEGMENTS: 32,768 decisions = `SEGS=128`); the 16-moment wait at 80,000 study steps
  (1053-1058; GOV-039 8.12); see-it-and-reach seeds 2 and 4 with their brains kept (1059-1060; GOV-038 3.9.4), then each asked what it can see (`reach_seen_probe.py`, marks frozen in 3.9.5). A `basic` run peaks at 4,940 MB of RAM: ask 6,000; read peaks from `time.txt`.
- **Clip streams on the 5.5 TB drive must be read by single reads** (`wm_bench.windows`), never through a memory map: it read 103 MB a step for 4 MB and kept the card
  idle (GOV-038 3.2.1). **P-B read: NOT met** (2026-12-24; 3.2.2): 4x the clips and 3x the study teach no permanence (0 of 6), and `slots` is lower on support in both seeds
  (0.10 / 0.75); `slotlat` 2 of 2, but it already met the gate at the smaller size. More of the same watching is not the next step.
- **What can change the policy or rewards, listed** (owner 2026-12-21: "yes start on the list"; [ASS-047](docs/assurance/ass-047-what-can-change-the-policy.md);
  nothing changed): learning progress is almost silent (0.10 % of scored visits paid); the imagination bonus pays indecision
  under WM2 and its RF-0 fix reads 0; saved skill copies made 30 % of one WM2 tour's decisions, so C3 is not yet evidence of
  the policy's retention (X-4, now jobs 982-991, keeps the ledger that settles it); changing any reward setting or the
  number of actions resets the action head and critic. Birth set B-1 to B-8 proposed, the owner's call. No WM2 learning
  run has been paid by the drive.
- **A2 steps 1-2 built (2026-12-22; GOV-037 5.6 "A2 build record"):** SkyBot's own loop acts through joints (`policy.continuous_draw: tanh`,
  `game.body: true`, `tools/devworld/reach_body.py`, `configs/games/body/`), default off. **Its registered budget does not fit** (about
  6.8 decisions a second: 2,097,152 = 3.5 days a seed): no seed queued; proposed: dry run, then arm control by planning. The owner's call.
- **Speed (owner 2026-12-22: "3.5days is absurd"; GOV-037 5.6 "Where a decision's time goes", "One recorded job"):**
  WM2 training is 87 % of a decision's time, physics 1 %; a Rust rewrite could give at most 1.15 x. `world_model.wm2.record: true` (default
  OFF, CUDA): the card replays the whole 32-moment walk as one recorded job: 456 -> 153 ms a step, the SAME lesson (2e-7).
- **Imagining first, in the main loop** (owner 2026-12-23; GOV-038 3.8): `body_planner.enabled` (default OFF; `policy/body_planner.py`,
  `configs/games/body/reach_imagine.yaml`): random newborn, learns to read its own posture, aims at postures it has felt, plans in WM2.
  Every new job script needs its own `#SBATCH --time=7-00:00:00`: without it Slurm cuts the job at ONE hour (998/999, caught in time).
- **Imagining first** (GOV-038 3.8.1, development): the stale posture reader is fixed (0.50 -> 0.14 rad); WM2 in the loop has studied
  about 16 times too little to know what a movement does (0.82 rad at 8 imagined steps against 0.05). Enough is about 80,000 clips (40,000 is not). **With 4x the study (about 81,000 clips) the same life REACHES** (`im_b5`, one development seed: 0.028 m, 23 of 24, in 43 minutes); counted 3-seed test queued (3.8.2; job 1009).
- **Counted reaching test MET, 3 of 3** (2026-12-23; job 1009; GOV-038 3.8.3): SkyBot's own loop reaches to 0.043 / 0.037 / 0.024 m in 10,240 decisions (about 2 hours, no reward paid);
  the same lives with hardly any study stay at 0.29-0.33. The goal is told as a posture, not seen. Defaults unchanged; proposed next: a SEEN goal, then the crib.
- **See it and reach for it** (owner 2026-12-23; GOV-038 3.9): the exam only says "touch"; SkyBot learns what a touch looks like from its own and imagines the movement that ends in one (`body_planner.touch`,
  default off; `configs/games/body/reach_seen.yaml`). The practice life reaches (0.075 m, one development seed); **counted test read: NOT met, 1 of 3**
  (2026-12-24; 3.9.3): 0.079 / 0.159 / 0.193 m against glass twins 0.182 / 0.193 / 0.162. Seeing guides the hand in some brains only; the distance falls as the touch picture (`touch_seen`) gets better. Cause open (the ball missing from
  WM2's slots, or too few touches); no brain was kept. Both rerun with the brain kept (3.9.4-3.9.5).
  **Seed 2 again is NOT the same life** (2026-12-25; 3.9.6): 0.143 m where it was 0.079; same seed and settings, cause not established. One life is a noisy measure of reaching: a fix needs its control beside it and enough seeds.
  **Both brains asked** (2026-12-25; 3.9.7-3.9.8): the ball's place IS in WM2's slots (0.017 / 0.052 m) and a touch reader taught on far more touches reaches (0.055 / 0.099 m; their own 0.114 / 0.140): the brain had too few touches; WM2, arm and
  planner are not the first fault. Touches, balls, their share and a finished brain are not told apart yet: `tools/devworld/reach_seen_few.py` (3.9.9-3.9.10) asked.
  **Read** (2026-12-25; 3.9.11): both brains say the touch reader was taught while WM2 was still changing; the life's own lesson through the finished WM2 reaches 0.062 / 0.103 m (lived 0.106 / 0.150).
  **A rest is NOT the fix** (read 2026-12-25; 3.9.12-3.9.14, `reach_seen_rest.py`): the old reader gains nothing from up to 20,352 more lessons with WM2 still (at most 0.015 m); a NEWBORN reader does in 5,120 (0.055 / 0.100 m; lived 0.111 / 0.138), 2 of 2 brains.
  **The young touch reader is built** (owner 2026-12-25; `body_planner.touch_young`, default OFF; 3.9.15): it learns beside the old one and takes over when it tells the newest touches better. Reviewed and amended before any run (3.9.16). Order: positive control and dry run of its tree, `proof` (can a life's 20 balls tell the better reader?), then seeds 5-8 with and without.
- **LB-3 PASSES 3 of 3** (GOV-039 8.17: looking back names the true cause 30 s earlier, 0.88-0.95 against 0.00-0.06). **Young touch reader read: does NOT help** (0 of 4; GOV-038 3.9.18), stays off. **G1-G3 passed in software** (processor, young brain; GOV-040); CodeRabbit then found gaps they did not ask about (a save sealed with a part missing, among six; GOV-040 section 4): mended 2026-12-29, and G1-G3 PASS again on the mended code (jobs 1545-1547).
- **WHY BRAINS ARE BLIND, FOUND (2026-12-29; [GOV-038 §3.17](docs/governance/gov-038-learning-efficiency-plan.md)): their eyes never opened.** The two stuck brains draw the same from the right picture, a wrong one and grey: so nothing they draw comes from the eye ("from the feel of the arm" was never shown: 3.19). The eye's output is 99 % one direction and `norm_in` removes the rest.
  Every newborn starts so; `plain` 9's eye opened at lessons 8,000 to 10,000. More study (stuck, 3.10.7) and `look_harder` (0 of 2, 3.15) therefore do NOT help. Repair `wm2.open_eye` (the default since 2027-01-02), tree `eye_20261229_code`, ids `runs/q_20261229_eye_ids.txt`, reader `learning_checks.py eye`.
- **FIVE WORLDS, ONE BRAIN: READ (2027-01-02; GOV-038 3.22):** ONE BRAIN, five worlds in a row, never reset (table, rails, lids, rich play, table), opened eye and the cure: does it collapse, and what does it keep? Seed 5 alone, then 6 and 7 together; tree `onebrain2_20270101_code`, ids `runs/q_20270101_onebrain_ids.txt`, records `runs/one_brain/`, reader `tools/devworld/one_brain.py`.
  **Seed 5 HOLDS** (2027-01-02; 3.22.2): no rise of the pushes at all, the table's ball drawn 0.70 -> 0.94, the hand 0.062 -> 0.037 m, nothing lost in three worlds away. But it did NOT learn hidden things (lids at chance) or the lawful lamp (lamps drawn 0.13), and its goals lie there no more than at random. One brain, no twin.
  **Seeds 6 and 7 HOLD too: 3 of 3** (3.22.3): no rise in fifteen worlds, every hand nearer at the end, and again neither hidden things, the lamp, nor goals at the lamp (fewer than at random, 3 of 3). **Owner 2027-01-02: fix hidden things AND rich play on throwaway brains BEFORE the birth.**
  **READ (2027-01-02): SkyBot DOES remember a hidden ball; the part that acts cannot get at it** (GOV-038 3.23.3; 3 of 3): two moments after the lid its touch sense is at chance (0.51 / 0.49 / 0.50), with its eyes shut it still knows (0.97 / 0.92 / 0.98); the slots lose the place within about 8 looks, the scene memory `h` keeps it (1.00 at 8, 3 of 3). Planner and touch sense read only the slots. Next (3.28, registered; `tools/devworld/use_memory.py`, tree `memory_20270102_code`): a touch sense that reads `h`, taught on what WM2 imagined BEFORE the touch: a lid lifts as the hand arrives, so the moment of the touch itself never asks for memory. Tried on copies of the kept brains first. A cold review stopped its first form (3.28.1: the touch sense was taught with its own answer among the inputs); mended tree `memory2_20270102_code`, counted job 1763.
  **The rich room's lawful lamp: not learned with twice the study, 3 of 3** (3.24.1): drawn 0.40 / 0.48 / 0.12 (bar 0.5), never foreseen. Is it rare, or too few moments? `rich_study.py lived` (3.24.2) asked that. **Read (3.24.3): it can be learned, and mostly was learned by heart:** foreseen 0.74 / 0.64 / 0.45 on moments it studied, -0.36 / 0.03 / -0.08 on fresh ones: too few different moments. Next (3.24.4, registered; `longer_stay.sbatch`, tree `stay2_20270102_code`, mended after a cold review, 3.24.5): the same brains stay three times longer, seed 5 first and alone; 6 and 7 only if it ends at 0.25 or more. The whole list before the birth: GOV-040 section 8.
  **OWNER 2027-01-02 (GOV-040 8.1):** every line of GOV-040 section 8 passes before the birth, the seven new ones included; **the opened eye is the DEFAULT** (GOV-038 3.25, from tree `eye3_20270102_code` on; an older brain wakes only with `open_eye: false`); the shared stage is in from birth; PP-1 must be reached; each of the 14 indicators gets an honest result, not all need be reached; a hurt permanent brain stays paused, repairs are tried on a copy, the owner chooses (8.2).
  **Before the first throwaway brain with both a shared stage and a sense of its own sight: look at the rules of care again with the owner.**
  Built and registered the same day: a life longer than its memory (GOV-038 3.26, `one_brain.sbatch MEMORY=3000`), new worlds with today's brains behind a gate (3.27, `new_world.sbatch KIND=five`). Mended after a cold review (3.26.1, 3.27.1) and queued on `eye3_20270102_code`, ids `runs/q_20270102_birthlist_ids.txt`: `basic` 1735 (eye and cure together: the tree is the working default only once it passes): **seed 1 FAILED, -81.7** (3.25.1): the known plateau (3 of 20 older brains) or harm by the pair, which one seed cannot tell. Four fresh seeds decide (3 of 4 must pass; ids `runs/q_20270102_basic4_ids.txt`); until then no game run on a tree from `eye3_20270102_code` on, body worlds are free. The practices found two faults of the scripts (3.26.2, 3.27.2: never ask a knowing brain to draw better in a stretch); again on `eye4_20270102_code`: practices 1749, 1750, rails births 1751-1753 (**read, 3.27.3: 3 of 3 see, 0.52 / 0.34 / 0.61, the gate is open**; the 27 new-worlds lives are 1768-1794), outlasting lives 1754-1756.
  **Any life longer than two worlds needs its memory looked at first:** the harness's usual ring (`PORT_RING`) holds 10,000 moments a stream, and once full the newest 4,192 are kept out of every lesson. And mark where a world breaks off (`one_brain.py door`), or the replay teaches a jump that never happened.
- **THE QUEUE NOW (2026-12-31; GOV-038 §3.16, §3.17):** (1) `open_eye`: two stuck brains, three births with and without; (2) the collapse: the three `last_round` trials PASS (GOV-039 8.24), five full studies 1459-1463, reader 1464; (3) the clip: done, in the README (3.8.4). **The cap FAILS** (1 of 5 collapsed at 18,415; GOV-039 8.25) and is not built. **A collapse is the same fault: the eye falls shut** (output 91-427 in size, 94-99 % one direction; seeing brains 5-8). **`open_eye` read: NOT met** (GOV-038 3.17): stuck brains end at 0.02 / 0.36; newborns see at lesson 8,000 in 3 of 3 (without it 1 of 3 by 12,000), but the bar was 6,000. **In whole lives it HELPS** (3.18.1: 5 of 5 end seeing against 3 of 5, reaches as well, no collapse; a brain refuses to wake with another eye than it was saved with). **Cost found beside it: its slots are nearer to copies of one another in 5 of 5 pairs** (`tools/devworld/slot_owner.py`), which object permanence may need; the pull together is in WM2's design from birth, and some brains learn to resist it (3.18.2). **The remedy is built, off: `wm2.stay_self` (GOV-038 3.20)**; **strength trials read (3.20.2-3.20.3): NO strength passes, on sight alone**: by lesson 24,000 0.01 and 0.1 do share the scene out (`divided` 0.43 / 0.58 against -0.01), but see the ball some 9,000 lessons later and less well (0.77 / 0.70 against 0.94; bar 0.84), and late sight spoils reaching (GOV-039 8.28). Dropped as a lesson from birth; it stays off. **See first, then share: NOT met either** (3.20.4: `divided` 0.168, but sight 0.825 against 0.838): `stay_self` is laid aside. Judge it by `divided` (`slot_owner.py`; bar 0.1; GOV-038 3.20.1), never by distance or `needs`: 0 of 5 opened-eye brains share the scene out. Ask at most two at a time (four hang in the graphics driver). Brains draw the arm from its feel, not the eye. **Six switches are OFF by default since 2026-12-29** (owner: "Take those 6 switches off"; ASS-047 8.1): imagination bonus, second novelty + empowerment, old game rewards, dream actor training, repeat-view penalty, saved skill copies. The drive left is weak (`curiosity.wm_progress` is its untested replacement). **`basic` with them off FAILED** (-180; job 1539; ASS-047 8.2): without saved skills nobody told SkyBot which actions a game has, so it chose among 48 and idled 9 times in 10. Mended (`_plain_mask`); never read a game played on `six_20261229_code`. **`basic` PASSES on `sixb_20261230_code`** (+78.4, 0 choices outside the 5 actions; 8.3.1): the default stands, and that tree is the working default. `basic` with the opened eye PASSES (+77.6, 3.18.1). **On by default since 2027-01-02 (owner, told of the cost; GOV-038 3.25).** **`last_round` FAILS** (GOV-039 8.26): calm and seeing in 5 of 5, but the link is lost in all (at most 0.08, bar 0.5). **Smaller step `--lr 1e-4` PASSES its five full studies** (GOV-039 8.27: no collapse, all see, link 0.93/0.56/0.83 in seed 5, 0.81, 0.58): the first cure that does. `basic` at 1e-4 passes (+75.8), but **its five lives read NOT as good** (2026-12-30; 8.28): calm and seeing in 5 of 5, yet 0.16 m farther from the ball (bar 0.02): it learns too slowly for a life. The step stays at 3e-4; nothing to ask the owner. **The lamp room with the opened eye FAILS** (2026-12-30; GOV-039 8.29.1): seed 5 collapses in 3 of 3 births (seeds 6 and 7 calm and linked), the usual-eye control too: the opened eye is no cure (it is on by default since 2027-01-02, together with the cure). **3e-4 for the first 10,000 lessons, 1e-4 after: FAILS** (GOV-039 8.30.1): calm and seeing in 5 of 5, seed 5 linked in 3 of 3, but seeds 6 and 7 miss the link (0.00, 0.08). **Where a collapse starts, found** (8.31.3): in 3 of 3 replays the first strange lesson explodes on its way back through WHICH slot wins which part of the picture; the whole brain's push hardly shows it (3 to 5 times against 18 to 216 for the eye), so no limit saw it. **The cure tried: `wm2.calm_sort`** (default off; 8.32): no way back through that contest, everything seen and foreseen the same to the bit. Its three trials PASS (8.32.2); **its five full studies FAIL by one short upset** (8.32.3): all see, the link in 4 of 5 (seed 5: 2 of 3), but one of seed 5's three was upset at lesson 9,348 (push 83, over in about 40 lessons, sight and link kept). It stays off. **Then `wm2.part_limit: 5`** (default 0 = off; 8.33): a limit for each part of the brain, which sees what a limit on the whole does not (8.31.3); its three trials PASS (8.33.2; one lesson pushed 1,313, was held, and nothing followed); **its five full studies FAIL** (8.33.3): seed 5 collapses in 2 of 3, one blind; exploded lessons come by the dozen and point nowhere, so making them smaller does not help. Off. **ChatGPT's five drift tests, read** (GOV-039 8.35.4; jobs 1660-1675): only the trusted push history (`trusted_parts`) passes its screen, where the old rule was calm too; clearing Adam's momentum, bounding slot corrections and undoing one lesson fail. No slow drift in the drawing: it worsens 4 to 20 lessons before, together with the pushes. After the first bad lesson nearly every lesson spoils that brain. No default changes. **Both together FAIL as registered, by one mild upset** (8.34.1; tree `both_20261231_code`): no push of 10 or more in any of the five, all see, link 0.85-0.94, the best so far. Off; its one upset is where the old push history loosened the limit (4.0 to 6.4 times). **Both WITH the trusted history PASS their six fresh studies** (2026-12-31; GOV-039 8.36.1; tree `safe_20261231_code`): none harmed, 6 of 6 see, 5 of 6 link (seed 5 0.93-0.97 in 3 of 3; seed 10 only 0.36, cause unknown). The first cure to pass at the usual step. **Its weak point: the limit has no way out** (`heads` held 4,721 lessons in a row in one study; no harm seen there, but a new world may need harder pushes). **The five births with the three on MISS as registered** (2027-01-01; 8.37.1; `runs/lamp_safe`): births calm 5 of 5, all see, all link (0.72-0.91), but seed 5's B was upset for some 60 lessons near the end of its second study (drawing 17 times, healed, sees 1.00 after). `heads` stayed held to the end in 3 of 5 studies, without harm seen; that did not cause the upset, and `part_give` would not have prevented it. **`basic` with the three on PASSES** (+77.6, bar +50; 8.37.2). **THE CURE IS THE DEFAULT since 2027-01-01** (owner: "can you make the earlier fix a default on"; 8.39; `configs/universal.yaml`, from the next tree on), although the births missed; no whole life has been lived with it. Without it: `posctl.sbatch SAFE=0`. The bench tools still start without it. **Five whole lives with the default, beside five fresh twins without it: NO HARM SEEN** (8.40.2): 4 of 5 end seeing against 2, the hand as near (0.004 m nearer), no sight lost, holds at most 260 lessons. Help is NOT shown (no life was upset in either arm). **The default stands; `cure2_20270101_code` is the working default tree.** Seed 22 is blind either way: the closed eye is still open work. **`wm2.part_give`** (8.38, off, no study yet) is the way out for the limit; older trees `part_20261230_code` (trials) and `part2_20261230_code` (studies), ids `runs/q_20261230_part_ids.txt`, `q_20261230_part2_ids.txt`. **Seed 5's trouble is its BRAIN, not its life** (8.31.4: its brain collapses in seed 6's life 2 of 2 and ends blind; seed 6's brain in seed 5's life is calm 2 of 2): some brains are more easily upset, so a cure is judged on seed 5. New waves are built on the working default's line, not on `calm2`'s, which is older.
  **Held until the repairs are settled:** the play lives (release 1425), the gentler tours (release 1434). Tests 4 and 6 were cancelled unlived, to be queued again on a tree whose brains see. **The owner said yes in advance to turning a repair on if it earns good marks:** its full studies, a `basic` check and a reaching life (GOV-039 8.24); short trials alone turn nothing on.
  Make a new code tree on `skybot` (`cp -a` there: 0.2 s), not over NFS from `main` (12 minutes).
- **WM2 CAN GO BLIND TO SMALL THINGS (2026-12-27; GOV-038 3.9.20, GOV-039 8.18-8.19):** the brain that missed most at reaching does not see the ball, and LB-4's three upset seed-5 brains lost the sight of the lamp partway through a study (0.985 -> 0.00). Run `tools/devworld/blind.py` on a WM2
  brain before reading its result as one about learning. It takes three lessons (one hard push; WM2's limit of 100 acts too late). **A limit of 2 FAILS (2 of 3 see) and `wm2.record` is not the cause** (read 2026-12-28; GOV-039 8.22): the push explodes (0.5 to 1e18). Next: hold the STEP (`lesson_watch.py --cap`), tried from studies kept just before a collapse (jobs 1321-1323; `runs/q_20261228_snap_ids.txt`). No default changes. A study on the card does NOT repeat exactly; on the processor it does.
  **Remedy trials read** (2026-12-28; GOV-039 8.22): `--cap 3` and `--lr 1e-4` stay calm where the untouched study rises (3 of 3 starts), `--eps 1e-6` does not (2 of 3); `--cap 3` goes on to five full card studies. **Stuck or slow?** (GOV-038 3.10.7): three blind brains study their own moments on (`tools/devworld/study_on.py`, tree `study_20261228_code`; ids `runs/q_20261228_cap_study_ids.txt`).
  **Four watched lives read** (2026-12-28; GOV-038 3.10.6): the 3 that end blind NEVER saw, and none collapsed, so holding the step is no repair for lives. The ball is over half of a blind brain's remaining drawing error: it is stuck or slow, not uninterested. Play brains foresee the lawful lamp from their own MOVEMENTS alone (read, 3 of 3 brains, 3.19: 0.84-0.88 with no picture at all, below 0 with another episode's movements),
  so in the play world `seen` voids nothing; a collapse does (built: `play_life.py`). Tests 3 and 5 use [ASS-048 §§5–7](docs/assurance/ass-048-skybot-audit-2026-12-28.md), tree `playfix_20261228_code`, jobs 1380–1401: cancelled unlived, replaced by GOV-038 §3.15's six rich lives; tests 4 and 6 stay on hold. X-4 closes at eight tours: 990, 991 cancelled (owner).
  **Outside the amended play tests, no blind brain may decide a test** (GOV-038 3.10.5; `tools/devworld/sight.py`, asked after every life; a blind brain voids its seed in every arm). Tests 4 and 6 were cancelled unlived on 2026-12-28 (GOV-038 3.16) and are queued again on a new tree once the sight is mended.
- **LB-4 read (2026-12-27; GOV-039 8.20):** handed the true cause, WM2 learns a link longer than any lesson (2 of 3: passes); finding the cause by itself 1 of 3 (fails). LB-5 to LB-7 may be built, after the sight.
- **Skills kept (`loop.keep_policy_on_reward_change`): NOT the default** (2026-12-28, five seeds read; ASS-047 5.2). `basic` is learned after the maze in 3 of 5 (seeds 8 and 9 fail; 4 needed; X-4 5 of 5). The maze starts higher on return in 4 of 5, but only seeds 6-8 show the policy itself keeping it (seed 9: 85 % of moves by saved skills; seed 10 kept nothing that shows).
  **Gentler way queued last:** exploration raised for 60 updates, not 20, seed 8, then 9 only if 8 passes (1434, gate 1436, 1435). Seed 10 weakens its reason: as certain as the others, it still learned.
- **THE EIGHT OPEN TESTS ARE BUILT AND QUEUED** (owner 2026-12-26: "make and queue the 8 other tests in order"; tree `eight_20261226_code`, commit 0faa446; most were cancelled by faults of the scripts and queued again: job ids `runs/q_20261226_eight_b_ids.txt`, script `rw/queue_eight_b.sh`; the table is GOV-038 3.10.4).
  Each waits for its practice run and its gate (`tools/devworld/gates.py`): LB-3/LB-4 (GOV-039 8.16), skills kept (ASS-047 5.2), curiosity goals (ASS-047 5.3), new worlds (GOV-038 3.12), richer play (3.11), hidden objects by acting (3.13), the safeguards G1-G3 (GOV-040).
  NOT queued: LB-5 to LB-7 (only if LB-4 passes), G4-G10 (USB drive, machine changes, the owner's yes). A gate that closes cancels what waits behind it: read its output in `slurm/gate_*.out` before requeueing. Processor-only lives ask `--mem=1500` (peak 740 MB at any length).
  **`loop.whole_save: auto` IS THE DEFAULT since 2026-12-30** (owner; GOV-040 section 4; from the next tree on): every WM2 run saves the whole brain (momentum, reward predictor, planner, random numbers), background study included. It wakes from its newest COMPLETE save; a newer copy that cannot be woken goes to `logs/rescued/`.
  Whoever copies or trims a brain's `logs/checkpoints` leaves `logs/saves` out or deletes it too. Compare only runs with the same setting. `enabled: true` = the permanent brain's strict way. G1-G3, the card test and `basic` (+78.4, four saves sealed) all PASS (GOV-040 section 4): **`whole2_20261230_code` is the working default tree.** `proof` of the young touch reader PASSES (GOV-038 3.9.17); its eight lives are read in 3.9.18.
- **NEXT STEPS: the open list is [GOV-038](docs/governance/gov-038-learning-efficiency-plan.md) 3.10.4** (tests queued, tests to queue, things to fix; keep it current). Order (owner 2026-12-24: "ok follow your recommended order"; 3.10): (1) fix reaching (the young touch
  reader, 3.9.15-3.9.16, being tested); (2) does experience help in a world it has never seen (3.10.3); (3) a richer play world; (4) hidden objects by acting (P5); (5) the permanent brain's safeguards and gate (GOV-040; owner: built just before the birth, only documents until then).
  Beside it: LB-3 and LB-4 (GOV-039). Backup, not built: pixels in but not graded on pixels (3.10.2).
- **LOOKING BACK is the first new building** (owner 2026-12-23; [GOV-039](docs/governance/gov-039-looking-back-plan.md)): a diary on `main`'s 5.5 TB drive, open
  questions, comparing, stitched lessons, trying it out; tests LB-1 to LB-7, LB-4 decides. Running jobs are not stopped. **What SkyBot receives must be
  true:** only lived moments, every gap told as a gap (`wm2.gap_token`, off; without it a stitched lesson is refused; GOV-039 8.3). **LB-1 built** (`diary.enabled`, off; GOV-039 8.1): exact live;
  it found that each episode began with the LAST episode's body sense: fixed, **`loop.body_at_reset` is the DEFAULT since 2026-12-23** (owner; 8.2; re-check BR-1 PASSES 3 of 3, 8.11).
  The diary stays on that one drive for now (owner: RAID 1 later). **LB-1 PASSES** (8.8, 8.10): exact 3 of 3, survives a kill, one diary over two wakings, costs nothing measurable. **The button-and-lamps room is built** (`tools/devworld/lamp_room.py`; GOV-039 8.4); LB-2 (`tools/devworld/open_questions.py`) amended before any run (8.5: only looking back can tell the two lamps apart). **Pilot
  read** (8.6): 98 % of its open questions are the real lamp, none the random one; but WM2 did not learn a 0.8 s wait INSIDE a lesson: **its prediction reads only the
  slots, never its scene memory `h`**. `world_model.wm2.scene_token` (default OFF) connects them: the wait is learned (one seed, 8.6.1). Counted test of both, 3 seeds:
  `tools/devworld/lb2_noise.sbatch` (8.7; id in `runs/lb2_submit.txt`). **Read** (2026-12-24; 8.9): scene memory NOT met, 0 of 3 (the pilot did not repeat; `scene_token` stays off); LB-2 passes 3 of 3; the positive
  control fails at 20,000 study steps. **With 80,000 the wait IS learned** (2026-12-25; 8.13-8.15: 0.003 / 0.005 / 0.003 against a bar of 0.5, switch off, 3 of 3; switch on 0.020 / 0.062 / 0.002, adds nothing): LB-3 and LB-4 may be prepared with that much study. Diaries of retired brains are deleted only from a list the owner agrees to.
- **New against impossible = how SURE SkyBot was** (owner's idea 2026-12-22; GOV-038 3.4.4): design note for P5; needs WM2's own
  uncertainty; learned from its record, never a declared rule.
- **L5a read: the reference does NOT learn** MiniGrid Memory S7 at 4.19 M steps (0 of 3, valid; GOV-036 5.1): SkyBot
  does not run it; the memory claim stays at short delays.

**Read first: [ASS-039](docs/assurance/ass-039-progress-and-error-review-2026-11.md) (the November review), then
[ASS-037](docs/assurance/ass-037-default-path-audit-and-reference-test.md) sections 3.2 to 3.6 and
[ASS-038](docs/assurance/ass-038-reward-repair-quick-ab-protocol.md) section 4.**

- **The default policy cannot learn.** `policy.arch: rssm` reads the world model's latent and never learns ViZDoom `basic`,
  even when paid the score. Every policy that reads FIXED features failed (frozen world model, encoder alone, 4x training,
  4x time, no dreams, SB3 with a frozen CNN). **`policy.arch: hybrid`** (its own CNN beside the detached latent) learns
  `basic` like `conv` (last tenth +72 to +78, 3 of 3). **`hybrid` IS THE DEFAULT since 2026-12-10** (owner: "make hybrid
  the default together with the LSTM", then "Hybrid now, LSTM later"; GOV-036 6.1-6.2): `rssm` failed `basic` 0 of 3 on
  the fixed learner. The world model stays detached (reward never reaches it); a stored `rssm` policy is refused on
  resume and starts fresh.
  Whether the latent adds memory is untested. **Every behaviour result before 2026-11-26 measured a learner that could not
  learn: read those as "unmeasurable", not "the change failed".**
- **Death label fixed** (ASS-038 4.3): `game.death` (`terminal` | `info` | `never` | `{reward_below: X}`, per gym YAML);
  ViZDoom's own `is_player_dead()` in the reftest env. Contaminated: ASS-038's `emo`/`both` arms and `fl3b_20261117_wave`'s labels.
- **Reward A/B** (`conv`, score never paid): RF-0 safe; E3B and control progress no better than the fixed default; emotion
  pay worse (the death label). `basic` cannot separate reward terms (any reward that ends episodes learns it); use
  `defend_the_center`. `my_way_home` is out of reach at 32,768 decisions.
- **`defend_the_center` screen read** (ASS-038 4.5; control passed first): `paid` learns 3 of 3; the default reward does
  NOT pay dying here (P-D2 falsified); emotion pay makes lives shorter 3 of 3 although its death predictor works (AUC
  0.94-0.96): futility stop. `rf0` leaned 2 of 3 but over 5 seeds it is 2 of 5, mean -5.8 length: futility stop.
  `base` seeds alone spread as wide as the effects screened for: measure an A/A floor before the next screen here.
- **IMP-50, smallest version** (owner 2026-11-30: "go with the small IMP-50, build it"; [ASS-040](docs/assurance/ass-040-learned-replay-mix-screen.md)):
  `world_model.replay_mix` (default `fixed`), tree `mix_20261130_code`. **Read: futility stop.** The bandit beats the
  control (5 of 5) but so does a shuffled bandit that learns nothing (4 of 5); bandit vs shuffled 2 of 5, no claim. The gain
  is MEM-1's share, not the learning. Further IMP-50 work needs IMP-52 first (owner's call). **Its harness does not
  repeat per seed on the GPU** (seed 1 A/A -0.18 then +0.66; the positive control does repeat exactly; cause not
  established, ASS-040 section 5 recheck): seeds are independent draws; a rerun is not a check.
  Nothing else in flight.
- **Latent memory screen** (owner 2026-11-30: "approve the T-maze design, build it"; [ASS-041](docs/assurance/ass-041-latent-memory-cue-tmaze.md)):
  the cue T-maze (`tools/reftest/cue_tmaze_env.py`), tree `cue_20261130_code`, `hybrid` latent on/off x cue visible/hidden
  + A/A, 4,096 decisions. **Read: the latent gives the policy NO usable memory** (hidden cue: latent 0.00/-0.07/0.00,
  no-latent -0.22/0.00/-0.06; the visible cue is learned). Open: does h hold the cue (probe), and does a longer budget
  change it. **Follow-up read** (owner 2026-12-01: "go ahead with the 16k wave and the probe"; ASS-041 8.2): at 16,384
  decisions still no memory (P-M5, P-M6 not met), and `tools/reftest/cue_hprobe.py` finds the cue never reaches h: the
  posterior keeps it in its probabilities but too faintly to survive the categorical SAMPLE, so z and h read it at chance
  even on the VISIBLE maze in 8 of 9 brains (the 9th carries a visible cue from the 2nd frame, a one-frame cue not at all).
  Next work, if any, is the world model's objective (small, unpredictable cues), not the policy.
- **Posterior-probabilities screen** (owner 2026-12-01: "go ahead with the posterior-probabilities screen";
  [ASS-042](docs/assurance/ass-042-posterior-probabilities-screen.md)): `world_model.feed_probs` (`off` default | `add` |
  `replace`), tree `fp_20261201_code`. **Read: P-F3 not met in either arm, futility stop as a screen**, but 1 of 3 seeds in
  each arm learns the hidden maze (+0.78 `replace`, +0.71 `add`), the first runs ever to (0 of 18 before). `replace` puts
  the cue in h in every brain (also untrained: by construction); `add` does not hold it to the junction. `add` seed 3
  scores with no cue in h on the fixed-walk probe: likely writes it into h through its own actions (untested).
  **Own-path probe, read** (owner 2026-12-03: "keep working on adjustments right now and do a and b"; ASS-042 7.2):
  `add` seed 3 (P-T0 +0.675 against +0.707) writes the cue into its own ACTIONS (blue: up at once; red: a wait or a wall
  bump first) and h integrates them (actions and h both read it at 0.939; z and zp at the junction at chance): memory
  through behaviour, which the fixed walk removed. `replace` seed 2 shows the same pattern but failed P-T0 (+0.55 against
  +0.78), so P-T2 is not read. Any later memory test must stop actions from carrying the cue (owner's call). Tool
  `tools/reftest/cue_otprobe.py` (version 3, tree `ot_20261203_code_v3`, `MODE=otprobe`, `--score`). **A probe that acts
  must play inside the real loop** (`ai.run`, hooks that only read): two dry probes that re-implemented the stepping body
  (option columns, the controller mask, the loop-assembled body sense) did not play the brain as trained (ASS-042 7.1).
- **`defend_the_center` A/A floor, read** (same instruction; ASS-038 4.6, job 422): at 16,384 decisions and 5 seeds the
  floor is 17.97 decisions in length and 1.67 in score, above the paid arm's own gap over `base` (+13, +1.6). P-AA2: the
  next reward screen there needs a longer budget or more seeds (owner's call). `base` seeds 4 and 5 were noise (twins
  0.85 and 1.65 against 2.88 and 2.06). Slurm verification 441 reproduced both floors from retained logs.
- **Next actions, proposed, each the owner's call** (recorded 2026-12-04: ASS-042 7.3, ASS-038 4.7):
  - **M-1 stopped at its positive control** (read 2026-12-05; [ASS-043](docs/assurance/ass-043-forced-walk-memory-screen.md)
    sections 6 to 6.2, ASS-013 section 45): the forced-walk maze (it walks the agent up the corridor; it chooses only at
    the junction) with the cue VISIBLE failed the registered +0.5 in 3 of 3 seeds (+0.02, -0.07, -0.10; jobs 458, 469),
    so the hidden screen never ran and M-1 says nothing about memory. All three LEARNED the cue by update 3 (about +82 of
    84 choices), went deterministic while correct (entropy 0.007), and one large update (KL 0.38-0.65) turned them into
    a fixed side they could not recover from (critic explained variance about 1.0, zero advantage). **M-1b withdrawn**
    before any run (ASS-043 6.3): forced rows dilute the policy gradient and the entropy bonus EQUALLY, so the bonus was
    never weak (the switch was just a 6x entropy coefficient; no local effect). Remaining suspect, not established:
    per-update advantage normalisation scales a solved task's flat advantages (raw SD 0.02-0.07) into large steps
    (KL 0.5-4.4) in 2 of the breaks. **M-1c withdrawn** before any run (owner 2026-12-05: "yes go ahead with M-1c";
    ASS-043 6.4): a floor on the normalising SD failed its local gate. Under Adam, shrinking a flat batch does not
    reliably shrink its step: in a check registered before fresh seeds, the floor cut the loss in 7 of 10 seeds and raised
    it in 3. The local stand-in never reaches the live break's size. Common to every break: the policy at the logit
    bound, and the rollout KL check firing at its first reading (16 minibatch steps), after the damage. Proposed, owner's
    call: **M-1d**, the forced-visible control with `policy.kl_check_every` lowered in the arm's overlay (no code).
    **M-1d failed its control** (same instruction; ASS-043 6.5.1; jobs 500-503, `runs/m1d_dispatch/score.json`):
    `kl_check_every: 1` (effect present in the dry run). Last tenth +0.99, -0.07, +0.12: 1 of 3 above +0.5, so the cadence
    is not the fix and the hidden screen does not run. Seed 1 is the first forced-visible run to hold the cue (0 of 6
    before). Descriptive: whole-rollout KL now stays small (2 of 192 updates above 0.3), but single 32-row minibatch steps
    still reach KL 4-5 at entropy about 0.01, which no after-the-step check can undo. Remaining suspect, not established:
    saturation at the logit bound / single-step size. Next step is the owner's call.
    **SB3 PPO on the forced-visible maze, read: HOLDS 3 of 3** (owner 2026-12-06: "go ahead with the SB3 PPO run on the
    maze"; ASS-043 6.6.1; jobs 517-519): last tenth +1.00 in every seed, no break in about 26,000 trials after learning
    (learned by trials 6,144-7,168; +0.55 to +0.72 at SkyBot's matched budget). The task is fine: **the breaks are in
    SkyBot's learner**. Candidates, none isolated: its PPO settings (entropy 0.03, minibatch 32, logit bound 5.0), the
    `hybrid` network, or the forced rows in its batches. Which first is the owner's call.
    **T-1, SkyBot with SB3's PPO settings, read: HOLDS 2 of 3** (ASS-043 6.7.1; jobs 522-526): last tenth +1.00, +0.92,
    +0.33 (1 of 9 with SkyBot's own settings). Seed 3 broke once at a near-certain junction (minibatch KL 17.25; no cap,
    entropy down to 0.0004). The settings (with the cap off) are the cause; T-2/T-3/T-4 split them.
    **PPO code audit** (owner 2026-12-06; [RES-019](docs/research/res-019-ppo-code-audit-2026-12.md)): no rebuild; F-1
    confirmed: `policy.logit_range` RESCALES, so a saturated row gets zero gradient with two valid actions (none along
    the spread with more), and a break flips the choice whole (KL 4.93 at range 5; 11 of 12 M-1d flips followed an
    update at the cap). Witness `tests/policy/_logit_cap_gradient_smoke.py`. F-2: 8x more gradient steps per sample
    than SB3. **T-2..T-6 queued at high priority behind T-1** (owner 2026-12-06: "Do all of T-1 to T-6 in order of your
    recommended"; RES-019 6, ASS-043 6.8): tree `rf_20261206_code` (default-off switches `policy.logit_bound_mode`,
    `policy.adv_norm_scope`, `policy.telemetry.ppo_extra`); jobs 529 pre-flight, 530 posctl, 531-535 dry, 536 effect
    check, 537 T-2 nocap, 538 T-4 mb256, 539 T-5 nolat, 540 T-3 tanh, 541 T-6 advvalid, 542 reading
    (`runs/rf_dispatch/score.json`). F-7 resolved: a time-out is stored as terminal (no leak; a small time-limit bias).
    **T-2 (cap off alone): 0 of 3** (ASS-043 6.8.2): the cap is not the whole cause; the junction goes fully certain and
    still flips; F-5: the encoder is then trained almost only by the critic (value/policy gradient 215 to 361,000).
    **T-4 (minibatch 256, 4 epochs, cap ON): HOLDS 3 of 3** (ASS-043 6.8.3; +0.99, +1.00, +0.98, zero flips): the main
    cause is update aggressiveness (RES-019 F-2). Candidate default `minibatch_size: 256`, `n_epochs: 4` (owner's call,
    after RES-019 section 4's verification).
    **T-5 (latent off): 1 of 3** (ASS-043 6.8.4): flips continue at full size; latent drift (F-3) is not the cause.
    **T-3 (smooth cap): 1 of 3** (ASS-043 6.8.5): the policy keeps its gradient, but flips continue; the cap is a real
    defect, not the main cause. Main cause: update aggressiveness (T-4).
    **T-6: 0 of 3; the wave's reading (job 542) confirms: only T-4 holds** (ASS-043 6.8.6, RES-019 section 7). Proposed fix
    `minibatch_size: 256`, `n_epochs: 4` (owner's call after `basic` regression beside the reference and the 5-seed claim).
    **FIX MADE DEFAULT** (owner 2026-12-07: "Please fix SkyBot first"): `configs/minecraft_skybot.yaml` `minibatch_size: 256`,
    `n_epochs: 4`; tree `fx_20261207_code`. **Fix check queued first** (RES-019 section 8): its positive control 570, then
    ONE tour of one brain (maze -> ViZDoom basic -> maze, 8,192 decisions each) 571, reading 572 (`runs/fx_dispatch/fx.json`;
    C1 maze learned and kept, C2 basic after the maze, C3 maze relearned, C4 posctl). **Read: FAILS, C1-C4 all false**
    (RES-019 8.1): posctl -94 (old default +52), basic after maze -127, maze 0.43 / 0.44 (rises, never holds +0.5). The
    reference PPO is ALSO below -50 on basic at 8,192 (-206/-150/-109; learns by about 24-32k in 2 of 3): the calm settings
    are slower and the check's budget was sized to the old learner (a defect of the check). Do not read waves from
    `fx_20261207_code` until the owner picks: re-run at 32,768, a middle setting, or revert the default.
    **Owner picked the re-run** (2026-12-07: "go ahead with (a), the 4x longer check"; RES-019 8.2, same bars): jobs 575
    posctl 32k, 576 tour 32k per leg, 577 reading (`runs/fx32_dispatch/fx32.json`).
    **Read: PASSES, C1-C4 all true** (RES-019 8.3): maze learned by the 3rd tenth and held (0.98-1.00), `basic` after it
    +68, maze relearned +0.98, posctl +77 (reference at the same budget -132/+48/+36). One seed, not a claim. The fixed
    default is the working learner; read it at 32,768, not 8,192 (it is slower than the old one). `min_rows_per_update`
    raised 128 -> 256 (owner 2026-12-07; CI contract: floor >= minibatch).
    **5-seed confirmation queued** (owner 2026-12-07: "go ahead with the 5-seed confirmation of the fix"; RES-019 8.4):
    tree `fx_20261207b_code` (+ floor 256), posctl 578, tours seeds 1-5 579-583, reading 584 (`runs/fx5_dispatch/fx5.json`);
    confirmed if 4 of 5 seeds pass C1-C3 and posctl passes.
    **FIX CONFIRMED, 5 of 5** (read 2026-12-08; RES-019 8.5): every seed learns the maze and holds it, learns `basic` after it
    (+57 to +75; the reference ends at -132/+48/+36 at the same budget) and relearns the maze (0.97-0.99). Posctl +76.7. The
    fixed default (minibatch 256, 4 epochs, read at 32,768) is the working learner.
    **Memory test queued after it** (owner 2026-12-07: "ok, queue the memory test after the confirmation"; ASS-043
    section 7): M-1's hidden screen on `fx_20261207b_code`, same rules, prefix `m1fx`, jobs 585-594 behind 584
    (`runs/m1fx_dispatch`). Hold 588 onwards if the confirmation is not confirmed (owner decides).
    **Requeued 2026-12-08** (ASS-043 7.1): my queue script's readers wrote to a relative path, so the chain stalled after
    valid dry runs. The dry reading by hand PASSES. Steps 2-4 were requeued unchanged as jobs 604-610.
    **M-1 on the fixed learner, read** (ASS-043 7.2):
    - The visible control PASSES (+0.99), for the first time.
    - The hidden screen finds 0 of 3 favourable: every arm plays at chance, feed off included. Futility stop.
    - The h probes show the cue IS in h at the junction (1.00 in every `replace` brain, live too; by construction under
      `replace`), but the policy does not use it within 16,384 decisions.
    - The bottleneck is now the policy's use of h, not storage. Next is the owner's call.
    **Latent-only diagnostic queued** (owner 2026-12-08: "go ahead with the one-switch diagnostic after the python check";
    ASS-043 section 8): `policy.arch: rssm` (latent alone, no CNN), everything else as in section 7. Dry 623, visible
    control 625, hidden seeds 1-3 627, readings 624/626/628, after the Python check. Favourable seed: rssm > +0.3 and
    beats 7.2's hybrid by more than the twin spread.
    **Read: 0 of 3** (ASS-043 8.1): the visible control PASSES (+0.993; the first latent-only policy ever to learn), but
    hidden seeds end -0.029, -0.007, +0.165 (seed 3 beats hybrid by 0.154 > spread 0.128, under +0.3). The policy does
    not use h even when h is all it sees: the CNN path is not the cause. Next suspects: credit over the forced steps,
    budget. Next step is the owner's call.
    **Working-memory plan adopted** (owner 2026-12-10: LSTM "as a default on if it proves well";
    [GOV-036](docs/governance/gov-036-working-memory-plan.md)): the policy reads h DETACHED, so its memory is never
    shaped by reward; every agent that solves such tasks trains a recurrent memory by the reward through time. Plan:
    `policy.memory: lstm` (default-off switch, not built yet) through L0 reference, L1 build, L2 screen, L3 no harm,
    L4 claim, then default on (owner's go-ahead). **L0 queued** (ASS-043 section 9): `tools/reftest/ppo_ref.py --memory
    lstm` (recurrent PPO; `--memory none` byte-identical to R0), wave `rw/ppo_lstm.sbatch` job 639, reading 640
    (`runs/lstm_dispatch/score.json`); dry run 636 clean (13 min a run, 1.1-1.4 GB). **L0 read: LEARNS 3 of 3**
    (ASS-043 9.1; controls valid: visible +0.999, no-memory +0.009): the standard method learns the hidden maze, so
    SkyBot's 0 of 3 is a suspected defect. Even the reference learns late (4,096-6,144 trials) and relearns 1-2 times
    before holding; at SkyBot's old budget (5,460 trials) it had learned in 2 of 3: **L2 resized to 65,536 decisions per
    stream**. Owner 2026-12-10: "Follow through with the L0-L4 plan ... test the risks ... works across the step loops
    and segments ... prevent forgetting between games as much as possible": design and risks R-1..R-11 with fixes and
    tests in GOV-036 3.1-3.2, forgetting options in GOV-036 section 7. **`rssm` check queued** (GOV-036 6.1; owner:
    "yes, queue the rssm check"): `rw/posctl.sbatch` `ARCH=rssm` (new setting; unset = hybrid as before), 32,768
    decisions, seeds 1-3, jobs 645-647 (`runs/rssmpc_dispatch`). **Read: 0 of 3** (last tenths -58, -163, -145; `hybrid` +77 to +79):
    `rssm` still cannot learn `basic` on the fixed learner, so `hybrid` is proposed as the default WITH the LSTM (GOV-036
    5, 6.1; owner's call). L1 built and tested (GOV-036 4.1; suite ALL PASS on the Mac and on `main`'s GPU); L1 lab
    checks: posctl 648 on tree `mem_20261210_code`, dry 649 (`MEM=lstm`). **L1 passes** (dry run clean; posctl seed 2
    +78.04, identical to the parent tree). **L2 visible control PASSES** (job 652, last tenth +0.878; GOV-036 4.1); hidden
    seeds 1-3 run one at a time as job 654, reading 655 (`runs/l2_dispatch/screen.json`; 2 of 3 above +0.5 to go on).
    **L2 PASSES 3 of 3** (2026-12-11; +0.983, +0.985, +0.988 on the hidden forced-walk maze where every memory-less arm
    played at chance): the first SkyBot that remembers a cue it no longer sees. **L3 queued** (GOV-036 4.1): posctl `lstm`
    658-660, fix tours `lstm` 661/663/665 and matched `none` 662/664/666 on `mem_20261210_code` (`runs/l3_dispatch`).
    **L3 read** (2026-12-12): posctl `lstm` 3 of 3 (+77.8 to +78.7, seed 1 too); tours: `basic` after the maze fails in
    `lstm` seeds 1 and 3 and `none` seed 2, so `lstm` passes C1-C3 1 of 3 (bar 2 of 3: NOT met), `none` 2 of 3; retention
    follows whether `basic` was learned (interference), not the memory. Throughput equal. Next: seeds 4-5 both arms
    (owner's call); L4 waits.
    **L3 extension read: L3 PASSES** (2026-12-14; GOV-036 4.1; jobs 667-670): over 5 seeds `lstm` passes C1-C3 3 of 5,
    `none` 2 of 5; `basic` after the maze fails `lstm` 2, `none` 1 (within the bar). L4 (jobs 671-675) is read when it
    ends: `lstm` hidden maze seeds 4/5 +0.988 / +0.005, so `lstm` learns it in 4 of 5; `none` and A/A twins still running.
    **L4 read: CLAIM MADE** (2026-12-15; GOV-036 4.1): `lstm` minus `none` +0.97/+0.99/+0.99/+1.00/-0.01, floor 0.012
    (A/A SD 0.026, t, df 4), 4 of 5 beyond, mean +0.79; every memory-off run and twin at chance. Two runs (`none` s5, twin
    1003) fail the reader's audit after host suspensions (AI/gaming mode) and are read from trial outcomes; the claim also
    holds without them. L0-L4 all passed: `policy.memory: lstm` default on is the owner's call (GOV-036 section 5).
    **L5b (longer delay, reference first): DOES NOT LEARN** (2026-12-15, GOV-036 5.1): at a 14-frame delay the reference
    LSTM stays at chance 3 of 3 over 32,768 trials (controls valid), so SkyBot does not run it; the memory claim holds for
    short delays. L5a (MiniGrid Memory reference) runs on the CPU nodes (jobs 723-724).
    **OWNER PRIORITY (2026-12-15): "go ahead and fix the learner reliability first."** About 1 in 4-5 runs under the
    current learner never starts learning `basic` within 32,768 decisions (GOV-036 7.1). F-1 (fresh `basic`, seeds 5-14,
    tree `memdef_20261215e_code`, jobs 706-715 behind the default check 705) measures the rate any fix must beat; then
    screen fixes aimed at "the policy settles on a mediocre behaviour without finding the reward".
    **`policy.memory: lstm` IS THE DEFAULT since 2026-12-15** (owner: "turn memory on by default"; GOV-036 section 5):
    `configs/minecraft_skybot.yaml`, beside `arch: hybrid`. A memory-off checkpoint resumes with its weights and a fresh
    LSTM (R-8). The first lab tree with this default needs its positive control before any wave on it is read.
    **Correction:** the first default check (job 684) FAILED: the run had no memory, because `configs/universal.yaml`
    (merged OVER the base) still said `none` (ASS-013 section 49). Fixed there; the default takes effect from tree
    `memdef_20261215e_code`, whose check reruns first. Test `tests/infra/_composed_defaults_smoke.py`.
    **Rerun PASSES** (job 705): +77.82, identical to the explicit-memory run, memory on in every record. Trees from
    `memdef_20261215e_code` on are the working default.
    **Reference on every rung** (owner 2026-12-06: "add a single-file PPO reference to the plan ... doesn't necessarily
    need to beat model"; [GOV-034](docs/governance/gov-034-reference-anchored-foundation-ladder.md)): `tools/reftest/ppo_ref.py`
    (single-file PPO, SB3's recipe; contracts pass). **R0 VALIDATED** (GOV-034 section 8): maze +1.00 x3, learned by
    trials 6,144-8,192, no breaks; `basic` +76 to +80 at 90-100k, as SB3.
    Rule: a rung where SkyBot fails to learn or hold but the reference passes is a suspected defect. **MiniGrid 3.1.0
    and Crafter 1.8.3 installed** (owner 2026-12-06: "yes install MiniGrid and Crafter"; GOV-034 section 6) in a separate
    folder, `pylib_bench`, beside `pylib` on `main` and NFS; put it on `PYTHONPATH` to use them (`venv_mc` untouched).
    Adapters `tools/reftest/bench_envs.py` (MiniGrid DoorKey/Memory first-person 56 px, Crafter 64 px; contracts pass
    on `main`). A developmental track (D0 violation-of-expectation probes on the world model, D1 playroom, D2 infant
    body, D3 locomotion) is proposed in GOV-034 section 7; installing MuJoCo and starting it are the owner's call.
  - **D-1 decided (a)** (owner 2026-12-05; ASS-038 4.9, 4.10): stay at 16,384 decisions; no reward screens on
    `defend_the_center` (its A/A floor is wider than the effects; 32,768 did not grow the gaps). `floor32k` not run.
    **Reward-rung survey, read** (owner 2026-12-05; ASS-038 4.11 to 4.11.2; jobs 472-477, tree `rs_20261205_code`,
    `runs/rs_20261205_dispatch/survey.json`). `defend_the_line` PASSES the screen: paid above base 3 of 3, gap 3.57
    pooled SDs (paid 15.4/15.2/12.9 kills, base 8.9/10.5/10.9). `take_cover` fails (2 of 3, 0.42 SD; base learns it too).
    The audit confirmed every number, but the pass is fragile:
    - with 3 seeds the gap is 1.2-6.0 SDs (95 %), and dropping seed 1 or 2 gives 2.88 or 2.65;
    - the score mostly follows survival (lives 27 % longer, kills 12 % faster);
    - the runs carry no death counter, so R3 was not measured.

    **A/A floor, read** (owner 2026-12-06: "go ahead with both, the floor wave first"; ASS-038 4.12, 4.12.1; jobs
    492-499, tree `aa_20261206_code`, `runs/aa_20261206_dispatch/floor.json`): every gate passed (neutrality identical,
    posctl 495, deaths only). Score floor **3.29** (A/A SD 2.46, the A/A does not claim) is below the survey's mean
    paid-minus-base gap **+4.46**, so `defend_the_line` CAN carry a reward screen; 2 of 3 survey gaps lie beyond the floor
    (seed 3's +1.99 does not): a 5-seed screen there is plausible, not assured. R3 measured: every episode ends `died`.
    **5-seed screen, read: NO CLAIM** (owner 2026-12-06: "go ahead with the 5-seed reward screen on defend_the_line";
    ASS-038 4.13.1; jobs 513-515): paid minus base +6.63, +4.77, +1.99, +3.87, +0.69, mean +3.59, 3 of 5 beyond the
    floor 3.29 (4 needed). Paid is above base 5 of 5 but not beyond noise: `defend_the_line` cannot carry a reward
    screen at 16,384 decisions; per the registered branch, next is a designed pixel rung (owner's call).
  - **Developmental path adopted** (owner 2026-12-06; ADR-015, GOV-035): MuJoCo 3.17.0 installed and verified on `main`
    (`pylib_bench`; physics and a 64 x 64 headless EGL camera). MIMo verified on paper (MIT; maintained), but it pins
    mujoco 3.3.0, numpy 2.0.2 and torch 2.6.0; the plan is its body files on current MuJoCo, and downloading it is the owner's call.
    D0 scene generator built and verified (`tools/devworld/voe_scenes.py`: five possible/impossible event pairs at 64 x 64
    seen through SkyBot's own eye, contracts pass on `main` to the renderer's measured precision, inspected by eye;
    GOV-035 section 3.4). MIMo downloaded (commit `040b0ae`, MIT) and checked: all scenes load and simulate on MuJoCo 3.17,
    and the eye cameras `eye_left`/`eye_right` render first person; its pinned requirements are not installed.
    **MuJoCo under Python 3.15** (checked 2026-12-15): `venv_py315` already has MuJoCo 4.1.0; it renders D0's clips
    within the renderer's precision (`tests/devworld/_voe_novel_smoke.py` A, `_voe_scenes_smoke.py`). Do NOT put
    `pylib_bench` on PYTHONPATH for MuJoCo under 3.15: its MuJoCo 3.17 is built for 3.10 and shadows 4.1.0. **D0
    registered** ([ASS-044](docs/assurance/ass-044-d0-physical-expectation.md)): clip set rendered once (500 possible,
    100 held-out pairs), watch world, surprise probe (KL posterior||prior at the onset), wave `tools/devworld/d0_watch.sbatch`,
    reader `d0_check.py`; pass if VoE rate >= 0.70 and >= 0.20 over untrained in 2 of 3 seeds. Chain queued behind R0: jobs 552 pre-flight, 553-555 dry, 556-557
    seeds 1-3 and probes, 558 reading (`runs/d0_dispatch/score.json`). Dry run passed end to end (ASS-044 section 5); recorded before
    the full results: KL surprise grows with visual change, and 4 of 5 impossible versions show LESS change (vanish, hang
    still, leave view), so a miss points at the measure first. **D0 read: INCOMPLETE as registered** (ASS-044 section 6):
    seed 2 valid and passes (VoE 0.99 vs untrained 0.48); seeds 1 and 3 fail the absolute +-0.02 instrument bound (-0.07,
    +0.13 against gaps of 17 and 10 nats) although their rates are 1.00 and 0.94. Surprise holds where impossible clips
    move LESS, so motion does not explain it; "novelty, not physics" is not ruled out. Next (owner's call): 5 seeds with a
    gap-relative bound, or the content-matched control first.
    **D0b read: NOVELTY EXPLAINS D0** (2026-12-15; [ASS-045](docs/assurance/ass-045-d0b-novelty-control.md)): against a
    possible-but-never-watched twin, the kept brains score 0.67 / 0.57 / 0.55 (bar 0.70). Gravity 1.00 in all three
    (an expectation of falling), support 1.00/0.70/0.65, permanence 0.00 in all three (a slowing ball that stops hidden
    surprises MORE than one that vanishes). Next by the registration: the world model's objective, before more seeds.
  - **`reftest` workflow built** (owner 2026-12-07: "ok, build the run workflow meanwhile"; OPS-012 section 11): waves as
    committed JSON requests (`tools/reftest/requests/`, validated by `tools/reftest/dispatch.py`), owner-only
    `workflow_dispatch`, remote output scrubbed, tree built from the dispatched commit with a receipt. Remote paths checked
    on the cluster with `sbatch` stubbed (nothing queued). Usable once the file is on `main` (the merge below); first
    request `wf_first_posctl`.
  - **Dependabot alerts reviewed** (owner 2026-12-07; SEC-001 "Dependency alerts"): all 60 are Pillow in
    `docker/trainer/requirements.txt`. Pillow 13.0.0 (all fixed) needs Python >= 3.11 and every host venv is 3.10, so pins
    are 12.3.0 below 3.11 and 13.0.0 from 3.11 (resize outputs bit-identical); 42 alerts stay open until the hosts move
    to Python 3.11+ (owner's call). SkyBot never opens an outside image file with Pillow.
  - **Python 3.15 move, in progress** (owner 2026-12-07: "Can you possibly update the python to the latest if nothing
    breaks?"; ASS-013 section 9): `venv_py315` built on `main` BESIDE `venv_mc` (untouched; MineRL stays there). All 138
    suites have identical outcomes under 3.10 and 3.15; GPU works (torch 2.15, CUDA 13.2). Learning check job 595 (posctl
    32k under 3.15). **595 FAILED** (2026-12-08; OPS-012 section 12): last tenth -54.6 against +76.7 under 3.10 (same tree).
    It learns about 4x more slowly. One seed, so the cause is not established. **No switch:** everything stays on 3.10 /
    `venv_mc`. **Matched check queued** (owner 2026-12-08: "ok, run the matched python seeds after it"; OPS-012 section 12):
    posctl seeds 2-4 under 3.10 (611, 599, 601) and 3.15 (612, 600, 602) after 610. 3.15 is fine if it passes 3 of 4
    (seed 1 included), and the check is informative only if 3.10 also passes 3 of 4.
    **Read 2026-12-10: 3.10 passes 4 of 4, 3.15 passes 3 of 4** (seeds 2-4 +78.0 to +79.0, as fast as 3.10; seed 1 stays
    the only slow run in 8). By the registered rule 3.15 does not break learning; switching the hosts is the owner's call.
    **PINNED TO 3.15** (owner 2026-12-10: "I want you to pin skybot and the lab to 3.15 python"; OPS-012 section 12):
    every lab job script (repo `tools/reftest`, `tools/devworld`; NFS `rw/`, `ladder/`, backups `*.py310_20261210`), the
    dispatcher, CI (torch 2.15.0 CPU, numpy 2.5.5, as `venv_py315`), the Mac venv, requirements (Pillow 13.0.0 only)
    and the trainer image. `venv_mc` (3.10) stays ONLY for MineRL and the old SB3 scripts; old trees are re-read with it.
  - **Housekeeping:** merge `Adjustments` into `main` (pull request, the owner merges); ask GitHub Support to purge the
    pre-rewrite commits (OPS-001's 2026-12-03 note); FL-3b stays blocked.
- **Device:** the current portability harness honours explicit `PORT_DEVICE` and defaults to CUDA when available,
  otherwise CPU. Historical immutable trees (including D-1's comparison tree) can report `cpu` while using CUDA;
  read their `Using device` log line. That GPU is why `main` is 6-7x
  faster than `skybot`/`node1`. Never mix CPU and GPU nodes inside one comparison. **3 at a time on `main`** (owner
  2026-11-30): out of date since 2026-12-24, see "`main` since 2026-12-24" above: then `--mem=4300` (Slurm left 12,952 MB); memory was the limit, not the GPU (about
  1 GB of VRAM each; +31 % throughput over 2). Every new wave's dry run records peak RSS (`/usr/bin/time -v`) first; a wave
  whose peak is over about 3.9 GB keeps 5,000 MB (`posctl.sbatch`: 4.14 GB, so 5,000). **Slurm DOES enforce `--mem`
  now** (2026-12-16, ASS-013 section 50: a job under a 900 MB request was killed at 1.45 GB; the 2026-11-30 note that it
  did not is out of date): request at least the measured peak. **Memory-on SkyBot runs peak at 5.5 GB and request 6,000,
  so `main` runs TWO at a time**; the WM2 bench requests 3,500 MB (three at a time when no SkyBot run is on `main`).
- **Gaming mode can pause `main`** (homelab-infra ADR-0012, 2026-12-01): the owner lends `main`'s GPU to games from
  Grafana's Gaming dashboard. It drains `main`, SUSPENDS its running Slurm jobs (requeues `gpubench`, and the newest job
  while memory is short) and resumes them when play ends; it refuses while a campaign stage or `sw_*` job runs. A resumed
  run can have one episode cut short (`step hung/failed` in its run.log, the 120 s step timeout firing on waking): read
  such a seed's timing and repeatability with that in mind. Every job it touched: `sudo homelab-gaming status` and
  `/var/log/homelab-gaming.log` on `main` (OPS-012 section 10). **AI mode** (homelab-infra ADR-0014) does the same and
  with `--now` REQUEUES running jobs. Since 2026-12-15 (GOV-036 harness fix): trees from `memdef_20261215b_code` on keep
  a step that completes within `parallel_envs.step_timeout_grace_s` (60 s) after waking, and every lab/repo job script
  moves a requeued job's own partial folder aside (`<out>_requeued_<time>_r<n>`). Older trees still cut the episode.
- **Firm November findings** (claims, gym): MEM-1 (new-data share) on CliffWalking; MEM-1b (cross-episode windows) on
  FrozenLake; a toured brain learns new games worse because of the old replay, not the weights (GOV-025, ASS-030).
- **Deferred:** IMP-50 to IMP-53 (GOV-033) until the reward work is read; the 3-day continuous run (owner: leave it out of
  plans and reports); the GOV-030 phases continue only on the working learner (R-4).
- **Campaign on `main`:** held after FL-3a (`stop-after`). Active driver: `driver_slurm_20261123/tools/campaign.py`
  (revision 41). CPU waves run on Slurm; GPU and real-time Doom stay in `main`'s campaign. Status: skill `campaign-status`.
  On 2026-12-03 the board's Start button (pressed by mistake; it starts the campaign, not Slurm) ran FL-3a's report,
  FL-3b's suites and FL-3b's dry run, which failed its own check (no event records written) and blocked 14 FL-3b stages;
  the driver then stopped with nothing runnable (ASS-013 section 43). Leave them blocked: FL-3b predates the working
  learner. The board shows campaign stages only; reference-test waves submitted straight to Slurm do not appear on it.
- **Version control:** branch `Adjustments`. The repository `RyanMoore-phys/SkyBot` is PUBLIC again since 2026-12-28 (owner; private for part of that day). Read back through the API: branch rules active, secret scanning and push protection on, fork workflows need the owner's approval (OPS-001). Scan before every push all the same.
  Its history was rewritten on 2026-12-03 (owner-approved one-off force-push of all four branches: noreply emails, no LAN or
  tailnet addresses, no home paths), so every commit ID before 2026-12-03 changed: the catch-up commit `6ac672e` is now
  `a069ae0`; OPS-001's dated note maps the other IDs the docs cite. Fork pull-request workflows need the owner's approval;
  only GitHub-owned actions are allowed (use the CLI, not a third-party action). CI is green from `d9128fa`.

## 2. Standing rules (owner)

**Principles**
- **Learned, not declared — always.** Meaning, skill, goals and checkpoints are earned from experience, never scripted.
  Enforced by `tests/policy/_no_scripted_skills_smoke.py`. Only universal, learned signals: no surprise-times-agency
  drive, no hard-wired cue ("red flash = pain"). A learning-progress drive on WM2's own prediction errors IS approved
  (owner 2026-12-16, ADR-017 item 7: "learnable surprise").
- **No outside-model weights in a SkyBot brain** (owner 2026-12-10; [ADR-016](docs/decisions/adr-016-no-llm-written-weights-in-skybot.md)):
  never start from, distil from or edit towards weights an LLM (or any outside model) wrote. It is declared knowledge,
  it would void the developmental measurements, and early gains can cost lifelong plasticity. Instinct comes from
  structure, the body and SkyBot's own earlier experience. Only a far-future, throwaway benchmark brain may test it.
- **One universal brain, one learning process for every game.** No legacy brain (ADR-004). Every reward term, world-model
  loss and drive runs identically in every game; no `if game == ...`. A term that needs engine state is re-derived from
  pixels, sound, own-body senses and buttons, never switched off per game. Telemetry too.
- **No engine reads for rewards or inputs.** Rewards only as a player could get them. Streams may observe a peer's frames,
  sound and actions, never its engine state (ADR-006). Adding a game = a game interface + a checkpoint detector (WP-16).
- **End goal: an agent that learns forever, at the best quality, in any environment.** Judge a change by learning speed on
  a new environment, retention, plasticity with age and the absence of a ceiling. Checkpoints measure; they are never
  rewards (ASS-007).
- **Behaviour first.** Policy-side gaps before more replay experiments.

**Evidence**
- **Claim rule:** five seeds of one hour (one hour = one complete seed run), at least 4 of 5 favourable beyond a calibrated
  floor, positive mean; floor t-adjusted with a pooled A/A SD (ASS-007 Amendments 9, 10; `tools/power_plan.py
  kofn_verdict(..., floor_rule="t")`). Record nulls and negatives honestly. An A/A twin must differ from its control in
  the noise the floor measures (seed + 1000).
- **Bottom-up (ADR-010):** a layer is added only after the layer below passes a reference. **No real Doom until the base
  works again.** Build no new package until the ladder reaches the layer it needs (R-4).
- **Testing economy:** a dry run whose check asks for each switch's EFFECT counter; then a 3-seed screen; seeds 4 and 5
  only for an arm that leans favourably; stop for futility; one question per wave; no arm before its prerequisite passed;
  budget sized to where learning shows; GPU learning runs on `main`, everything CPU-only on the CPU nodes (section 3).
- **Test tiers (owner 2026-12-15: "focus mainly on if it works or not types of tests and save the longer tests for
  actually important tests"):** pick the cheapest tier that answers the question.
  1. **Works / is the same (minutes):** local suites, the COMPOSED config (`tests/infra/_composed_defaults_smoke.py`),
     and short exact-equivalence runs: GPU runs on `main` repeat exactly per seed, so a few segments compared number for
     number against a known run show whether a change altered behaviour (this would have caught ASS-013 section 49 in
     about 5 minutes instead of 75). Quick checks can go to the CPU nodes.
  2. **Screen (hours, 3 seeds):** only for a real learning question.
  3. **Claim (5 seeds + A/A twins):** only before changing a default.
  Before shortening a budget, check on existing runs that the shorter reading agrees with the full one (GOV-036 7.1: a
  half-length `basic` control misreads memory-on runs, so it was NOT shortened).
- **No Python-version comparisons** (owner 2026-12-15: "no need to run tests for 3.15 vs 3.10 completely
  unnecessary"): 3.15 is the environment; do not queue 3.10-vs-3.15 tests.
- **Positive control first (R-1):** before reading any wave whose POLICY learns from a new code tree, run `rw/posctl.sbatch`
  on that tree at 32,768 decisions (its default since 2026-12-28; a healthy learner FAILS at 8,192, RES-019 8.1). Not needed when a
  short run repeats a passed run episode for episode, nor for tests where the planner acts or only WM2 studies.
- **Before queueing, ask what each job can still tell us** (owner 2026-12-28): not what is known, not a control that cannot act, not a
  test likely to be void. Try every gate and control on records that exist, and let no question wait for another it does not need.
- **No run longer than it needs (owner, 2026-11-30):** before queuing, check where learning shows in existing runs and size
  the budget to that (a dry run of a few segments shows a tree RUNS; only a budget past the learning point shows it LEARNS).
- **Evidence comes from `main` or the cluster.** Quick suites run on `main` as pre-flight (`scripts/preflight_main.sh`,
  detached, watched until DONE, recorded in ASS-013 section 9); a pre-flight is never evidence.
- **Development evidence is not program evidence** (ASS-007 14.1).

**Change discipline**
- One difference per change; every new behaviour behind a default-off switch; no default changes without the owner.
- Before staging anything: skill `change-preflight`; to queue on `main`: skill `stage-campaign-revision`. Never edit an
  activated snapshot or driver; a new driver starts from the ACTIVE one. Never stop a running campaign stage.
- **No per-task time limits.** `est_hours` is a plan only.
- **When a change needs more compute:** shrink the model, then streams, then stepping rate (ADR-005).
- **Git (owner, 2026-11-30):** commit and push to the working branch (deploy key, host `github-skybot`); never force-push,
  never push to the default branch (pull requests only, merged by the owner). Scan every push for addresses, logins, keys,
  tokens: the repo is public. Never wipe `skill_bank_mc_curiosity/` on a host.
- **Privacy:** no IPs, logins or tokens in tracked files; real values are only in the untracked `CLAUDE.local.md`, the
  runner `.env`, `observer/*.env`. Host access: [OPS-008](docs/operations/ops-008-host-access.md).

**Documents**
- Follow `docs/README.md` (IDs, naming, register, `tools/check_docs.py`). Cross-references are reciprocal: after changing
  links run `python3 tools/doc_backlinks.py`; never edit a generated "Referenced by" block; append above the
  `backlinks:start` marker. Results are appended, never edited into a protocol. Keep section 1 of this file current so the
  next agent starts from the repo.

## 3. Running things

- **Repo venv only** (`./venv/bin/python`, Python 3.15; lab: `/workspace/devai/venv_py315`); prefix `PYTHONPATH=.`. Tests are standalone `__main__` scripts that
  print numbered contracts and end with `[name] ALL PASS`; `tests/run_all.py unit|contract|legacy|all` shells out to them.
  Suites live in `tests/<group>/`, offline tools in `scripts/<group>/`. A `contract` failure is a design claim that stopped
  holding: a finding, not a chore.
- **Known Mac-only red:** `_incident_bundle_smoke` contract I (no `flock`). If a stub agent is left running:
  `pgrep -fa "incident_smoke|supervise_skybot"`.
- **Slurm** ([OPS-012](docs/operations/ops-012-slurm-cluster.md)): submit on `skybot` through `main`
  (`ssh -o BatchMode=yes`, `timeout` on the inner hop, `nohup` for anything that must outlive the connection). Shared NFS
  `/srv/openmc/skybot/`. **Run everything you can on `main`** (owner 2026-12-18: "Run everything you can on main"; it
  supersedes the CPU-node preference below for anything `main` can take; a wave's seeds stay on one machine). Physics
  worlds render 20 x faster there (GPU EGL; the CPU nodes render in software). Previously: **use the CPU nodes** (owner 2026-12-15; OPS-012 section 13): `skybot` and `node1` have Python
  3.15 and the shared CPU venv `/srv/openmc/skybot/venv_py315`; put CPU-only reference runs (`ppo_ref.py`, 3-4x slower
  than `main`), suites, dry runs, readers and quick checks there (`--nodelist`/`--exclude=node2` override a script's
  `--exclude`); keep SkyBot learning runs (GPU, 6-9x slower elsewhere) on `main`; never mix CPU and GPU machines inside one
  comparison, and keep each seed's paired runs on one machine. `node2` stays off torch jobs (no AVX2). Check a job's
  state (`squeue -j`) before `scancel`: a running array task is lost (GOV-036 5.1). Scheduling is FIFO: `nice`
  and `scontrol top` do nothing; `scontrol hold`/`release` to reorder. `main`'s NFS client can lag a minute: read anything a
  decision rests on through `skybot`.
- **Reference-test harness:** `/srv/openmc/skybot/reftest_20261123/` (waves `rw/*.sbatch`, one JSON overlay per arm in
  `rw/*arms.txt`); envs `tools/reftest/vizdoom_scenario_env.py` (the same env for SB3 and SkyBot) and
  `ref_gym_adapter.py`; driver `tools/brain_portability.py tour` with `PORT_LOG_LEVEL=INFO`; each leg's result carries
  `effect_counters`. Code trees `/srv/openmc/skybot/code/<name>_code` with a `SNAPSHOT_NOTE`. The controller needs slot 0
  plus one entry per NATIVE action, no-op included.
- **Campaign on `main`:** `bash /workspace/experiments/campaign_20261022/campaign_ctl.sh status|stop|start|stop-after`;
  retire, never edit the state file (`campaign_ctl.sh retire|restore`). Board: Grafana "SkyBot Tests".
- **Stopping a live trainer:** `touch runlogs/STOP` (graceful; read between segments). Never `kill` it (the supervisor
  relaunches). `pkill -f "tailscale nc ..."` also kills the socat bridge.
- **Do not trust Apple-GPU (MPS) world-model runs** (diverged to NaN); CPU or CUDA only.

## 4. Lessons not yet turned into checks

Each of these has bitten more than once. Check for them by name in review. (Lessons that ARE checks now:
`tools/stage_lint.py` rules, `tools/measure_guard.py`, the falsifier contracts.)

- **Guard becomes latch** (at least 10 times: competence gate, macro removal, magnet budget, dream trust gate). Every guard
  needs an escape the agent can reach; state what re-opens it. "A human notices" is a latch.
- **Duplicated stepping bodies.** `_collect_segment` (the live one) and `_run_episode_parallel` duplicate reward logic: use
  `replace_all`, grep the count is 2. `_run_episode` (single env, `num_envs <= 1`) has none of the later wiring: keep
  `num_envs: 2`. A gate around shared code (`if minecraft_counters:`) hides it in every other game. `self._lifelong` must
  only ever be the bool.
- **Telescoping potentials are for progress.** A state cost uses the plain difference (gamma = 1) or sitting still becomes a
  wage (`_gui_farm_smoke`).
- **Reward channels:** before adding a term, answer which channel, is it gated, does it survive occlusion, what does it pay
  while the agent does nothing.
- **No one-way doors** in the action space (`test_no_one_way_doors`).
- **Skills are copies, not memories:** never key effects on a skill's name.
- **A switch turned off takes along what hung on it.** Before switching a part off, look for what else is handed over through it, and play the real game: saved skills carried the list of real actions (ASS-047 8.2). A test that asks only "is it off" sees nothing.
- **Measure before theorizing; falsify your own fix;** encode a real failure as a test with a docstring naming the incident
  and numbers. A counter you have not validated proves nothing (`places`, KILLCOUNT, reported EV, effective rank, clamped
  KL `0.110`: watch z-info).
- **A dry-run check must be tested against what the producer returns**, at the wave's exact shape, and must reach the line
  that writes the report on data long enough to produce readings.
- **Read a stage's record, not only its status;** a counter that resets on read must not be read at the end of a run;
  a CPU tour is deterministic (confirm on fresh seeds).
- **Staging:** `COPYFILE_DISABLE=1` for every `tar`; check every ship on arrival (grep the new symbol); zsh does not split an
  unquoted `$VAR`; do not copy `--nodelist` lines between job scripts; a parent snapshot is the newest one holding every fix
  the test reads; build a shared file as parent + this change's hunk and diff both ways; ship a suite's imports with it.
- **Do not trust `STATE.md`** or any status note over the running system.
- **A default is what `compose` returns** (`configs/universal.yaml` is merged OVER `minecraft_skybot.yaml`): change it
  where it wins and check the composed config (`tests/infra/_composed_defaults_smoke.py`; the memory default was silently
  overridden on 2026-12-15, ASS-013 section 49).
- **Host facts worth knowing:** the campaign's checkpoints and replay data (before 2026-12-14) are on `main`'s 5.5 TB
  drive, `/mnt/temp_drive/archive/workspace-experiments/`, same paths; records stay in `stages/` (ASS-013 section 48);
  `main` has 40 GB RAM / 8 GB VRAM; `/tmp` on `main` is a small tmpfs; the host has had
  abrupt restarts (make waves restart-safe); `workflow_run` executes the DEFAULT branch's workflow file; Actions logs are
  public and `.env` values are not masked (never `echo` a host value).

## 5. Where to look

| Question | Document |
|---|---|
| The November review: progress, defects, causes | [ASS-039](docs/assurance/ass-039-progress-and-error-review-2026-11.md) |
| The world-model rebuild (WM2): decision, plan, timeline | [ADR-017](docs/decisions/adr-017-world-model-rebuild.md), [GOV-037](docs/governance/gov-037-world-model-rebuild-plan.md), [ASS-046](docs/assurance/ass-046-wm2-reference-bench.md) |
| Looking back: causes further away than one lesson (LB-1 to LB-7) | [GOV-039](docs/governance/gov-039-looking-back-plan.md) |
| The largest goal, consciousness: the 14 indicator properties, SkyBot's standing, what must change | [GOV-041](docs/governance/gov-041-consciousness-indicator-baselines.md) |
| The permanent brain: rules of care, safeguards, gate before birth, freedom steps | [ADR-018](docs/decisions/adr-018-care-of-the-permanent-brain.md), [GOV-040](docs/governance/gov-040-ready-for-birth-plan.md) |
| Working memory (the policy LSTM): plan, risks, forgetting | [GOV-036](docs/governance/gov-036-working-memory-plan.md) |
| Why no LLM-written or outside-model weights in the brain | [ADR-016](docs/decisions/adr-016-no-llm-written-weights-in-skybot.md) |
| Why the policy could not learn; the hybrid fix | [ASS-037](docs/assurance/ass-037-default-path-audit-and-reference-test.md) |
| Reward repair, death label, the current screen | [ASS-038](docs/assurance/ass-038-reward-repair-quick-ab-protocol.md) |
| Policy-learning improvements (IMP-nn) | [RES-015](docs/research/res-015-ppo-investigation-and-policy-improvement-register.md) |
| Memory and replay (MEM-1, MEM-1b) | [GOV-025](docs/governance/gov-025-human-like-long-term-memory-plan.md), [ASS-030](docs/assurance/ass-030-lifelong-memory-protocol.md) |
| Affective program | [GOV-030](docs/governance/gov-030-affective-learning-implementation-plan.md), [ASS-034](docs/assurance/ass-034-affective-learning-evaluation-protocol.md) |
| The campaign register, pre-flight log, revision history | [ASS-013](docs/assurance/ass-013-unattended-test-campaign.md) |
| The claim rule and checkpoints | [ASS-007](docs/assurance/ass-007-adaptability-evaluation-protocol.md) |
| Slurm cluster | [OPS-012](docs/operations/ops-012-slurm-cluster.md) |
| Host access, operations | [OPS-008](docs/operations/ops-008-host-access.md), [OPS-005](docs/operations/ops-005-operations.md) |
| Games, launchers, installs | [ARC-004](docs/architecture/arc-004-universal-games.md) |
| Everything before 2026-11-30 in this file | [`legacy/CLAUDE-2026-11-30.md`](legacy/CLAUDE-2026-11-30.md) |

## 6. The honest scoreboard

SkyBot has never finished a Doom level and never learned to chop a tree. Most historical "progress" was the agent finding
a way to get paid for doing nothing, or a learner that could not learn. Judge a change by what it does to behaviour on a
working learner, never by the reward number.
