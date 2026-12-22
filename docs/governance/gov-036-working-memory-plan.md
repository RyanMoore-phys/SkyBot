# Working memory: a policy LSTM trained by reward, from reference to default

> **Document control:** [GOV-036](../README.md#governance) · Governance / plan · **State:** Planned 2026-12-10; L0 PASSED (LEARNS 3 of 3, ASS-043 9.1); L1 next · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-12-10. **Authority:** the owner, 2026-12-10: "For the memory issue could we perhaps look towards LTSM models
for inspiration for proven methods to fix this issue", then "yes, go ahead with the LSTM reference after 3.15", then "Make
sure to schedule and plan tests for the learning including LSTM which I plan to keep as a default on if it proves well."
**Stage served:** S0 ([GOV-035](gov-035-developmental-curriculum.md)): a policy that learns and holds a choice, here a choice that needs what was seen earlier.

## 1. The problem and the proposed fix

SkyBot stores the maze's cue in its world model's memory (the GRU state h reads the cue at 1.00 at the junction, [ASS-043](../assurance/ass-043-forced-walk-memory-screen.md)
7.2) but its policy does not use it: 0 of 3 seeds with the policy's own CNN beside the latent (7.2), 0 of 3 with the
latent alone (8.1). The policy reads h DETACHED ("PPO cannot reshape it", `developmental_loop.py`): h is trained only to
predict frames, and its code for the cue is whatever prediction needed, moving as the world model learns.

Every agent that solves memory tasks of this kind (IMPALA, R2D2, recurrent PPO) trains its recurrent memory **by the
reward, through time**: a choice's result flows back into what the memory kept. The fix proposed here gives SkyBot's
policy a small LSTM of its own, trained that way, beside the world model and leaving it unchanged.

## 2. Fit with SkyBot (assessment, 2026-12-10)

**For:**
- **A known-good method.** Recurrent PPO is the standard, well-measured answer to partial observability; the reference ([GOV-034](gov-034-reference-anchored-foundation-ladder.md))
  ladder can show it on the same task first (L0).
- **Human-like division of labour.** A predictive memory of the world (the world model, cortex-like) beside a working
  memory shaped by reward (the policy LSTM, prefrontal-like, trained by a dopamine-like signal). Both are learned.
- **The standing rules hold.** Learned, not declared: the LSTM learns what to keep; nothing names the cue. Universal:
  the same switch and the same training in every game, no per-game code. One brain: an addition to it, never reset.

**Risks, each with its check:**
- **Speed.** Sequence training re-runs every rollout through time: slower updates. Checked: L1 records seconds per update
  and L3 the throughput against the default.
- **Two stepping bodies and segments.** The state must be carried across segments and both stepping bodies
  (`_collect_segment`, `_run_episode_parallel`; CLAUDE.md section 4), zeroed at each episode start, and stored per row so
  each update can re-run its rollout. Checked: L1 contracts.
- **Dreams.** The dream actor is distilled into the real policy (`dream_training` augment mode, on by default). A recurrent
  policy needs that distillation to run over sequences or to skip the LSTM. Decided in L1, with a contract either way;
  the L2-L4 arms run with dreams as configured by default.
- **Forgetting across games.** The LSTM is weights like the rest of the policy; L3's tour measures it.
- **Lifelong runs have no episodes.** The state then carries indefinitely, as a person's does; the gradient window is the
  rollout. Nothing to change; noted.

**GRU or LSTM?** The reference uses an LSTM (the published recipe). A GRU is equivalent in practice; the switch takes
`lstm` first and may take `gru` later, one question at a time.

## 3. The switch

`policy.memory: none | lstm` (default `none`: byte-identical). Under `lstm`, an LSTM(128) reads the policy's full input
row (`_augment`: features, body sense, knowledge) once per DECISION, and its output is appended to that row for the
actor and the critic (a side path: the heads still see everything they saw before). Effect counter: `memory` and the
chunk count in the update record (`last_update_stats`, `learning.jsonl`).

### 3.1 Design, from the code map (2026-12-10)

SkyBot acts one stream at a time through several callers (the option executor's scouts and meta decisions, the
options-off loops, the single-env body, the standby actor, evaluation); a decision row can span several steps (an
option's `tau`); rows can be dropped (real-time credit) or never stored (standby, scouts inside an option); PPO
minibatches are random single rows; dream distillation and consolidation feed flat rows. The design follows from that:

- **State per stream, stepped per decision.** The policy keeps one (h, c) per stream, steps it only inside
  `select_action` for that stream, and zeroes it wherever the stream's world-model state is reset (episode start, death
  without `carry_death`, a scout's reset, a new leg).
- **Each row stores the state it was acted from** (`mem_in`) and a continuity flag: true only when the previous LSTM step
  of that stream was the previous stored row of that stream.
- **Training re-runs chunks.** Rows are grouped per stream in time order into chunks of at most 32 rows, split wherever
  continuity breaks; each chunk starts from its first row's stored state and is back-propagated through; minibatches are
  whole chunks (about 256 rows). Every place that recomputes log-probs over the rollout (the rollout KL check, the
  diagnostics) uses the same chunk path.
- **Frozen skill copies and flat-row paths act with a zero memory input** (a skill is a habit, not a working memory;
  dream distillation and consolidation have no stored state). `policy.memory_distill: zero | skip` chooses whether dream
  distillation still trains the actor on such rows; `zero` by default (measured in L3, see R-7).

### 3.2 Risks, fixes and the short test for each (L1 contracts, all before any wave)

| Risk | Fix | Test (falsifier in brackets) |
|---|---|---|
| R-1 the re-run does not reproduce what was acted (the classic recurrent-PPO bug) | chunks start from the stored state; same inputs | with lr 0, KL between acting and the first training pass < 1e-6 over 3 updates across segments [dropping the stored state > 1e-6] |
| R-2 a stream's state leaks into another stream | state keyed by stream in every `select_action` caller | two streams fed different cues: each stream's state depends only on its own rows [a shared state fails] |
| R-3 state not zeroed at an episode start, or zeroed mid-episode | reset hooked where the world-model state resets | state is zero at every stored episode-start row and non-zero at the second row [no reset hook fails] |
| R-4 segments break the sequence | state lives on the policy across segments; rows carry across segments until an update | a 2-segment run: the second segment's first row's `mem_in` equals the last LSTM output of the first [a per-segment reset fails] |
| R-5 the two stepping bodies differ (CLAUDE.md section 4) | the same hooks in `_collect_segment`, `_run_episode_parallel`, `_run_episode` | each body run with `lstm`: rows stored with `mem_in`, continuity true inside an episode, resets at starts |
| R-6 dropped or unstored steps (real-time credit, standby, scouts in an option) | the continuity flag splits the chunk there | a dropped row starts a new chunk from its own stored state; R-1 still holds |
| R-7 dream distillation trains a memory-free actor input | `memory_distill: zero` (default) or `skip`; contract both | `skip`: the actor's memory columns get no gradient from distillation; `zero`: distillation loss unchanged from `none` |
| R-8 checkpoints: an old brain must still load; a new brain must save its LSTM | LSTM keys optional on load (absent = fresh LSTM), saved when present | save/load round trip identical; a `none` checkpoint loads into `lstm` with a fresh LSTM and its old weights intact [strict loading fails] |
| R-9 speed | chunked re-run, one LSTM call per chunk | seconds per update recorded; L3 compares throughput with `none` |
| R-10 `none` changes | everything behind the switch | `none` byte-identical: the same update stats and actions on a fixed seed before and after the change |
| R-11 forgetting between games | section 7 | L3 measures retention; section 7 lists the options |
| R-12 offline growth (`tools/grow_brain.py`) would pass an LSTM policy unchecked (`verify_policy` compares actor and critic only) | an LSTM policy is left as is, with the reason, until `verify_policy` also compares the LSTM | an LSTM checkpoint is refused for that reason [a `none` checkpoint is not] |
| R-13 other callers of `select_action` (the planner's fallback, the dream visualizer) step stream 0's memory | each keeps its own memory key (`planner`, `viz`; evaluation `eval`) | the fallback leaves stream 0 untouched [routed to stream 0, it moves] |
| R-14 `hybrid` re-reads STORED frames, so a stored-vs-acted difference would compound along a chunk | none needed: measured exact | live lifelong body, arch `hybrid`, lr 0: update KL 0.0 (contract R-1h) |

## 4. The test ladder (each step waits for the one before; one question per wave)

| Step | Question | Runs | Pass | Est. time on `main` |
|---|---|---|---|---|
| **L0** reference | Does the standard recurrent PPO learn the hidden forced maze? (ASS-043 section 9) | 3 hidden + visible control + no-memory control, 32,768 trials each | LEARNS: 2 of 3 above +0.5, controls valid | **done: LEARNS 3 of 3** (ASS-043 9.1) |
| **L1** build | Does SkyBot's `policy.memory: lstm` run as specified? | local contracts; positive control (posctl) on the new tree (R-1); a dry run with the effect counter | contracts: exact re-run (KL 0) with falsifier, reset at episode start, state across segments, both stepping bodies; dry run: `memory: lstm` in every PPO record | build 1-2 sessions; checks about 1 h |
| **L2** screen | Does SkyBot with an LSTM learn the hidden maze? | visible control 1 seed, then hidden seeds 1-3, `hybrid`, forced walk, **65,536 decisions per stream** (about 21,800 trials; resized 2026-12-10, below), feed off | visible above +0.5 first; a hidden seed is favourable above +0.5 in its last tenth (the reference's bar; every memory-less arm so far sits at chance, ASS-043 7.2, 8.1, 9.1); 2 of 3 to go on | about 11 h (2.6 h a run, 2 at a time) |
| **L3** no harm | Does the LSTM cost anything where memory is not needed? (plus the latent-reliance check, 6.2) | posctl (`basic`, 32,768) seeds 1-3, and the fix tour (maze, `basic`, maze; [RES-019](../research/res-019-ppo-code-audit-2026-12.md) section 8) seeds 1-3, `lstm` on | posctl passes 3 of 3; tours pass C1-C3 in at least 2 of 3 (the default's 5 of 5 is the reference); throughput recorded | about 7 h |
| **L4** claim | Is the gain real? ([ASS-007](../assurance/ass-007-adaptability-evaluation-protocol.md) claim rule) | hidden maze, 5 seeds `lstm` against 5 `none`, plus the A/A twins for the floor | 4 of 5 favourable beyond the t-adjusted A/A floor, positive mean | about 8 h |
| **L5** beyond the maze | Does it carry to another memory task and a longer delay? | MiniGrid Memory (GOV-034 R2b adapter), reference beside SkyBot; the maze with a longer corridor | reference first; SkyBot learns where the reference does | planned after L4 |

**L2 resized (2026-12-10, after L0):** the reference first learned the hidden maze at 4,096-6,144 trials and held it only
from about 9,700-21,000 trials (ASS-043 9.1); at 7.2/8.1's budget (5,460 trials) it had learned in 2 of 3 seeds. L2
therefore runs 4x longer (65,536 decisions per stream, about 21,800 trials), and its bar is absolute (+0.5) because a
matched-budget `hybrid` without memory does not exist at that length; L4 supplies the matched comparison.

Budgets follow the existing runs (CLAUDE.md "no run longer than it needs"): L3 matches the fix
confirmation. Times are plans, not limits.

### 4.1 L1 record (2026-12-10)

**Built** (commits `b826446`, `fefad46`, `2e5494f` on `Adjustments`): `policy.memory: none | lstm` and
`policy.memory_distill: zero | skip` (defaults `none`, `zero`; `configs/universal.yaml`). Suite
`tests/policy/_policy_memory_smoke.py`: R-1..R-10 plus R-1h, R-2b, R-12, each with a falsifier, ALL PASS on the Mac
(Python 3.15, CPU). Measured: exact re-run KL about 1e-8 (policy level) and 0.0 (live body, `rssm` and `hybrid`); the
falsifier that drops the stored state 7.7e-3; no leak between streams (0.0 against 0.342 shared); resets at every episode
start; the state carried across segments exactly (0.0 against 0.983 with a per-segment reset); all three stepping bodies
store the state on every row (continuity 0.92-0.98). Existing suites unchanged before and after (14 policy suites, unit
tier). Speed, policy level, 1,024 rows: `lstm` 1.6-6.8x `none` per update (noisy on the Mac; L3 measures it on `main`).
Known gaps, written down: the episodic body's scout reset and the standby hand-back are not exercised live (the waves
are synchronous and store stream 0 only in that body); offline growth refuses an LSTM policy until `verify_policy` checks
the LSTM (R-12).

**Lab checks, registered before they run** (tree `mem_20261210_code` = commit `2e5494f`):
1. **Pre-flight on `main`:** `_policy_memory_smoke.py` and the unit tier under `venv_py315` (not evidence).
2. **Positive control** (R-1 rule), `rw/posctl.sbatch` on the new tree, memory unset (the default `none`), 32,768
   decisions, seed 1. Bar: `pass` (last tenth above -50), as the fixed learner passes (+76.7 to +79.0).
3. **Dry run**, `rw/cue_wave_arch.sbatch` `MEM=lstm`, forced walk, `FEED` unset, `MODE=keep`, `SEGS=4`, visible and hidden
   seed 1 (`PFX=l1dry`). Bar: both runs complete; every PPO record in `probe.jsonl` has `memory` `lstm` and
   `mem_chunks` >= 1 and a finite policy loss; peak memory recorded (it sizes L2's slots).
If 2 and 3 pass, L2 is queued as registered in section 4 (visible control first, then hidden seeds 1-3 at 65,536
decisions per stream, `hybrid`, forced walk, feed off).

**L1 lab checks, read (2026-12-10):**
1. **Pre-flight on `main`:** unit tier pass; the L1 suite failed once on a CUDA-only fault in the TEST (ASS-013 section 9),
   then ALL PASS on the GPU (live re-run KL 2.1e-9 `hybrid`, 3.7e-9 `rssm`).
2. **Positive control, job 648: FAILS its bar** (last tenth -54.63, bar -50; first tenth -143.18; 1,876 episodes; peak
   4.83 GB). It is **identical, episode by episode in each stream (973 and 903 episodes), to job 595**, the 3.15 seed-1
   run on the parent tree `fx_20261207b_code`, which failed the same way. So: (a) with `memory` unset the new tree plays
   EXACTLY as the parent over 32,768 decisions (R-10 at system level); (b) the 3.15 seed-1 failure is deterministic, a
   property of that seed under 3.15 (seeds 2-4 passed, OPS-012 section 12), not chance and not this tree. This harness
   therefore repeats per seed under 3.15 (unlike ASS-040's GPU note under 3.10).
3. **Dry run, job 649: PASS.** Both runs complete; all 4 PPO records of each name `memory` `lstm` and arch `hybrid`, with
   86 chunks per update and a finite policy loss; no traceback; peaks 3.90 GB at 1,024 decisions per stream.

**Follow-up, registered before it runs:** because the registered control failed, its seed-2 twin decides. Positive
control seed 2 on `mem_20261210_code`, memory unset, 32,768 decisions. **Prediction:** it reproduces the parent tree's
3.15 seed 2 (job 612, +78.04) episode by episode per stream. Pass = `pass` true; identity is recorded either way. The L2
visible control (`MEM=lstm`, seed 1, 65,536 decisions per stream) is queued `afterok` on it, so it runs only if it passes
(jobs 651 control, 652 visible; `runs/l2_dispatch/jobs.txt`).

**Seed-2 control, read: PASS and identical as predicted** (job 651): +78.04, 6,412 episodes, identical episode by
episode in each stream (3,188 and 3,224) to the parent tree's job 612. **L1 passes.**

**L2 chain** (`runs/l2_dispatch/jobs.txt`; reader `tools/reftest/l2_check.py`, contracts `tests/audits/_l2_check_smoke.py`
A-C with falsifiers; its exact job command was run on `main` from `/` on the dry run's folders first: correct output, exit 1
below the bar as expected): visible control 652 (`l2_vis_lat_lstm_s1`) -> reading 653 (exit 1 below +0.5 stops the
chain) -> hidden seeds 1-3 654 (`afterok`; 6,800 MB each, one at a time until the visible run's peak is known) -> reading
655 (`runs/l2_dispatch/screen.json`). Registered reading as in section 4: favourable above +0.5; 2 of 3 to pass.

**L2 visible control, read (2026-12-10):** PASSES. Job 652 (`l2_vis_lat_lstm_s1`, 65,536 decisions, 8,519 s on `main`)
ends its last tenth at **+0.878** (first tenth +0.858, 256 PPO records, every one `memory` `lstm`); the reading 653 wrote
`runs/l2_dispatch/visible.json` and exited 0, so the hidden seeds 654 started (`afterok`). The memory-on learner learns
and holds the visible cue as the memory-off learner did (+0.99, ASS-043 7.2); it is lower, so the memory costs a little
on the visible task (one seed: not read further). The job script does not record peak memory (`/usr/bin/time` is not in
the cue wave), so the hidden seeds stay one at a time at 6,800 MB (about 7.5 h for the three).

**L2 screen, read (2026-12-11): PASSES 3 of 3** (job 654, reading 655, `runs/l2_dispatch/screen.json`). On the hidden
forced-walk maze (arm `hid_lat_lstm`, variant `forced`: the same maze on which every memory-less arm played at chance,
ASS-043 7.2 and 8.1), seeds 1-3 end their last tenth at **+0.983, +0.985, +0.988** (first tenths +0.41, +0.33, +0.56; 256
PPO records each, all `memory` `lstm`; 8,388-8,569 s each). Bar: above +0.5 in 2 of 3. For the first time SkyBot carries a
cue it no longer sees to the decision that needs it. A 3-seed screen, not a claim (L4 is the claim).

**L3 registered (2026-12-11, before any result; owner 2026-12-10: "Follow through with the L0-L4 plan").** Tree
`mem_20261210_code`, 32,768 decisions (`SEGS=128`), Python 3.15, jobs in `runs/l3_dispatch/jobs.txt`:
- posctl `MEM=lstm` seeds 1-3: jobs 658-660 (`runs/posctl_lstm_mem_20261210_code_s<n>`).
- the fix tour (maze, `basic`, maze; RES-019 section 8) with `MEM=lstm` seeds 1-3 (661, 663, 665; `runs/fxlstm_tour32k_s<n>`)
  and, matched, memory off seeds 1-3 (662, 664, 666; `runs/fxnone_tour32k_s<n>`) on the same tree, so retention (section
  7: the return leg's first tenth, `maze_b_first_tenth_kept`) is compared `none` against `lstm` under one Python and one
  tree. Script `tools/reftest/fx_tour.sbatch` gained a default-off `MEM` (unset: the overlay exactly as before; tested
  both ways and on a bad value), shipped as `rw/fx_tour_mem.sbatch` (the code tree is not edited).
- Reading: `fx_check.py` per tour (`--decisions 32768`, `--posctl` the same seed's posctl). **Amendment to section 4's
  posctl bar, written before results:** posctl seed 1 fails with memory OFF under 3.15 on this tree, deterministically
  (job 648, -54.63; identical to 595), so "posctl passes 3 of 3" cannot be met by the control itself. The posctl part is
  read seed for seed against memory off (seed 1: no harm if it is not below -54.63 by more than the twin spread; seeds 2
  and 3: pass above +50 as the control does). Tours: C1-C3 in at least 2 of 3 `lstm` seeds, as registered. Retention:
  `lstm` minus `none` on `maze_b_first_tenth_kept` per seed, descriptive (3 seeds; no claim). Throughput: seconds per
  run, `lstm` against `none`.
- Two at a time on `main` (5,000 MB posctl, 6,000 MB tours; peaks recorded by `/usr/bin/time` in the tours).

**L3, read (2026-12-12): posctl PASSES; the tour bar is NOT met; retention is not improved by the memory.**
- posctl `lstm`: **3 of 3** (last tenth +77.82, +78.29, +78.66; 1 h 12-13 m each, peak 5.5 GB). Seed 1 passes although its
  memory-off twin fails (-54.63, job 648): the amended bar is met on every seed.
- Fix tours (`fx_check.py`, 32,768 a leg; maze_a last tenth / `basic` after the maze / maze_b last tenth / maze_b first tenth):

| seed | `lstm` | `none` |
|---|---|---|
| 1 | 0.94 / **-121** / 0.99 / 0.67 | 0.93 / +74 / 0.55 / -0.06 |
| 2 | 0.97 / +76 / 0.98 / 0.06 | 0.97 / **-82** / 1.00 / 0.53 |
| 3 | 0.98 / **-83** / 0.99 / 0.47 | 0.99 / +75 / 0.97 / 0.07 |

  C1 and C3 hold in all six runs. C2 (`basic` learned after the maze) fails in `lstm` seeds 1 and 3 and in `none` seed 2:
  `lstm` passes C1-C3 in **1 of 3** (bar: 2 of 3, **not met**), `none` in 2 of 3. Three seeds cannot separate 1 of 3 from
  2 of 3. Memory off on this tree under 3.15 also fails C2 once, where the 3.10 confirmation passed 5 of 5 (RES-019 8.5).
- Retention (`lstm` minus `none`, maze_b first tenth): +0.74, -0.47, +0.40 (mean +0.22), but descriptively it follows
  `basic`, not the memory: the maze is kept in exactly the three runs that did NOT learn `basic` (0.67, 0.47, 0.53) and
  forgotten in the three that did (-0.06, 0.06, 0.07), in either arm. This is interference by new learning (stability
  against plasticity), not a memory effect. No retention claim either way.
- Throughput: tours 3 h 32-38 m `lstm` against 3 h 30-33 m `none` (about 1-2 % slower); peaks 5.0-5.6 GB both.
- Next (owner's call): seeds 4-5 of both tour arms (4 runs, about 7 h at two at a time) to see whether `basic`-after-maze
  fails more often with the memory or is a fragility of the 3.15 learner in both; L4 waits on it.

**L3 extension and L4, registered (2026-12-12, before any result; owner 2026-12-12: "Follow your recommended. If can you
queue at least 12+ hours of test that would be great").** Jobs in `runs/l3_dispatch/jobs.txt` (`l3x_*`) and
`runs/l4_dispatch/jobs.txt`; tree `mem_20261210_code`; Python 3.15; two at a time on `main` (`--mem=6000`: peaks 5.0-5.7 GB).
1. **L3 extension, first:** fix tours seeds 4 and 5, `lstm` and `none` (`runs/fx{lstm,none}_tour32k_s{4,5}`). Read with
   section 4's bar over 5 seeds: `lstm` passes C1-C3 in at least 3 of 5, AND `basic`-after-maze fails in `lstm` no more
   than 1 seed more often than in `none`. If `lstm` fails it, the memory harms learning a second game and goes to section
   7 (a slower LSTM learning rate first) before any default. Retention stays descriptive.
2. **L4, queued behind it so it runs while the owner is away; read ONLY if L3 passes** (otherwise it is recorded as
   descriptive and the claim waits). Hidden forced-walk maze, 65,536 decisions (`SEGS=256`), `cue_wave_arch.sbatch`
   `MODE=keep FORCED_WALK=1 PFX=l2`, arm `hid_lat` (latent on):
   - `lstm` seeds 4-5 (`MEM=lstm`, `FORCED_SEED_OFFSET=3`); seeds 1-3 are L2's runs (screen seeds reused, as the
     testing-economy rule's "seeds 4 and 5 for an arm that leans favourably").
   - `none` seeds 1-5 (no `MEM`): the matched memory-off control at this budget.
   - A/A: `hid_lat_aa` without `MEM`, seeds 1001-1005 (seed + 1000), twins of the control.
   - Reading: paired difference `lstm` minus `none` per seed on the last tenth; A/A SD from `none` minus its twin (df 4);
     `kofn_verdict(diffs, aa_sd, floor_rule="t", aa_df=4)`. Claim if 4 of 5 beyond the floor and a positive mean.

**L3 extension read (2026-12-14; jobs 667-670, `fx_check.py --decisions 32768`): L3 PASSES.** Last tenths, maze A /
`basic` after the maze / maze B (first tenth of maze B in brackets):

| seed | `lstm` | `none` |
|---|---|---|
| 4 | 0.99 / +71.2 / 0.99 (0.06): C1-C3 pass | 0.15 / +77.7 / 0.50 (0.01): C1, C3 fail (maze A never learned) |
| 5 | 0.98 / +73.7 / 0.97 (0.07): C1-C3 pass | 0.91 / +70.0 / 0.96 (0.15): C1 fails (dips to 0.45 in tenth 7) |

Over 5 seeds `lstm` passes C1-C3 in 3 of 5 (seeds 2, 4, 5; bar 3 of 5: met) and `none` in 2 of 5 (seeds 1, 3).
`basic` after the maze fails in `lstm` 2 of 5 (seeds 1, 3) and in `none` 1 of 5 (seed 2): one more, within the bar. So the
memory does not harm learning a second game by the registered rule, and L4 is read when its jobs end. Descriptive: the
`basic` failures (3 of 10 tours) look like a fragility of the tour itself in both arms, not of the memory.
L4's `lstm` seeds 4-5 (job 671) ended first: seed 4 last tenth +0.988 (first +0.23), seed 5 +0.005 (correct 0.503, chance).
So `lstm` learns the hidden maze in 4 of 5; the claim is read only against the `none` and A/A runs (672-675).

**L4 read (2026-12-15; jobs 671-675 all ended): CLAIM MADE.** Last tenth on the hidden forced-walk maze, 65,536 decisions:

| seed | `lstm` | `none` | `lstm` - `none` | A/A twin (seed+1000) | `none` - twin |
|---|---|---|---|---|---|
| 1 | +0.983 | +0.011 | +0.972 | +0.042 | -0.031 |
| 2 | +0.985 | -0.006 | +0.991 | -0.024 | +0.018 |
| 3 | +0.988 | -0.006 | +0.994 | +0.011 * | -0.017 |
| 4 | +0.988 | -0.007 | +0.995 | -0.037 | +0.030 |
| 5 | +0.005 | +0.013 * | -0.008 | -0.002 | +0.015 |

`kofn_verdict(diffs, aa_sd=0.0258, floor_rule="t", aa_df=4)`: floor 0.012, 4 of 5 beyond it (k = 4), mean +0.789:
**claim**. Every `none` run and every twin plays at chance (correct 0.48-0.52); `lstm` seed 5 never learned (0.503).
\* **Two runs fail `forced_check.read_run`'s audit** and are read from their trial outcomes (`cue_check.tenths` on
`forced_returns.jsonl`), not by the registered reader: `none` seed 5 (job 673_7) and twin 1003 (674_14). Both were
SUSPENDED by the host mid-run (674_14 by AI mode on 2026-12-14 for about 4 min; 673_7 twice by gaming mode on 2026-12-15,
both the owner's own use) and each carries one or two actions at a phase index 6 and one or two extra trials (21,846 and
21,845 trials against 21,844), the step timeout's cut episode on waking (CLAUDE.md, gaming mode). Every other run,
including suspended ones that came through clean (twin 1002, `none` seed 4), passes the audit. The verdict does not rest
on them: with only the audited runs (seeds 1-4, A/A SD from twins 1001/1002/1004, df 2) the claim also holds (floor
0.003, 4 of 4, mean +0.988); `none` seed 5 enters only seed 5's difference, which is not beyond the floor either way.
Three requeued runs (`none` seed 5, twins 1001, 1002; AI mode `--now`, 2026-12-14) were rerun from scratch; their partial
folders are kept as `runs/*_requeued_20261214`. Finding for the harness: a forced-walk run that is suspended can break its
own audit; such runs should be rerun or the step timeout made suspension-aware (not done).
Not yet run: an independent results audit. By section 5, L0-L4 have now all passed; turning `policy.memory: lstm` on by
default is the owner's call.

## 5. Turning it on by default

The owner's intent (2026-12-10): **default on if it proves well.** Proving well means all of: L0 LEARNS; L1 contracts and
dry run pass; L2 2 of 3; L3 no harm; L4 the claim. Then `policy.memory: lstm` goes into `configs/minecraft_skybot.yaml`
(and, if needed, `policy.arch: hybrid`, see section 6) in one change with the owner's go-ahead, and CLAUDE.md section 1
records it. A failure at any step stops the ladder there and is recorded; what follows is the owner's call.

**DONE (2026-12-15; owner: "turn memory on by default as well as anything else that the tests have openly supported").**
`configs/minecraft_skybot.yaml` `policy.memory: lstm` beside `policy.arch: hybrid` (already the default since 2026-12-10).
Nothing else qualifies: every other off switch in section 6 lacks a pass on the working learner (`feed_probs` did not help
the policy; MEM-1/MEM-1b were measured on the old learner; the smooth logit cap held 1 of 3). Local pre-flight on the
Mac (not evidence): `_config_keys_smoke`, `_policy_memory_smoke`, `_brain_portability_smoke`, `_universal_loop_smoke`,
`_collection_path_smoke` ALL PASS. No lab code tree carries this default yet: the next tree built from it is the first,
and its positive control (R-1) runs before any wave on it is read.

**Default check, registered before the run (2026-12-15; owner: "Okay follow you recommended 1-5 in order", step 1).**
Tree `memdef_20261215_code` = commit `7507474` (+ the untracked files of `mem_20261210_code`; `diff -rq` against it
shows only the config defaults, docs, tests and the reftest readers). `rw/posctl.sbatch` with `CODE=memdef_20261215_code`,
`SEGS=128` (32,768 decisions), seed 1, **`MEM` unset**: the memory comes from the config default alone.
- Effect counter: every PPO record in `probe.jsonl` names `memory` `lstm` with at least one chunk.
- Bar: `posctl.json` `pass`.
- Prediction: the run reproduces `posctl_lstm_mem_20261210_code_s1` (+77.82): the brain is the same (the overlay fixes
  `arch: hybrid`; the only non-comment config change is the memory default) and this control repeats exactly on `main`'s
  GPU (section 4.1, L1). A different number with the pass would mean the default path is not identical to the overlay
  path; recorded either way, and the cause found before any wave on this tree is read.

**Default check read (job 684, 2026-12-15): FAILED as registered.** Last tenth -54.63 (not +77.82); all 128 PPO records
`memory None`: the run had no memory. Cause (ASS-013 section 49): `configs/universal.yaml` is merged over
`minecraft_skybot.yaml` and still said `memory: none`, so the default never reached a composed config. Fixed in
`universal.yaml`; `tests/infra/_composed_defaults_smoke.py` now checks every owner default in the composed config.
**Re-registered, same bar and prediction:** the same run on tree `memdef_20261215e_code` (the fix); F-1 (section 7.1)
moves to that tree and is read only after it passes.

**Default check rerun (job 705, tree `memdef_20261215e_code`, 2026-12-15): PASSES as predicted.** Last tenth +77.82 and
first tenth -125.12, both identical to `posctl_lstm_mem_20261210_code_s1`; all 128 PPO records `memory lstm` (at least
20 chunks each). The default (`hybrid` + `lstm`) is in force for every composed run from this tree on; F-1 (jobs
706-715) was released by it.

**Amendment before any result (2026-12-15):** job 683 (on `memdef_20261215_code`) was cancelled after 3 minutes, nothing
read, so that ONE tree carries both step 1 and step 2 of the owner's list: tree `memdef_20261215b_code` adds the
step-timeout grace below. Same run, bar and prediction (+77.82 exactly): the grace acts only after a step timeout, and an
unsuspended run has none (its leg records `step_timeouts` to show it). `memdef_20261215_code` stays, unused.

**L4 independent audit (2026-12-15, results-auditor, read-only): CONFIRMED.** Every number reproduced from the raw
files; all 15 runs on `main`, tree `mem_20261210_code`, 131,072 steps each, the memory switch as stated in every PPO
record; the two audit failures verified (length-7 trials: `none` s5 at steps 55,489 and 55,688; twin 1003 at 9,781, each
beside a `step hung/failed` line); the verdict holds under every floor variant tried (audited runs only 0.0025, 4 of 4;
RMS SD df 5: 0.0106; plug-in: 0.0104). **Corrections to the L4 read above** (appended, not edited): job 673 (`none` s5)
was suspended NINE times by gaming mode (05:28-08:19 UTC, about 2 h; two of those wakings cut a trial), not twice; twin
1003's 4-minute suspension (22:57-23:01 UTC 2026-12-14) is confirmed in Slurm's log but its cause is not established (no
gaming-mode record; AI mode drained `main` at that minute); the audited-only floor is 0.0025, not 0.003. **Recorded
confounds:** reusing `lstm` seeds 1-3 was registered after their L2 results were known (none dropped, but not blind),
and they ran alone where the others ran two at a time (same node and tree). The floor is small because every memory-off
run sits at chance; the real uncertainty is reliability: the memory learns in 4 of 5 seeds. **Claimed:** on this maze at
65,536 decisions per stream the policy memory learns a cue the agent no longer sees in 4 of 5 seeds; memory-off never
does. **Not claimed:** that it learns reliably, or anything about other tasks or budgets (L5).

**Harness fix (2026-12-15; owner's step 2: "keep paused runs from tripping their own check").** (a)
`parallel_envs.step_timeout_grace_s` (code default 0 = old behaviour; `configs/minecraft_skybot.yaml` 60): after a step
timeout the loop waits once more and KEEPS a step that completes (`_await_step`, both stepping bodies; counters
`step_timeouts.late_kept` / `.hung` in each leg's result). Test `tests/loop/_step_timeout_grace_smoke.py` (falsifier:
grace 0 raises on the same late step). (b) Requeue guard in every job script that refuses an existing run folder (repo
`tools/reftest/*.sbatch`, lab `rw/cue_wave_arch.sbatch`, `fx_tour_mem.sbatch`, `ppo_lstm.sbatch`, backups
`*.pre_requeue_20261215`): only when Slurm restarted the job (`SLURM_RESTART_COUNT` > 0) is the partial folder moved to
`<out>_requeued_<time>_r<n>`; a fresh job still refuses (checked both ways on the Mac).

### 5.1 L5, the reference first (registered 2026-12-15 before any full run; owner: "Okay follow you recommended 1-5 in order", step 3)

Question (section 4 table, L5): does a memory carry beyond the one maze, to (a) another memory task and (b) a longer
delay? GOV-034's rule: the reference runs first; SkyBot runs a rung only where the reference learns. (The table's "R2b
adapter" is a slip: in GOV-034 MiniGrid Memory is R4b.) Tree `memdef_20261215c_code` (the reftest code below; the brain
is that of `memdef_20261215b_code`); every run on `main`, CPU, Python 3.15, up to 3 at a time.

**L5a, MiniGrid Memory S7** (`Bench-MiniGrid-MemoryS7-v0`, first person 56 x 56, 7 actions; the agent sees an object,
walks a corridor out of sight of it, and must touch the matching one of two at the far end). `tools/reftest/ppo_minigrid.sbatch`:
`ppo_ref.py --memory lstm` seeds 1-3 and `--memory none` seeds 1-3, 4,194,304 steps each (about 3 h at the dry run's
400 steps a second). Reader `tools/reftest/minigrid_check.py` (contracts `tests/audits/_minigrid_check_smoke.py`):
success = return above 0; score = the last tenth's success rate.
- VALID only if every `none` run ends at or below 0.65 (memory-less picks the right object about half the time).
- LEARNS if `lstm` ends at or above 0.90 in at least 2 of 3. Then SkyBot runs it beside the reference (registered then).
- DOES NOT LEARN (valid): beyond the reference at this budget; a longer budget is the owner's call.
- Dry run (job 685, 20,480 steps each, 2026-12-15): both ran (51 s, 1.1-1.3 GB); it found a reader defect, fixed before
  any full run: the memory-less summary carries no `memory` key (contract F).
- **Amendment (2026-12-15, before any L5a result; owner: "Can't we place less important jobs on them [the slower
  nodes]"):** moved off `main` to free it for the GPU work. I cancelled job 688 believing it all pending; its three `lstm`
  runs had started 10-22 minutes earlier on `main` (0.19-0.38 M of 4.19 M steps; partial folders kept as
  `runs/mg_lstm_s*_cancelled_20261215`, never read). My defect: check a job's state before cancelling it. Requeued whole:
  seeds 1 and 3 on `skybot` (job 723), seed 2 on `node1` (job 724), one run at a time per node, each seed's `lstm` and
  `none` on the same node; those nodes run Python 3.14 + torch 2.11 CPU (the shared venv), measured 3-4x slower than
  `main` on this env (20,480 steps: 147 s `skybot`, 191 s `node1`, 51 s `main`). Bars, budget and reader unchanged.

**L5b, the longer delay** (`cue_tmaze_env` `wait=10`: 10 forced no-op steps at the corridor's foot before the forced
walk, so the cue is gone for 14 frames before the choice instead of 4; `wait=0` is the original maze byte for byte;
contracts `tests/environments/_cue_delay_smoke.py`; `forced_walk.py`, `forced_check.read_run(wait=)` and `ppo_ref`'s
`MazeSeq("hidden_w10")` follow it). The reference exactly as L0 (ASS-043 section 9) with `WAIT=10`:
`rw/ppo_lstm.sbatch` array 0-4, `PFX=ppow10`, `STEPS=524288` (the same 32,768 trials, now of 16 frames). Read by
`lstm_ref_check.py --prefix ppow10 --frames 524288` with L0's registered rule unchanged: VALID if the visible control
ends above +0.5 and the 4-frame-stack control within +-0.2; LEARNS if the hidden LSTM ends above +0.5 in 2 of 3.
- LEARNS: SkyBot's forced-walk maze at `wait=10` runs next (`cue_wave_arch.sbatch` gains `WAIT`; registered then).
- DOES NOT LEARN: the delay is beyond the reference at this budget; SkyBot does not run it.

**L5b reference read (2026-12-15; job 687, `lstm_ref_check.py --prefix ppow10 --frames 524288`): DOES NOT LEARN, valid.**

| Run | Last tenth | Learned at trial |
|---|---|---|
| hidden LSTM seed 1 / 2 / 3 | -0.018 / +0.009 / -0.004 | never |
| visible LSTM seed 1 (control) | +0.997 | 3,072 (one break after) |
| 4-frame stack, hidden (control) | -0.004 | never |

All five complete (32,768 trials, 25-34 min, peak 1.1-1.4 GB). The memory is not cut short by the method: the reference
re-runs whole 128-step sequences from their saved state, so a 16-frame trial is inside every gradient. At a 4-frame delay
the same reference learned 3 of 3 by trials 4,096-6,144 (L0); at 14 frames none of 3 learned in 32,768. Per the
registered branch SkyBot does not run the longer delay; whether to try a longer budget or a middle delay (for example
wait 4, a cue gone 8 frames) is the owner's call. Descriptive: this is the first rung where the standard method itself
fails, so it marks where SkyBot's memory claim currently ends (4-frame delays), not a SkyBot defect.

**L5a reference read (2026-12-16; jobs 723/724, `minigrid_check.py --prefix mg --steps 4194304`): DOES NOT LEARN, valid.**

| Run | Last tenth success (`lstm` / `none`) | Episodes (`lstm` / `none`) |
|---|---|---|
| seed 1 (`skybot`) | 0.500 / 0.499 | 406,251 / 437,688 |
| seed 2 (`node1`) | 0.108 / 0.000 | 27,685 / 17,354 |
| seed 3 (`skybot`) | 0.501 / 0.499 | 629,657 / 440,109 |

Complete (every run reached 4,194,304 steps). VALID (every `none` run at or below 0.65). `lstm` reaches 0.90 in 0 of 3,
so the standard recurrent PPO does not solve MiniGrid Memory S7 at this budget; per the registered branch SkyBot does not
run it. Descriptive: seeds 1 and 3 in both arms settle at exactly chance (reach an object every episode, pick one at
random); seed 2 in both arms rarely reaches either object (episodes run to the time limit, 15-25x fewer of them), a
failure to explore, not of memory, and it is the one seed on `node1` (cause not established). With L5b this makes the
second memory rung the reference fails: SkyBot's memory claim stays at short delays. A longer budget is the owner's call.

## 6. Other switches that are still off (review, 2026-12-10)

| Switch | Default | Evidence | Recommendation |
|---|---|---|---|
| `policy.arch` | `rssm` (latent alone) | `hybrid` learns `basic` 3 of 3 (ASS-037); every rung since runs `hybrid`. `rssm` never learned `basic` before the PPO fix; on the fixed learner it learned the visible maze (ASS-043 8.1), `basic` untested | **The most important one.** Before the LSTM default: posctl with `rssm` on the fixed tree, 3 seeds (about 3 h). If `rssm` fails, `hybrid` becomes the default together with the LSTM (owner's call) |
| `world_model.feed_probs` | `off` | puts the cue into h (ASS-042, 7.2); the policy still did not use it | Leave off; re-test only if L2 fails |
| `world_model.new_data_share` (MEM-1) | off | a firm claim on CliffWalking (gym), measured on the old learner | Re-screen on the working learner after L4 |
| `world_model.cross_episode_windows` (MEM-1b) | off | a firm claim on FrozenLake; conflicts with episode resets | After MEM-1, if at all |
| `policy.logit_bound_mode: tanh` | hard cap | a real defect, not the main cause (RES-019 T-3) | A cheap screen after L3 |

Nothing else needs turning on for the LSTM ladder. `policy.arch` is the open default that matters most.

### 6.1 The `rssm` check (registered 2026-12-10 before any run; owner: "yes, queue the rssm check after the LSTM reference")

- **Question:** on the fixed learner, does the default `policy.arch: rssm` (latent alone) learn ViZDoom `basic`?
- **Runs:** `rw/posctl.sbatch` with `ARCH=rssm` (a new setting; unset is the `hybrid` control exactly as before), tree
  `fx_20261207b_code`, 32,768 decisions (`SEGS=128`), seeds 1-3, Python 3.15; jobs 645-647
  (`runs/rssmpc_dispatch/jobs.txt`), outputs `runs/posctl_rssm_fx_20261207b_code_s{1,2,3}`.
- **Effect counter:** every PPO record in `probe.jsonl` must name `rssm` (read by hand, as `rssm_check.py` does).
- **Bar per run:** `posctl.json` `pass` (last tenth above -50). `hybrid` on the same tree and budget passed 4 of 4 under
  3.10 and 3 of 4 under 3.15 (+76.7 to +79.0; OPS-012 section 12).
- **Reading:** `rssm` passes in at least 2 of 3: it learns `basic` on the fixed learner and stays a possible default
  (the owner chooses). It passes in 0 or 1: `rssm` still cannot learn here, and `hybrid` is proposed as the default
  together with the LSTM (section 5). The LSTM ladder runs on `hybrid` either way (every rung since ASS-037 does).
- Descriptive: each run's first tenth above -50, its last tenth beside `hybrid`'s, its peak memory.

**Result (read 2026-12-10; jobs 645-647):**

| Seed | Last tenth | Tenths (mean return) | Pass | Peak |
|---|---|---|---|---|
| 1 | -58.3 | -167, -134, -103, -113, -59, -92, -106, -98, -100, -61 | no | 5.45 GB |
| 2 | -163.4 | -141, -159, -142, -134, -128, -188, -154, -178, -183, -167 | no | 5.44 GB |
| 3 | -144.6 | -165, -152, -124, -132, -131, -179, -132, -131, -105, -145 | no | 5.40 GB |

- Effect counter: all 128 PPO records of each run name `rssm`.
- **Registered reading: 0 of 3. `rssm` still cannot learn `basic`, even on the fixed learner** (`hybrid` on the same tree
  and budget: +76.7 to +79.0). No tenth of any seed ever rose above -50. **Proposed: `policy.arch: hybrid` becomes the
  default together with `policy.memory: lstm`** (section 5), the owner's call at that point.
- Descriptive, not tested: `rssm` did learn the forced maze's visible cue (ASS-043 8.1), one colour filling a wall row;
  `basic` needs where a target is on the screen, which the latent alone does not seem to carry well enough to act on
  (the November finding, ASS-037, still holds after the PPO fix).

### 6.2 Decision: `hybrid` is the default now, the LSTM later (owner, 2026-12-10)

The owner: "okay make hybrid the default together with the LSTM", then, asked when, chose "Hybrid now, LSTM later":
`policy.arch: hybrid` became the default in `configs/minecraft_skybot.yaml` on 2026-12-10; `policy.memory: lstm` becomes
the default only when L2-L4 pass (section 5). The owner then asked whether this goes against the project's causal
model; the answer, recorded for future readers:

- **The world model, SkyBot's causal model, is unchanged.** It still learns from its own first-person frames what
  follows an action, its memory h lives inside it, and dreams, curiosity and the D0 physics tests all read it. Both
  `hybrid` and the LSTM read its state DETACHED, so reward never reaches it: it is still shaped only by prediction.
- **Only the decision-maker changes.** `hybrid` gives the policy its own small vision network, trained by reward, beside
  the world model's summary (goal-directed attention to task details, such as where a target is); the LSTM gives it a
  working memory trained by reward. A predictive world model beside reward-shaped attention and working memory is also
  how brains divide the work.
- **The standing rules hold:** learned, not declared (both learned from experience); first person (the same eyes); one
  brain (additions; the world model and its memories carry over; only the old `rssm` policy, which never learned,
  restarts); universal (no per-game code); ADR-016 (standard initialisation only).
- **The same behaviour surface:** the same senses, actions, curiosity, dreams and skills. New: it can act on fine detail
  and on what it saw moments ago; each skill carries a small vision network of its own (about 2 MB); training with the
  LSTM is slower (measured in L3).
- **Caveat, now measured in L3:** with its own eyes the policy relies less exclusively on the world model, so it could
  learn to bypass it. L3 adds a latent-reliance check: the same trained brains acting with the policy's latent input
  zeroed, against intact; a large drop means decisions use the world model. The D0 tests measure the world model
  directly, independent of the policy.

**Switch checks** (2026-12-10): the start-up suite `tests/loop/_skybot_boot_smoke.py` (in CI's core gate) failed twice
under `hybrid` on assumptions written for `rssm` in the TEST, not in SkyBot: it fed a skill the bound slot's perception
width (conv + latent, 512) where the loop hands a hybrid skill the live latent (256), and it called a hybrid skill's
encoder without the latent. Fixed to feed what production feeds; all 7 steps pass under `hybrid` (build, mint, bind and
act, practise, persist and reload, the encoder stored as a delta). The same kind of assumption in
`tests/audits/_throughput_wave_smoke.py` (A2i: the encoder-feature carry must be ON except under `rssm`; `hybrid` also
reads the live latent and the loop forces the carry off for both) was fixed too: CI's core list 31 of 31 under `hybrid`.
ASS-013 section 9 records it.

## 7. Forgetting between games (owner 2026-12-10: "We want to prevent forgetting between games as much as possible")

**What is known.** On the fixed learner the tour maze -> `basic` -> maze relearns the maze in every seed (RES-019 8.5), but
what survives of the maze right after `basic`, before any relearning, varied from almost nothing to about half by seed.
Earlier, a toured brain learned new games worse because of the old world-model replay, not the weights (GOV-025, ASS-030).

**Why an LSTM could make it worse.** It is more weights trained by each game's reward; a recurrent memory tuned to one
game's timing can be overwritten by the next. **Why it could make it better.** A recurrent policy can recognise WHICH
world it is in from what it has seen and switch its behaviour (meta-learning agents do this); the same weights can hold
two games apart if they can tell them apart.

**Measure first (in L3, no new code).** For every tour, with `none` and with `lstm`: maze score in the first 512 trials
of the return leg (retention, before relearning), trials to relearn to +0.9, and `basic`'s score after the maze
(transfer). Retention is the number to protect.

**Options, in the order to try them** (each a default-off switch, one per wave, every one universal: no game names):
1. **Consolidation, already built** (`developmental_ai/policy/consolidation.py`, WP-2, off and untested): after each PPO
   update, pull the policy toward older snapshots of itself on replayed states (snapshot distillation) and penalise moving
   weights that mattered (online EWC). Needs: run on the working learner, then make it sequence-aware for the LSTM (it
   feeds flat rows today).
2. **Policy rehearsal from older experience:** a small share of each update from older rollouts kept for the purpose
   (behaviour kept by replaying it, as the brain replays during sleep), learning from them only through distillation to
   the policy that acted, not PPO (PPO cannot learn from old rows).
3. **A slower memory:** the LSTM's learning rate at a fraction of the heads' (two speeds of plasticity), so working
   memory changes slowly across games while the heads adapt.
4. **Context from the past:** nothing to build; measure whether the LSTM's state separates the games (a probe on h by
   game). If it does, option 1 or 2 on top of it is the strongest combination.

Each option's bar: retention above `none`'s by more than the twin spread, no loss of learning speed on the new game.
Order after L4 (or earlier, at the owner's call, if L3 shows the LSTM makes retention worse).

### 7.1 Measure first: is it forgetting, or an unreliable learner? (2026-12-15; owner: "follow you recommended 1-5", step 5)

**Read-only diagnosis (2026-12-15, every tour and 32,768-decision control on the share; no runs).**
- Failed `basic` legs never START learning (no learn-then-collapse). Minibatch KL stays 0.02-0.055 (no break) and
  entropy falls normally to a mediocre policy.
- Nothing at the end of the first maze leg separates failures from passes: entropy, top-action probability, last maze
  tenth and first `basic` tenth all overlap.
- The one failed FRESH control (`posctl_py315_fx_20261207b_code_s1`, -54.6) has the same signature as the failed tours.
- A real but non-fatal maze effect: tours start `basic` lower (first tenth about -185 against -130) and learn later.
- Counts at 32,768: Python 3.10 0 of 10 failed (6 tours, 4 fresh); Python 3.15 4 of 17 (3 of 10 tours, 1 of 7 fresh;
  memory on or off alike). Fisher one-sided p about 0.14: not separable.
- So the data lean to run-to-run unreliability of the learner within the budget, not interference; moderate strength.

**F-1, registered before any run: fresh `basic` reliability under Python 3.15.** `rw/posctl.sbatch`,
`CODE=memdef_20261215b_code` (the current default: `hybrid` + `lstm`), `SEGS=128` (32,768 decisions), seeds 5-14, `MEM`
unset; read only after the default check (job 684) passes. Bar per run: `posctl.json` `pass` (last tenth above -50).
F = the number of the 10 that fail.
- F >= 2: a fresh brain fails too, at a rate like the tours' (3 of 10): the target is the learner's reliability at this
  budget, not forgetting; section 7's options wait. Next: the cause in the learner (owner's call).
- F = 0: the fresh learner is reliable; the tours' failures point at the maze; next F-2: tours seeds 6-10, `lstm`,
  against these fresh seeds (interference measured directly).
- F = 1: not separable; F-2 runs as well.

**Amendment before any F-1 run (2026-12-15):** jobs 692-701 on `memdef_20261215b_code` were cancelled while all pending
(that tree's composed config had no memory, ASS-013 section 49). F-1 runs unchanged on `memdef_20261215e_code`, queued
`afterok` behind that tree's default check, so it starts only if the check passes.

**Can F-1 be shortened? Checked, no (2026-12-15; owner: "if you need to shorten current tests please do so").** Every
32,768-decision hybrid control on the share scored by `posctl_check.score` at its first 8,192 / 12,288 / 16,384
decisions: at 16,384 every memory-off run agreed with its final result (10 of 10), but 2 of the 3 memory-ON runs that
pass at 32,768 still fail at 16,384 (`posctl_lstm_mem_20261210_code_s2` -149.7, `_s3` -79.9): the memory slows early
`basic`, and F-1 runs with memory on. A half-length F-1 would count slow passes as failures, so it stays at 32,768.

**Reliability fix candidates (owner 2026-12-15: "go ahead and fix the learner reliability first"; proposed, the screen
is registered only after F-1 gives the baseline rate).** The failed runs' signature: the critic never fits (explained
variance 0.08-0.19 against rising in passes), advantages stay wide, and the policy settles on a slow-but-paid behaviour
(40-56 % of episodes positive, 34-41 steps against 6-7 when solved). The reference PPO, slower but never failing
`basic`, differs in exactly the settings that shape the critic's data. Each candidate is ONE composed-config value
(an arm overlay, no code), in order of expected effect:
- **R-A larger update batch:** `min_rows_per_update` 256 -> 1,024 (the reference's 8 x 128), minibatch 256 and 4 epochs
  unchanged, so gradient steps per sample stay the same (RES-019 F-2's fix is kept) while advantage normalisation and the
  critic see 4x more rows per update.
- **R-B shorter horizon:** `gamma` 0.995 -> 0.99 (the reference's): an easier value target in a game whose episodes
  last 6-40 steps.
- **R-C entropy bonus** 0.03 -> 0.01 (the reference's), only if R-A and R-B do not move the critic.
Screen shape (tier 2): the 10 F-1 seeds again with the candidate, paired by seed, plus its explained variance as the
effect counter; a candidate goes on only if it fails fewer seeds than F-1 and does not slow the passes.

**F-1 read (2026-12-16; jobs 706-715, `runs/posctl_memdef_20261215e_code_s5`..`_s14`, `posctl.json`): F = 0.** All 10
fresh memory-on brains learn `basic` within 32,768 decisions: last tenths +76.81, +77.12, +77.97, +73.10, +76.29, +75.41,
+78.11, +78.61, +77.55, +75.75 (seeds 5-14; first tenths -108.8 to -173.6). By the registered branch the fresh learner
is reliable on the current default; R-A..R-C are NOT screened (nothing to fix on a fresh brain), and F-2 runs.

**F-2, registered before any run (2026-12-16): does the maze leg make `basic` fail?** `rw/fx_tour_mem.sbatch`,
`CODE=memdef_20261215e_code` (composed default: `hybrid` + `lstm`, as F-1), `MEM` unset (as F-1), `SEGS=128` per leg,
seeds 6-10 (paired with F-1's fresh seeds 6-10), `OUTNAME=f2_tour_s<seed>`; queued behind the WM2 bench (job 735), two at
a time on `main` (6,000 MB each). Effect check: memory on in each run's log, as F-1. Bar per tour: the `basic` leg's last
tenth above -50 (`fx_check` C2). F2 = the number of the 5 tours whose `basic` leg fails (fresh F-1 seeds 6-10: 0 of 5).
- F2 >= 2: the maze leg causes the failures (interference); section 7's options are the target (owner's call which).
- F2 = 0: no interference at this budget; together with F = 0 the earlier 3.15 failures read as chance or older trees;
  the reliability item closes and WM2's P0 gate (GOV-037) is met.
- F2 = 1: not separable; recorded, no fix screened now; P0 is treated as met for WM2's purposes, noted as a risk.

**F-2 read (2026-12-16; jobs 739-743, `runs/f2_tour_s6..s10`): F2 = 0.** Every tour's `basic` leg clears -50 after the
maze: last tenths +77.1, +59.2, +74.7, +65.8, +72.4 (seeds 6-10). Every tour also passes C1 and C3 (maze first visit last
tenth 0.98, 0.99, 0.55, 0.97, 0.95; second visit 0.96, 0.94, 0.96, 0.99, 0.83): 5 of 5 pass C1-C3. Effect check: the
memory LSTM is loaded in every run's log; no `step hung` line and no requeue; peak RSS 5.0-5.6 GB. Scored with
`fx5_check.seed_result` (the registered C1-C3) on the retained `returns_*.jsonl`.
Descriptive: after the maze `basic` learns later than fresh (F-1's same seeds): seeds 7 and 9 sit near -100 for half the
leg and cross 0 only in tenths 7 and 8 (+59.2, +65.8 at the end), so at this budget the margin is thinner after a maze;
seed 8's first maze is just over the bar (0.55). By the registered branch: no interference at this budget, the
reliability item closes, and WM2's P0 gate (GOV-037) is met. The L3 tours' `basic` failures (2 of 5 `lstm`) read as
chance or the slower post-maze start, not a defect screened for here.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ADR-016](../decisions/adr-016-no-llm-written-weights-in-skybot.md): No weights written by a language model in a SkyBot brain
- [ADR-017](../decisions/adr-017-world-model-rebuild.md): A new world model for SkyBot: objects, abstract prediction, learned from its own experience
- [GOV-037](gov-037-world-model-rebuild-plan.md): WM2: rebuilding SkyBot's world model after the infant mind
<!-- backlinks:end -->
