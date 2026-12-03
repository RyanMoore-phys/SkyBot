# Compute throughput: implementation plan and record

> **Document control:** [GOV-023](../README.md#governance) · Governance / implementation plan and execution record · **State:** CP-1, CP-7 and CP-8a built 2026-11-05 behind default-off switches, pre-flighted locally and on `main`, queued on `main` as revision 11b (`cmp_20261105_*`, driver `driver_cmp_20261105b`); no result yet; no default changed; CP-2 deferred; CP-3 to CP-6 and CP-8 to CP-11 planned, not built · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-05. **Owner instructions:**
- "I want my cpu and gpu working much harder for this training and simply computing more at a time to learn quicker. … If cpu and gpu didn't have to wait for each other (fully async) that would be best … What options are avaliable without blowing up the ram."
- "Could we make CPU & GPU fully asynchronous? If we could implement importance weighting and V-trace with an A/B that would be great, but I don't want asynchronous curiosity training to change the reward and lose drive, so please investigate potential fixes to this. Please explore the option of b16 autocast + TF32 … Compiled time loop for the RSSM? Also batch imagination wider. Make sure that the vlm is off."
- Decisions by question, 2026-11-05: synchronous Doom comes in **as an arm after the asynchronous work**, real time stays the default; build **in the order of section 4**.
- "Keep building, stage both together. Don't interfere with the other agent's work if you can avoid it. Okay lets not change world model structure. Okay compress the replay in ram. Sure move the curiosity training to another process, if you allocate the training to gpu vram or ram safety just to speed it up with room them please do so. Find a right spot for it. Make sure the docs are updated and tests are queued appropriately" (2026-11-05).

**Related:** the step profile [RES-015](../research/res-015-ppo-investigation-and-policy-improvement-register.md) section 6; the sleep process WP-40 in [GOV-021](gov-021-learning-loop-repair-plan.md) section 7 (CP-8 extends it, it does not duplicate it); the compute order [ADR-005](../decisions/adr-005-compute-pressure-order.md); the queue record [ASS-013](../assurance/ass-013-unattended-test-campaign.md).

## 1. Scope

Make each decision and each world-model update cost less, so that the same hardware (`main`: RTX 5050 8 GB, 6 cores / 12 threads, 16 GB RAM, NVMe) carries more streams, more training per wall second, or synchronous play faster than real time. Changes are of two kinds and are kept apart:

- **Same learning** (the math is unchanged): judged by an equivalence check against the unchanged code, not by an A/B.
- **Learning changes** (anything that changes what is trained on, when, or with what weights): default-off, one difference per arm, A/B on `main` as usual.

Out of scope: a Rust rewrite (advised against, 2026-11-05: the time is in GPU launches and reward assembly, not in Python arithmetic, and a rewrite resets every baseline), and a change of world-model structure (section 3.4).

## 2. What was found before building (2026-11-05)

1. **No overlap with the queue on `main`.** Active driver `driver_port_20261104d` (CLAUDE.md still names `…c`). Running: `pol_20261102_understand_first`. Queued: the categorical pilots behind the human threshold gate, `port_20261104_*_v4`, `pol_20261102_pain*`, `lrn_20261101_battery_screens`. None touches step speed, PPO correction, precision, the RSSM loop or imagination width. `port_20261104_replicate_v2` ended `failed rc=1` with an empty log (86 results, 1 missing) and is superseded by `_v4`.
2. **Overlap inside the plans:** GOV-021 WP-40 (a sleep process with an inference copy and shared-memory replay) is the start of CP-8. A peer session (2026-11-05, "improving the current world model") was asked which world-model files it is changing; no answer by the time of writing, so `world_model/rssm.py` is not edited by this plan until it answers (CP-6 waits).
3. **The VLM is off.** `llm.enabled: false` in `configs/minecraft_skybot.yaml` (not overridden), and Ollama is not running on `main`. The `vlm` phase of the step timer (9 %) is a misnomer: it times the knowledge-graph bookkeeping that runs in that phase (creature and tool meaning, fact retraction). RES-015 FIX-15 (a finer split) still applies.
4. **bf16 is already on.** A composed `run_config.yaml` of a live run on `main` carries `amp_dtype: bf16`, `grad_checkpoint: true`, `fused_adam: true`, batch 8 x 32. The autocast wraps the loss only (`rssm.py`, `train_step`). On the host's torch 2.11.0+cu128, cuDNN convolutions already allow TF32 and matmuls do not, so TF32 can only touch the fp32 parts (PPO, curiosity, acting), which are small and launch-bound: little is expected, and CP-1 measures it.
5. **Where the time goes** (`lrn_20261101_profile`): GPU 31 to 36 %, 3.35 of 8.15 GB; phases curiosity 31 %, `store_ppo` 19 %, act 13 %, env 10 %, world 10 %, `vlm` 9 %, PPO 5 %; by function the scouts' reward (`_scout_mixed_reward` 46 s of 233, computed stream by stream in a Python loop), `imagine_trajectory` 42 s, `empowerment_score` 34 s (pays -0.02 to -0.04 per segment), curiosity training 29 s, and a measurement-only world-model loss (the paired-progress shadow, reward 0) 16 s on the acting thread.
6. **Real time is not what limits experience; compute is.** About 5.4 decisions per second per stream at 8 streams, one replay row per decision. In synchronous mode with `action_repeat: 4` the same compute gives the same rows per second and about 22 tics per second of game per stream, slower than real time's 35. So `realtime: false` speeds learning only after the step itself is cheaper (CP-2 to CP-8).
7. **Frames are not kept forever.** The replay is a RAM ring of about 45 minutes per stream, overwritten oldest first; the disk sees the buffer once per stop and the lifelong store only when switched on. Keeping a window lets the world model learn from each frame many times; discarding after one pass loses sample efficiency and raises forgetting (RES-016). The SSD concern applies only if every frame went to disk at synchronous speed (about 8 TB a day raw at 2,000 frames per second); CP-7 compresses in RAM instead.

## 3. Answers recorded

### 3.1 Asynchronous curiosity without losing drive

*First proposal (superseded the same day):* deliver the curiosity reward late but exact, computed by a learner in the existing per-step order. **An audit of every read of the per-step reward in `_collect_segment` ruled it out:** four act-time decisions depend on its value in the same step, non-linearly and with history: the farm detector's income average (`step_income` -> `last_loop_damp`), the reward mixer's running scale (`_int_ema`), the scouts' own farm damp (`stream_farm_damp`) and the Doom/player stuck watch (`observe_reward`, which can rewind or truncate a stream the next step). A late reward would change all four.

**Built instead (CP-8a): overlap, not delay.** The reward is still computed on the acting thread exactly as before; only the gradient step moves. The training for step t runs on a background thread, on its own CUDA stream on a GPU, while the acting thread finishes step t (episodic novelty, PPO storage, the game step, the world model's observe); the first later call that reads the module's weights (`compute_intrinsic_reward`, `forward`, `state_dict`, ...) waits for it. So every reward is computed with the same weights as without it, by construction, and no drive can be lost. Memory: the same parameters and optimizer on the same device (no second model, no second CUDA context), plus one clone of the step's inputs (~3 MB). Avoided: batching the updates (the probe in `configs/minecraft_skybot.yaml` near `train_every` lost 48 to 79 % of the drive) and stale weights (a reward change). **Limit:** the two threads share Python's GIL, so the overlap is real only while one waits on the GPU, the game or I/O; if the stage shows the GIL eating the gain, the next step is a process training the same parameters through CUDA IPC (CP-8).

### 3.2 V-trace and importance weighting

In the process split the rollout is collected by a policy one or two updates older than the one trained. The correction is V-trace targets and truncated importance weights on the stored behaviour log-probabilities (IMPALA; APPO in Sample Factory). Registered as RES-015 IMP-47 with an A/B (none against V-trace at matched lag).

### 3.3 Wider imagination

Two different things: (a) the same imagined rollouts computed together, for example the seven scouts' per-stream calls in one batch, which is same-learning (CP-3); (b) more imagined start states per dream, which changes how much the policy learns from dreams and is an A/B (RES-015 IMP-48). CP-1 measures what width costs.

### 3.4 Changing the world model's structure (S5WM, R2I, minGRU)

Not pursued. To train in parallel over time, R2I makes the posterior depend on the observation only, q(z_t | o_t) instead of q(z_t | h_t, o_t), and its recurrence linear in the hidden state (R2I section 3.1, equation 2); S5WM follows the same pattern. That removes context-dependent perception, the core of the predictive-processing view behind WP-20. R2I reports performance comparable to DreamerV3 on Atari and DMC, not better, and the speed-up grows with sequence length while ours is 32. It also conflicts with the owner's 2026-10-29 decision to keep the RSSM. CP-6 (a compiled time loop of the same math) is the route to speed without that trade.

## 4. Packages, in order

| ID | Package | Kind | How it is judged | State |
|---|---|---|---|---|
| CP-1 | `tools/compute_bench.py`: world-model training speed, VRAM, drift against base, acting ms (2 and 8 streams), imagination ms at widths 1 to 256, for `ckpt_off`, `tf32`, `compile_step`, `compile_step_ro`, `fp32`, `batch16` | Measurement | Its contracts `tests/infra/_compute_bench_smoke.py`; numbers from a stage on `main` | **Built, pre-flighted** |
| CP-2 | Telemetry off the acting thread: the paired-progress shadow loss, and the per-step `.item()` reads accumulated on the device and read once per segment | Same learning | Reward, ledger and PPO rows identical on a recorded segment | **Deferred** (2026-11-05): the progress evaluator shares state with the acting thread and takes the world-model lock; moving it needs its own locking design |
| CP-3 | Scouts' imagination and empowerment computed for all scouts in one call | Same learning (sampling order aside) | Equivalence on a recorded segment; sampled terms compared in distribution | Planned |
| CP-4 | Acting forward (embed, observe step, policy) captured as a CUDA graph at a fixed batch | Same learning | Outputs equal with sampling fixed; acting ms | Planned |
| CP-5 | World-model batches prefetched into pinned memory and copied on a side stream | Same learning | Same batches in the same order; trainer s/step | Planned |
| CP-6 | `world_model.compile_loop`: the RSSM time loop compiled (same math), in the model | Same learning | Drift against base as CP-1; waits for CP-1's numbers and the peer session | Planned |
| CP-7 | Compressed RAM ring: `world_model.buffer_growth.compress` (`world_model/compressed_rows.py`), time-delta + zlib chunks of 16 rows, sealed on a background thread, the budget charged at the measured size | Same learning (lossless) | `tests/world_model/_compressed_replay_smoke.py` (8 contracts); RAM and sampling cost on real frames in `cmp_20261105_bench` | **Built, queued** |
| CP-8a | `curiosity.train_overlap` (`curiosity/train_overlap.py`): the curiosity gradient step overlapped with the acting step, barrier before the next read of the weights (3.1) | Same learning (same reward sequence) | `tests/curiosity/_train_overlap_smoke.py` (5 contracts, falsifier included) on CPU and on CUDA (`cmp_20261105_gpu_checks`); the real loop in `cmp_20261105_dryrun` | **Built, queued** |
| CP-8 | Process split: game workers, an inference server, a learner (extends GOV-021 WP-40); curiosity as CP-8a or, if the GIL eats CP-8a's gain, a process sharing the parameters through CUDA IPC | Same learning for curiosity; PPO lag is a learning change, carried by CP-9 | Equivalence of the curiosity reward; acting latency under load; crash isolation | Planned |
| CP-9 | V-trace and importance weighting for the lagged PPO (RES-015 IMP-47) | Learning change | A/B on `main`, five seeds | Planned |
| CP-10 | Wider imagination (RES-015 IMP-48) | Learning change | A/B on `main` | Planned |
| CP-11 | Synchronous Doom as an arm (`realtime: false`), judged at real-time checkpoints | Learning change | A/B on `main` after CP-8 | Planned (owner, 2026-11-05) |

Not a package, for the owner: empowerment costs about 34 of 233 s per segment and pays about nothing (RES-015 section 6); removing it is a reward change. Grad checkpointing off is adopted only if CP-1 shows speed with the VRAM to spare.

## 5. Rules for every package

One difference per change, behind a default-off switch; both stepping bodies through one helper where a body is touched (CLAUDE.md section 4.2); local pre-flight recorded in ASS-013 section 9; evidence from `main` only; when a change needs more compute, ADR-005's order applies. RES-015's "Sample Factory scale: No" verdict was written for real-time Doom; CP-11 is the owner's decision to test the alternative, not a reversal of the verdict on scale.

## 6. Record

**2026-11-05, CP-1 built.** `tools/compute_bench.py` reuses `tools/rssm_size_experiment.py` (build, batches, evaluation, acting ms) and `tools/wm_calibration.py` (z-info) and leaves `tools/wm_pilot.py` and `world_model/rssm.py` untouched (compilation is applied to the instance's per-step functions). Local pre-flight (ASS-013 section 9): a first trial on synthetic frames printed the drift column as `nan` (it read a loss key `loss`; the model reports `total`), fixed; `imagine_ms` bound its widths at definition time, so the module setting did not apply, fixed before the suite ran; `tests/infra/_compute_bench_smoke.py` then passed all six contracts (same math reads zero drift, a doubled learning rate reads drift from step 2, a failing variant is recorded and the run completes, a learning change is labelled and never compared as equivalent, the output fields, TF32 restored) in 79 s. Not staged; the stage would read `stages/wm21_pilot/data.npz` on `main`.

**2026-11-05, CP-7 and CP-8a built; revision 11b queued.**
- **CP-7.** A real-frame measurement on `main` chose the codec: time delta then zlib level 1 keeps real Doom frames at 1 / 2.55 (2,000 frames of the WP-21 pilot data; ~105 MB/s compress, ~330 MB/s decompress); only the standard library, as lz4 and zstandard are not on `main`. `CompressedRows` has `BlockArray`'s interface, so the hook is one constructor branch in `ReplayBuffer`; `_row_bytes` and the multi-stream first-block sizing charge the compressed size (assumed 1 / 2 until 32 chunks are sealed, then the measured size x 1.15); the memory census reports the column's held bytes. Saves and loads are unchanged on disk (raw `.npy`), and load across modes.
- **CP-8a.** Section 3.1. One wiring point, the shared helper `_curiosity_train`, so all three stepping bodies get it; the overlap is built once after the module and only the unbatched path (`train_every` 1, the live setting) routes to it. It logs `curiosity overlap: submitted N waits M mean_wait_ms X` every 1,024 steps, which the dry-run check reads.
- **Defects found while building, each recorded before its fix (ASS-013 section 9):** the replay save path recognised `BlockArray` by type only; revision 11's replay bench and contract C fed `add()` 0..255 frames, which saturated every pixel (the ratio read 21.7x; found by the pre-flight on `main`; revision 11 was never activated); the bench suite's synthetic frames were uniform noise, which cannot compress. Separately, `_scout_reward_smoke` contract 3 fails on the untouched last commit: pre-existing, not from this work.
- **Measured so far (pre-flight, not evidence):** on 3,000 real frames, CPU at nice 19 beside a GPU stage, the compressed column held 2.24x less RAM including its decoded cache, with batches byte-identical, but sampling a batch of 8 x 32 took 214.9 ms against 18.6 ms raw. That cost falls on the world-model trainer thread, not the acting thread; if it holds in the bench stage, CP-7 trades RAM for training rate, and CP-5 (prefetch on a side thread; zlib releases the GIL) or a cheaper decode is the way to keep both.
- **Queued (ASS-013 section 22):** `cmp_20261105_tests`, `_gpu_checks`, `_bench`, `_dryrun`, `_dryrun_check`, about 1.3 host-hours, right after `pol_20261102_understand_first`.

## 7. Predictions, registered before the stages run (2026-11-05)

Each is scored as written when its stage finishes; a miss is recorded, not re-worded.

| ID | Stage | Prediction |
|---|---|---|
| P-CP1-1 | `bench` | `ckpt_off` is the same math: drift of the total loss below 1e-2 at every step (bf16 rounding only), at least 1.1x the steps per second of `base`, and more VRAM |
| P-CP1-2 | `bench` | `tf32` moves steps per second by less than 5 % either way (the fp32 parts are small) |
| P-CP1-3 | `bench` | `compile_step` and `compile_step_ro` either fail to compile or run within 0.8x to 1.5x of `base`; neither reaches 2x (the time loop stays a Python loop) |
| P-CP1-4 | `bench` | `fp32` is slower than `base` and uses more VRAM (what bf16 buys today) |
| P-CP1-5 | `bench` | `batch16` trains at least 1.4x the frames per second of `base` (launch-bound) |
| P-CP1-6 | `bench` | Imagination at width 256 costs at most 1 / 20 of width 1 per imagined state |
| P-CP7-1 | `bench` | On 20,000 real frames: RAM ratio 2.0x to 3.0x, sampled batches identical, sampling at most 10x slower per batch than raw |
| P-CP8-1 | `gpu_checks` | On CUDA with deterministic kernels, overlapped and inline give the same errors, rewards, weights and Adam state; the barrier-removed falsifier differs |
| P-CP8-2 | `dryrun`, `dryrun_check` | Both arms run 14 minutes without a traceback; the overlap arm logs submitted and waited steps; the compress arm's census shows a `CompressedRows` column at ratio >= 1.5 while the world model trains |

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [GOV-024](gov-024-lifelong-learning-gaps-plan.md): Learning forever: the six gaps, plan and record
<!-- backlinks:end -->
