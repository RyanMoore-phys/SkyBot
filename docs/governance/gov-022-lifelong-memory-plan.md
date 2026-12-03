# Lifelong memory: implementation plan and record

> **Document control:** [GOV-022](../README.md#governance) · Governance / implementation plan and execution record · **State:** Built 2026-11-04 behind default-off switches, contract suites pass locally (also on the fixed stepping body), queued on `main` (`port_20261104_*`; corrected `*_v2` staged, not activated); no `main` result yet; no default changed · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-04. **Owner instructions:**
- "Is there a possibility we can shift away from the replay buffer all together, or somehow make the replay buffer much much longer and much less prone to loss over time. Continiously running agents that are always learning and improving is the best possible outcome."
- "For the ways to make it much longer, can you please implement and run tests on all 5. Try to include all of these changes in the actual design, having the tests is more to verify that these functions and new changes work as intended. Please investigate and make changes."

**Investigation and options:** [RES-016](../research/res-016-forgetting-and-lifelong-memory.md). **Test protocol and predictions:** [ASS-030](../assurance/ass-030-lifelong-memory-protocol.md). **The portability results that started it:** [ASS-029](../assurance/ass-029-brain-portability-across-environments.md). **Queue record:** [ASS-013](../assurance/ass-013-unattended-test-campaign.md) section 19.

## 1. Scope

The world model's replay is a RAM ring that keeps about 45 minutes per stream on `main` (RES-016 section 2). This plan adds a lifelong memory beside it, with the five parts the owner asked for. The ring is unchanged. Everything is behind `world_model.lifelong_memory.enabled`, default off; with the switch off no thread starts, no file is written and every batch comes from the ring as before (contract J of the unit suite, contract A of the loop suite).

**Not in this plan** (RES-016 section 5; each waits for the owner to name it): world-model weight regularisation (EWC, SI, MAS), distillation from a slow copy, refreshing stale PER priorities, a sleep phase, capacity growth on a forgetting signal, and the policy's own forgetting.

## 2. Packages

| Package | Part | What it does | Switch |
|---|---|---|---|
| LM-1 | 1. Store on disk, compressed | Every row the ring receives is also cut into 64-row chunks of one stream and written to disk on a background thread: frames delta-coded along time, then zlib. Lossless. A restart ends a chunk. | `enabled` |
| LM-2 | 2. Tiers and the batch mix | Hot = the ring, warm = the store, cold = the archive (LM-5). Each world-model batch takes `long_fraction` (0.25) of its rows from the store. `retention: spaced` thins the store with age: equal numbers per doubling of age. | `long_fraction`, `retention: spaced` |
| LM-3 | 3. Reservoir | Once full, the n-th chunk is kept with probability K/n and replaces a uniform resident, so every moment of the life is equally likely to be stored. `fifo` is kept as the control. | `retention: reservoir` (the default when enabled) |
| LM-4 | 4. Informative | At the door, a near-repeat of a resident is not written once the store is full. At eviction, the base retention picks an anchor victim (which decides the age), and the least informative of the anchor's neighbours in age goes: uniqueness x surprise, with unlearnable noise halved. | `informative.enabled` |
| LM-5 | 5. Latent archive | An evicted chunk is encoded by the current world model into its posterior codes (one class per categorical per step) and kept. Every `every` world-model steps the dynamics (GRU, prior, continue head) are rehearsed on archived codes, teacher-forced; the encoder and decoder get no gradient. Pinned probe chunks measure code drift; an entry is weighted by its agreement and retired below `agreement_floor`. A growth retires older codes. | `latent_archive.enabled` |

## 3. Files

| File | Change |
|---|---|
| `developmental_ai/world_model/lifelong_memory.py` | New: codec, `ChunkStore` (persistence, crash recovery, the three retentions, informative choice), `LifelongMemory` (tap, writer thread, batch mix, archive), `latent_rehearsal_loss`. |
| `developmental_ai/world_model/replay_buffer.py` | A tap at the end of `ReplayBuffer.add` (None unless attached), `MultiStreamReplayBuffer.attach_lifelong`, and no tap while a saved replay is loaded (the splice path re-adds rows). |
| `developmental_ai/core/developmental_loop.py` | Built beside the ring in `__init__`; mixed into every batch in `_train_world_model` (the ring's rows keep their PER indices, the store's rows get their per-sequence error back as their score); consolidation at each block; rehearsal after each step (`_lm_after_step`); a report line per block; index saved with each checkpoint; closed after the trainer stops. One hook site for all stepping bodies: the tap is in `add`, which every body calls. |
| `configs/universal.yaml` | The `world_model.lifelong_memory` block, `enabled: false`. |
| `tests/world_model/_lifelong_memory_smoke.py` | New: 26 contracts, A to J (ASS-030 section 3). |
| `tests/world_model/_lifelong_memory_loop_smoke.py` | New: the memory in the real trainer, and a relaunch into another game. |
| `tools/brain_portability.py` | A small-ring setting (`PORT_RING`), memory overlays (`PORT_LM`), the forgetting matrix with a dynamics error (`--matrix`), world-model frames per leg, and the corrected G-1 check. |
| `tools/portability_wave.py`, `tools/portability_report.py`, `tools/portability_program.py`, `tools/campaign.py` | New wave runner, report and stage program; the program is inserted after the running stage. |

## 4. Defects found by the contracts while building (cause recorded before each fix)

1. **Reservoir admission.** "Full" was tested as `bytes < max_bytes`. Every eviction leaves the store just under budget, so every chunk was admitted and evicted a random resident, and old chunks decayed away: 0.00 of residents came from the first half of the life. Fix: "full" means the next chunk would need an eviction. After it: 0.50.
2. **Informative retention skewed the store old.** Choosing the least informative of any candidates means the chunks that survive many rounds are the most unique, which are the old ones: 0.72 of residents came from the first half, against 0.36 for the base policy. Fix: the base policy's victim is the anchor and decides the age; the choice is among the anchor's neighbours in age. After it: 0.36 against 0.36.
3. **Repeats aged the reservoir.** A near-repeat refused at the door still advanced the reservoir's clock, so fewer evictions happened than the clock assumed and the unique chunks skewed old (0.63). Fix: a refused repeat is not counted as offered. After it: 0.60, inside the pre-set tolerance of 0.25. This residual is reported as a known effect of heavy repetition.
4. **The archive refused FiLM.** The first version refused models with FiLM action conditioning, and the live brain uses FiLM, so the archive would never have run live. Fix: the rehearsal recursion takes the same FiLM input as `RSSM.observe_step`. Contract I checks that it reproduces `observe_sequence`'s hidden state exactly with FiLM on.
5. **Test sizing, not code.** The loop suite's first budget never filled, so nothing was evicted. It was reduced so the archive path runs.

## 5. Costs and limits

- **Disk.** At 64 px, CartPole frames compressed 95 x in a random-play sample and 14 x in the agent's own play (855 bytes per frame against 12,288). `main` frames are 128 px (49 KB raw); at 10 x, the default 50 GB holds about 10 million frames, about 64 hours of all 8 streams at 5.4 decisions per second. To be measured on Doom.
- **Backup.** The store lives in `brain_universal/lifelong_memory/` and travels with the brain. The `node2` mirror copies brain state; a 50 GB store makes that mirror much larger. The owner decides whether to mirror it.
- **Code drift.** In a young model the codes drift fast: in the loop suite only 12.5 % of probe codes agreed between the first and last snapshot of one short leg. The archive weights entries down by agreement and retires them, so a young brain's archive mostly turns over. Its value is expected later in life.
- **Acting thread.** The tap appends a row and, once per chunk, stacks it. A stalled writer drops chunks and counts them; it never blocks (contract G).
- **Not built:** a lossy codec (it would teach the decoder its artefacts), sharded files (one file per chunk now; 300,000 files at 50 GB), and the policy columns (store rows carry NaN, which the ring already writes for "unknown").

## 6. Order of work and owner decisions

1. The local suites pass (ASS-030 section 3; ASS-013 section 9).
2. Queued on `main` (`port_20261104_*`, ASS-013 section 19): the suites in the snapshot's own tree, the ASS-029 replication, the forgetting arms, and the report.
   - That snapshot still has the stepping-body defect found afterwards (RES-016 section 3.5), so its forgetting arms measure the episodic body.
   - The corrected waves `port_20261104_*_v2` are staged and wait for the owner to activate them.
3. **Owner decisions after the results:**
   - whether to turn the memory on for the live brain, and with which parts;
   - the disk budget and whether `node2` mirrors the store;
   - whether to name any of RES-016 section 5's other options.

   No default changes without that.

<!-- backlinks:start (generated by tools/doc_backlinks.py; do not edit) -->
## Referenced by

- [ASS-039](../assurance/ass-039-progress-and-error-review-2026-11.md): Progress and error review, November 2026
- [GOV-025](gov-025-human-like-long-term-memory-plan.md): Human-like long-term memory: consolidation, protection and skills, plan
<!-- backlinks:end -->
