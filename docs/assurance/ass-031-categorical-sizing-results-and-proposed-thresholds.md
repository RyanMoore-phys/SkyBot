# Categorical sizing pilot: results and proposed thresholds

> **Document control:** [ASS-031](../README.md#assurance-and-evidence) · Assurance / sizing record and proposal · **State:** PROPOSED 2026-11-04, awaiting the owner's decision; the gate `cat_thresholds_frozen` stays CLOSED · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-11-04. **What this is:** the results of the independent sizing pilot `cat_sizing` that [ASS-012](ass-012-categorical-system-testing-protocol.md) section 5 requires before its resource thresholds are frozen, and a proposed value for each threshold. **Why now:** 16 categorical tasks on `main` wait behind the human gate `cat_thresholds_frozen` ([ASS-013](ass-013-unattended-test-campaign.md) section 20). Sizing data is not acceptance evidence (ASS-012 section 5, step 3).

## 1. The pilot

- **What ran:** the `main` stage `cat_sizing`, which finished on 2026-11-01 from 04:30:56 to 04:52:57 UTC with exit code 0.
  - Baseline configuration, Doom, seed 99, 20 minutes, tiny world model x 8 streams.
  - Real time, `action_repeat: 4`.
- **What it kept:**
  - `resources.csv`: available RAM and GPU memory, sampled once a second, 1,290 samples over 1,321 s with no gap over 2 s.
  - The trainer's log: per-segment loop timing and autoscaler lines.
  - `learning.jsonl`: six segments of 1,024 steps.
  - `run_config.yaml`.
- **Where it is:** `stages/cat_sizing/` in the campaign root on `main`. Analysis copies were made locally, read-only.

## 2. Measurements

| Measure | Result |
|---|---|
| Available RAM, 1 Hz (host 16 GB) | min **3,723 MB** (1 s), p1 5,129, p5 6,307, median 7,785 MB. Below 5,000 MB for 5 s in total, below 4,000 MB for 2 s. The dips are short spikes, one at the replay save (04:45:01). |
| GPU memory, 1 Hz (8,151 MB card) | **4,556 MB** maximum; p95 4,556 and median 4,554, so it is flat. |
| Decision rate per stream, segment means | 5.74 (first segment, warming up), then **4.52 to 4.98 decisions/s**. The slowest segment was 4.52. |
| Loop time per decision, segment means | **201 to 222 ms** (environment round trip 19 to 20 ms; own work 182 to 201 ms). |
| Configured decision interval | `action_repeat: 4` at Doom's 35 tics/s is **114 ms**. |
| Per-decision latency distribution (p95, p99) | **Not kept.** Only segment means survive. |
| Missed-decision rate | **Not measured.** |
| Trainer RSS | **Not sampled.** The resource sampler records host RAM only. |
| Checkpoint and disk use | **Not sampled.** The replay save wrote 32,768 transitions in 2.3 s; its size was not recorded. |

### Findings

- **S-1. The baseline already misses the decision interval.**
  - Each decision takes 201 to 222 ms against a configured 114 ms, so every stream acts about every 7.7 tics instead of 4.
  - ASS-012 section 7 says: record this, then resize or rebaseline before acceptance testing; never turn an existing failure into a pass.
- **S-2. Four of the seven required thresholds cannot be set from this pilot.** They are p95/p99 latency, missed decisions, RSS and disk.
  - ASS-012 says "No blank required threshold is a runnable protocol", and that missing telemetry is inconclusive, never a pass.
- **S-3. The per-component timing is wrong.**
  - In `learning.jsonl` the components go negative: `act_ms` -4,648 and `ppo_ms` -13,013 in some segments.
  - The likely cause is clocks being subtracted across segments or threads. This has not been investigated.
  - The loop-timing line in the log is consistent, and section 2 uses it.

## 3. Proposed thresholds (for the owner to accept, change or refuse)

| Threshold (ASS-012 section 7) | Proposal | Basis |
|---|---|---|
| Minimum available RAM | **Fail** if under **2,000 MB for 5 s or more in a row**, or under **1,000 MB in any sample** | The baseline never fell below 3,723 MB. This leaves about 1.7 GB of margin and stays clear of the OOM killer. |
| Maximum VRAM | **6,000 MB** | 1.3 x the flat baseline of 4,556 MB, with 2.1 GB left on the card. |
| Throughput floor | **4.0 decisions/s per stream**, mean of each segment | 11 % under the slowest segment (4.52). Run-to-run noise is about 10 % (ASS-013 section 10). |
| p95 / p99 decision latency | **Cannot be set** (S-2). Proposed **after** per-decision timing is logged: p95 at most 1.25 x and p99 at most 1.6 x the new baseline median. | The segment means do not give a distribution. |
| Missed-decision rate | **Cannot be set** (S-1, S-2). | Against 114 ms the baseline misses nearly every decision, so the interval itself has to be decided first (below). |
| Maximum trainer RSS | **Cannot be set** (S-2). Provisional figure: about 11.5 GB, from the mock deployment of 2026-10-18 (steady 9.2 to 9.6 GB, peak 11.2 GB at a resume). | Not measured in this pilot. |
| Checkpoint and disk allowance | **Cannot be set** (S-2). Provisional: at least 30 GB free on the host, which the driver already checks (`min_free_gb`). | Not measured in this pilot. |

## 4. Recommendation

**Do not open the gate yet.** Freezing now would freeze three numbers and four blanks, which ASS-012 does not allow. Two steps come first, each the owner's decision:

1. **Decide the decision interval (S-1).**
   - **Option a:** rebaseline. Declare the realised interval of about 220 ms (8 streams on this host) as the interval under test, and record that.
   - **Option b:** resize in [ADR-005](../decisions/adr-005-compute-pressure-order.md)'s order (model size, then streams, then stepping rate) until a decision fits in 114 ms. Fewer streams shorten the loop: in Stage C, 2 streams ran at about 12 decisions/s per stream, about 83 ms ([RES-004](../research/res-004-rssm-size-experiment.md)).
2. **Run a second sizing pilot with the missing telemetry.**
   - Per-decision latency kept (for p95, p99 and missed decisions).
   - The trainer's RSS and the run directory's disk use, sampled at 1 Hz alongside the existing sampler.
   - This needs a small change to the resource sampler in `tools/eval_run.sh` and the loop's timing record. It is not built; it waits for the owner's instruction.

With both done, every threshold in section 3 can be filled from measurements. The owner then freezes them by creating `gates/cat_thresholds_frozen` in the campaign root, and this document records the frozen values as a result.
