# Can the policy use a cue after five forced moves?

> **Document control:** ASS-043 · Assurance / experiment protocol · **State:** Registered before training · **Custodian:** Repository maintainer · Revision history: Git.

## 1. Question and implementation plan

The hidden-maze learner in [ASS-042](ass-042-posterior-probabilities-screen.md) could store the cue through its first move. M-1 tests whether the hybrid policy can use the cue when both colours require the same five actions. Use a separately named diagnostic environment, a reference-harness-only decision mask, and the ordinary two-stream training loop. All option columns are unavailable throughout this variant. On steps zero through four only controller slot 2 (native up) is available. At the junction only slots 4 and 5 (left and right) are available; choosing one resolves the trial at that end. The control schedule depends only on trial phase. Colour is evaluator truth.

## 2. Pre-flight and instrumentation

- In both colours a remembering oracle must score +1, a current-frame policy must average within 0.15 of zero over 400 seeds, and junction pixels must match. A visible version supplies the current-frame positive control. Arbitrary proposed corridor moves must produce the same frames and position as five ups for a fixed seed.
- At the actual decision boundary, mask all primitive and option columns outside the phase's allowed set. In the real RSSM observe call verify the executed one-hot for each forced row against slot 2, and check every junction row against the selected left/right slot. Count both colours, each stream, each delay and each observed choice. A missing observation, an extra action, a missing colour or a prefix mismatch invalidates a run.
- Record dry runs at 1,024 decisions per stream for baseline, twin and replace. Require completed tours, per-stream coverage, both outcomes, correct feed mode and evidence that probabilities were used in replace. Before reading the screen require the independent 8,192-decision paid hybrid basic control and the forced-visible positive control. Obtain a cold review, use a fresh immutable tree on the cluster, and record each failure before repair in [ASS-013](ass-013-unattended-test-campaign.md).

## 3. Predictions and decision rule

Three seeds (1–3) for feed off and replace, and off twins 1001–1003. Use the same trainer, GPU and budget of 16,384 decisions per stream as the parent screen. The forced-visible control must score above +0.5 in its last tenth. Reuse the last-tenth episode return and A/A spread rule of ASS-042. Read all three pairs. A favourable seed has a replace-minus-off difference greater than the maximum absolute twin-minus-off gap and replace score above +0.3. Two or more favourable seeds warrant seeds 4 and 5 and their twins. Any claim uses the registered five-seed t-adjusted A/A floor. The three-seed result is a screen.

On kept replace brains run the fixed-walk h probe and its untrained control. Check world-model restoration for the trained reading, cue-frame encoder accuracy at least 0.9, and all 400 walks arriving at the identical junction. If behaviour fails the screen but h exceeds its shuffled floor by 0.10 in two of three brains, investigate how the policy reads h. If h also fails, diagnose cue encoding and recurrent retention before changing the policy. A failed instrument or positive control stops interpretation.

## 4. Related work

[ASS-041](ass-041-latent-memory-cue-tmaze.md) defines the original maze and [ASS-038](ass-038-reward-repair-quick-ab-protocol.md) records the independent Doom budget decision. Slurm array 445 resumed after checking the GPU, NFS, slurmd and gaming state. The two investigations use separate output directories.

## 5. Pre-flight record

Local single-segment plumbing tour observed controller and RSSM rows but failed the training check (one untrained leg). Cold review found the lifelong loop zeroes state on a normal terminal and does not ingest the next reset frame before the first action. A cue shown only on reset could be missed after every episode. Before training, move the hidden colour to the first forced step, verify its pixels at the RSSM encoder input, and read h at the live junction before the choice from the last 400 visits, against a shuffled-label floor. The remaining four prefix frames are neutral. Record the actual variant and per-phase coverage.

The corrected 128-decision-per-stream local tour passed the normal tour check and the new reader. Both colours reached the actual RSSM encoder, every forced action matched its native action and RSSM one-hot, and 42 six-step trials completed. Parent-based stage lint passed on seven files and the A/A seed check passed. The cue and scorer suites passed along with the parent posterior, world-model and campaign regressions.

### 5.1 Independent observations for the live h reading

Before staging the memory report, cold review found that all 21 pairs of terminal trials in the two-stream plumbing run shared a cue. Both streams reset on the same schedule with the same cue seed. Pooling paired rows across cross-validation folds would leak the other stream's cue label into training, and a row-wise shuffle would break the pairing. Retain the last 400 visits as evidence, and use the primary stream's 200 successive junctions for both the live accuracy and its shuffle floor. The native scores still describe actual play on both streams; the experimental replicate is the training seed. The optional confirmation reader also needs the parent tree's power-plan module directly; the parent lacks the later Doom scorer.

The first preflight copy stopped before suite launch: preserving NFS permissions on the local preflight filesystem returned “Operation not supported”. The immutable tree passed its seven-file parent diff. Verify the local copy by SHA-256 before launching the CPU suites. The authoritative final manifest digest starts with `67b43e70a963`; the legacy short receipt was written before manifest regeneration.

### 5.2 Host pre-flight and submission

All 1,212 manifest file hashes matched on the local preflight copy. Detached CPU suites passed on the GPU host: scorer (under one second), maze (8 s), posterior (3 s). Slurm jobs 453–456 run the three dry arms, their score and the trained/untrained replace probe. Jobs 457–459 check paid basic and the forced-visible positive control. Only after those succeed can jobs 460–462 run and score the hidden screen. Jobs 463–464 run the two fixed-walk probes per replace seed and read the primary stream's live memory. Failed dependencies cancel later stages. See the [submission receipt](../../experiments/forced_walk_20261204/queue_receipt_v1.json).
