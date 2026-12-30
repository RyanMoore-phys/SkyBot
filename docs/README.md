# Documentation control and index

**Document ID:** DOC-001  
**Classification:** Repository documentation governance  
**Custodian:** Repository maintainer  
**Status:** Active  
**Revision control:** Git history is the authoritative revision history.

This index defines how the repository's authored documentation is organized,
identified, linked, reviewed, and retained. It is a repository practice inspired
by controlled-document methods; it does not claim compliance with a government
records regime or an external certification standard.

## 1. Authority and scope

The repository contains design intent, implementation references, operational
procedures, research protocols, experimental results, incident records, and
agent instructions. These records do not all have the same authority.

Use the following order when statements disagree:

1. A frozen protocol governs the experiment it names. Its results are reported
   in a separate record and do not silently amend the protocol.
2. Current code and configuration describe implemented behavior. Architecture
   and operations documents explain that behavior, but may lag behind it.
3. A document marked proposed, planned, draft, or unverified describes intent
   only; it is not evidence that a feature exists.
4. Audit, incident, and experiment records remain historical evidence. Later
   corrections should be appended or linked, not silently rewritten into the
   original account.
5. `README.md` is the public entry point. `CLAUDE.md` is the repository's
   agent-facing working and incident record; neither replaces this register.

When a document conflicts with executable behavior, record the discrepancy and
update the document or code in the same change where practical. For an
experiment, preserve the preregistration and make the deviation explicit.

## 2. Document identification and naming

Canonical authored documents under `docs/` use a permanent identifier and a
lowercase kebab-case filename:

```text
<category>-<three-digit-sequence>-<short-description>.md
```

For example, `ops-005-operations.md` has the permanent ID `OPS-005`. The ID is
the stable citation; the title and filename may be clarified, but an assigned
ID is not reused. A move or rename must update this register and all repository
links in the same change.

Repository entry-point names such as `README.md` and `CLAUDE.md` retain their
conventional names. Machine-generated experiment reports retain their
experiment identifiers, timestamps, hashes, and generated naming because those
names carry provenance. They are records, not canonical authored guidance.

## 3. Lifecycle and document control fields

Each controlled document begins with a control line that identifies its ID,
class, lifecycle state, and custodian. Git commits provide the revision history;
no independent approval board, signed release, or version number is implied.

Lifecycle states used in this repository:

| State | Meaning |
|---|---|
| **Active reference** | Maintained guidance for a current design or operating practice; verify time-sensitive steps before use. |
| **In progress** | Implementation or evaluation is underway; completion claims remain bounded by the stated evidence. |
| **Proposed** | Design intent only; not an implementation claim. |
| **Protocol** | Defines a planned or frozen procedure. Changes after results exist must be disclosed. |
| **Record** | Historical audit, report, result, or decision evidence. Preserve its original scope and date. |
| **Register** | A maintained inventory of assumptions, milestones, telemetry, or controlled items. |

Status is descriptive, not an approval. Where the document itself contains a
more specific status, the more specific statement governs.

## 4. Directory map

| Directory | Document class | Intended use |
|---|---|---|
| [`governance/`](governance/) | Roadmaps, objectives, program plans, and audit findings | What the project is trying to do, what is next, and what evidence or decisions constrain it. |
| [`architecture/`](architecture/) | System architecture and design | How components fit together and what is proposed or implemented. |
| [`operations/`](operations/) | Setup, deployment, runtime operations, and monitoring | How to provision, run, and observe the system. |
| [`assurance/`](assurance/) | Protocols, evaluations, audits, and system reports | How claims are checked and what evidence currently supports them. |
| [`research/`](research/) | Research questions, technical proposals, and experiment plans | Why a research direction is being pursued and how it can be falsified. |
| [`foundation/`](foundation/) | Shared foundation design, assumptions, and telemetry registers | Cross-cutting contracts and supporting research infrastructure. |
| [`decisions/`](decisions/) | Architecture decision records | Durable decisions, their context, and consequences. |
| [`security/`](security/) | Security policy and threat model | Security boundaries, handling practices, and vulnerability reporting. |
| [`legacy/`](legacy/) | Superseded or retired records, in the same category subfolders (`legacy/decisions/`, `legacy/assurance/`) | Kept for history. An ID is permanent, so a moved record keeps its name, ID and register row; its state says it is legacy. See also the repository-level [`../legacy/`](../legacy/README.md) for retired files that are not documents. |
| [`../experiments/`](../experiments/) | Preregistrations, generated reports, and experiment records | Immutable or provenance-bearing evidence outputs. |

## 5. Controlled document register

The register is the authoritative lookup for canonical `docs/` documents.
Lifecycle states are intentionally conservative; a `Record` does not mean a
claim is currently true, and an `Active reference` does not certify that every
line has been recently revalidated.

### Governance

| ID | Canonical document | State | Scope |
|---|---|---|---|
| GOV-001 | [Research roadmap](governance/gov-001-research-roadmap.md) | Record / roadmap | Research ladder, claims, evidence status, and strategic direction. |
| GOV-002 | [Next objectives](governance/gov-002-next-objectives.md) | In progress | Near-term work items and their stated completion/evidence state. |
| GOV-003 | [Audit findings](governance/gov-003-audit-findings.md) | Record | Chronological incident and failure findings; retain corrections and retractions. |
| GOV-004 | [Improvement plan](governance/gov-004-improvement-plan.md) | Proposed / in progress | Cross-cutting plan and its staged work. |
| GOV-005 | [Claims and evidence register](governance/gov-005-claims-evidence-register.md) | Register | Material project claims, evidence scope, and limitations. |
| GOV-006 | [Decision record process](governance/gov-006-decision-record-process.md) | Active reference | How durable decisions are recorded and superseded. |
| GOV-007 | [Contributor and change guide](governance/gov-007-contributor-and-change-guide.md) | Active reference | Change, documentation, evidence, and security practices. |
| GOV-008 | [Human-like learning program: motivation](governance/gov-008-human-like-learning-motivation.md) | Proposed | Why SkyBot's learning is being changed, the owner's decisions, candidate work packages, required A/B tests and future documents, and a change log. |
| GOV-009 | [Implementation plan: human-like learning program](governance/gov-009-implementation-plan.md) | In progress (build-only; untested) | Per-difference theory, intended change, explicit code changes, testing and inclusion procedure; schedule, risks and coverage of every recorded difference. |
| GOV-010 | [Relational implementation plan](governance/gov-010-relational-implementation-plan.md) | In progress (build-only; untested) | Second layer built on GOV-009: a relation registry and per-cluster plans to connect the learning blocks as the map does. |
| GOV-011 | [Execution record: block plan](governance/gov-011-execution-record-gov-009.md) | In progress | Package-by-package record of the GOV-009 build (build-only mode): state, files, switches, deviations, tests to run later. |
| GOV-012 | [Execution record: relational plan](governance/gov-012-execution-record-gov-010.md) | In progress | Package-by-package record of the GOV-010 build (build-only mode). |
| GOV-013 | [Categorical system testing plan](governance/gov-013-categorical-system-testing-plan.md) | Proposed execution plan; scope confirmed | Functional groups, within-group coherence, cross-group boundaries, readiness gates and serialized host schedule. |
| GOV-014 | [Corrective plan after the AB-00 interim analysis](governance/gov-014-corrective-plan-after-ab00.md) | Approved by owner 2026-10-22; documents revised before any change; execution recorded in section 10 | Source diversity (WP-6), repairs to the intrinsic-signal findings F-13 and F-04, and a fresh-control arm; tests and queue changes. |
| GOV-015 | [Corrective plan for the categorical-harness findings and the host contract-tier failures](governance/gov-015-corrective-plan-categorical-findings.md) | Owner instruction 2026-10-23; plan written, execution recorded in section 9 | Fixes for 24 open findings of ASS-014 (guards, latches, persistence, wrong behaviour), the host contract-tier triage, the new tests, predictions. |
| GOV-016 | [Implementation plan: predictive-coding core versus the RSSM (WP-20)](governance/gov-016-predictive-coding-core-plan.md) | Owner instruction 2026-10-25; built, nothing run; tests queued on `main` | Second selectable latent core, the pilot gate, the A/B, queue, predictions. |
| GOV-017 | [Containerization, Kubernetes and AIOps proposal](governance/gov-017-cluster-and-aiops-proposal.md) | Proposed | Owner requirements, document map, scope, risks and unresolved inventory for the cluster program. |
| GOV-018 | [Cluster and AIOps implementation plan](governance/gov-018-cluster-and-aiops-implementation-plan.md) | In progress; local implementation authorized | Phased work packages, owner-led installation, migration, release gates and completion criteria; local results in ASS-022. |
| GOV-020 | [RSSM experiment program: all recommendations from the two reviews](governance/gov-020-rssm-experiment-program.md) | Built and queued | Fifteen isolated packages; grouped controls reduce the conditional schedule to ~477 h; host receipts, no promotion. |
| GOV-019 | [Implementation plan: world-model objective repair, latent-prediction target and structured latents (WP-21 to WP-29)](governance/gov-019-world-model-objective-and-structure-plan.md) | Proposed; plan only, nothing built or run | Seven switchable packages: KL repair, JEPA-style target, settling on it, learned precision, time hierarchy, agency and object measurements; order, predictions, owner decisions. |
| GOV-021 | [Implementation plan: repairing the learning loop (WP-30 to WP-61)](governance/gov-021-learning-loop-repair-plan.md) | In progress; first instruction built and queued, no result | Measure every link, then repair in dependency order: instruments, rate control, truthful imagination, policy signal, persistence, novelty, sleep, causality, goals, memory; files, switches, suites, order and owner decisions. |
| GOV-022 | [Lifelong memory: implementation plan and record](governance/gov-022-lifelong-memory-plan.md) | Built behind default-off switches; local suites pass; queued on `main`, no result | The five ways to keep the whole life in the world model's replay: a compressed disk store, tiers with a batch share, reservoir and informative retention, and a latent archive; files, defects found while building, costs and owner decisions. |
| GOV-023 | [Compute throughput: implementation plan and record](governance/gov-023-compute-throughput-plan.md) | CP-1, CP-7, CP-8a built behind default-off switches; queued on `main` (revision 11b); no result; no default changed | Make each decision and world-model update cheaper on the same host: a compute bench, telemetry off the acting thread, batched scout terms, CUDA-graph acting, pinned prefetch, a compiled RSSM loop, a compressed ring, the process split with deferred-exact curiosity, V-trace, wider imagination and a synchronous Doom arm; why the world model's structure is not changed. |
| GOV-024 | [Learning forever: the six gaps, plan and record](governance/gov-024-lifelong-learning-gaps-plan.md) | Items 1, 3, 5 built and tested locally behind default-off switches or as tools; nothing staged; no default changed | The owner's end goal (an agent that learns forever in any environment) and the remaining gaps: the inverted learning-progress gate (IMP-21), a lifelong scorecard with plasticity by position, power planning (unanimity loses power with seeds), whole-world-model plasticity measurement and remedies; proposed stages, predictions and the owner's decisions. |
| GOV-025 | [Human-like long-term memory: consolidation, protection and skills, plan](governance/gov-025-human-like-long-term-memory-plan.md) | Step 1 (measures and the replay-mix experiment) built and queued 2026-11-07; later packages plan only | Why a toured brain learns a new game worse (a local 2 x 2: the replay's mix of old games, not the weights), and the plan for human-like memory: instruments, a new-data share, sleep on rising error, synaptic consolidation, fast and slow learners, kept skills (gated), with order, gates and the owner's decisions. |
| GOV-026 | [Object-centric dynamics alongside the latent: plan and record](governance/gov-026-object-centric-latent-dynamics-plan.md) | OC-1 built behind default-off switches; suite passes locally; queued on `main`; no result | The end state (RSSM latent for the scene, slots for objects, both learned), phases OC-1 to OC-6, what OC-1 changes file by file, and the record of building it. |
| GOV-027 | [One long continuous run with evaluation-only checkpoints: plan and record](governance/gov-027-continuous-run-plan.md) | Built; staged on `main` as revision 22; dry run and 7-day run queued; no result | The run, the pre-registered promotion rule, the checkpoints C1 to C9 and I1, the daily held-out probe, the node2 test week, and the change-preflight discipline. |
| GOV-028 | [Simple world to Doom: MEM-1 transfer A/B, the replay fix, and MEM-1 on in the continuous run](governance/gov-028-simple-to-doom-transfer-and-replay-fix.md) | Built; pre-flighted; predictions registered; no result | Three ViZDoom training scenarios as games, the simple-to-Doom transfer A/B of MEM-1 + MEM-1b, the replay fix (margin 0 + tail guard) and its A/B, and rule v2 of the continuous run's switches. |
| GOV-029 | [Implementation plan from the ASS-033 audit](governance/gov-029-implementation-plan-from-ass-033.md) | Proposed; nothing built | Owner decisions D-1 to D-5 and packages IP, ST, OP, OB, PG, PR that follow from ASS-033, with contracts, gates and order. |
| GOV-030 | [Implementation plan: from today's SkyBot to affective memory and learning](governance/gov-030-affective-learning-implementation-plan.md) | Proposed; nothing built | Phases 0 to 10 (foundations, curriculum floor, appraisal, event memory, use, boundaries, rumination, modulation, helplessness, teacher, integration), packages AF-00 to AF-30, gates G0 to G9, owner questions Q-1 to Q-6. |
| GOV-031 | [Lifelong-learning fixes 1 to 6](governance/gov-031-lifelong-learning-fixes.md) | Built 2026-11-16 behind default-off switches; queued | Per-window reconstruction balance, batches balanced by look, a slow teacher, savings on revisit, a learned context state, and SkyBot's own predicted-life signal as reward. |
| GOV-032 | [The fast learner: an episodic controller that acts directly](governance/gov-032-fast-learner-plan.md) | FL-1 built behind a default-off switch | Memory of (situation, action, felt outcome), values from experience, relative recall, earned trust, PPO through the explore channel; FL-2 to FL-4 planned. |
| GOV-033 | [Training memory: a world-model trainer that remembers what helped](governance/gov-033-training-memory-plan.md) | Proposed; nothing built; deferred until the reward issue (ASS-037 sections 3.4 and 3.5) is resolved | IMP-50 to IMP-53 from RES-015: held-out error by learned situation kind, a training ledger, a learned replay mix, and that history carried with the brain; switches, hooks, order, gym-tour tests and predictions P-TM-1 to P-TM-8. |
| GOV-034 | [A reference learner on every rung: verifying the foundation against a known-good PPO](governance/gov-034-reference-anchored-foundation-ladder.md) | Adopted 2026-12-06; reference PPO built (contracts pass); R0 registered and queued | A single-file reference PPO (SB3's recipe) beside SkyBot on every rung (maze, basic, defend_the_center, hidden-cue maze, a continual sequence); the reference is a comparison, not a target; on-track rules (learns, holds, not 4x slower); R0 validates it against SB3. |
| GOV-036 | [Working memory: a policy LSTM trained by reward, from reference to default](governance/gov-036-working-memory-plan.md) | Planned 2026-12-10; L0 running | Why SkyBot stores the cue but does not use it; the `policy.memory: lstm` switch; ladder L0 reference, L1 build, L2 screen, L3 no harm, L4 claim, L5 beyond the maze; default-on rule; review of the other switches still off (`policy.arch` first). |
| GOV-037 | [WM2: rebuilding SkyBot's world model after the infant mind](governance/gov-037-world-model-rebuild-plan.md) | Adopted 2026-12-16; P0 to P2 done, WM2 is the default; body track running | The target (T1-T8), the changes C-0..C-10 with benefits, costs and reasons, paths not taken, phases P0-P7 with gates and timeline, the re-verification inventory, risks, many-tests-per-run compute plan. |
| GOV-038 | [Learning without a mountain of experience: planning, early infancy, hierarchy, novelty and hidden objects](governance/gov-038-learning-efficiency-plan.md) | Adopted 2026-12-20; reaching by imagining met (3.8.3); sight is the open problem, current queue in 3.15 | The owner's 2026-12-20 decisions: self-pretraining on SkyBot's own worlds (early infancy), planning with curiosity goals, a world-model hierarchy, novelty versus violation, hidden-object memory; steps P-A..P-F with gates; P-A plan-to-reach and P-B early infancy at scale registered. |
| GOV-039 | [Looking back: how SkyBot learns causes that are further away than its lesson](governance/gov-039-looking-back-plan.md) | Adopted 2026-12-23; LB-1 to LB-3 passed; LB-4: the link is learned from the true cause (2 of 3), not from its own guesses (1 of 3); long studies collapse (8.22) | A diary of the whole life on disk, open questions, comparison with times it went normally, stitched lessons with a true time gap, trying it out, sleep; truthfulness rules; storage and deletion; tests LB-1 to LB-7 with gates and controls, LB-4 decides. |
| GOV-040 | [Ready for birth: the safeguards, the gate and the freedom steps of SkyBot's permanent brain](governance/gov-040-ready-for-birth-plan.md) | Adopted 2026-12-24; to be built just before the birth; G1 to G3 pass in software | Whole saves, pause at any time, automatic pause, 12-hour backups with a USB copy kept elsewhere, security; gate G1 to G10; freedom steps F0 to F4 as trust is earned. |
| GOV-041 | [The largest goal: consciousness, and the baselines SkyBot would have to reach](governance/gov-041-consciousness-indicator-baselines.md) | Adopted as the largest goal 2026-12-29; step 2 read 2026-12-29 (ASS-050); nothing built | The 14 indicator properties of Butlin, Long et al. (2023); when one counts as reached; SkyBot's standing on each; what would have to change, in order; the owner's decisions on the name, on throwaway brains and on what comes before the birth. |
| GOV-035 | [The developmental curriculum: from a physical world to games and robots](governance/gov-035-developmental-curriculum.md) | Adopted 2026-12-06 (ADR-015); S0's reliability item closed; D0 read; body first, reaching under way | Stages S0 (foundation), D0 physical expectation, D1 contingency and play, D2 infant body, D3 locomotion, D4 objects as means, D5 games, D6 robots; rules, references, entry gates; the build plan (MuJoCo installed, MIMo verified on paper, D0 design). |

### Architecture

| ID | Canonical document | State | Scope |
|---|---|---|---|
| ARC-001 | [Architecture](architecture/arc-001-architecture.md) | Active reference | Main learner topology, subsystems, reward structure, actions, and configuration. |
| ARC-002 | [Flow maps](architecture/arc-002-flow-maps.md) | Active reference | Current data and control paths, tied to observed implementation. |
| ARC-003 | [General infrastructure](architecture/arc-003-general-infrastructure.md) | Mixed: implemented and proposed | Infrastructure rationale and implementation ledger; use its per-item status. |
| ARC-004 | [Universal games](architecture/arc-004-universal-games.md) | In progress | Shared agent and game-adapter design; live-host claims are explicitly bounded. |
| ARC-005 | [Game onboarding standard](architecture/arc-005-game-onboarding-standard.md) | In progress (built, untested) | The game interface and evaluator-side detector a new game supplies, the shared environment contract and both timing styles, and the evaluator-isolation rule. |
| ARC-006 | [Relation registry](architecture/arc-006-relation-registry.md) | In progress (built, untested) | Each line of the owner's map as a switchable, measured channel `rel.<FROM>.<TO>`; generated map copy, conformance report, dead-wire alarm and evaluator-leakage guard. RW-8 adds representation metrics, RW-9 peer diagnostics, RW-11 skill diagnostics, and RW-14 context-width telemetry. |
| ARC-007 | [Cluster platform](architecture/arc-007-cluster-platform.md) | Proposed | Existing GPU and CPU nodes, placement, resource envelopes, networking and availability limits. |
| ARC-008 | [Training run lifecycle](architecture/arc-008-training-run-lifecycle.md) | Proposed | Run contract, exclusive GPU admission, priority at checkpointed boundaries and world lifecycle. |
| ARC-009 | [AIOps observation and budget](architecture/arc-009-aiops-observation-and-budget.md) | Proposed | Read-only observation, token limits, separate type credentials and shared USD 20 monthly budget. |
| ARC-010 | [Target structure of the learning loop](architecture/arc-010-target-learning-loop.md) | Proposed | Intended wake and sleep structure, processes, what stays, compatibility; not the implemented system. |
| ARC-011 | [Target structure of affective memory and learning](architecture/arc-011-affective-learning-architecture.md) | Proposed | Parts, inputs, outputs, attachment points and switches of appraisal, event memory, recall, boundaries, rumination, modulation, helplessness remedies and the teacher. |

### Decisions

| ID | Canonical document | State | Scope |
|---|---|---|---|
| ADR-001 | [One shared brain for universal games](decisions/adr-001-shared-universal-brain.md) | Accepted | One shared policy and world model across supported games. |
| ADR-002 | [Evaluator state is not a learning input](decisions/adr-002-evaluator-state-is-not-a-learning-input.md) | Accepted | Keep privileged engine state outside learning inputs and targets. |
| ADR-003 | [Preserve legacy brain isolation](legacy/decisions/adr-003-preserve-legacy-brain-isolation.md) | Superseded on this branch (ADR-004) | Keep legacy Minecraft state separate from the universal path. |
| ADR-004 | [Retire the legacy brain on this branch](decisions/adr-004-retire-the-legacy-brain-on-this-branch.md) | Accepted | The universal brain is the only target on this branch; legacy compatibility is out of scope. |
| ADR-005 | [Order of response when a change needs more compute](decisions/adr-005-compute-pressure-order.md) | Accepted | Reduce model size first, then streams, then stepping rate; thresholds still to define. |
| ADR-006 | [Parallel streams may observe one another](decisions/adr-006-streams-may-observe-one-another.md) | Accepted | Peer observation is permitted within ADR-001 and ADR-002; mechanism undecided. |
| ADR-007 | [Two selectable world-model cores until a comparison decides](decisions/adr-007-two-selectable-world-model-cores.md) | Accepted | The RSSM and the predictive-coding core both stay in the tree until WP-20 returns. |
| ADR-008 | [Cluster orchestration and observer boundary](decisions/adr-008-cluster-orchestration-and-observer-boundary.md) | Proposed | Kubernetes orchestration choices, alternatives and read-only AIOps authority. |
| ADR-009 | [World-model objective and structure changes are selectable options](decisions/adr-009-world-model-changes-are-selectable-options.md) | Proposed | Each change is a default-off key; defaults change only after a pilot and a five-seed A/B; the pixel decoder stays; anti-collapse is required. |
| ADR-010 | [Learning evidence is read bottom-up](decisions/adr-010-learning-evidence-is-read-bottom-up.md) | Accepted | Ladder of evidence, behaviour hours follow lower evidence, a falsifier must be able to fail, one bundled test allowed. |
| ADR-011 | [Innate capacities and the diagnostic reward exception](decisions/adr-011-innate-capacities-and-diagnostic-reward.md) | Accepted | Test for allowed built-in capacity under learned-not-declared, a ruling on self-preservation, and a discarded-brain exception to ADR-002 for the positive control. |
| ADR-012 | [Affective memory: what SkyBot remembers, how it feels, and how boundaries are treated](decisions/adr-012-affective-memory-principles.md) | Accepted | The owner's fifteen rulings of 2026-11-11: appraisal from own models, memory as cause/context/effect/feeling, recall by objects, working memory across death, curriculum. |
| ADR-013 | [A teacher outside the brain: help that suggests, never states](decisions/adr-013-teacher-help-path.md) | Accepted | Bounded exception: suggestions and pointing only, native form, time-based wait, tapering, learned asking, no paid API, anti-conditioning, help-off evidence. |
| ADR-014 | [Two learning systems: a fast learner that acts directly](decisions/adr-014-two-learning-systems.md) | Accepted | A hippocampus-like fast learner (no gradients, values from experience, earned trust) in front of the gradient-trained slow learner; PPO stays as the slow habit learner; amends GOV-030 AF-14 and AF-15. |
| ADR-016 | [No weights written by a language model in a SkyBot brain](decisions/adr-016-no-llm-written-weights-in-skybot.md) | Accepted (owner, 2026-12-10) | A SkyBot brain never starts from or is edited towards weights an outside model wrote (LLM "weight-space programming", distillation of outside knowledge); only a far-future throwaway benchmark brain may test it. Why: learned not declared, clean measurements, lifelong plasticity, evolution passes rules not knowledge; instinct comes from structure, the body and SkyBot's own early experience. |
| ADR-017 | [A new world model for SkyBot: objects, abstract prediction, learned from its own experience](decisions/adr-017-world-model-rebuild.md) | Accepted (owner, 2026-12-16) | WM2 replaces the RSSM world model (D0b: novelty, not physics): object slots, abstract multi-step prediction, blurry-to-sharp vision, action-conditioned, per-object surprise, events, touch. Default as soon as built; `rssm_v1` the control only; gates per step; everything built on the old model re-verified or retired; no old brain carries over; learning-progress drive approved. |
| ADR-018 | [The care of SkyBot's permanent brain](decisions/adr-018-care-of-the-permanent-brain.md) | Accepted (owner, 2026-12-24); rules of care adopted | Utmost care from the permanent brain's first day; five signs (carries over, keeps, learns faster with age, grows with its world, recognises itself) after which SkyBot is treated as, and called, the closest digital being to conscious; what that does not prove; the rules on pausing, copying, deleting, changing, hardship and freedom. |
| ADR-015 | [Human Artificial Intelligence: SkyBot follows the path of human development](decisions/adr-015-human-artificial-intelligence-developmental-path.md) | Accepted (owner, 2026-12-06) | The mission and defined path: create a human mind from code; worlds built on how infants learn (MuJoCo physics, infant bodies), rising to games and robots; one brain throughout; games are benchmarks until then. |

### Security

| ID | Canonical document | State | Scope |
|---|---|---|---|
| SEC-001 | [Security policy and threat model](security/sec-001-security-policy.md) | Active reference | Repository security boundaries, handling, and vulnerability reporting; reviewed 2026-12-03 for the public repository. |
| SEC-002 | [Cluster and AIOps threat model](security/sec-002-cluster-and-aiops-threat-model.md) | Proposed | Trust boundaries, identities, permissions, disclosure controls and incident response. |

### Operations

| ID | Canonical document | State | Scope |
|---|---|---|---|
| OPS-001 | [CI setup](operations/ops-001-ci-setup.md) | Active reference | Self-hosted CI setup and security assumptions; the repository public again since 2026-12-03, and the CI repair of that day (dated notes). |
| OPS-002 | [Game server](operations/ops-002-game-server.md) | Active reference | External Minecraft server setup and connectivity. |
| OPS-003 | [MineRL build](operations/ops-003-minerl-build.md) | Active reference | MineRL provisioning and build failure diagnosis. |
| OPS-004 | [Monitoring](operations/ops-004-monitoring.md) | Active reference | Metrics stacks, dashboards, and extension. |
| OPS-005 | [Operations](operations/ops-005-operations.md) | Active reference | Runtime procedures, status, recovery, and backups. |
| OPS-006 | [Replication guide](operations/ops-006-replication.md) | Active reference | Reprovisioning from clean machines. |
| OPS-007 | [Runner mini](operations/ops-007-runner-mini.md) | Active reference | Self-hosted runner deployment on the Linux Mac mini. |
| OPS-008 | [Host access](operations/ops-008-host-access.md) | Active reference | How to reach `main`, where each value lives (never in the repository), what to ignore as stale, and what to do when a connection fails. |
| OPS-009 | [Cluster delivery and operations](operations/ops-009-cluster-delivery-and-operations.md) | Proposed | Trusted CI submission, campaign handoff, daily operation, maintenance and rollback. |
| OPS-010 | [Cluster storage and recovery](operations/ops-010-cluster-storage-and-recovery.md) | Proposed | Durable state, retention, backup, restoration and failure procedures. |
| OPS-011 | [Owner-led Kubernetes installation](operations/ops-011-owner-led-kubernetes-installation.md) | Proposed | Staged command companion, prerequisites, expected checks and stop conditions for owner execution. |
| OPS-012 | [Slurm cluster](operations/ops-012-slurm-cluster.md) | Active | The three-node Slurm cluster and its NFS share for CPU harness waves, one Slurm job per seed, the pre-flight rule, and the owner's steps to add `main`. |

### Assurance and evidence

| ID | Canonical document | State | Scope |
|---|---|---|---|
| ASS-001 | [Continuous-control ablation](legacy/assurance/ass-001-ablation-continuous-control.md) | Record | Reported developmental-machinery ablation on Hopper-v4. |
| ASS-002 | [Action-stall audit](assurance/ass-002-action-stall-audit.md) | Record | Historical diagnosis and subsequent recovery account. |
| ASS-003 | [Policy-learning protocol](assurance/ass-003-policy-learning.md) | Protocol / in progress | Preregistered policy-learning diagnosis and evaluation. |
| ASS-004 | [System report](assurance/ass-004-system-report.md) | Record | Dated system status summary with links to detailed records. |
| ASS-005 | [Testing plan](assurance/ass-005-testing-plan.md) | Protocol | Verification plan for the foundation machinery. |
| ASS-006 | [Real-time action-lag incident](assurance/ass-006-realtime-action-lag-incident.md) | Record | Real-time transitions paired with the wrong action; contributing defects, fixes, and verification status. |
| ASS-007 | [Adaptability evaluation protocol](assurance/ass-007-adaptability-evaluation-protocol.md) | Protocol (draft, not frozen) | The program's main metric (adaptability by owner-set checkpoints) and the five-seed, one-hour evidence standard. |
| ASS-008 | [Branch documentation audit](assurance/ass-008-audit-adjustments-branch.md) | Record | A reviewer's audit of the branch's documentation and plan: issues and questions, 2026-10-21. |
| ASS-009 | [Audit response: Adjustments branch](assurance/ass-009-audit-response-adjustments-branch.md) | Record | Disposition of each finding in the branch documentation audit, what was changed, and what the owner must decide. |
| ASS-010 | [Current system limitations](assurance/ass-010-current-system-limitations.md) | Record | Dated baseline of what the system could not do on 2026-10-21, with the evidence for each limitation. |
| ASS-011 | [Main evaluation readiness and run record](assurance/ass-011-main-evaluation-readiness.md) | Doom A/A development calibration running on `main` | Records Doom held-out-map evaluation setup, AB-00 schedule, and results. |
| ASS-012 | [Categorical system testing protocol](assurance/ass-012-categorical-system-testing-protocol.md) | Draft template; harness built, first run recorded in ASS-014; no category run frozen under it | Integration contracts, boundary/fault scenarios, resource criteria and reporting; complements A/A and T1/T2. |
| ASS-013 | [Unattended test campaign](assurance/ass-013-unattended-test-campaign.md) | Record; installed on `main` and running | The queue that runs A/A, tests, pilots, T1/T2 A/Bs and categorical tests with no operator; its rules and escapes. |
| ASS-014 | [Categorical harness first-run findings](assurance/ass-014-categorical-harness-first-run-findings.md) | Record; no finding fixed | The 28 defects and design gaps the categorical harness found in its first run, with evidence and the consequences for the queued runs. |
| ASS-015 | [AB-00 Doom A/A interim analysis](assurance/ass-015-ab00-interim-analysis.md) | Record; interim, AB-00 still running | Sixteen finished A/A runs: operational health, learning signals, why the checkpoint metric is empty, the noise floor that exists, and recommended structural changes. |
| ASS-016 | [AB-00 final result and the fresh-control comparison](assurance/ass-016-ab00-final-and-fresh-control.md) | Record; AB-00 complete, fresh control complete | Twenty A/A runs and ten fresh-control runs: no transfer visible on the held-out maps, the ten-pair noise floor, and what it means. |
| ASS-017 | [Host test stages and two queue incidents](assurance/ass-017-host-test-stages-and-queue-incidents.md) | Record; contract tier re-queued, five suites unexplained | First host run of the unit and contract tiers (13 red suites classified), the latch that blocked every A/B, and the restart hazard. |
| ASS-018 | [Campaign progress check, 23 October 2026](assurance/ass-018-campaign-progress-2026-10-23.md) | Record; queue running, no behavioural result yet | Queue state, WP-6 coverage pass, contract tier second run (9 red), categorical harness first complete run, time left. |
| ASS-019 | [Predictive-coding core versus the RSSM: comparison protocol](assurance/ass-019-predictive-coding-core-comparison-protocol.md) | Protocol; pre-registered, no result yet | Pilot gate, same-snapshot A/B, measures, decision rules, limits. |
| ASS-020 | [Recent changes: static implementation and documentation audit](assurance/ass-020-recent-changes-static-audit.md) | Record; runtime unverified | Source-only audit of PC, evaluation gating, consolidation, launch migration and documentation; no tests run. |
| ASS-021 | [Cluster and AIOps acceptance plan](assurance/ass-021-cluster-and-aiops-acceptance-plan.md) | Proposed protocol; not frozen, not run | Requirement-linked infrastructure, scheduling, security, budget, recovery and performance validation. |
| ASS-022 | [Cluster implementation findings](assurance/ass-022-cluster-implementation-findings.md) | In progress; local checks passed, live infrastructure unverified | Implemented components, quick test results, limitations and numbered follow-up tasks after GOV-018. |
| ASS-023 | [World-model changes: pilot and A/B protocol](assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md) | Proposed protocol; thresholds not frozen, not run | Common gates W0-W5, per-package measures, stage-2 shape, decision rules. |
| ASS-025 | [RSSM experiment program: preregistered comparison and adoption protocol](assurance/ass-025-rssm-experiment-protocol.md) | Authorized; no results | Controls, falsifiers and multi-package inference; Amendment 1 adds grouped controls/futility and benchmarked offline concurrency. |
| ASS-026 | [RSSM experiment implementation: findings and outstanding host evidence](assurance/ass-026-rssm-experiment-implementation-findings.md) | Record; host evidence pending | Fifteen implemented packages, corrections, local checks, queue receipt and adoption follow-up. |
| ASS-024 | [Descriptive re-scoring of the completed A/Bs, and why their checkpoint records are empty](assurance/ass-024-descriptive-rescoring-of-completed-ab-runs.md) | Record; descriptive, no claim | Counts recovered from the runs' logs for all 17 finished A/Bs against the A/A noise; the shared-baseline artefact; what five seeds can see; corrections made; open decisions. |
| ASS-027 | [Learning ladder: measures, gates, predictions and proposed instrument](assurance/ass-027-learning-ladder-protocol.md) | Protocol; in force, no result yet | Eight rungs, 22 measures, gates, cost rules, pre-registered predictions, a proposed reachable instrument, and proposed stages. |
| ASS-028 | [Learning review: verified findings and queue actions](assurance/ass-028-learning-review-findings-and-queue-record.md) | Record; behaviour stages held, no learning result | Evidence and location of each finding, check of the second review's citations, the stop taken and the one refused, disposition of every stage family. |
| ASS-029 | [Brain portability across environments: protocol](assurance/ass-029-brain-portability-across-environments.md) | Results 1 to 3; repeated on `main` (`port_20261104_*`) | One saved brain shifted unchanged across six small gym games played from pixels: one learning process, one brain shape, lossless shift, continuity, vertical scale, descriptive transfer. Owner-authorised run on a rented VM. |
| ASS-030 | [Lifelong memory: test protocol and predictions](assurance/ass-030-lifelong-memory-protocol.md) | Pre-registered; local contracts pass; `main` stages queued | Contracts for each part of the lifelong memory, and eight forgetting arms on `main` (an overflowing ring against the memory's parts) with predictions and reading rules. |
| ASS-031 | [Categorical sizing pilot: results and proposed thresholds](assurance/ass-031-categorical-sizing-results-and-proposed-thresholds.md) | Proposed; gate `cat_thresholds_frozen` closed | The `cat_sizing` measurements, a proposed value for each ASS-012 resource threshold, and why four cannot be set yet (the baseline misses its decision interval; latency, RSS and disk were not recorded). |
| ASS-032 | [Object-centric dynamics: test protocol and predictions](assurance/ass-032-object-centric-dynamics-protocol.md) | Predictions registered; no result yet | The OC-1 stages on `main` (suites, cost bench, 3,000-step pilot, dry run), measurements M-1 to M-5, predictions P-OC-1 to P-OC-8, decision rules. |
| ASS-033 | [Audit of recent work (revisions 14 to 23c): configuration, documents, code and goals](assurance/ass-033-audit-of-recent-work-2026-11-09.md) | Record; read-only audit | Findings A-01 to A-12 (instrument confounds in the queued A/Bs, claim-rule alpha and power, 7-day run restart risk, goal drift) and 26 suggestions. |
| ASS-034 | [Evaluation protocol for affective memory and learning](assurance/ass-034-affective-learning-evaluation-protocol.md) | Protocol; written before any build | Instrument validation on truth worlds, behaviour and lifelong measures, gate criteria, the adapted teacher A/B (untaught, taught, placebo, A/A) and anti-conditioning predictions. |
| ASS-035 | [Protocol and predictions for the lifelong-learning fixes](assurance/ass-035-lifelong-fixes-protocol.md) | Protocol; written before any stage ran | The lifelong wave (7 arms, 4 measures, revisits) and the emotion wave (pain and fear against measured, 10 seeds), the dry run, predictions P-F1 to P-F6. |
| ASS-036 | [Protocol and predictions for the fast learner](assurance/ass-036-fast-learner-protocol.md) | Protocol; written before any wave ran | Contracts A to I, the truth-world wave (avoidance, one-shot signature, approach, revisit, superstition, cost), predictions P-FL-1 to P-FL-6. |
| ASS-037 | [Cold audit of the default path, and the reference test](assurance/ass-037-default-path-audit-and-reference-test.md) | Audit read; reference test running | Findings AU-01 to AU-12 on the switches-off path; Stable-Baselines3 PPO against SkyBot on standard ViZDoom scenarios. |
| ASS-038 | [Reward repair: quick A/B protocol](assurance/ass-038-reward-repair-quick-ab-protocol.md) | Protocol and results: quick A/B read 2026-11-29; `defend_the_center` screen read 2026-11-30 (no reward variant beats the default; emotion pay worse); section 4.6 (read 2026-12-03): the map's A/A floor is 18 decisions / 1.67 score at 16,384 decisions, too wide for the screened effects; next actions D-1 and D-2 in 4.7 | RF-0 and three reward terms (E3B novelty, emotion as pay, progress in control) behind default-off switches; an 8-arm, 5-seed conv-policy A/B on two ViZDoom scenarios with predictions P-RW-1 to P-RW-8. |
| ASS-039 | [Progress and error review, November 2026](assurance/ass-039-progress-and-error-review-2026-11.md) | Record; read-only review, not independent | Whether SkyBot progressed toward its end goal from late October to 29 November 2026; a catalogue of the month's defects by kind and cost; six ranked causes (above all, no positive control until 26 November); signs of promise; proposals R-1 to R-6, not built. Written for readers outside the project. |
| ASS-040 | [Learned replay mix (IMP-50, smallest version): build, pre-flight and screen](assurance/ass-040-learned-replay-mix-screen.md) | Protocol and result, 2026-11-30; no claim for the learned mix (the shuffled falsifier matches it); futility stop | GOV-033 IMP-50 in its smallest form: a bandit picks MEM-1's new-data share per world-model block from held-out gain; screened on the MEM-1 harness (CliffWalking) against the control, an A/A twin and MEM-1 at 50 %; predictions P-IM-0 to P-IM-4; the cold review's findings and the pre-flights. |
| ASS-041 | [Does the world model's latent give the policy memory? The cue T-maze screen](assurance/ass-041-latent-memory-cue-tmaze.md) | Protocol and result, 2026-12-01; the latent gives no usable memory at 4,096 decisions (P-M3 not met) | A new minimal memory task (a cue seen once, a choice after a delay) run through the positive control's harness; `hybrid` with and without the latent, cue visible or hidden, an A/A twin; budget set by a calibration run; predictions P-M0 to P-M4. |
| ASS-042 | [Does the cue reach h if the GRU is given the posterior's probabilities? The feed_probs screen](assurance/ass-042-posterior-probabilities-screen.md) | Protocol and result, 2026-12-02; P-F3 not met in either arm (1 of 3 seeds each learns the hidden maze); `replace` puts the cue in h; section 7 (own-path probe, read 2026-12-03): the first learner writes the cue into its own actions and h integrates them (memory through behaviour); next actions M-1 to M-3 in 7.3 | `world_model.feed_probs` (off \| add \| replace, default off): the GRU gets the categorical probabilities as well as, or instead of, the sample; screened on the hidden-cue T-maze against the ASS-041 section 8 wave, with h-probes; predictions P-F0 to P-F3. |
| ASS-043 | [Can the policy use a cue after five forced moves?](assurance/ass-043-forced-walk-memory-screen.md) | Registered 2026-12-04 | Forced-walk memory screen, decision-mask and RSSM action checks, dry runs and claim rule. |
| ASS-044 | [D0: does SkyBot's world model come to expect physics by watching?](assurance/ass-044-d0-physical-expectation.md) | Registered 2026-12-06 before any run | GOV-035 stage D0: five violation-of-expectation event pairs in MuJoCo seen first person; the world model watches possible clips only; surprise = KL(posterior||prior) at the onset; pass if VoE rate >= 0.70 and >= 0.20 over untrained in 2 of 3 seeds; untrained and pixel-change references. |
| ASS-045 | [D0b: is D0's surprise physics, or surprise at the never-seen?](assurance/ass-045-d0b-novelty-control.md) | Registered 2026-12-15 before any probe | ASS-044 option (b): for permanence, support and gravity a possible-but-never-watched twin that ends like the impossible clip; D0's kept brains probed impossible vs novel, untrained and A/A references; physics if P >= 0.70 and >= 0.20 over untrained and A/A in 2 of 3 seeds. |
| ASS-046 | [WM2 reference bench: which world-model design learns infant physics from SkyBot's own clips?](assurance/ass-046-wm2-reference-bench.md) | Registered 2026-12-16 before the screen | GOV-037 P1: `pixel`, `latent`, `slots`, `slotlat` from scratch on D0 clips x 3 seeds; D0b, D0 VoE and a hidden-object probe (colour, speed) read at six steps of each run; instrument validated on raw pixels; decision rule for P2. |
| ASS-047 | [What can change SkyBot's policy or rewards: the list before the permanent brain is born](assurance/ass-047-what-can-change-the-policy.md) | Read 2026-12-21 (no setting changed then); six groups switched off by default 2026-12-29 (section 8.1); `basic` passes with them off 2026-12-30 (8.3.1) | Every reward term, scaler, weight-update path and action source under WM2, with measured shares; findings on learning progress, the imagination bonus, skill copies and the policy reset rule; proposed birth set B-1 to B-8. |
| ASS-048 | [SkyBot audit of sight, lesson stability and the curiosity tests](assurance/ass-048-skybot-audit-2026-12-28.md) | Scoring and replay repaired 2026-12-28; its queue replaced by GOV-038 3.15 | Retained reach and play results, replay reconstruction, scoring defects and checks before accepting the curiosity tests. |
| ASS-049 | [SkyBot learning audit and proposed experiments](assurance/ass-049-skybot-learning-audit-2026-12-29.md) | Audited 2026-12-29, proposals only | Overnight WM2 outcomes, reproduced scoring defects, sensory input routing, checkpoint risks and a staged test plan for vision, memory and behaviour. |
| ASS-050 | [Four consciousness indicators, asked of brains already kept](assurance/ass-050-indicators-on-kept-brains.md) | Read 2026-12-29: AE-2 shown; RPT-1, HOT-1, HOT-4 not shown | GOV-041 step 2: recurrence, top-down seeing, embodiment and a space of qualities, asked of five opened-eye lives beside their newborns and two blind brains; bars, void rule and what each outcome changes. |

### Research

| ID | Canonical document | State | Scope |
|---|---|---|---|
| RES-001 | [Central behavioral problem and plan](research/res-001-central-behavioral-problem-and-plan.md) | Proposed | Action-credit diagnosis, proposed changes, and evidence gates. |
| RES-002 | [Perspective learning](research/res-002-perspective-learning.md) | In progress | Learning spatial structure from motion and visual observations. |
| RES-003 | [Plurality roadmap](research/res-003-plurality-roadmap.md) | In progress | Phased work toward richer observation structure. |
| RES-004 | [RSSM size experiment](research/res-004-rssm-size-experiment.md) | Protocol / in progress | Evidence plan for model-size and growth decisions. |
| RES-005 | [Skill discovery](research/res-005-skill-discovery.md) | Proposed | Game-agnostic discovery and validation of repeatable effects. |
| RES-006 | [Human-like learning gap analysis](research/res-006-human-like-learning-gap-analysis.md) | Record | Dated term-by-term and relationship-level comparison of SkyBot against the AI-counterpart learning map (`assets/ai_learning.mmd`). |
| RES-007 | [Hard and deferred differences](research/res-007-hard-and-deferred-differences.md) | Proposed | Register of map differences that cannot be built reliably now: reason, interim approximation, and revisit trigger. |
| RES-008 | [Relationship gap analysis](research/res-008-relationship-gap-analysis.md) | Record | Every line of `assets/ai_learning.mmd` (326 compared) against SkyBot: connected, partial, missing, deliberate or not established. |
| RES-009 | [Hard and deferred relationships](research/res-009-hard-and-deferred-relationships.md) | Proposed | Register of map lines that cannot be built reliably now: reason, interim approximation, revisit trigger. |
| RES-010 | [Predictive coding as the world model's latent core](research/res-010-predictive-coding-core.md) | Proposed; built behind a default-off switch, untested | Motivation, design mapped onto the RSSM, hypotheses with ways to fail, out of scope. |
| RES-011 | [The world model's math: a critique, and options that reflect human-like learning](research/res-011-world-model-math-critique-and-human-like-options.md) | Proposed; nothing built or run | Findings M-1 to M-8 on the present objective, JEPA-style target, precision, time hierarchy, agency and objects, with effort and failure modes. |
| RES-012 | [Combined catalogue of what to test, explore and fix](research/res-012-combined-learning-hypotheses-catalogue.md) | Proposed; nothing built or run | Two independent reviews merged: defects, instruments, policy, world model, causality, imagination, motivation, memory, compute and environments, with source, basis, falsifier and package. |
| RES-013 | [Designs for the learning-loop components](research/res-013-learning-loop-component-designs.md) | Proposed; nothing built or run | Equations, new parts and failure modes for rate control, truthful imagination, advantage estimators, persistence, novelty, sleep, counterfactuals, search, warp-first decoding, effect-embedded actions, goals and retrieval. |
| RES-014 | [Energy-based models for SkyBot, and what the local critic probes add](research/res-014-energy-probes-and-critic-noise.md) | Record; nothing built or adopted | Why the TEM paper does not fit as a world model, local pre-flight results for energy and critic-noise probes, and a correction about frozen critic values in live advantages. |
| RES-015 | [PPO investigation and the policy-learning improvement register](research/res-015-ppo-investigation-and-policy-improvement-register.md) | Proposed; nothing built or run | The central list of policy-learning improvements: PPO findings from the code and the first ladder runs, bottlenecks and dependencies, fixes and rewrites considered with sources, and a recommended order. |
| RES-016 | [Forgetting, the FrozenLake leg, G-1 and the lifelong memory: investigation](research/res-016-forgetting-and-lifelong-memory.md) | Investigated with local diagnostics; five options built, the rest proposed | G-1 is a harness reading, the FrozenLake leg is under-trained, forgetting is far worse than the VM showed and the replay on `main` keeps 45 minutes; the options to keep the whole life. |
| RES-017 | [Object-centric dynamics alongside the latent: research and fit](research/res-017-object-centric-latent-dynamics.md) | Written before OC-1; no result yet | What exists (slots, never run), the literature (SOLD, Object-Centric Dreamer, SlotFormer, slot quality and robustness, textured scenes, infant object principles), the fit with learning forever, cost and risks. |
| RES-018 | [Affective memory and learning: what SkyBot has, what is missing, and the system it should become](research/res-018-affective-memory-and-learning.md) | Written 2026-11-11; no result | The current memory and signals, issues I-1 to I-17, the target system and why, and the path. |
| RES-019 | [SkyBot's PPO: code audit, defects and the tests that would confirm the fixes](research/res-019-ppo-code-audit-2026-12.md) | Audit read 2026-12-06; F-1 confirmed by a witness test; tests proposed; nothing changed | The logit cap rescales and so kills the gradient at saturation (zero with two valid actions): breaks flip whole (KL 4.93), 11 of 12 M-1d flips followed an update at the cap; updates 8x more aggressive than SB3; latent drift; minor items; tests T-1 to T-6, fix verification, alternatives. No rebuild. |

### Foundation

| ID | Canonical document | State | Scope |
|---|---|---|---|
| FND-001 | [A/B protocol](foundation/fnd-001-ab-protocol.md) | Protocol | Frozen comparisons, preregistration, and reporting rules. |
| FND-002 | [Assumption register](foundation/fnd-002-assumptions.md) | Register | Explicit assumptions and their code counterparts. |
| FND-003 | [Baseline audit](foundation/fnd-003-baseline-audit.md) | Record | Code-reading baseline audit and unresolved live evidence. |
| FND-004 | [Experience reconciliation](foundation/fnd-004-experience-reconciliation.md) | Design | Responsibilities and boundaries for experience stores. |
| FND-005 | [Learning-process improvements](foundation/fnd-005-learning-process-improvements.md) | Record / design | Implemented scope and limits of foundation improvements. |
| FND-006 | [Foundation milestones](foundation/fnd-006-milestones.md) | Register | Milestone and evidence status by foundation stage. |
| FND-007 | [Native runtime](foundation/fnd-007-native-runtime.md) | Decision record | Evidence threshold for considering a native runtime. |
| FND-008 | [Learning telemetry inventory](foundation/fnd-008-telemetry-inventory-learning.md) | Record | Dated inventory of learning telemetry and measurement limits. |
| FND-009 | [Operations telemetry inventory](foundation/fnd-009-telemetry-inventory-operations.md) | Record / proposal | Dated operations telemetry audit and proposed work. |

## 6. Change control and maintenance

When adding or materially revising a canonical document:

1. Assign the next unused ID in the appropriate series and use the naming
   protocol above. Never recycle an ID.
2. Add or revise the control line and register entry in the same change.
3. State the purpose, scope, lifecycle state, evidence basis, and known limits
   near the beginning of the document. Separate implemented behavior from
   planned work and measured results from interpretation.
4. Update links from `README.md`, code comments, configuration comments, and
   other documents when a canonical path changes. Prefer a link to a stable
   document over a prose-only filename reference.
5. For protocols, retain the frozen hypothesis, metrics, seeds, and failure
   conditions. Record deviations and results separately.
6. For historical records, append corrections with dates and preserve the
   original finding, including retractions and superseding evidence.
7. **Cross-references are reciprocal.** If a document links another, the other must link back, and no controlled
   document may stand alone. Cite related records in the document's own "Related records" section; the
   generated "Referenced by" block at the end of each file lists the documents that cite it but that it does
   not cite. Never edit that block by hand: run `python3 tools/doc_backlinks.py` after changing links (it is
   idempotent), and `python3 tools/check_docs.py` fails on a stale block or an isolated document.
8. Use the Git commit as the revision event. A substantive change should make
   its reason and affected document IDs clear in the change description.

Review a document when its linked code or configuration changes, a procedure
fails during use, new evidence changes a claim, a protocol is about to be run,
or a security or operational dependency changes. Operational procedures should
be checked against the actual deployment before they are followed. Research
status should identify whether evidence is synthetic, offline, shadow, or live.

## 7. Code-to-document references

Code comments should link to the controlling document ID or canonical path when
they describe a non-obvious invariant, a dated design decision, an experiment
gate, or an operational constraint. Comments should explain the local reason;
the document should carry the broader rationale and evidence. Avoid duplicating
large procedures or mutable status summaries in comments.

This reorganization updates repository references to canonical paths. If a
future move or rename is required, update source comments, configuration
comments, Markdown links, and this register in the same change.

## 8. Records that retain their existing names

The following are deliberately outside the canonical naming scheme:

- `README.md` and `CLAUDE.md` use established tool and repository entry-point
  names.
- Experiment artifacts under `experiments/` preserve experiment IDs, prereg
  hashes, timestamps, and generated-output names for traceability. They are
  evidence records, not canonical authored guidance.
- `roms/README.md` and `scripts/brain_mirror/README.md` are directory-level
  navigation files.

Generated records should not be renamed without updating the producing
workflow and provenance references.

## 9. Documentation integrity check

The `documentation` job in `.github/workflows/ci.yml` runs
`python tools/check_docs.py` on a hosted runner. It checks canonical document
names and IDs, index registration, local Markdown links in the root README
and `docs/`, and reciprocal cross-references (`tools/doc_backlinks.py`). This is a static
documentation integrity check; it does not execute project tests or validate
the factual currency of operational and research statements.

## 10. Security and change guidance

The repository security policy is [SEC-001](security/sec-001-security-policy.md).
Contributor and change practices are maintained in
[GOV-007](governance/gov-007-contributor-and-change-guide.md); no separate
root-level contribution document is maintained.
