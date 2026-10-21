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

### Architecture

| ID | Canonical document | State | Scope |
|---|---|---|---|
| ARC-001 | [Architecture](architecture/arc-001-architecture.md) | Active reference | Main learner topology, subsystems, reward structure, actions, and configuration. |
| ARC-002 | [Flow maps](architecture/arc-002-flow-maps.md) | Active reference | Current data and control paths, tied to observed implementation. |
| ARC-003 | [General infrastructure](architecture/arc-003-general-infrastructure.md) | Mixed: implemented and proposed | Infrastructure rationale and implementation ledger; use its per-item status. |
| ARC-004 | [Universal games](architecture/arc-004-universal-games.md) | In progress | Shared agent and game-adapter design; live-host claims are explicitly bounded. |

### Decisions

| ID | Canonical document | State | Scope |
|---|---|---|---|
| ADR-001 | [One shared brain for universal games](decisions/adr-001-shared-universal-brain.md) | Accepted | One shared policy and world model across supported games. |
| ADR-002 | [Evaluator state is not a learning input](decisions/adr-002-evaluator-state-is-not-a-learning-input.md) | Accepted | Keep privileged engine state outside learning inputs and targets. |
| ADR-003 | [Preserve legacy brain isolation](decisions/adr-003-preserve-legacy-brain-isolation.md) | Accepted | Keep legacy Minecraft state separate from the universal path. |

### Security

| ID | Canonical document | State | Scope |
|---|---|---|---|
| SEC-001 | [Security policy and threat model](security/sec-001-security-policy.md) | Active reference | Repository security boundaries, handling, and vulnerability reporting. |

### Operations

| ID | Canonical document | State | Scope |
|---|---|---|---|
| OPS-001 | [CI setup](operations/ops-001-ci-setup.md) | Active reference | Self-hosted CI setup and security assumptions. |
| OPS-002 | [Game server](operations/ops-002-game-server.md) | Active reference | External Minecraft server setup and connectivity. |
| OPS-003 | [MineRL build](operations/ops-003-minerl-build.md) | Active reference | MineRL provisioning and build failure diagnosis. |
| OPS-004 | [Monitoring](operations/ops-004-monitoring.md) | Active reference | Metrics stacks, dashboards, and extension. |
| OPS-005 | [Operations](operations/ops-005-operations.md) | Active reference | Runtime procedures, status, recovery, and backups. |
| OPS-006 | [Replication guide](operations/ops-006-replication.md) | Active reference | Reprovisioning from clean machines. |
| OPS-007 | [Runner mini](operations/ops-007-runner-mini.md) | Active reference | Self-hosted runner deployment on the Linux Mac mini. |

### Assurance and evidence

| ID | Canonical document | State | Scope |
|---|---|---|---|
| ASS-001 | [Continuous-control ablation](assurance/ass-001-ablation-continuous-control.md) | Record | Reported developmental-machinery ablation on Hopper-v4. |
| ASS-002 | [Action-stall audit](assurance/ass-002-action-stall-audit.md) | Record | Historical diagnosis and subsequent recovery account. |
| ASS-003 | [Policy-learning protocol](assurance/ass-003-policy-learning.md) | Protocol / in progress | Preregistered policy-learning diagnosis and evaluation. |
| ASS-004 | [System report](assurance/ass-004-system-report.md) | Record | Dated system status summary with links to detailed records. |
| ASS-005 | [Testing plan](assurance/ass-005-testing-plan.md) | Protocol | Verification plan for the foundation machinery. |
| ASS-006 | [Real-time action-lag incident](assurance/ass-006-realtime-action-lag-incident.md) | Record | Real-time transitions paired with the wrong action; contributing defects, fixes, and verification status. |

### Research

| ID | Canonical document | State | Scope |
|---|---|---|---|
| RES-001 | [Central behavioral problem and plan](research/res-001-central-behavioral-problem-and-plan.md) | Proposed | Action-credit diagnosis, proposed changes, and evidence gates. |
| RES-002 | [Perspective learning](research/res-002-perspective-learning.md) | In progress | Learning spatial structure from motion and visual observations. |
| RES-003 | [Plurality roadmap](research/res-003-plurality-roadmap.md) | In progress | Phased work toward richer observation structure. |
| RES-004 | [RSSM size experiment](research/res-004-rssm-size-experiment.md) | Protocol / in progress | Evidence plan for model-size and growth decisions. |
| RES-005 | [Skill discovery](research/res-005-skill-discovery.md) | Proposed | Game-agnostic discovery and validation of repeatable effects. |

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
7. Use the Git commit as the revision event. A substantive change should make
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
names and IDs, index registration, and local Markdown links in the root README
and `docs/`. This is a static
documentation integrity check; it does not execute project tests or validate
the factual currency of operational and research statements.

## 10. Security and change guidance

The repository security policy is [SEC-001](security/sec-001-security-policy.md).
Contributor and change practices are maintained in
[GOV-007](governance/gov-007-contributor-and-change-guide.md); no separate
root-level contribution document is maintained.
