# Cluster implementation: local findings and follow-up register

> **Document control:** ASS-022 · Assurance / implementation and findings record · **State:** In progress; local foundation implemented and short checks passed, live infrastructure unverified · **Custodian:** Repository maintainer · Revision history: Git.

**Date:** 2026-10-28. **Authority:** owner requested implementation of the containerization/Kubernetes/AIOps proposal with short local infrastructure tests and a findings document tracking subsequent work. Controlling plan: [GOV-018](../governance/gov-018-cluster-and-aiops-implementation-plan.md); requirements: [GOV-017](../governance/gov-017-cluster-and-aiops-proposal.md).

## 1. Outcome and scope

Implemented an opt-in cluster foundation with durable queueing, validated run requests, constrained Kubernetes Job rendering/reconciliation, immutable artifact helpers, a read-only numerical observer, an API budget ledger, container definitions, inactive Kubernetes resources and a separate CI workflow. Short local checks exercise those components without contacting a cluster, GPU host or model provider.

**The full GOV-018 rollout is not complete.** This work does not claim an installed Kubernetes cluster, a successful container build, a running GPU trainer, complete learner checkpoint restoration, or live Minecraft/AIOps integration. Real continuous training and Minecraft client dispatch are rejected by the implementation rather than silently treated as working. The owner's preference to install Kubernetes personally remains in effect.

The repository was being reorganized concurrently during implementation. Existing unrelated edits were preserved. The new check lives under `tests/infra/`; the campaign stage list was not changed, and the contract tier of `tests/run_all.py` lists both cluster suites since the audit (section 7). No live service, training process, world, credential or API balance was changed.

## 2. Delivered components

| Surface | Implemented behavior | Current limit |
|---|---|---|
| [Cluster package](../../developmental_ai/cluster/__init__.py) | Dependency-light infrastructure package, separate from learning imports | Standard-library core; trainer additionally needs its runtime dependencies |
| [Run contract](../../developmental_ai/cluster/contracts.py) | Exact fields, digest-pinned images, provenance hashes, priority authorization and explicit Minecraft world choice | First contract omits deadlines, campaign dependencies and full checkpoint lineage schema |
| [Queue and budget](../../developmental_ai/cluster/store.py) | SQLite transactions, immutable idempotency, exclusive active run, priority between segments, restart reattachment, persistent failure hold and audited operator release | One coordinator/GPU slot; no automatic failover or distributed writer-fencing claim |
| [Artifact helpers](../../developmental_ai/cluster/artifacts.py) | Hash-verified immutable generations, corruption/symlink rejection, baseline clone and resume selection | Local filesystem integrity; not proof of complete learner state or independent backup |
| [Control/gateway service](../../developmental_ai/cluster/service.py) | Separate processes/stores, bearer identity roles, execution allowlist, optional TLS, bounded requests and observer denial of mutation | Not load-tested; site certificates/network routing required |
| [Observer](../../developmental_ai/cluster/observation.py) | Local fallback, fixed medium-reasoning Luna request, 2,000-token output cap, conservative input bound, no tools, timeout without retry | Numeric metrics only; external logs/vision disabled; model quality untested |
| [Collector adapter](../../developmental_ai/cluster/collector.py) | One-way sanitized snapshot upload with source-age accounting | Existing runtime exporters still need wiring to this format |
| [Kubernetes integration](../../developmental_ai/cluster/kubernetes.py) | Suspended Kueue Jobs, GPU request, no preemption, deterministic names, approved image/config checks, Job/Pod completion evidence | Installed CRDs, real API behavior and failure recovery untested |
| [Worker](../../developmental_ai/cluster/worker.py) | Short canary; fresh finite Doom wrapper; signal forwarding; successful immutable archive evidence | Interrupted finite runs fail; real continuous resume/Minecraft rejected |
| [Kubernetes bundle](../../deploy/kubernetes/README.md) | 46 base resources and 6 Kueue resources; quotas, default-deny policies, narrow roles, retained-storage claims and suspended observer/server templates | All deployments/server replicas zero; observer suspended; site-specific prerequisites required |
| [Platform Dockerfile](../../docker/cluster/Dockerfile), [trainer Dockerfile](../../docker/trainer/Dockerfile), [server Dockerfile](../../docker/minecraft/Dockerfile) | Non-root images, explicit reviewed base arguments, no embedded game assets/secrets | Docker unavailable locally; no builds run; dependency resolution still unverified |
| [Cluster CI](../../.github/workflows/cluster.yml) | Hosted quick checks; separately gated publication and trusted submission | No workflow executed or settings/secrets provisioned; no automatic production schedule enabled |

## 3. Local verification record

The short suite [tests/infra/_cluster_infrastructure_smoke.py](../../tests/infra/_cluster_infrastructure_smoke.py) contains 16 tests. The initial 14-test version passed in 1.128 seconds. After adding completion-evidence and collector checks, all 16 passed in 1.138 seconds. These are local behavioral checks, not substitutes for the live acceptance scenarios in [ASS-021](ass-021-cluster-and-aiops-acceptance-plan.md).

| Check | Observation | What it establishes |
|---|---|---|
| Run validation and identity | Passed | Mutable image, unknown command, unauthorized urgent priority and invalid numeric types rejected |
| Priority/idempotency/restart | Passed | Duplicate identical request retained once; active continuous canary finishes before urgent/normal work; successor resumes its segment counter |
| Concurrent claim/failure | Passed | Multiple local claimers see one active identity; failed work holds admission; explicit stopped-writer confirmation releases it |
| Artifact corruption/world modes | Passed | Hash changes detected; baseline remains intact; explicit resume returns selected generation; symlinks rejected |
| Budget limits/race/rollover | Passed | Disabled/type/month caps enforced; one pending reservation; ambiguous charge blocks later requests across restart/month |
| Numeric observation/fake provider | Passed | Unapproved text/secret fields omitted; bounded no-tool request; fake usage accounted; timeout retains reservation |
| Authorization and cooldown | Passed | Observer cannot submit; allowlist checked; collector/observer routes separated; paid gateway restart freezes admission |
| Manifest invariants | Passed | GPU allocation requested; Job initially suspended; observer has no role binding; applications inactive and priorities non-preempting |
| Fake Kubernetes reconciliation | Passed | Restart reattaches to deterministic Job identity without a duplicate create |
| Completion evidence and collector age | Passed | Invalid terminal message produces an explicit recovery hold; valid owned-Pod evidence advances the run; collector drops extra fields and records source age |
| Canary worker | Passed | One-second fixture archives/verifies state; repeated completion reuses the same generation |
| `kubectl kustomize` base and Kueue | Passed | Both bundles render locally with kubectl v1.37.1 / Kustomize v5.8.1; no cluster contacted |
| CLI Job rendering | Passed | Example request produces a JSON Job locally |
| Minecraft entrypoint shell syntax | Passed | `sh -n` accepts the script; no Java/server process executed |
| Python syntax compilation | Passed after environment correction | macOS cache write was sandbox-blocked on the first attempt; approved retry succeeded; not a source-code failure |
| Documentation integrity | Passed | 89 controlled documents and 91 Markdown files; new findings registered and reciprocal backlinks regenerated |

Direct application-route tests do not exercise an actual HTTPS listener, certificate chain, CNI or API-server admission. Fake provider checks do not spend money and do not assess model report accuracy. The artifact fixture is a few bytes, not the actual multi-gigabyte brain/replay. No training test or scientific comparison was run.

## 4. Findings and next tasks

| ID | Priority / state | Finding and next action | Closure evidence |
|---|---|---|---|
| CL-01 | P0 / owner installation | Live inventory, versions, storage and node joins unknown. Owner follows OPS-011, confirms GPU and CPU node roles/capacity. | Private inventory and healthy node/runtime/CNI checks |
| CL-02 | P0 / open | Container builds not possible locally because Docker is absent. Build the three images on an authorized Linux builder, resolve direct/transitive dependencies, pin resulting digests and smoke their entry points. | Build logs, dependency lock/SBOM and container boot evidence |
| CL-03 | P0 / open | Existing learner checkpoint routines can log and tolerate persistence failures, and resume can fall back to partial restoration. File hashes alone cannot certify exact continuation. Inventory and verify all required state before allowing real segmented resume. | Controlled save/restore comparison including optimizer, replay, RNG, counters and environment semantics |
| CL-04 | P0 / open | Minecraft server template exists, but client/rendering packaging, server readiness beyond TCP, paired world/brain commits and automatic server teardown are not wired. | Both world modes and a paired save/restore run through the coordinator |
| CL-05 | P0 / owner configuration | Storage claims intentionally reference an unprovisioned retained class. Supply correctly placed volumes, sufficient space, independent backups and restore procedure. | Bind/restore checks; actual retained reclaim policy and failure domains |
| CL-06 | P0 / owner configuration | TLS identities, private CI/collector ingress and Kubernetes API egress depend on site details. Base policy intentionally blocks unspecified paths. | Actual TLS handshake, allowed flows and denied-flow/RBAC tests |
| CL-07 | P0 / open | Existing campaign still owns its host workflow. Do not start the new coordinator on production state alongside it. Map stages/gates and perform a natural-boundary handoff. | One dispatcher, frozen snapshot/protocol identity preserved, rollback rehearsed |
| CL-08 | P1 / open | Request schema and run lifecycle are intentionally smaller than ARC-008: no deadline expiry, campaign dependency graph, full lineage restore or distributed fencing. | Implement remaining contract fields and corresponding short transition tests |
| CL-09 | P1 / open | Numeric collector interface exists, but live Prometheus/learner exporter bridge is not installed. Raw logs, vision sampling and shared compact history are deferred. | Freshness/throughput evidence from both environments without learning feedback |
| CL-10 | P0 before paid / open | API key, current pricing, account access, egress proxy/allowlist, provider reconciliation and model-quality canary unverified. Keep paid mode disabled. | Small budgeted canary plus provider/local accounting reconciliation |
| CL-11 | P1 / open | Training Job cleanup is withheld to protect evidence; report/ledger retention needs a controlled archival/pruning job. Automatic observer TTL alone is insufficient for long operation. | Artifact-aware cleanup protects active/referenced state and disk reserves |
| CL-12 | P1 / open | Real failure/restore, workload load, GPU scheduling and control-plane resilience have not been tested. | Short owner-run GPU and policy checks first; later full ASS-021 gates |
| CL-13 | P1 / open | CI is opt-in and has not run. Configure the protected environment, trusted repository/runner, exact request and digest allowlists; pin third-party actions for release. | Hosted check and authorized canary submission, no secrets in logs |
| CL-14 | P1 / fixed 2026-10-28 | Audit: `observe()` caught only `ValueError` and `OSError` around the budget reservation, so a missing, damaged or locked ledger raised `sqlite3.OperationalError` out of the gateway (HTTP 503, no cooldown stamp, retried at once). No paid call could happen (it failed closed) but the report was lost and the failure was noisy. `sqlite3.Error` is now treated as a budget denial and the local report is returned. | `tests/infra/_cluster_audit_smoke.py` (missing, damaged and locked ledger; provider never called) |
| CL-15 | P0 / fixed 2026-10-28 | Audit: the Kueue `ClusterQueue` covered `cpu`, `memory` and `nvidia.com/gpu`, but every rendered Job also requests `ephemeral-storage`. A queue admits only workloads whose requested resources it covers, so on the documented behavior of Kueue the first Job would have stayed suspended with no error in our code. `ephemeral-storage` (nominal quota 8Gi, the namespace request quota) is now covered. **Not confirmed on a cluster**; the cross-file check is. | the same suite: needed resources are a subset of covered resources, one Job fits the queue and namespace quotas |
| CL-16 | P0 / open | Audit: the Doom adapter reads `rom` (default `roms/doom/freedoom2.wad`) relative to the working directory. The worker runs `run.py` with `cwd=/work/<run>/<segment>` and mounts the assets claim at `/assets`; nothing connects them, and a symlink would be refused by the artifact inventory. A fresh finite Doom Job would fail at start. **Change:** the precomposed run config must name the WAD by absolute path (`/assets/doom/freedoom2.wad`), and the worker should refuse before launching if the configured file is missing; add that preflight with a fake-config test once the composed config's `rom` key is confirmed on a real composed file. | A Doom canary Job that reaches its first step |
| CL-17 | P2 / open, design | Audit: the 30-minute gateway cooldown also suppresses the free local report, so a run that fails 10 minutes after a report is not reported by `/observe` until the window ends (ARC-009 section 3 says an event-triggered summary and deterministic alerts do not wait). **Change:** apply the cooldown to paid calls only, and let a state change to `failed` produce a local report immediately. Deterministic Grafana alerts are unaffected. | Test: failure inside the window yields a local report and no paid call |
| CL-18 | P1 / open (part of CL-08) | Audit: `Queue.claim()` returns the active row with its **unchanged** generation, so a coordinator restart reattaches correctly but nothing raises the generation when a replacement writer takes over; a stale pod that carries the same generation could still have its completion accepted. The unique `active` index prevents two claimed runs, not a stale writer. **Change:** bump the generation when the previous writer is fenced (operator or lease expiry) and have the worker verify it before commit. | Transition test with a stale generation after takeover |
| CL-19 | P2 / fixed 2026-10-28 | Audit: `prepare_world` refused to clone when `worlds/<run>` already existed, so a retry after a crash that followed the commit failed for good (a guard that becomes a latch, CLAUDE.md 4.1). It now accepts an existing clone only if it verifies and its manifest names this baseline and run; another baseline or a damaged clone is still an error. | audit suite: retry accepted, different baseline refused, tampered clone refused |
| CL-20 | P3 / fixed 2026-10-28 | Audit: `--state` is a directory for the service but the queue database file for `dispatch` and `resolve-failure`; a directory gave an opaque SQLite error. Both are accepted now. | audit suite |

P0 means required before activating the affected production capability, not that the existing host is known unsafe. No finding authorizes changing learning behavior to make infrastructure checks pass. These items are the tasks following the implementation plan; retain their IDs when adding outcomes.

## 5. Plan execution mapping

| Package | Current state |
|---|---|
| CP-0 / CP-1 | Installation instructions and local foundations available; live inventory/installation owner-led and not performed |
| CP-2 | Candidate Doom container and fresh finite wrapper built as source; image/GPU/restore gates not run |
| CP-3 | Local queue/reconciler/Kueue bundle implemented; canary transitions checked; real segment resume remains blocked by CL-03/08 |
| CP-4 | Separate CI workflow and idempotent API implemented; campaign mapping and live workflow remain open |
| CP-5 | Server image/template and world helpers implemented; full Minecraft lifecycle remains open |
| CP-6 | Numeric envelope/collector/report interfaces implemented; live exporter bridge remains open |
| CP-7 / CP-8 | Local budget/auth/observer behavior implemented and fake-provider tested; paid activation remains off |
| CP-9 / CP-10 | No live recovery/soak/cutover performed; owner installation and outstanding findings precede activation |

## 6. Reproduction and operational handoff

Run the commands in [the deployment handoff](../../deploy/kubernetes/README.md). That file explains image builds, secrets/TLS, storage, execution policy, queue recovery and CI activation. Use [OPS-011](../operations/ops-011-owner-led-kubernetes-installation.md) for cluster setup and [SEC-002](../security/sec-002-cluster-and-aiops-threat-model.md) for the intended security boundary. This findings record governs what has actually been checked; the proposal documents remain design intent where they describe more complete behavior.

## 7. Audit of 2026-10-28

The implementation was read in full (the `cluster` package, the Kustomize bundles, the three Dockerfiles, `cluster.yml`, the suite and this record) and both suites were run locally, which GOV-018 permits for these short CPU checks: the 16 original tests passed, and the 9 added by the audit passed.

**What held up.** The security posture matches SEC-002 and ARC-008: digest-pinned images only, exact request fields, roles taken from the server-side identity file and never from the caller, no redirect following on any outbound call, bounded request and response sizes, a fail-closed ledger with a single pending reservation, the unknown charge carried across months, an explicit operator path for reconciliation (`budget-reconcile`, `budget-enable`) and for failure release (`resolve-failure`), non-preempting priority at both the pod and the queue, default-deny network policy, restricted pod security, an observer with no role binding, and every deployment at zero replicas with the observer suspended. The completion evidence is read from the owned pod's terminated message and bound to run, generation and segment.

**Fixed** (code, manifest, test and this register; nothing was run on a cluster): CL-14, CL-15, CL-19, CL-20, and the trainer requirements no longer pin `crafter` or `minigrid` (CL-02): the Doom path imports neither, the host has neither, and each adds resolution risk to an image that has to match the host. The fixes are covered by [`tests/infra/_cluster_audit_smoke.py`](../../tests/infra/_cluster_audit_smoke.py), which also joins pieces that no earlier check compared (the Job against the queue, namespace, priority class, volume claims, node selector and taint; every support pod against the CPU role).

**Open, with the change required:** CL-16 (the Doom WAD path; a fresh finite Doom Job would not start), CL-17 (cooldown on the free local report), CL-18 (generation bump on takeover, part of CL-08), and the existing CL-01 to CL-13. The ones that most change what "implemented" means are CL-16, CL-03 (a file hash is not a restorable learner state) and CL-07 (the old campaign dispatcher must not run beside the new coordinator).

**Honest limits of this audit.** It is a read of the code and a set of local checks. Kueue's refusal of an uncovered resource (CL-15) is taken from its documented behavior and was not observed. No image was built, no manifest was applied, no TLS handshake, network policy, GPU or provider call was exercised, and the model identifier and prices cited in ARC-009 are as reported by the earlier session and were not verified by this audit.
