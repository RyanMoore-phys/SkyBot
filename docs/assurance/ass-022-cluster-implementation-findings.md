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
| CL-16 | P0 / code fixed locally 2026-10-29; live acceptance open | Explicit config preparation maps composed ROM paths into `/assets` before hashing/approval; worker checks every configured WAD before creating a workspace or launching. Missing/empty assets reject without blocking a corrected retry. Section 9 records passing reproductions and CLI checks. | Real Doom canary reaching its first step remains required; file availability does not prove WAD validity or renderer health |
| CL-17 | P2 / fixed locally 2026-10-29 | Paid-call cooldown is separate from free reporting. Changed evidence produces a local report during cooldown; explicit failure warns even without heartbeat metrics. Paid attempt time survives free reports and restart; unchanged evidence remains deduplicated. Section 9 records fake-provider and reproduction checks. | Local regression passed; no paid API call or live telemetry integration claimed |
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

## 8. Queue check and local reproduction, 2026-10-29

**Authority:** owner asked to run the tests locally if the tasks were not already queued on `main` or recorded as fixed, and to record reproducible findings in the appropriate documents. This entry adds evidence; it does not implement fixes or replace the 2026-10-28 audit.

### 8.1 Queue and fix-status check

Read the live campaign status on `main` and the staged test definitions without starting, stopping or modifying any host workload. The status snapshot was updated at `2026-10-29T07:08:01Z`. It contained no cluster-specific stage. The frozen `code` tree contained no cluster suite or cluster registration in its `tests/run_all.py`. The `gov015_code` source used by the pending `gov015_verify3` stage and the `gov015_test_new` tree likewise contained neither cluster suite nor a cluster registration. `test_extras` contained no cluster suite. Thus the local contract-tier registration does not mean these tests are present in the host's staged campaign.

CL-16, CL-17 and CL-18 remain open in this register, as do CL-03 and the outstanding build/delivery work in CL-02/CL-13. CL-14, CL-15, CL-19 and CL-20 remain recorded fixes; their regression checks were included in the existing suites, not treated as new implementation tasks. No campaign stages were added or changed.

### 8.2 Commands and results

| Command | Result | Scope |
|---|---|---|
| `python3 tests/infra/_cluster_infrastructure_smoke.py` | **PASS: 16 tests, 1.126 seconds** | Existing local infrastructure contracts |
| `python3 tests/infra/_cluster_audit_smoke.py` | **PASS: 9 tests, 10.339 seconds** | Cross-file consistency and recorded audit regressions; includes a deliberate locked-ledger wait |
| `venv/bin/python tools/probes/cluster_open_findings.py` | **FAIL: 2 assertions, 0.547 seconds** | Reproduces CL-16 and CL-17 against desired fixed behavior |
| `python3 tools/check_docs.py` | **PASS: 93 controlled documents, 95 Markdown files** | Documentation integrity at the time of this check |

The new [focused reproduction probe](../../tools/probes/cluster_open_findings.py) uses temporary files, the real configuration composer and application/worker functions. It intercepts subprocess launch and configures no model provider. No learner, game, container, cluster workload or paid API call runs. It is deliberately not added to the passing contract tier or CI: its assertions describe the intended fixed behavior and currently fail. Reuse those assertions when implementing the fixes; do not invert them to make known defects pass.

### 8.3 Findings reproduced

**CL-16 — confirmed locally, still open.** Composing the actual checked-in Doom configuration produces two streams with `parallel_envs.streams[*].game_cfg.rom` set to `roms/doom/freedoom2.wad`. This confirms the concrete composed key that the earlier audit left to verify. For the missing-asset preflight check, the fixture replaces those values with an absolute path to a nonexistent WAD in temporary storage and explicitly selects a fresh finite run. The worker still reaches `subprocess.Popen`; the probe intercepts that call and fails the assertion that launch should not occur. No child process is created. The fix needs both container-appropriate asset paths and validation before launching. This is not evidence of a successful or failed live Doom boot.

**CL-17 — confirmed locally, still open.** A running observation at a controlled timestamp returns a local report. A subsequent `failed` observation ten minutes later returns `{"skipped": true, "reason": "cooldown_or_unchanged"}`. The assertion requiring an immediate local failure report fails. No provider is configured and the provider-call mock records zero calls. The cooldown must distinguish paid-call admission from free local reporting.

**CL-18 / CL-03 — no new closure evidence.** The existing suite tests stale generation rejection and byte-level artifact integrity, but does not establish writer takeover/fencing or complete learner restoration. Reattaching with an unchanged generation is not itself a takeover test. No new production failure reproduction or save/restore experiment was attempted for these items; they remain open.

**CL-02 / CL-13 — build/delivery not exercised.** Docker is still absent from the local command path. No image build, hosted CI workflow or deployment was triggered. Their closure evidence remains outstanding.

### 8.4 Next action

Implement CL-16 and CL-17 as separate scoped changes, make their reproduction assertions pass, rerun both existing suites, and append the resulting evidence here. Keep CL-18 and full learner continuity as distinct work; do not close them based on these passing smoke suites. This session changed only the reproduction probe and documentation, with no production code fix or host queue modification.

## 9. Reproduced finding fixes and local verification, 2026-10-29

**Authority and scope:** the owner requested fixes for the reproduced findings and their recording. CL-16 and CL-17 are corrected in repository code. Sections 7 and 8 retain the earlier audit and failing reproduction evidence; the current register above and this section supersede their open status for these two code defects. No host queue, live trainer, cluster resources or provider credentials were changed.

### 9.1 Changes

**CL-16:** `developmental_ai/cluster/configuration.py` validates the composed ViZDoom stream structure and prepares a copy with absolute container asset paths. `prepare-doom-config` maps `roms/doom/freedoom2.wad` to `/assets/doom/freedoom2.wad`, rejects traversal and absolute paths outside the selected mount, refuses to overwrite its output and prints the prepared file's SHA256. Preparation occurs before immutable ConfigMap rendering and execution-policy approval. The worker preserves those approved bytes and checks every ROM is an absolute, readable, nonempty regular file before creating the run workspace or starting the trainer. Learning options are not changed. The owner must still supply a fresh finite config, legal assets and a validated runtime.

**CL-17:** gateway deduplication still skips identical envelopes, but the 30-minute paid-attempt clock no longer suppresses reports for changed evidence. A failure during that interval returns a deterministic local warning without calling the configured provider. The paid timestamp/digest survive intervening free reports and restart; the attempt is recorded before provider invocation. Old-format stamps conservatively preserve their prior cooldown. Failed state warns even if heartbeat data is absent. Budget admission, restart reconciliation and observer authority remain enforced.

The five dependency-free regressions are registered in the contract runner. Cluster CI now includes both the existing audit suite and the new fixes suite, and its path filter covers all cluster smoke suites. The composed-config/CLI probe additionally requires PyYAML in the repository venv; it is an explicit local check. Hosted CI was not invoked.

### 9.2 Local evidence

| Command | Result | Scope |
|---|---|---|
| `venv/bin/python tests/infra/_cluster_infrastructure_smoke.py` | 16 passed, 1.155 s | Existing infrastructure behavior |
| `venv/bin/python tests/infra/_cluster_audit_smoke.py` | 9 passed, 10.392 s | Cross-file consistency, ledger denial and earlier fixes |
| `venv/bin/python tests/infra/_cluster_fixes_smoke.py` | 5 passed, 0.017 s | Path mapping/rejection, asset availability, failure without heartbeat, paid cooldown across local reports/restart using a fake provider |
| `venv/bin/python tools/probes/cluster_open_findings.py` | 3 passed, 0.484 s | Both formerly failing reproductions; missing asset leaves no workspace; supplying it permits an intercepted launch; CLI digest and immutable ConfigMap agree; output overwrite rejected |

All 33 checks passed locally. The launch interception starts no learner or game; the WAD fixture is deliberately not a playable asset. Fake-provider responses incur no API spend. These results close the reproduced code defects, not the live infrastructure acceptance gates.

Documentation verification also passed: `python3 tools/doc_backlinks.py` required no generated changes; `python3 tools/check_docs.py` validated 93 controlled documents and 95 Markdown files. `git diff --check` reported no whitespace errors.

### 9.3 Remaining work and owner sequence

Repository work remains: CL-18/CL-08 writer fencing and takeover, CL-03 complete checkpoint restoration, CL-07 campaign admission/migration, and the other open register items. Do not enable real continuous runs or automatic takeover on the strength of these smoke checks.

The owner can now follow OPS-011 for node inventory and manual Kubernetes installation, then the handoff in `deploy/kubernetes/README.md`: review/pin and build images on a Linux builder; configure retained storage, GPU integration, Kueue, identities, TLS and site network policy; render/review resources and perform live admission/network/storage checks. Keep application replicas at zero and paid access off until those prerequisites and the exclusive admission handoff are complete. Start acceptance with the infrastructure canary. For a later fresh finite Doom canary, prepare the composed config before hashing, place WADs under the assets mount and record its first-step evidence here. CL-16 live acceptance stays open until that canary succeeds. OPS-010 and ASS-021 govern backup/recovery and subsequent runtime/security acceptance.

## 10. Observed on `main`, 2026-10-31 (read only, nothing changed)

`kubelet.service` is enabled and fails every 10 seconds, about 350 restarts an hour, because `/var/lib/kubelet/config.yaml` does not exist: the package is installed and the node has not been initialised. It runs on the same host as the real-time campaign and adds to the journal. This is the owner's installation ([OPS-011](../operations/ops-011-owner-led-kubernetes-installation.md)), so it was left alone. Until the node is initialised: `sudo systemctl disable --now kubelet`. Also seen: `wg-quick@wg0` in the failed state since 19:45 UTC on 2026-10-31, and about 500 failed SSH logins an hour from another LAN machine using the host login, which is worth checking on that machine.
