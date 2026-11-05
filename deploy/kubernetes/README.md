# SkyBot cluster implementation handoff

This is an **inactive, opt-in foundation**, not an installed cluster. Read
[GOV-018](../../docs/governance/gov-018-cluster-and-aiops-implementation-plan.md)
and the implementation/result register
[ASS-022](../../docs/assurance/ass-022-cluster-implementation-findings.md).
The owner performs cluster setup using
[OPS-011](../../docs/operations/ops-011-owner-led-kubernetes-installation.md).

The implementation currently supports infrastructure canaries and fresh finite
Doom Job templates. Real continuous brain resume and the Minecraft client/run
lifecycle are deliberately rejected until their persistence contracts are
implemented and verified. The Minecraft **server** template is separate.

## 1. Fast local checks

From the repository root, no credentials or cluster connection are needed:

```bash
python3 tests/infra/_cluster_infrastructure_smoke.py
python3 tests/infra/_cluster_audit_smoke.py
python3 tests/infra/_cluster_fixes_smoke.py
venv/bin/python tools/probes/cluster_open_findings.py
kubectl kustomize deploy/kubernetes/base > /tmp/skybot-base.yaml
kubectl kustomize deploy/kubernetes/kueue > /tmp/skybot-kueue.yaml
python3 -m developmental_ai.cluster.cli render-job \
  deploy/kubernetes/examples/canary-request.json > /tmp/skybot-canary.json
python3 tools/check_docs.py
sh -n docker/minecraft/entrypoint.sh
```

The checked-in `resources.yaml` files use JSON syntax, which is valid YAML.
The Kueue bundle requires the installed release to serve its `v1beta1` API.
Rendering succeeds without CRDs; it does **not** validate the installed API or
prove that a CNI enforces policy. Perform server-side dry-run only after the
owner has installed the cluster and compatible CRDs.

## 2. Images

Build on an authorized Linux container builder. No Docker installation was
available on the development machine for these checks. Supply reviewed,
digest-pinned base images; do not replace the placeholders with mutable tags.

```bash
docker build -f docker/cluster/Dockerfile \
  --build-arg PYTHON_IMAGE="${SKYBOT_PYTHON_IMAGE:?digest-pinned Python 3.11 Debian image}" \
  -t skybot-platform:local .
docker build -f docker/trainer/Dockerfile \
  --build-arg TRAINER_BASE_IMAGE="${SKYBOT_TRAINER_BASE_IMAGE:?compatible digest-pinned PyTorch CUDA image}" \
  -t skybot-trainer:local .
docker build -f docker/minecraft/Dockerfile \
  --build-arg JAVA_IMAGE="${SKYBOT_JAVA_IMAGE:?compatible digest-pinned Debian Java image}" \
  -t skybot-minecraft:local .
```

Trainer requirements are candidate direct pins, not a complete transitive lock
or a validated match to the GPU host. Verify resolution, imports, renderer and
GPU operation before using the image. Minecraft requires a separately supplied
server JAR/checksum, owner EULA acceptance and private `server.properties`.
No game assets, credentials or brain state are baked into these images.

Use a site Kustomize overlay to replace `skybot-platform:local` and
`skybot-minecraft:local` with published digests. Run requests likewise require
an image digest. The example digest is intentionally non-runnable.

## 3. Site prerequisites before activating any application

- Confirm the node identities/roles and measured requests/limits. CPU support
  workloads select `skybot.dev/role=cpu`; trainers select `gpu` and tolerate
  `skybot.dev/gpu-only=true:NoSchedule`. Keep the control-plane taint.
- Install compatible Kueue and NVIDIA runtime/device integration. Select the
  NVIDIA runtime as required by that integration; this bundle does not install
  drivers or silently change the runtime default.
- Provide the `skybot-retained` storage class/backing volumes with **Retain**
  reclaim policy. Bind each claim to its intended node/storage backend and
  arrange a real independent archive/backup. Two PVC names do not prove two
  failure domains. The control pod's two containers share one SQLite volume;
  keep one replica and a filesystem with reliable local locking.
- Create `control-identity` and `gateway-identity` Secrets in
  `skybot-platform`, each containing `identities.json`: a mapping from
  SHA256(random bearer token) to one of `submitter`, `operator`, `collector`,
  or `observer`, restricted to the identities that service needs. Generate
  high-entropy tokens outside the repository. Do not use the smoke-test tokens.
- Create `control-tls` and `gateway-tls` TLS Secrets for their actual private
  service names. Create `observer-identity` in `skybot-aiops` containing the
  observer bearer `token` and trusted `ca.crt`. Grant that identity no Kubernetes
  RoleBinding. Private submission clients must also trust the certificate CA.
- Populate `execution-policy` with exact permitted `images`, `configs`
  (SHA256 hashes of file bytes), and `environments`. Start with `canary` only.
  Both the API and dispatcher enforce the allowlist; the default is empty.
- Add site-specific NetworkPolicies for the control/dispatcher pod to reach
  the private Kubernetes API endpoint, and for the trusted submitter/collector
  to reach control on TCP 8443. Those addresses depend on CNI/NAT behavior and
  are intentionally not invented in tracked files. Verify actual denied and
  permitted traffic. Provider egress stays denied initially.

Create a small canary config file outside the repository, render its immutable
ConfigMap with the command below, and place its exact file digest in the run
request and execution allowlist. Even the canary mounts the approved config.

```bash
python3 -m developmental_ai.cluster.cli render-config /private/path/run.yaml \
  > /tmp/skybot-run-config.json
```

After inspecting the rendered resources and completing the owner-led setup,
apply the base, queue resources and run ConfigMap. All application replicas are
zero and the observer CronJob is suspended. Scaling control to one activates
its dispatcher as well as the API; do that only after legacy admission is
stopped and the canary allowlist is ready. The gateway remains independent and
does not need paid access to return deterministic local reports.

## 4. Interfaces and identities

| Process / route | Identity | Behavior |
|---|---|---|
| Control `POST /runs` | submitter or operator | Validate and queue once per immutable run ID; only operator can submit urgent |
| Control `GET /runs` | submitter or operator | Queue and attempt status |
| Control `POST /telemetry` | collector | Store a bounded allowlisted numerical envelope |
| Control `GET /telemetry` | observer or operator | Read current envelope with collector age included |
| Gateway `POST /observe` | observer | Local report or budget-gated model call; cooldown/deduplication |
| Gateway `GET /report` | observer or operator | Last report; historical reports also live on gateway storage |
| Gateway `GET /budget` | operator | Per-type reservations, conservative settled cost bounds and token usage |
| Either `GET /healthz` | no credential | Minimal process health; no sensitive data |

There are no observer endpoints for command execution, workload mutation or
priority changes. The dispatcher alone has a projected Kubernetes token for
Job creation/read and Pod inspection in `skybot-training`. It does not read
Secrets or delete PVCs. The HTTP API container does not mount that token.

An existing trusted collector can export a small file such as:

```json
{"run_id":"canary-one","state":"running","metrics":{"steps":100,"steps_per_second":2,"heartbeat_age_seconds":0}}
```

Send it through the one-way adapter:

```bash
python3 -m developmental_ai.cluster.collector /private/path/snapshot.json \
  --url "${SKYBOT_CONTROL_URL:?private HTTPS URL}" \
  --token-file /private/path/collector-token --ca-file /private/path/ca.crt
```

The adapter adds source-file age and excludes unapproved text. Wiring existing
Prometheus/learner exporters to produce this snapshot is a follow-up; the
bundle does not claim to be collecting live training metrics already.

## 5. Paid observation remains disabled

The gateway starts with `SKYBOT_ALLOW_PAID=false`, no mounted provider key and
no external egress. Initialize its durable ledger with `budget-init`; it starts
disabled. For a future paid canary, create a separate observer API key, mount
it only into the gateway, set `SKYBOT_OBSERVER_API_KEY_FILE`, set
`SKYBOT_PRICE_CONFIRMED_DATE` after pricing/account verification, and permit
only the approved provider path through the site's egress controls. The model
is fixed to `gpt-6-luna`, medium reasoning, no tools, and text only.

After gateway startup, reconcile the ledger and run the operator-only local
`budget-enable PATH --reconciled` command on that protected volume. Paid
gateway startup deliberately disables admission again, so a stale restore or
restart cannot silently reuse an old balance. A pending/uncertain provider
request also blocks further paid calls until reconciled; no timeout retries.
Separate future agent types require explicit code/policy/budget configuration.

Use `budget-status PATH` to inspect reservations. To settle an ambiguous call,
first obtain definitive provider usage/charge evidence, then run
`budget-reconcile PATH --reservation ID --actual-microdollars AMOUNT --evidence REF --provider-confirmed`.
Amounts are integer microdollars (USD 1 = 1,000,000). Never clear a pending
reservation just to unblock observation. A charge exceeding its reservation
disables admission for review.

Current accounting stores conservative usage-based upper bounds, not a claim
of matching the provider invoice to the cent. Global spendable balance is
USD 18 and observer allocation USD 16, inside the owner's USD 20 ceiling.
Provider reconciliation and tax/account-wide handling remain prerequisites.

## 6. CI and safe failure recovery

`cluster.yml` runs the quick checks on hosted runners. Image publication and
submission are explicit workflow-dispatch options restricted to the default
branch. Submission also requires `CLUSTER_SUBMISSION_ENABLED=true`, an exact
`CLUSTER_TRUSTED_REPOSITORY`, a runner labeled `skybot`, a protected `cluster`
environment, `CLUSTER_RUN_REQUEST_JSON`, and the private endpoint/token secrets.
Publication requires `CLUSTER_PYTHON_IMAGE`. Review the digest from the publish
result before putting it in the execution allowlist/request. Publish and submit
options are independent; submission never assumes a newly built tag is approved.

The pipeline submits a durable request and exits; the coordinator owns the
subsequent run. Do not activate it alongside the existing campaign dispatcher.
Scheduling and campaign-graph migration remain follow-ups in ASS-022.

A failed or ambiguous Job holds the queue in `recovery_required`. Inspect its
Job, pods and archived/work data, stop/fence the old writer, and retain evidence.
Then the owner can close that attempt on the control database:

```bash
python3 -m developmental_ai.cluster.cli resolve-failure \
  --state /private/path/queue.sqlite --run-id canary-one \
  --evidence incident-record-reference --confirmed-stopped
```

This records the operator's confirmation; it cannot prove that a remote writer
is stopped. It does not delete artifacts or restart the old run. A retry uses
a new run ID. Training Job cleanup is withheld; only observer Jobs currently
have automatic TTL. Install an artifact-aware cleanup controller before long
unattended operation.

## 7. Doom asset preparation and remaining audit gates

CL-16 and CL-17 code fixes and local evidence are recorded in ASS-022 section 9.
Before approving a fresh finite Doom run, prepare its composed config using the
repository venv (PyYAML required):

```bash
venv/bin/python -m developmental_ai.cluster.cli prepare-doom-config \
  /private/path/composed.yaml --out /private/path/container-run.yaml
venv/bin/python -m developmental_ai.cluster.cli render-config \
  /private/path/container-run.yaml > /tmp/skybot-doom-config.json
```

The first command prints `config_sha256`; use that exact digest in the request
and execution allowlist. Review the prepared file before approval. It maps
`roms/doom/freedoom2.wad` to `/assets/doom/freedoom2.wad` for every composed
ViZDoom stream without changing learning options. Supply the matching files
under `doom/` in the read-only assets claim. Existing absolute paths must be
under `/assets`; traversal and output overwrite are rejected. Custom
`--assets-root` values require matching site mounts; the supplied Job uses
`/assets`. The worker checks assets before allocating the workspace or starting
the trainer. This checks availability, not WAD format or renderer operation.
The real first-step Doom canary remains outstanding.

Gateway reports for changed evidence remain available during the paid-call
cooldown. Identical evidence is deduplicated; paid calls retain their 30-minute
attempt interval across free reports and restarts. Paid access stays disabled.
`--state` accepts the service directory or the queue database file (CL-20).
Writer takeover fencing and complete learner restoration remain open; do not
activate continuous training until those gates are satisfied.
