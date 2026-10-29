"""Render reviewable Jobs and reconcile one admitted run; no shell execution."""
import base64
import json
import os
from pathlib import Path
import ssl
import urllib.error
import urllib.parse
import urllib.request

from .contracts import canonical, fingerprint, validate_run


def security():
    return {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]}}


def job_name(row):
    return "run-" + row["id"] + "-" + str(row["segment"])


def render_job(request, segment=0, generation=1):
    request = validate_run(request, urgent=True)
    if request["environment"] == "minecraft":
        raise ValueError("Minecraft trainer/client integration is not certified; server template is separate")
    if request["environment"] != "canary" and request["mode"] == "continuous":
        raise ValueError("continuous learner resume requires checkpoint acceptance")
    name = "run-" + request["run_id"] + "-" + str(segment)
    data = base64.b64encode(canonical(request).encode()).decode()
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": {
        "name": name, "namespace": "skybot-training", "labels": {
            "app": "trainer", "skybot.dev/run": request["run_id"],
            "kueue.x-k8s.io/queue-name": "training",
            "kueue.x-k8s.io/priority-class": "skybot-" + request["priority"]},
        "annotations": {"skybot.dev/request-sha256": fingerprint(request)}},
        "spec": {"suspend": True, "backoffLimit": 0, "parallelism": 1, "completions": 1,
            "template": {"metadata": {"labels": {"app": "trainer", "skybot.dev/run": request["run_id"]}},
                "spec": {"serviceAccountName": "trainer", "automountServiceAccountToken": False,
                    "restartPolicy": "Never", "terminationGracePeriodSeconds": 360,
                    "priorityClassName": "skybot-" + request["priority"],
                    "nodeSelector": {"skybot.dev/role": "gpu"},
                    "tolerations": [{"key": "skybot.dev/gpu-only", "operator": "Equal",
                                     "value": "true", "effect": "NoSchedule"}],
                    "securityContext": {"runAsNonRoot": True, "runAsUser": 10001,
                                        "runAsGroup": 10001, "fsGroup": 10001,
                                        "seccompProfile": {"type": "RuntimeDefault"}},
                    "containers": [{"name": "trainer", "image": request["image"],
                        "securityContext": security(),
                        "command": ["python", "-m", "developmental_ai.cluster.worker"],
                        "args": ["--request", data, "--segment", str(segment),
                                 "--generation", str(generation)],
                        "env": [{"name": "PYTHONDONTWRITEBYTECODE", "value": "1"},
                                {"name": "PYTHONPATH", "value": "/app"},
                                {"name": "HOME", "value": "/tmp"}],
                        "resources": {"requests": {"cpu": "1", "memory": "2Gi", "ephemeral-storage": "1Gi"},
                                      "limits": {"nvidia.com/gpu": 1, "cpu": "4", "memory": "12Gi",
                                                 "ephemeral-storage": "4Gi"}},
                        "volumeMounts": [{"name": "work", "mountPath": "/work"},
                                         {"name": "archive", "mountPath": "/archive"},
                                         {"name": "config", "mountPath": "/config", "readOnly": True},
                                         {"name": "assets", "mountPath": "/assets", "readOnly": True},
                                         {"name": "tmp", "mountPath": "/tmp"}]}],
                    "volumes": [{"name": "work", "persistentVolumeClaim": {"claimName": "training-state"}},
                                {"name": "archive", "persistentVolumeClaim": {"claimName": "training-archive"}},
                                {"name": "assets", "persistentVolumeClaim": {"claimName": "game-assets"}},
                                {"name": "config", "configMap": {"name": "config-" + request["config_sha256"][:16]}},
                                {"name": "tmp", "emptyDir": {"sizeLimit": "1Gi"}}]}}}}


class Client:
    def __init__(self):
        host = os.environ["KUBERNETES_SERVICE_HOST"]
        if ":" in host:
            host = "[" + host + "]"
        self.base = "https://" + host + ":" + os.getenv("KUBERNETES_SERVICE_PORT", "443")
        self.root = Path("/var/run/secrets/kubernetes.io/serviceaccount")
        self.context = ssl.create_default_context(cafile=str(self.root / "ca.crt"))

    def request(self, method, path, value=None):
        token = (self.root / "token").read_text().strip()
        req = urllib.request.Request(self.base + path, method=method,
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
            data=canonical(value).encode() if value is not None else None)
        try:
            with urllib.request.urlopen(req, context=self.context, timeout=15) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404 and method == "GET":
                return None
            raise


def reconcile(queue, client, policy):
    row = queue.claim()
    if not row:
        return "idle"
    request = json.loads(row["request"])
    if (request["image"] not in policy.get("images", [])
            or request["config_sha256"] not in policy.get("configs", [])
            or request["environment"] not in policy.get("environments", ["canary"])):
        queue.fail(row["id"])
        return "policy_rejected"
    path = "/apis/batch/v1/namespaces/skybot-training/jobs"
    name = job_name(row)
    job = client.request("GET", path + "/" + name)
    if job is None:
        try:
            spec = render_job(request, row["segment"], row["generation"])
        except ValueError:
            queue.fail(row["id"])
            return "unsupported_run"
        client.request("POST", path, spec)
        return "submitted"
    if job["metadata"].get("annotations", {}).get("skybot.dev/request-sha256") != fingerprint(request):
        queue.fail(row["id"])
        return "identity_mismatch"
    conditions = {x["type"] for x in job.get("status", {}).get("conditions", []) if x.get("status") == "True"}
    if "Failed" in conditions:
        queue.fail(row["id"])
        return "recovery_required"
    if "Complete" not in conditions:
        return "waiting"
    pods = client.request("GET", "/api/v1/namespaces/skybot-training/pods?labelSelector=" +
                          urllib.parse.quote("batch.kubernetes.io/job-name=" + name))
    for pod in pods.get("items", []):
        if not any(ref.get("uid") == job["metadata"].get("uid")
                   for ref in pod["metadata"].get("ownerReferences", [])):
            continue
        for status in pod.get("status", {}).get("containerStatuses", []):
            done = status.get("state", {}).get("terminated", {})
            if status.get("name") == "trainer" and done.get("exitCode") == 0:
                try:
                    result = json.loads(done.get("message", "{}"))
                    if (result.get("run_id") == row["id"] and result.get("generation") == row["generation"]
                            and result.get("segment") == row["segment"] and result.get("verified") is True):
                        queue.finish(row["id"], row["generation"], result["artifact"])
                        return "completed"
                except (ValueError, TypeError, KeyError, AttributeError):
                    pass  # invalid completion becomes an explicit recovery hold below
    queue.fail(row["id"])
    return "completion_evidence_missing"
