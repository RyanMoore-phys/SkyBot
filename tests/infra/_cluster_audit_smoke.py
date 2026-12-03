"""Cross-file consistency checks for the cluster foundation, born of the 2026-10-28 audit (ASS-022 CL-14, CL-15).

The first suite (`_cluster_infrastructure_smoke.py`) checks each component on its own. These checks join the pieces that must agree and were
never compared: the Job the code renders against the queue and the manifests that must admit it, and the gateway against a damaged ledger.
Short, local, no cluster, no credentials (GOV-018).

Run: python3 tests/infra/_cluster_audit_smoke.py
"""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from developmental_ai.cluster.artifacts import commit_generation, prepare_world, verify_generation
from developmental_ai.cluster.cli import queue_path
from developmental_ai.cluster.kubernetes import render_job
from developmental_ai.cluster.observation import observe
from developmental_ai.cluster.store import Budget

BASE = json.loads((ROOT / "deploy/kubernetes/base/resources.yaml").read_text())["items"]
KUEUE = json.loads((ROOT / "deploy/kubernetes/kueue/resources.yaml").read_text())["items"]


def request(priority="normal"):
    value = json.loads((ROOT / "deploy/kubernetes/examples/canary-request.json").read_text())
    value.update(run_id="audit-one", brain="audit-one", priority=priority,
                 mode="continuous" if priority == "continuous" else "finite")
    return value


def of(items, kind, name=None):
    return [r for r in items if r["kind"] == kind and (name is None or r["metadata"]["name"] == name)]


class Consistency(unittest.TestCase):
    def test_a_damaged_ledger_denies_paid_access_instead_of_raising(self):
        value = {"run_id": "one", "state": "running", "metrics": {"heartbeat_age_seconds": 1}}
        calls = []
        with tempfile.TemporaryDirectory() as d:
            missing = observe(value, Budget(Path(d) / "never-initialised.sqlite"), lambda body: calls.append(body) or {})
            self.assertEqual(missing["observation"], "budget_denied")
            self.assertEqual(missing["source"], "local")
            damaged = Path(d) / "damaged.sqlite"
            damaged.write_bytes(b"this is not a database" * 50)
            self.assertEqual(observe(value, Budget(damaged), lambda body: calls.append(body) or {})["observation"], "budget_denied")
            locked_path = Path(d) / "locked.sqlite"
            budget = Budget(locked_path, initialize=True)
            budget.enable_after_reconciliation()
            holder = sqlite3.connect(str(locked_path), isolation_level=None)
            holder.execute("BEGIN IMMEDIATE")
            try:
                import developmental_ai.cluster.store as store
                original = store.sqlite3.connect
                store.sqlite3.connect = lambda *a, **k: original(*a, **dict(k, timeout=0.2))
                try:
                    self.assertEqual(observe(value, Budget(locked_path), lambda body: calls.append(body) or {})["observation"],
                                     "budget_denied")
                finally:
                    store.sqlite3.connect = original
            finally:
                holder.close()
        self.assertEqual(calls, [], "no provider call may happen when the ledger cannot be read")

    def test_queue_covers_every_resource_the_job_requests(self):
        pod = render_job(request())["spec"]["template"]["spec"]
        needed = set()
        for container in pod["containers"]:
            needed |= set(container["resources"].get("requests", {})) | set(container["resources"].get("limits", {}))
        queue = of(KUEUE, "ClusterQueue", "training")[0]
        covered = set(queue["spec"]["resourceGroups"][0]["coveredResources"])
        quota = {r["name"] for f in queue["spec"]["resourceGroups"][0]["flavors"] for r in f["resources"]}
        self.assertEqual(covered, quota, "every covered resource needs a quota in the flavor")
        self.assertLessEqual(needed, covered, "Kueue will not admit a workload that requests a resource its ClusterQueue does not cover")

    def test_queue_quota_holds_one_job_and_namespace_quota_holds_the_queue(self):
        pod = render_job(request())["spec"]["template"]["spec"]["containers"][0]["resources"]
        quota = {r["name"]: r["nominalQuota"] for r in of(KUEUE, "ClusterQueue")[0]["spec"]["resourceGroups"][0]["flavors"][0]["resources"]}

        def units(v):
            v = str(v)
            for suffix, mult in (("Gi", 2**30), ("Mi", 2**20), ("m", 0.001)):
                if v.endswith(suffix):
                    return float(v[:-len(suffix)]) * mult
            return float(v)
        for name, value in pod["requests"].items():
            self.assertLessEqual(units(value), units(quota[name]), name)
        self.assertEqual(int(quota["nvidia.com/gpu"]), 1, "one exclusive GPU slot")
        namespace = [r for r in of(BASE, "ResourceQuota") if r["metadata"]["namespace"] == "skybot-training"][0]["spec"]["hard"]
        for name, value in pod["limits"].items():
            if name != "nvidia.com/gpu":
                self.assertLessEqual(units(value), units(namespace["limits." + name]), "namespace limit for " + name)

    def test_job_names_resolve_to_queue_namespace_priority_and_volumes(self):
        for priority in ("continuous", "normal", "urgent"):
            job = render_job(request(priority))
            labels = job["metadata"]["labels"]
            namespace = job["metadata"]["namespace"]
            local = [r for r in of(KUEUE, "LocalQueue") if r["metadata"]["name"] == labels["kueue.x-k8s.io/queue-name"]]
            self.assertTrue(local and local[0]["metadata"]["namespace"] == namespace)
            training = [r for r in of(BASE, "Namespace") if r["metadata"]["name"] == namespace][0]
            selector = of(KUEUE, "ClusterQueue")[0]["spec"]["namespaceSelector"]["matchLabels"]
            self.assertTrue(all(training["metadata"]["labels"].get(k) == v for k, v in selector.items()))
            self.assertTrue(of(KUEUE, "WorkloadPriorityClass", labels["kueue.x-k8s.io/priority-class"]))
            pod = job["spec"]["template"]["spec"]
            self.assertTrue(of(BASE, "PriorityClass", pod["priorityClassName"]))
            self.assertTrue(of(BASE, "ServiceAccount", pod["serviceAccountName"]))
            claims = {r["metadata"]["name"] for r in of(BASE, "PersistentVolumeClaim") if r["metadata"]["namespace"] == namespace}
            for volume in pod["volumes"]:
                if "persistentVolumeClaim" in volume:
                    self.assertIn(volume["persistentVolumeClaim"]["claimName"], claims)
            defined = {v["name"] for v in pod["volumes"]}
            for container in pod["containers"]:
                self.assertLessEqual({m["name"] for m in container["volumeMounts"]}, defined)

    def test_the_trainer_toleration_and_selector_match_the_queue_flavor_and_taint_plan(self):
        pod = render_job(request())["spec"]["template"]["spec"]
        flavor = of(KUEUE, "ResourceFlavor")[0]["spec"]["nodeLabels"]
        self.assertEqual(pod["nodeSelector"], flavor)
        self.assertEqual([(t["key"], t["value"], t["effect"]) for t in pod["tolerations"]],
                         [("skybot.dev/gpu-only", "true", "NoSchedule")])     # the taint OPS-011 applies to the GPU node

    def test_support_pods_never_ask_for_the_gpu_node(self):
        for r in BASE:
            if r["kind"] in ("Deployment", "StatefulSet", "CronJob"):
                spec = r["spec"].get("template", r["spec"].get("jobTemplate", {}).get("spec", {}).get("template", {}))["spec"]
                self.assertEqual(spec["nodeSelector"].get("skybot.dev/role"), "cpu", r["metadata"]["name"])

    def test_a_world_clone_retry_after_a_late_crash_is_accepted_but_a_different_selection_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "src"; source.mkdir()
            (source / "level.dat").write_bytes(b"w")
            commit_generation(source, root / "baselines" / "base", {})
            commit_generation(source, root / "baselines" / "other", {})
            first = prepare_world(root, "baseline_clone", "base", "run-one")
            again = prepare_world(root, "baseline_clone", "base", "run-one")          # the retry after a crash that followed the commit
            self.assertEqual(first, again)
            verify_generation(again)
            with self.assertRaises(ValueError):
                prepare_world(root, "baseline_clone", "other", "run-one")              # same run, different baseline: never silently reused
            (first / "level.dat").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                prepare_world(root, "baseline_clone", "base", "run-one")               # a damaged clone is never accepted

    def test_state_option_accepts_the_directory_or_the_database_file(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(queue_path(d), Path(d) / "queue.sqlite")
            self.assertEqual(queue_path(Path(d) / "queue.sqlite"), Path(d) / "queue.sqlite")

    def test_the_trainer_image_does_not_pin_packages_the_doom_path_never_imports(self):
        pins = (ROOT / "docker/trainer/requirements.txt").read_text()
        self.assertNotIn("crafter==", pins)
        self.assertNotIn("minigrid==", pins)


if __name__ == "__main__":
    unittest.main(verbosity=2)
