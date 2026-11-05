"""Offline rendering, explicit operator utilities and opt-in dispatch."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

from .artifacts import commit_generation, hash_file, verify_generation
from .contracts import canonical
from .kubernetes import Client, reconcile, render_job
from .store import Budget, Queue


def queue_path(value):
    """`--state` is the queue database file for dispatch and resolve-failure but a directory for the service (CL-20): accept both."""
    path = Path(value)
    return path / "queue.sqlite" if path.is_dir() else path


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render-job")
    render.add_argument("request")
    config = sub.add_parser("render-config")
    config.add_argument("config")
    prepare = sub.add_parser("prepare-doom-config")
    prepare.add_argument("config")
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--assets-root", default="/assets")
    dispatch = sub.add_parser("dispatch")
    dispatch.add_argument("--state", required=True)
    dispatch.add_argument("--policy", required=True)
    dispatch.add_argument("--once", action="store_true")
    submit = sub.add_parser("submit")
    submit.add_argument("request")
    submit.add_argument("--url", required=True)
    submit.add_argument("--token-file", required=True)
    budget = sub.add_parser("budget-init")
    budget.add_argument("path")
    budget = sub.add_parser("budget-enable")
    budget.add_argument("path")
    budget.add_argument("--reconciled", action="store_true", required=True)
    budget = sub.add_parser("budget-status")
    budget.add_argument("path")
    budget = sub.add_parser("budget-reconcile")
    budget.add_argument("path")
    budget.add_argument("--reservation", required=True)
    budget.add_argument("--actual-microdollars", type=int, required=True)
    budget.add_argument("--evidence", required=True)
    budget.add_argument("--provider-confirmed", action="store_true", required=True)
    verify = sub.add_parser("verify-generation")
    verify.add_argument("path")
    recovery = sub.add_parser("resolve-failure")
    recovery.add_argument("--state", required=True)
    recovery.add_argument("--run-id", required=True)
    recovery.add_argument("--evidence", required=True)
    recovery.add_argument("--confirmed-stopped", action="store_true", required=True)
    args = ap.parse_args()
    if args.command == "render-job":
        print(json.dumps(render_job(json.loads(Path(args.request).read_text())), indent=2))
    elif args.command == "prepare-doom-config":
        import yaml
        from .configuration import prepare_doom_config
        prepared = prepare_doom_config(yaml.safe_load(Path(args.config).read_text()), args.assets_root)
        # Exclusive creation prevents accidental replacement of an approved config.
        with Path(args.out).open("x") as output:
            yaml.safe_dump(prepared, output, sort_keys=False)
        print("config_sha256=" + hash_file(args.out))
    elif args.command == "render-config":
        digest = hash_file(args.config)
        print(json.dumps({"apiVersion": "v1", "kind": "ConfigMap", "immutable": True,
                          "metadata": {"name": "config-" + digest[:16], "namespace": "skybot-training"},
                          "data": {"run.yaml": Path(args.config).read_text()}}, indent=2))
    elif args.command == "dispatch":
        queue, client = Queue(queue_path(args.state)), Client()
        policy = json.loads(Path(args.policy).read_text())
        while True:
            try:
                print(reconcile(queue, client, policy), flush=True)
            except Exception as error:
                print("reconciliation unavailable: " + type(error).__name__, flush=True)
                if args.once:
                    raise
            if args.once:
                break
            time.sleep(10)
    elif args.command == "submit":
        if not args.url.startswith("https://"):
            raise ValueError("submission requires private HTTPS endpoint")
        token = Path(args.token_file).read_text().strip()
        req = urllib.request.Request(args.url.rstrip("/") + "/runs", method="POST",
            data=Path(args.request).read_bytes(), headers={"Authorization": "Bearer " + token,
                                                         "Content-Type": "application/json"})
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **kw):
                return None
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=30) as response:
            result = json.load(response)
        print(canonical(result))
    elif args.command == "budget-init":
        Budget(args.path, initialize=True)
        print("Initialized disabled ledger; reconciliation required before enabling.")
    elif args.command == "budget-enable":
        Budget(args.path).enable_after_reconciliation()
    elif args.command == "budget-status":
        print(json.dumps(Budget(args.path).snapshot(), indent=2))
    elif args.command == "budget-reconcile":
        if not 1 <= len(args.evidence) <= 256:
            raise ValueError("bounded provider evidence reference required")
        Budget(args.path).settle(args.reservation, args.actual_microdollars,
                                {"provider_confirmed": True, "evidence": args.evidence})
    elif args.command == "verify-generation":
        print(verify_generation(args.path))
    elif args.command == "resolve-failure":
        Queue(queue_path(args.state)).resolve_failure(args.run_id, args.evidence, args.confirmed_stopped)
        print("Failed attempt closed; state retained. Any retry requires a new run ID.")


if __name__ == "__main__":
    main()
