"""Authenticated control/gateway HTTP processes; localhost by default.

Identities file maps SHA256(bearer token) to role, never roles supplied by callers.
Deploy only behind authenticated private TLS or the optional TLS listener.
"""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import ssl
import threading
import time

from .contracts import canonical, fingerprint
from .observation import envelope, observe, paid_provider_from_environment
from .store import Budget, Queue


class Application:
    def __init__(self, mode, state, identities, provider=None, policy=None):
        self.mode, self.state = mode, Path(state)
        self.state.mkdir(parents=True, exist_ok=True)
        self.identities = identities
        self.queue = Queue(self.state / "queue.sqlite") if mode == "control" else None
        self.budget = Budget(self.state / "budget.sqlite") if mode == "gateway" else None
        self.provider = provider
        self.policy = policy or {"images": [], "configs": [], "environments": []}
        if provider is not None:
            # A restored or restarted gateway needs explicit reconciliation; no
            # automatic trust in a possibly stale backup's enabled bit.
            with self.budget.transaction() as c:
                c.execute("UPDATE budget_meta SET enabled=0 WHERE id=1")
        self.lock = threading.Lock()

    def handle(self, method, path, token, value=None):
        if method == "GET" and path == "/healthz":
            return 200, {"ok": True, "mode": self.mode}
        role = self.identities.get(hashlib.sha256(token.encode()).hexdigest()) if token else None
        if not role:
            return 401, {"error": "unauthorized"}
        if self.mode == "gateway" and method == "GET" and path == "/budget" and role == "operator":
            return 200, self.budget.snapshot()
        if self.mode == "gateway" and method == "GET" and path == "/report" and role in ("operator", "observer"):
            last = self.state / "last_observation.json"
            return 200, json.loads(last.read_text()) if last.exists() else {"status": "unknown"}
        if self.mode == "control":
            if method == "POST" and path == "/runs" and role in ("submitter", "operator"):
                if (not isinstance(value, dict) or value.get("image") not in self.policy.get("images", [])
                        or value.get("config_sha256") not in self.policy.get("configs", [])
                        or value.get("environment") not in self.policy.get("environments", [])):
                    return 403, {"error": "execution policy denied"}
                created = self.queue.submit(value, urgent=role == "operator")
                return (201 if created else 200), {"run_id": value["run_id"], "created": created}
            if method == "GET" and path == "/runs" and role in ("submitter", "operator"):
                return 200, self.queue.list()
            if method == "POST" and path == "/telemetry" and role == "collector":
                clean = envelope(value)
                with self.lock:
                    tmp = self.state / "telemetry.tmp"
                    tmp.write_text(canonical({"observed_at": time.time(), "data": clean}))
                    tmp.replace(self.state / "telemetry.json")
                return 200, {"stored": True}
            if method == "GET" and path == "/telemetry" and role in ("observer", "operator"):
                path = self.state / "telemetry.json"
                if not path.exists():
                    return 200, {"run_id": "unknown", "state": "unknown", "metrics": {}}
                saved = json.loads(path.read_text())
                clean = saved["data"]
                age = max(0, time.time() - saved["observed_at"])
                clean["metrics"]["heartbeat_age_seconds"] = clean["metrics"].get("heartbeat_age_seconds", 0) + age
                return 200, clean
        if self.mode == "gateway" and method == "POST" and path == "/observe" and role == "observer":
            clean = envelope(value)
            with self.lock:
                stamp = self.state / "last_observation.json"
                last = json.loads(stamp.read_text()) if stamp.exists() else {}
                now = time.time()
                digest = fingerprint(clean)
                if last.get("digest") == digest:
                    return 200, {"skipped": True, "reason": "unchanged"}
                # Preserve the paid clock through free reports and restarts.
                # Old-format stamps conservatively retain their prior cooldown.
                paid_at = last.get("paid_at", last.get("at"))
                paid_digest = last.get("paid_digest", last.get("digest"))
                eligible = (self.provider is not None and digest != paid_digest
                            and (paid_at is None or now - paid_at >= 1800))
                report = observe(clean)  # local failures are never held by the paid cooldown
                record = {"at": now, "digest": digest, "report": report,
                          "paid_at": paid_at, "paid_digest": paid_digest}
                tmp = self.state / "last_observation.tmp"
                if eligible:
                    record.update(paid_at=now, paid_digest=digest)
                    # Persist the attempt before sending; a crash cannot erase its cooldown.
                    tmp.write_text(canonical(record))
                    tmp.replace(stamp)
                    report = observe(clean, self.budget, self.provider)
                    record["report"] = report
                reports = self.state / "reports"
                reports.mkdir(exist_ok=True)
                (reports / (str(time.time_ns()) + ".json")).write_text(canonical(report))
                tmp.write_text(canonical(record))
                tmp.replace(stamp)
                return 200, report
        return 403, {"error": "forbidden"}


def handler(application):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # no request bodies/tokens/paths in access logs

        def do_GET(self):
            self.respond("GET")

        def do_POST(self):
            self.respond("POST")

        def respond(self, method):
            self.connection.settimeout(10)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 16384 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("invalid size")
                data = json.loads(self.rfile.read(length)) if length else None
                auth = self.headers.get("Authorization", "")
                token = auth[7:] if auth.startswith("Bearer ") else ""
                status, result = application.handle(method, self.path, token, data)
            except (ValueError, TypeError, KeyError):
                status, result = 400, {"error": "invalid request"}
            except Exception:
                status, result = 503, {"error": "service unavailable"}
            payload = canonical(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("control", "gateway"), required=True)
    ap.add_argument("--state", default="/state")
    ap.add_argument("--identities", required=True)
    ap.add_argument("--policy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    identities = json.loads(Path(args.identities).read_text())
    policy = json.loads(Path(args.policy).read_text()) if args.policy else None
    app = Application(args.mode, args.state, identities,
                      paid_provider_from_environment() if args.mode == "gateway" else None, policy)
    server = ThreadingHTTPServer((args.host, args.port), handler(app))
    if os.getenv("SKYBOT_TLS_CERT"):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(os.environ["SKYBOT_TLS_CERT"], os.environ["SKYBOT_TLS_KEY"])
        server.socket = context.wrap_socket(server.socket, server_side=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
