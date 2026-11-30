"""Campaign control API: the ONLY thing the Start / Pause / Stop buttons of the Grafana dashboard "SkyBot Tests" can reach
(owner request 2026-11-04; ASS-013 section 20). It runs on `main` and does nothing but call the campaign's own control script:

    POST /control/start   ->  campaign_ctl.sh start        resume; also cancels a pending pause
    POST /control/pause   ->  campaign_ctl.sh stop-after   the running task finishes, then nothing new starts
    POST /control/stop    ->  campaign_ctl.sh stop         stop NOW: the running task ends, its current seed repeats on start
    POST /control/retire  ->  tools/campaign_retire.py retire  body {"stage": "<id or prefix*>", "reason": "..."}: the task (and
                              what can only follow it) leaves the queue, the tables and the counters; the driver never starts it
    POST /control/restore ->  tools/campaign_retire.py restore body {"stage": "<the exact pattern retired>"}
    GET  /health          ->  {"ok": true}

Guards (each with its escape, CLAUDE.md 4.1):
  token     header X-Campaign-Token must equal CONTROL_TOKEN (constant-time compare); the token lives only in
            observer/control.env on `main` and in the deployed dashboard file on the monitor host, never in this repository.
  origin    a browser request must come from CONTROL_ORIGIN (the Grafana address); CORS answers only that origin.
  one at a time, and not more often than every MIN_INTERVAL_S: a second press while one runs gets 409, too soon 429.
  audit     every request, accepted or refused, is a line in observer/control.log.
After an action the board is pushed at once (scripts/campaign_board_push.sh), so the dashboard shows the new state.
Contracts: tests/campaign/_campaign_control_smoke.py.

Run (on main, as the campaign's user; see scripts/systemd/skybot-campaign-control.service):
    python scripts/campaign_control.py --env /workspace/experiments/campaign_20261022/observer/control.env
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ACTIONS = {"start": "start", "pause": "stop-after", "stop": "stop"}
REGISTER_ACTIONS = ("retire", "restore")           # ASS-013 section 39: answered at once, with the register's own verdict
MIN_INTERVAL_S = 20.0


def load_env(path: str) -> dict:
    out = {}
    for ln in open(path):
        ln = ln.strip()
        if ln and not ln.startswith("#") and "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


class Control:
    def __init__(self, token: str, origin: str, ctl: list, log_path: str, push: list = None, min_interval: float = MIN_INTERVAL_S,
                 retire_cmd: list = None):
        if len(token) < 24:
            raise SystemExit("CONTROL_TOKEN must be at least 24 characters")
        self.token, self.origin, self.ctl, self.log_path, self.push = token, origin.rstrip("/"), ctl, log_path, push
        self.min_interval = min_interval
        self.retire_cmd = retire_cmd
        self.lock = threading.Lock()
        self.busy = False
        self.last = 0.0

    def log(self, **kw):
        kw = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(kw) + "\n")

    def register(self, action: str, body: dict):
        """Retire or restore through tools/campaign_retire.py; returns (http code, answer). Its own refusals (no such task, a
        running task, a missing reason) come back to the person who pressed the button."""
        if not self.retire_cmd:
            return 404, {"ok": False, "error": "retire is not configured on this service"}
        stage = str(body.get("stage", "")).strip()
        args = [action, stage] + (["--reason", str(body.get("reason", ""))] if action == "retire" else []) + ["--by", "owner (dashboard)"]
        try:
            r = subprocess.run(self.retire_cmd + args, capture_output=True, text=True, timeout=60)
        except Exception as e:                         # noqa: BLE001
            self.log(event="error", action=action, error=f"{type(e).__name__}: {e}")
            return 500, {"ok": False, "error": "the retire tool did not run; nothing was changed"}
        self.log(event="done", action=action, stage=stage, rc=r.returncode, output=(r.stdout + r.stderr)[-1500:])
        if r.returncode != 0:
            return 400, {"ok": False, "error": (r.stderr.strip().splitlines() or ["refused"])[-1].replace("REFUSED: ", "")}
        if self.push:
            threading.Thread(target=lambda: subprocess.run(self.push, capture_output=True, text=True, timeout=300), daemon=True).start()
        try:
            out = json.loads(r.stdout)
        except ValueError:
            out = {}
        n = len(out.get("tasks", []))
        msg = (f"Retired {stage} ({n} task{'s' if n != 1 else ''}). It leaves the board at the next refresh." if action == "retire"
               else f"Restored {stage}. It returns to the board at the next refresh.")
        return 200, {"ok": True, "action": action, "message": msg}

    def run(self, action: str):
        try:
            r = subprocess.run(self.ctl + [ACTIONS[action]], capture_output=True, text=True, timeout=1200)
            self.log(event="done", action=action, rc=r.returncode, output=(r.stdout + r.stderr)[-1500:])
            if self.push:
                subprocess.run(self.push, capture_output=True, text=True, timeout=300)
        except Exception as e:                         # a failed action is logged; the service stays up
            self.log(event="error", action=action, error=f"{type(e).__name__}: {e}")
        finally:
            with self.lock:
                self.busy = False


def make_handler(c: Control):
    class H(BaseHTTPRequestHandler):
        server_version = "skybot-campaign-control"

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if self.headers.get("Origin", "").rstrip("/") == c.origin:
                self.send_header("Access-Control-Allow-Origin", c.origin)
                self.send_header("Vary", "Origin")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):                     # the audit log replaces the default stderr lines
            pass

        def _refuse(self, code, why, action=None):
            c.log(event="refused", action=action, why=why, client=self.client_address[0], origin=self.headers.get("Origin"))
            self._send(code, {"ok": False, "error": why})

        def do_OPTIONS(self):
            if self.headers.get("Origin", "").rstrip("/") != c.origin:
                return self._refuse(403, "origin not allowed")
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", c.origin)
            self.send_header("Access-Control-Allow-Methods", "POST, GET")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Campaign-Token")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Vary", "Origin")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "busy": c.busy})
            self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(n, 65536)) if n else b""
            parts = self.path.strip("/").split("/")
            action = parts[1] if len(parts) == 2 and parts[0] == "control" else None
            origin = self.headers.get("Origin")
            if origin is not None and origin.rstrip("/") != c.origin:
                return self._refuse(403, "origin not allowed", action)
            if not hmac.compare_digest(self.headers.get("X-Campaign-Token", ""), c.token):
                return self._refuse(401, "missing or wrong token", action)
            if action in REGISTER_ACTIONS:
                try:
                    body = json.loads(raw or b"{}")
                    body = body if isinstance(body, dict) else {}
                except ValueError:
                    return self._refuse(400, "the body is not JSON", action)
                with c.lock:
                    if c.busy:
                        return self._refuse(409, "another action is still running", action)
                    c.busy = True
                try:
                    c.log(event="accepted", action=action, stage=str(body.get("stage", ""))[:130], client=self.client_address[0], origin=origin)
                    code, answer = c.register(action, body)
                finally:
                    with c.lock:
                        c.busy = False
                return self._send(code, answer)
            if action not in ACTIONS:
                return self._refuse(404, "unknown action", action)
            with c.lock:
                if c.busy:
                    return self._refuse(409, "another action is still running", action)
                if time.time() - c.last < c.min_interval:
                    return self._refuse(429, f"wait {c.min_interval:.0f} s between actions", action)
                c.busy, c.last = True, time.time()
            c.log(event="accepted", action=action, client=self.client_address[0], origin=origin)
            threading.Thread(target=c.run, args=(action,), daemon=True).start()
            msg = {"start": "Starting the campaign.", "pause": "Pause requested: the running task finishes, then nothing new starts.",
                   "stop": "Stopping now: the running task ends and its current seed will repeat on start."}[action]
            self._send(202, {"ok": True, "action": action, "message": msg + " The board refreshes when it is done."})
    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, help="control.env with CONTROL_TOKEN, CONTROL_ORIGIN, CONTROL_BIND, CONTROL_PORT")
    a = ap.parse_args(argv)
    env = load_env(a.env)
    obs = os.path.dirname(os.path.abspath(a.env))
    root = env.get("CAMPAIGN_ROOT", os.path.dirname(obs))
    c = Control(env["CONTROL_TOKEN"], env["CONTROL_ORIGIN"], ["bash", os.path.join(root, "campaign_ctl.sh")],
                os.path.join(obs, "control.log"),
                push=["/usr/bin/flock", "-w", "120", "/tmp/campaign_board.lock", "/bin/bash", os.path.join(obs, "campaign_board_push.sh")],
                retire_cmd=[env.get("CONTROL_PYTHON", "/workspace/devai/venv_mc/bin/python"), os.path.join(obs, "campaign_retire.py"), "--root", root])
    srv = ThreadingHTTPServer((env.get("CONTROL_BIND", "0.0.0.0"), int(env.get("CONTROL_PORT", "8765"))), make_handler(c))
    c.log(event="listening", bind=env.get("CONTROL_BIND", "0.0.0.0"), port=int(env.get("CONTROL_PORT", "8765")))
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
