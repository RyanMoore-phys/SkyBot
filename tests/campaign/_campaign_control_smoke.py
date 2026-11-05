"""Campaign control API contracts (owner request 2026-11-04: Start / Pause / Stop buttons on the dashboard; scripts/campaign_control.py;
ASS-013 section 20). A real server on a free local port, with a FAKE campaign_ctl.sh that only records what it was asked.

Contracts:
  A. Each button maps to the campaign's own control: start -> `start`, pause -> `stop-after`, stop -> `stop`, and nothing else.
  B. The token is required: none or a wrong one is 401, and campaign_ctl is not run.
  C. Only the dashboard's origin: a browser request from another origin is 403; the CORS preflight answers only the allowed origin.
  D. One at a time and not too often: a second press within the interval is 429; an unknown action is 404.
  E. Every request, accepted or refused, is in the audit log; the token never appears in it.

Run: PYTHONPATH=. python tests/campaign/_campaign_control_smoke.py
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from http.server import ThreadingHTTPServer  # noqa: E402

import campaign_control as CC  # noqa: E402

N = [0]
TMP = tempfile.mkdtemp(prefix="control_smoke_")
TOKEN = "t" * 40
ORIGIN = "http://grafana.example:3000"


def ok(msg):
    N[0] += 1
    print(f"  {N[0]}. ok    {msg}")


def req(base, path, method="POST", token=TOKEN, origin=ORIGIN):
    r = urllib.request.Request(base + path, method=method, data=b"{}" if method == "POST" else None)
    if token is not None:
        r.add_header("X-Campaign-Token", token)
    if origin is not None:
        r.add_header("Origin", origin)
    if method == "OPTIONS":
        r.add_header("Access-Control-Request-Method", "POST")
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def main():
    calls = os.path.join(TMP, "calls.txt")
    fake = os.path.join(TMP, "campaign_ctl.sh")
    open(fake, "w").write(f'#!/bin/bash\necho "$1" >> {calls}\n')
    log = os.path.join(TMP, "control.log")
    c = CC.Control(TOKEN, ORIGIN, ["bash", fake], log, push=None, min_interval=0.0)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), CC.make_handler(c))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def wait_idle():
        for _ in range(100):
            if not c.busy:
                return
            time.sleep(0.05)

    print("A. each button maps to the campaign's own control")
    for action in ("pause", "start", "stop"):
        code, hdr, body = req(base, f"/control/{action}")
        assert code == 202 and json.loads(body)["ok"] and hdr.get("Access-Control-Allow-Origin") == ORIGIN, (code, body)
        wait_idle()
    assert open(calls).read().split() == ["stop-after", "start", "stop"], open(calls).read()
    ok("pause -> stop-after, start -> start, stop -> stop (202, with the CORS header for the dashboard)")
    print("B. the token is required")
    before = open(calls).read()
    assert req(base, "/control/stop", token=None)[0] == 401 and req(base, "/control/stop", token="x" * 40)[0] == 401
    time.sleep(0.2)
    assert open(calls).read() == before
    ok("no token or a wrong one: 401, and campaign_ctl is not run")
    print("C. only the dashboard's origin")
    assert req(base, "/control/stop", origin="http://evil.example")[0] == 403
    code, hdr, _ = req(base, "/control/stop", method="OPTIONS")
    assert code == 204 and hdr.get("Access-Control-Allow-Origin") == ORIGIN and "X-Campaign-Token" in hdr.get("Access-Control-Allow-Headers", "")
    assert req(base, "/control/stop", method="OPTIONS", origin="http://evil.example")[0] == 403
    assert open(calls).read() == before
    ok("another origin is 403 (request and preflight); the preflight allows only the dashboard and the token header")
    print("D. one at a time, and not too often")
    c.min_interval = 60.0
    c.last = time.time()
    assert req(base, "/control/start")[0] == 429
    assert req(base, "/control/reboot")[0] == 404
    assert open(calls).read() == before
    ok("a second press within the interval is 429; an unknown action is 404; neither runs anything")
    print("E. audit")
    lines = [json.loads(x) for x in open(log)]
    assert sum(1 for x in lines if x["event"] == "accepted") == 3 and sum(1 for x in lines if x["event"] == "done") == 3
    assert sum(1 for x in lines if x["event"] == "refused") >= 6 and TOKEN not in open(log).read()
    ok(f"{len(lines)} audit lines: every accepted, done and refused request; the token is never written")
    srv.shutdown()


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("[_campaign_control_smoke] ALL PASS")
