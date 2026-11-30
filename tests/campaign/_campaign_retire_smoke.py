"""Contracts for the owner's RETIRE register (owner, 2026-11-20: "a manual option for me to remove / subsugate these denied tests
so that they don't appear on the main page and not on the grafana counter ... deny tasks (either tasks that will happen, waiting,
or stopped)"; ASS-013 section 39): tools/campaign_retire.py, its use by tools/campaign_board.py, the driver's block_reason
(tools/campaign.py), the control service's retire/restore actions (scripts/campaign_control.py) and the dashboard's forms.

  A  THE REGISTER: retire writes {pattern, reason, at, by} atomically and logs RETIRE to campaign.log; it REFUSES a pattern that
     matches nothing, a running task, an empty reason and a malformed pattern (the register unchanged by each); restore removes
     the exact pattern and refuses one that is not there; a prefix ending in * covers a whole family.
  B  THE BOARD: a retired task is `retired`, outside the queue and every counter, with its reason; a task that can only follow
     it (the gate's dependent) goes with it; a FINISHED task is never relabelled. FALSIFIER: the same fake campaign without the
     register counts 2 waiting for a person (the gate and its dependent) and 1 blocked; with it, 0 and 0, and `retired_stages` counts them.
     An unreadable register retires NOTHING and says so (it never hides a task by accident).
  C  THE DRIVER never starts a retired task: block_reason returns "retired by the owner: <reason>" for a pending task and
     nothing for a RUNNING one (retiring never changes a live process); with no register it returns what it returned before.
  D  THE BUTTONS: POST /control/retire with {stage, reason} and the token retires (200, with the count); a refusal from the
     register comes back as 400 with its reason; no token -> 401; POST /control/restore restores (200).
  E  THE DASHBOARD has the Retire form (elements stage, reason) and the Restore form (stage) posting to /control/retire and
     /control/restore, a Retired tasks table and a Retired counter; the "wait for a person, or blocked" table still selects only
     those two statuses (so a retired task never appears there).

Run:
    PYTHONPATH=. python tests/campaign/_campaign_retire_smoke.py
"""
import importlib.util
import json
import os
import sys
import threading
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campaign_retire as RT  # noqa: E402
import campaign_board_dashboard as DASH  # noqa: E402
import campaign_control as CC  # noqa: E402
import _campaign_board_smoke as BS  # noqa: E402  (its fake driver, log and state)

FAILS = []
TOKEN = "t" * 32
ORIGIN = "http://grafana.example"


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def refused(fn):
    try:
        fn()
        return False
    except ValueError:
        return True


def main() -> int:
    print("[campaign-retire] ASS-013 section 39")
    root, drv = BS.setup("retire_a")
    reg = os.path.join(root, RT.REGISTER)
    r1 = RT.retire(root, "human", "categorical gate closed for good", by="test")
    before = open(reg).read()
    bad = [refused(lambda: RT.retire(root, "nothing_like_this", "x")), refused(lambda: RT.retire(root, "port_run", "x")),
           refused(lambda: RT.retire(root, "pol_next", "  ")), refused(lambda: RT.retire(root, "../etc", "x")),
           refused(lambda: RT.restore(root, "never_retired"))]
    unchanged = open(reg).read() == before
    fam = RT.retire(root, "pol_*", "a whole family", by="test")
    log = open(os.path.join(root, "campaign.log")).read()
    RT.restore(root, "pol_*")
    check("A", r1["tasks"] == ["human"] and all(bad) and unchanged and {"pol_next", "pol_check"} <= set(fam["tasks"])
          and "RETIRE human" in log and "RETIRE pol_*" in log and [e["pattern"] for e in RT.load(root)["entries"]] == ["human"],
          f"retired {r1['tasks']}; refusals (no match, running, no reason, bad pattern, restore absent) {bad}; register unchanged "
          f"by them {unchanged}; family pol_* -> {fam['tasks']}, then restored")

    plain_root, plain_drv = BS.setup("retire_plain")
    base = BS.build(plain_root, plain_drv)["meta"]
    RT.retire(root, "wm_blocked", "held program closed", by="test")
    RT.retire(root, "old_done", "finished long ago", by="test")
    b = BS.build(root, drv)
    rows = {r["id"]: r for r in b["stages"]}
    m = b["meta"]
    bad_root, bad_drv = BS.setup("retire_bad")
    open(os.path.join(bad_root, RT.REGISTER), "w").write("{not json")
    mb = BS.build(bad_root, bad_drv)["meta"]
    check("B", base["waiting_person_stages"] == 2 and base["blocked_stages"] == 1
          and m["waiting_person_stages"] == 0 and m["blocked_stages"] == 0 and m["retired_stages"] == 3
          and rows["human"]["status"] == "retired" and rows["cat_after_gate"]["status"] == "retired"
          and "follows a retired task (human)" in rows["cat_after_gate"]["why"] and rows["wm_blocked"]["priority"] is None
          and rows["old_done"]["status"] == "done" and rows["port_run"]["status"] != "retired"
          and m["queued_stages"] == base["queued_stages"]
          and mb["retired_stages"] == 0 and mb["blocked_stages"] == 1 and "unreadable" in mb["retire_register_error"],
          f"without the register: waiting {base['waiting_person_stages']}, blocked {base['blocked_stages']}; with it: waiting "
          f"{m['waiting_person_stages']}, blocked {m['blocked_stages']}, retired {m['retired_stages']}; the gate's dependent: "
          f"{rows['cat_after_gate']['why']!r}; a finished task stays {rows['old_done']['status']}; an unreadable register: "
          f"retired {mb['retired_stages']}, blocked {mb['blocked_stages']}")

    spec = importlib.util.spec_from_file_location("campaign_driver_t", os.path.join(ROOT, "tools", "campaign.py"))
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    states = {"pol_next": {"status": "pending"}, "port_run": {"status": "running"}}
    fake = types.SimpleNamespace(c=types.SimpleNamespace(root=root, code=root), st=lambda sid: states[sid], by_id={})
    RT.retire(root, "pol_next", "denied before it ran", by="test")
    RT.retire(root, "port_*", "a family that includes the running task", status={"port_x": "pending"}, by="test")
    pend = D.Campaign.block_reason(fake, {"id": "pol_next", "requires": []})
    run_reason = D.Campaign.block_reason(fake, {"id": "port_run", "requires": []})
    empty = types.SimpleNamespace(c=types.SimpleNamespace(root=plain_root, code=plain_root), st=lambda sid: states[sid], by_id={})
    none_reason = D.Campaign.block_reason(empty, {"id": "pol_next", "requires": []})
    check("C", pend == "retired by the owner: denied before it ran" and run_reason is None and none_reason is None,
          f"a pending retired task: {pend!r}; a running one under a retired prefix: {run_reason!r}; without a register: {none_reason!r}")
    RT.restore(root, "port_*")

    c = CC.Control(TOKEN, ORIGIN, ["true"], os.path.join(root, "control.log"), push=None, min_interval=0.0,
                   retire_cmd=[sys.executable, os.path.join(ROOT, "tools", "campaign_retire.py"), "--root", root])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), CC.make_handler(c))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path, body, token=TOKEN):
        hdr = {"Content-Type": "application/json", "Origin": ORIGIN}
        if token:
            hdr["X-Campaign-Token"] = token
        rq = urllib.request.Request(url + path, data=json.dumps(body).encode(), method="POST", headers=hdr)
        try:
            with urllib.request.urlopen(rq, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    s1, a1 = post("/control/retire", {"stage": "pol_check", "reason": "denied from the dashboard"})
    s2, a2 = post("/control/retire", {"stage": "no_such_task", "reason": "x"})
    s3, _ = post("/control/retire", {"stage": "pol_check", "reason": "x"}, token=None)
    s4, a4 = post("/control/restore", {"stage": "pol_check"})
    srv.shutdown()
    check("D", s1 == 200 and "Retired pol_check (1 task)" in a1.get("message", "") and s2 == 400 and "no task matches" in a2.get("error", "")
          and s3 == 401 and s4 == 200 and all(e["pattern"] != "pol_check" for e in RT.load(root)["entries"]),
          f"retire {s1} {a1.get('message')!r}; unknown task {s2} {a2.get('error')!r}; no token {s3}; restore {s4} {a4.get('message')!r}")

    dash = DASH.build()
    forms = {p["options"]["update"]["url"].rsplit("/", 1)[1]: p for p in dash["panels"] if p.get("type") == "volkovlabs-form-panel"}
    els = {k: [e["id"] for e in p["options"]["elements"]] for k, p in forms.items() if k in ("retire", "restore")}
    titles = [p.get("title") for p in dash["panels"]]
    wait = next(p for p in dash["panels"] if p.get("title") == "Wait for a person, or blocked")
    wait_sql = json.dumps(wait.get("targets", []))
    check("E", els == {"retire": ["stage", "reason"], "restore": ["stage"]} and "Retired tasks" in titles and "Retired" in titles
          and "status IN ('blocked', 'waits for a person')" in wait_sql,
          f"forms {els}; panels Retired tasks and Retired present; the waiting/blocked table selects only its two statuses")
    print(f"[campaign-retire] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
