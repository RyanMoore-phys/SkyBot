"""Campaign board contracts (owner requests of 2026-11-04; tools/campaign_board.py, tools/campaign_history_merge.py,
tools/campaign_board_dashboard.py; ASS-013 section 20). A FAKE driver, log and state: no host needed.

The owner's rules, and the contract that holds each:
  A. Read-only, and from the driver: the state file is unchanged; the driver's Campaign.__init__ (which writes files on the
     real driver) is never called; the queue's order and estimates are the driver's own.
  B. History is true and never overlaps: runs come from the driver's log (START/END, owner stop, host shutdown from the boot
     list, with a continuation when the driver resumes the task after the restart; an empty continuation is dropped); no
     two runs overlap and none is negative, even when the journal ends seconds BEFORE a START.
  C. Nothing predicted: no predicted start or end exists in any table, the dashboard or the calendar.
  D. "Running" only when true: state says running AND the process is alive AND the service is active.
  E. Unavailable when stopped: service down -> system unavailable with its reason, nothing running; counts and queue time kept.
  F. Readable: durations as text (0.01 h -> "36 s", 2.65 h -> "2 h 39 min"), plain descriptions, the driver's title kept.
  G. Crashes: failed tasks and host shutdowns are crashes; owner stops, retries and seed restarts are info.
  H. Permanent history: a merge adds new runs and updates a run that ended; a run absent from a later snapshot stays; an older
     snapshot is refused; the queue is replaced.
  I. Dashboard: every query runs on the merged history DB; with a stale snapshot (or the system unavailable) the calendar
     shows no running or planned campaign task (finished ones stay, 2026-12-24) and "Running now" says unknown, while the
     queue count stays; the menu query is a string.
  J. The calendar cannot overlap. Its plugin puts two events side by side when their starts are < 15 min apart or one starts
     before the other ends (seen live: a 20 s and a 1 min task right after a 6 h one halved its width). Calendar blocks
     pass that test pairwise, including after a local midnight, and every run is listed in exactly one block.
  K. The Start / Pause / Stop buttons (see contract_k). L. The planned queue (see contract_l).
  M. An overrunning task pushes the WHOLE queue back at once (owner, 2026-11-04: replicate, estimated 2.5 h, still running
     at 5 h with 26 of 87 jobs done, while the calendar showed the next task "starting now" at every refresh). A running
     task's own wave progress record gives a forecast end; the running block ends at the latest of its estimate, now and that
     forecast, and every queued task moves back with it. Without a record it is stretched to now, as before.
  N. Every queued portability stage (revision 7c) has an estimate, a category, a task type, a system and a title, and each
     wave writes the progress.txt the forecast reads (owner, 2026-11-05: "make sure ... they have the necessary components
     for the dashboard").

Run: PYTHONPATH=. python tests/campaign/_campaign_board_smoke.py
"""
import datetime as dt
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import campaign_board as CB  # noqa: E402
import campaign_board_dashboard as DASH  # noqa: E402
import campaign_history_merge as MERGE  # noqa: E402

N = [0]
TMP = tempfile.mkdtemp(prefix="board_smoke_")
NOW = dt.datetime(2026, 11, 4, 20, 0, 0, tzinfo=dt.timezone.utc)

FAKE_DRIVER = textwrap.dedent('''
    import os
    TERMINAL = ("done", "done_with_failures", "failed", "skipped")
    OK = ("done", "done_with_failures")
    POLL_S, IDLE_S = 20, 300

    class Cfg:
        def __init__(self, a):
            self.root, self.code, self.gates = a.root, a.code, os.path.join(a.root, "gates")

    def build_stages(c):
        S = lambda **k: dict(dict(kind="cmd", requires=[], env={}, cwd=c.root + "/code_v1", blocked=None), **k)
        return [S(id="old_done", title="an old suite", est_hours=0.5),
                S(id="resumed", title="resumed after a restart", est_hours=3.0),
                S(id="port_run", title="the running wave", est_hours=2.0, env={"CUDA_VISIBLE_DEVICES": ""}),
                S(id="pol_next", title="agent arms", kind="eval", est_hours=2.65),
                S(id="pol_check", title="a quick check", est_hours=0.01, requires=["pol_next"]),
                S(id="human", title="HUMAN GATE", kind="gate", gate="human", est_hours=0.0),
                S(id="cat_after_gate", title="waits for the gate", est_hours=1.0, requires=["human"]),
                S(id="wm_blocked", title="held", est_hours=9.0, blocked="held by a record")]

    class Campaign:
        def __init__(self, *a, **k):
            raise AssertionError("the board must not call Campaign.__init__ (it writes overlays on the real driver)")
        def st(self, sid):
            return self.state["stages"][sid]
        def gate_open(self, name):
            return os.path.exists(os.path.join(self.c.gates, name))
        def block_reason(self, s):
            return s.get("blocked")
        def ready(self, s):
            return all(self.st(r)["status"] in OK for r in s["requires"])
        def classify(self, s):
            status = self.st(s["id"])["status"]
            if status in TERMINAL:
                return status
            if self.block_reason(s):
                return "blocked"
            if not self.ready(s):
                return "queued"
            if s["kind"] == "gate" and not self.gate_open(s["gate"]):
                return "waiting-human"
            return "runnable" if status in ("pending", "running") else status
''')
LOG = """2026-11-04T08:00:00Z START old_done pid 11: an old suite
2026-11-04T08:30:00Z END   old_done: done (rc=0)
2026-11-04T09:00:00Z START retired_failed pid 12: gone from the plan
2026-11-04T09:30:00Z END   retired_failed: failed (rc=1)
2026-11-04T10:00:00Z START resumed pid 13: resumed after a restart
2026-11-04T12:30:00Z INTERRUPTED resumed:s1 (phase target) by a host restart: reset to the start of the seed
2026-11-04T14:00:00Z END   resumed: done (rc=0)
2026-11-04T15:00:00Z START x_quick pid 14: a task the host took down before the journal flushed
2026-11-04T15:05:00Z RUN   campaign root
2026-11-04T15:05:01Z INTERRUPTED x_quick:s1 by a host restart
2026-11-04T15:05:01Z START x_quick pid 15: started again
2026-11-04T15:20:00Z END   x_quick: done (rc=0)
2026-11-04T16:00:00Z START pol_owner pid 16: stopped by the owner
2026-11-04T16:30:00Z HALT  stopped the stage process group 16
2026-11-04T16:31:00Z HALT  owner stop complete; stages interrupted: ['pol_owner']
2026-11-04T19:00:00Z START port_run pid 17: the running wave
"""
BOOTS = [("2026-10-01T00:00:00Z", "2026-11-04T11:00:00Z"), ("2026-11-04T12:00:00Z", "2026-11-04T14:59:50Z"),
         ("2026-11-04T15:04:00Z", "2026-11-04T19:59:00Z")]


def ok(msg):
    N[0] += 1
    print(f"  {N[0]}. ok    {msg}")


def setup(name, running_pid=17):
    root, drv = os.path.join(TMP, name, "campaign"), os.path.join(TMP, name, "driver_x")
    os.makedirs(os.path.join(drv, "tools"))
    os.makedirs(os.path.join(root, "stages", "port_run", "wave"))
    open(os.path.join(drv, "tools", "campaign.py"), "w").write(FAKE_DRIVER)
    st = {s: {"status": "pending", "attempts": 0} for s in ("pol_next", "pol_check", "human", "cat_after_gate", "wm_blocked")}
    st.update({"old_done": {"status": "done", "rc": 0, "attempts": 1, "started": "2026-11-04T08:00:00Z", "ended": "2026-11-04T08:30:00Z"},
               "resumed": {"status": "done", "rc": 0, "attempts": 1, "started": "2026-11-04T10:00:00Z", "ended": "2026-11-04T14:00:00Z"},
               "port_run": {"status": "running", "attempts": 1, "started": "2026-11-04T19:00:00Z", "pid": running_pid},
               "retired_failed": {"status": "failed", "rc": 1, "attempts": 1, "started": "2026-11-04T09:00:00Z", "ended": "2026-11-04T09:30:00Z"}})
    json.dump({"stages": st, "paused": None}, open(os.path.join(root, "campaign_state.json"), "w"))
    open(os.path.join(root, "campaign.log"), "w").write(LOG)
    return root, drv


def build(root, drv, service_up=True, now=NOW):
    return CB.build(root, drv, "/nonexistent-venv", now=now, host_probe=True, service_up=service_up)


def main():
    CB.boots = lambda: BOOTS                           # the fake host: its boot list, its OOM kills, one live process
    CB.ooms = lambda days=14: [("2026-11-04T18:00:00Z", "Out of memory: Killed process 1 (cc1plus)")]
    CB.pid_alive = lambda pid: pid == 17
    root, drv = setup("live")
    sp = os.path.join(root, "campaign_state.json")
    h0 = hashlib.sha256(open(sp, "rb").read()).hexdigest()
    board = build(root, drv)
    rows = {r["id"]: r for r in board["stages"]}
    runs = board["runs"]
    print("A. read-only, from the driver")
    assert hashlib.sha256(open(sp, "rb").read()).hexdigest() == h0
    q = [r["id"] for r in sorted((r for r in board["stages"] if r["priority"] is not None), key=lambda r: r["priority"])]
    assert q == ["port_run", "pol_next", "pol_check"], q
    assert (rows["pol_next"]["est_hours"], rows["pol_check"]["est_hours"]) == (2.65, 0.01)
    ok("state file unchanged; the constructor (which raises here) never called; queue = the driver's order and estimates")
    print("B. true history, no overlap")
    by = {(r["stage"], r["start"]): r for r in runs}
    assert by[("old_done", "2026-11-04T08:00:00Z")]["outcome"] == "done"
    assert by[("retired_failed", "2026-11-04T09:00:00Z")]["outcome"] == "failed"
    cut = by[("resumed", "2026-11-04T10:00:00Z")]
    cont = by[("resumed", "2026-11-04T12:30:00Z")]
    assert (cut["outcome"], cut["end"]) == ("host went down", "2026-11-04T11:00:00Z")
    assert (cont["outcome"], cont["end"]) == ("done", "2026-11-04T14:00:00Z") and cont["detail"].startswith("resumed")
    ok("a host shutdown ends a run at the journal's last entry; the driver's resumption is its own segment, which keeps the END")
    quick = [r for r in runs if r["stage"] == "x_quick"]
    assert [(r["start"], r["outcome"]) for r in quick] == [("2026-11-04T15:00:00Z", "host went down"), ("2026-11-04T15:05:01Z", "done")], quick
    assert quick[0]["end"] == quick[0]["start"]
    ok("a journal that ends 10 s before a START gives a zero-length run, never a negative one; an empty continuation is dropped")
    assert by[("pol_owner", "2026-11-04T16:00:00Z")]["outcome"] == "stopped by owner"
    srt = sorted(runs, key=lambda r: r["start"])
    assert all(a["end"] and a["end"] <= b["start"] for a, b in zip(srt, srt[1:]))
    assert all(r["end"] is None or r["end"] >= r["start"] for r in runs)
    ok(f"{len(runs)} runs, none overlapping, none negative; an owner stop ends a run as 'stopped by owner'")
    print("C. nothing predicted")
    text = json.dumps(board) + json.dumps(DASH.build())
    assert "predicted" not in text.lower(), "a prediction is shown somewhere"
    ok("no predicted start, end or event in the data or the dashboard")
    print("D. running only when true")
    assert rows["port_run"]["status"] == "running" and by[("port_run", "2026-11-04T19:00:00Z")]["outcome"] == "running"
    root2, drv2 = setup("deadpid", running_pid=999)
    b2 = build(root2, drv2)
    assert {r["id"]: r for r in b2["stages"]}["port_run"]["status"] == "running (not confirmed)" and b2["meta"]["running"] == "nothing"
    ok("running when state, live process and service agree; a dead pid is 'not confirmed' and nothing is shown as running")
    print("E. unavailable when stopped")
    root3, drv3 = setup("stopped")
    b3 = build(root3, drv3, service_up=False)
    assert b3["meta"]["system_state"] == "unavailable" and "not running" in b3["meta"]["unavailable_reason"] and b3["meta"]["running"] == "nothing"
    assert b3["meta"]["queued_stages"] == board["meta"]["queued_stages"] == 2 and b3["meta"]["queued_text"] == board["meta"]["queued_text"]
    ok("service down: unavailable with its reason, nothing running; queue count and time kept")
    root4, drv4 = setup("pausing")
    open(os.path.join(root4, "CAMPAIGN_STOP"), "w").close()        # the Pause button: stop-after, service still up
    b4 = build(root4, drv4)
    assert b4["meta"]["system_state"] == "pausing" and b4["meta"]["running"] == "port_run" and "press Start" in b4["meta"]["unavailable_reason"]
    b5 = build(root4, drv4, service_up=False)                       # the Stop button: the service goes down
    assert b5["meta"]["system_state"] == "unavailable" and b5["meta"]["unavailable_reason"].startswith("stopped by the owner")
    root6, drv6 = setup("paused", running_pid=999)
    open(os.path.join(root6, "CAMPAIGN_STOP"), "w").close()
    b6 = build(root6, drv6)
    assert b6["meta"]["system_state"] == "unavailable" and b6["meta"]["unavailable_reason"].startswith("paused by the owner")
    ok("Pause with a task running: 'pausing', still live; Pause with nothing running: paused; Stop: stopped by the owner")
    print("F. readable")
    assert (CB.duration_text(0.01), CB.duration_text(2.65), CB.duration_text(2.0), CB.duration_text(0.1)) == ("36 s", "2 h 39 min", "2 h", "6 min")
    assert rows["pol_check"]["est_text"] == "36 s" and rows["pol_next"]["description"].startswith("Runs the agent in Doom")
    assert rows["pol_next"]["technical_title"] == "agent arms" and rows["cat_after_gate"]["status"] == "waits for a person"
    ok("0.01 h reads '36 s', 2.65 h '2 h 39 min'; plain description first, the driver's title kept")
    print("G. crashes")
    kinds = {(c["kind"], c["severity"]) for c in board["crashes"]}
    assert {("stage failed", "crash"), ("host went down", "crash"), ("out of memory", "crash")} <= kinds, kinds
    assert {("owner stop", "info"), ("seed restarted after a host restart", "info")} <= kinds, kinds
    ok("failed task, host shutdown and OOM are crashes; owner stop and seed restart are info")
    print("H. permanent history")
    snap, hist = os.path.join(TMP, "snap.db"), os.path.join(TMP, "history.db")
    CB.write_db(board, snap)
    assert MERGE.merge(snap, hist).startswith("merged")
    again = MERGE.merge(snap, hist)                    # the same snapshot twice adds nothing (NULL stages once did)
    assert again.endswith("runs +0 new, 0 updated; crashes +0"), again
    later = build(root, drv, now=NOW + dt.timedelta(hours=1))
    later["runs"] = [r for r in later["runs"] if r["stage"] != "old_done"]           # pruned from the driver's log
    for r in later["runs"]:
        if r["stage"] == "port_run":
            r.update(end="2026-11-04T20:30:00Z", outcome="done")
    CB.write_db(later, snap)
    msg = MERGE.merge(snap, hist)
    con = sqlite3.connect(hist)
    assert con.execute("SELECT COUNT(*) FROM runs WHERE stage='old_done'").fetchone()[0] == 1
    assert con.execute("SELECT outcome FROM runs WHERE stage='port_run'").fetchone()[0] == "done" and "1 updated" in msg, msg
    CB.write_db(board, snap)
    assert MERGE.merge(snap, hist).startswith("refused")
    ok("a repeated merge adds nothing; a pruned run stays; a running run is updated when it ends; an older snapshot is refused")
    print("I. the dashboard on the history DB")
    dash = DASH.build()
    var = dash["templating"]["list"][0]
    assert isinstance(var["query"], str)

    # OPS-012 section 7: the System section reads the Slurm tables, which tools/slurm_board_merge.py creates in the same history
    # database (the deployment runs one merge before the dashboard goes up); its own contracts: _slurm_board_smoke.py
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import slurm_board_merge as SBM
    SBM.ensure(con)

    def run_all():
        res = {}
        for p in dash["panels"]:
            if not p.get("targets"):                    # the control buttons and the help text query nothing
                continue
            res[p["title"]] = con.execute(p["targets"][0]["queryText"].replace("$stage", "port_run").replace("$system", "main")).fetchall()
        con.execute(var["query"]).fetchall()
        return res
    con.execute("UPDATE meta SET generated = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')")
    live = run_all()
    calt = next(p["title"] for p in dash["panels"] if p["type"] == "marcusolsson-calendar-panel")
    claims = lambda res: [r for r in res[calt] if r[3] in ("running", "planned")]     # what may only be shown while it is true
    past = [r for r in live[calt] if r not in claims(live)]
    assert past and claims(live) and live["System"][0][0] == "AVAILABLE"
    con.execute("UPDATE meta SET generated = '2026-01-01T00:00:00Z'")
    stale = run_all()
    held = [r for r in live[calt] if r[3] == "running" and ": done" in r[5]]     # a finished task inside the running one's block: until 2026-12-29 it vanished with that block
    more = [r for r in stale[calt] if r not in past]
    assert held and len(more) == len(held) and all(r[3] == "done" for r in more) and set(past) <= set(stale[calt]) and not claims(stale), (held, more)
    assert stale["System"][0][0] == "UNAVAILABLE" and stale["Running now"][0][0].startswith("unknown")
    assert stale["Tasks in the queue"] == live["Tasks in the queue"] and stale["Queue time"] == live["Queue time"]
    con.execute("UPDATE meta SET generated = strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), system_state = 'unavailable'")
    assert run_all()[calt] == stale[calt]
    con.execute("UPDATE meta SET system_state = 'pausing'")
    pz = run_all()
    assert pz["System"][0][0] == "PAUSING" and len(pz[calt]) > 0 and pz["Status"][0][0].startswith("PAUSING")
    ok(f"all {sum(1 for p in dash['panels'] if p.get('targets'))} queries run; pausing: System PAUSING, calendar still shown; stale or stopped: only finished tasks on the calendar, running unknown, queue count and time kept")


def contract_k():
    print("K. the Start / Pause / Stop buttons")
    dash = DASH.build()
    forms = [p for p in dash["panels"] if p["type"] == "volkovlabs-form-panel"]
    acts = {}
    for f in forms:
        u = f["options"]["update"]
        assert u["method"] == "POST" and u["url"].startswith("__CONTROL_URL__/control/") and u["confirm"] is True
        assert u["header"] == [{"name": "X-Campaign-Token", "value": "__CONTROL_TOKEN__"}]
        assert f["options"]["confirmModal"]["title"] and f["options"]["confirmModal"]["body"]
        assert f["options"]["reset"]["variant"] == "hidden" and f["options"]["initial"]["method"] == "-"
        act = u["url"].rsplit("/", 1)[1]
        # the three campaign buttons carry no fields; the owner's retire / restore forms (ASS-013 section 39) carry theirs
        assert f["options"]["elements"] == [] if act in ("start", "pause", "stop") else [e["id"] for e in f["options"]["elements"]]
        acts[act] = f["options"]["submit"]["text"]
    assert set(acts) == {"start", "pause", "stop", "retire", "restore"}, acts
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import campaign_control as CC
    assert set(acts) == set(CC.ACTIONS) | set(CC.REGISTER_ACTIONS)
    txt = open(DASH.OUT).read()                       # the committed file carries placeholders only, never a token
    assert txt.count("__CONTROL_TOKEN__") == 5 and "X-Campaign-Token" in txt
    cells = set()
    for p in dash["panels"]:
        g = p["gridPos"]
        for x in range(g["x"], g["x"] + g["w"]):
            for y in range(g["y"], g["y"] + g["h"]):
                assert (x, y) not in cells, (p["title"], x, y)
                cells.add((x, y))
    ok("three buttons and the retire / restore forms, each a confirmed POST to the control service's own action; placeholders only in the repo; no panel overlaps")


def contract_l():
    print("L. the planned queue on the calendar")
    now = dt.datetime(2026, 11, 4, 23, 20, 30, tzinfo=dt.timezone.utc)
    S = lambda sid, pr, h, st=None, status="queued": {"id": sid, "priority": pr, "est_hours": h, "last_started": st, "category": "c",
                                                       "description": "d", "status": status}
    stages = [S("run", 0, 2.5, "2026-11-04T20:01:44Z", "running"), S("q1", 1, 1.5), S("q2", 2, 0.02), S("q3", 3, 6.0), S("q4", 4, 0.0),
              S("waits", None, 3.0, status="waits for a person"), S("blocked", None, 9.0, status="blocked")]
    plan = MERGE.planned_runs(stages, {"system_state": "available"}, now)
    t = lambda x: dt.datetime.strptime(x, CB.ISO).replace(tzinfo=dt.timezone.utc)
    assert [p["stage"] for p in plan] == ["run", "q1", "q2", "q3", "q4"]          # the driver's order; waiting and blocked not placed
    assert plan[0]["start"] == "2026-11-04T20:01:44Z" and plan[0]["end"] == "2026-11-04T23:21:00Z"   # overrunning: stretched to now
    for a, b in zip(plan, plan[1:]):
        assert a["end"] == b["start"]                                              # back to back
    for p_, h in zip(plan[1:], (1.5, 0.02, 6.0, 1 / 60)):
        assert abs((t(p_["end"]) - t(p_["start"])).total_seconds() - h * 3600) < 1, p_   # exactly the driver's estimate
    on_time = MERGE.planned_runs([S("run", 0, 2.5, "2026-11-04T22:00:00Z", "running"), S("q1", 1, 1.0)], {"system_state": "available"}, now)
    assert on_time[0]["end"] == "2026-11-05T00:30:00Z" and on_time[1]["start"] == "2026-11-05T00:30:00Z"   # allotted window kept
    assert [p["stage"] for p in MERGE.planned_runs(stages, {"system_state": "pausing"}, now)] == ["run"]
    stages2 = [dict(x) for x in stages]
    stages2[1]["est_hours"] = 4.0                                                   # the driver changes an estimate: the plan follows
    assert MERGE.planned_runs(stages2, {"system_state": "available"}, now)[2]["start"] == "2026-11-05T03:21:00Z"
    bl = MERGE.calendar_blocks(plan, now)
    for a, b in zip(bl, bl[1:]):
        assert t(b["start"]) - t(a["start"]) >= dt.timedelta(minutes=15) and t(a["end"]) <= t(b["start"])
    assert sum(b["runs"] for b in bl) == len(plan) and any(b["title"].endswith("(planned)") for b in bl)
    ok("running task over its allotted window (stretched when overrunning); then each queued task, in the driver's order, allotted exactly "
       "its estimate, back to back; waiting and blocked not placed; nothing after a pause; follows a changed estimate; no overlap")


def contract_m():
    print("M. an overrunning task pushes the whole queue back at once, from its own progress")
    now = dt.datetime(2026, 11, 5, 1, 4, 30, tzinfo=dt.timezone.utc)
    d = os.path.join(TMP, "stages", "wave_stage")
    os.makedirs(os.path.join(d, "wave"), exist_ok=True)
    lines = ["2026-11-04T18:00:00Z START replicate: 10 jobs, 4 at a time", "2026-11-04T18:30:00Z a/x_s1 rc=0 result=yes 999s",
             "2026-11-04T20:01:44Z START replicate: 10 jobs, 2 at a time"]                       # a restarted wave: only the newest counts
    lines += [f"2026-11-04T2{i}:00:00Z a/job_s{i} rc={i % 2} result=yes 3600s" for i in range(4)]  # a failed job is still finished
    open(os.path.join(d, "wave", "progress.txt"), "w").write("\n".join(lines) + "\n")
    pr = CB.stage_progress(d, now)
    assert (pr["done"], pr["total"], pr["par"]) == (4, 10, 2), pr
    assert pr["forecast_end"] == "2026-11-05T04:04:30Z", pr                 # 6 left x 3600 s / 2 at a time = 3 h from now
    assert CB.stage_progress(os.path.join(TMP, "stages", "no_record"), now) is None
    f = CB.progress_fields(d, now)
    assert f["progress_text"] == "4 of 10 jobs done" and CB.progress_fields(None, now)["forecast_end"] is None
    S = lambda sid, pr_, h, st=None, **kw: dict({"id": sid, "priority": pr_, "est_hours": h, "last_started": st, "category": "c",
                                                 "description": "d"}, **kw)
    plan = MERGE.planned_runs([S("run", 0, 2.5, "2026-11-04T20:01:44Z", **f), S("q1", 1, 1.5), S("q2", 2, 6.0)],
                              {"system_state": "available"}, now)
    assert plan[0]["end"] == "2026-11-05T04:05:00Z" and plan[1]["start"] == "2026-11-05T04:05:00Z", plan[:2]   # pushed back at once
    assert plan[2]["start"] == "2026-11-05T05:35:00Z" and "pushed back" in plan[0]["description"]
    early = dict(f, forecast_end="2026-11-04T21:00:00Z")                     # a forecast inside the estimate never shortens the window
    p2 = MERGE.planned_runs([S("run", 0, 2.5, "2026-11-04T20:01:44Z", **early), S("q1", 1, 1.0)], {"system_state": "available"},
                            dt.datetime(2026, 11, 4, 20, 30, tzinfo=dt.timezone.utc))
    assert p2[0]["end"] == "2026-11-04T22:31:44Z" and p2[1]["start"] == p2[0]["end"]
    nofc = MERGE.planned_runs([S("run", 0, 2.5, "2026-11-04T20:01:44Z"), S("q1", 1, 1.0)], {"system_state": "available"}, now)
    assert nofc[0]["end"] == "2026-11-05T01:05:00Z" and nofc[1]["start"] == nofc[0]["end"]   # no record: stretched to now, as before
    assert any(c.startswith("forecast_end") for c in CB.SCHEMA["stages"])
    ok("progress read from the task's own wave record (newest START only); remaining x mean job time / parallel; the running block "
       "ends at the latest of estimate, now and forecast, and every queued task moves back with it; no record -> stretched to now")


def contract_n():
    print("N. queued portability stages carry what the board needs")
    import types
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import portability_program as PP
    c = types.SimpleNamespace(root="/R", stages="/R/stages", py="/V/python")
    st = PP.stages(c)
    assert {"port_20261104_tests_v3", "port_20261104_rereport_v1", "port_20261104_replicate_v2", "port_20261104_forget_v2",
            "port_20261104_report_v2"} <= {s["id"] for s in st}
    for s in st:
        assert float(s.get("est_hours") or 0) > 0, s["id"]                       # a window on the calendar
        assert CB.category(s["id"]) != "Other", s["id"]                          # a category and its plain description
        assert CB.task_type(s) != "command", (s["id"], CB.task_type(s))          # a task type
        assert " CPU " in CB.system_of(s, "d"), s["id"]                          # the system it runs on
        assert s.get("title"), s["id"]
    wave_src = open(os.path.join(ROOT, "tools", "portability_wave.py")).read()
    assert "progress.txt" in wave_src and "START {a.wave}: {len(js)} jobs, {a.par} at a time" in wave_src
    waves = [s for s in st if s["id"].startswith(("port_20261104_replicate", "port_20261104_forget"))]
    assert waves and all("--out" in s["cmd"] and s["cmd"][s["cmd"].index("--out") + 1].endswith("/wave") for s in waves)
    ok(f"{len(st)} stages: an estimate, a category, a type, a system and a title each; every wave writes the progress.txt "
       "that the forecast reads (contract M), in the stage folder the board looks in")


def contract_j():
    print("J. the calendar cannot overlap")
    T = lambda h, m=0, s=0: (dt.datetime(2026, 11, 1, 4, 52, tzinfo=dt.timezone.utc) + dt.timedelta(hours=h, minutes=m, seconds=s)).strftime(CB.ISO)
    R = lambda st, a, b, o="done": {"stage": st, "start": a, "end": b, "outcome": o, "duration_text": "x", "category": "c", "description": "d"}
    runs = [R("long_6h", T(0), T(6, 22, 21)), R("tiny_20s", T(6, 22, 22), T(6, 22, 42)), R("short_1min", T(6, 22, 42), T(6, 23, 42), "failed"),
            R("next_1h39", T(6, 23, 42), T(8, 2, 32)), R("gap_ok", T(8, 30), T(9, 0)),
            R("over_midnight", "2026-11-02T07:00:00Z", "2026-11-02T08:05:00Z"), R("after_midnight", "2026-11-02T08:05:00Z", "2026-11-02T09:00:00Z")]
    bl = MERGE.calendar_blocks(runs, NOW)
    t = lambda x: dt.datetime.strptime(x, CB.ISO)
    for a, b in zip(bl, bl[1:]):
        assert t(b["start"]) - t(a["start"]) >= dt.timedelta(minutes=15), (a["title"], b["title"])
        assert t(a["end"]) <= t(b["start"]), (a["title"], b["title"])
        assert t(a["start"]).second == 0 and t(a["end"]).second == 0
    listed = sum(b["runs"] for b in bl)
    assert listed == len(runs) and all(any(r["stage"] + ":" in b["details"] for b in bl) for r in runs)
    merged = next(b for b in bl if "tiny_20s:" in b["details"])
    assert "short_1min:" in merged["details"] and "next_1h39:" in merged["details"] and merged["outcome"] == "failed"
    both = [R("ended", T(20), T(20, 5)), R("to_come", T(20, 6), T(29), "planned")]
    b1, b2 = MERGE.calendar_blocks(both, NOW), MERGE.calendar_blocks(both[:1], NOW)
    assert len(b1) == 1 and "to_come" in b1[0]["details"] and b1[0]["outcome"] == "done", "why calendar_done exists: one block, called done, holds a task still to come"
    assert "to_come" not in b2[0]["details"] and t(b2[0]["end"]) < t(b1[0]["end"])
    mid = next(b for b in bl if "over_midnight:" in b["details"])      # 08:00 UTC is midnight in Pacific time on 2 Nov
    assert "after_midnight:" in mid["details"]
    ok(f"{len(runs)} runs -> {len(bl)} blocks: starts >= 15 min apart, each ends by the next start, whole minutes; every run listed once; "
       "a short run after a long one and a run 5 min after midnight join a block; a block takes its worst outcome")


if __name__ == "__main__":
    try:
        main()
        contract_j()
        contract_k()
        contract_l()
        contract_m()
        contract_n()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("[_campaign_board_smoke] ALL PASS")
