"""Contracts for the Slurm view of the SkyBot Tests board (owner 2026-11-21: "show main's jobs as well as the jobs of any other
skybot, node1, node2 job through a button like in node exporter that allows me to switch which system I am viewing"; OPS-012
section 7): tools/slurm_board_collect.py, tools/slurm_board_merge.py and the System section of tools/campaign_board_dashboard.py.

  A  THE COLLECTOR parses squeue/sinfo as Slurm prints them: local times become UTC, a pending job has no start, a running job's
     end (start + limit) is dropped, CPU counts are read from A/I/O/T.
  B  THE MERGE keeps every job permanently: a running job that completes gets its end and state; a job that vanished between
     polls is `ENDED (not seen)` with its end the last time it was seen (never invented); nodes are replaced; an OLDER snapshot is
     refused and changes nothing.
  C  THE DASHBOARD has a System menu (main, skybot, node1, node2, default main) and every panel of its section runs against a
     database built by the merge, for every choice; the jobs table shows a node's own Slurm jobs, and the campaign's runs only on
     main (FALSIFIER: on skybot the campaign rows are absent).
  D  A PAUSED JOB HAS NO END (2026-12-24: gaming mode suspended three jobs and each was stored as ending a week later, its time
     limit, and stayed so after it resumed). The collector drops it, the merge clears one already stored, and a job lost from view
     ends when it was last seen.
  E  THE CALENDAR shows each machine's Slurm jobs whether or not the campaign runs (it was empty for three weeks after the campaign
     stopped): running, paused, done, failed; never one shorter than 5 minutes, a waiting one, or another machine's.

Run:
    PYTHONPATH=. python tests/campaign/_slurm_board_smoke.py
"""
import json
import os
import sqlite3
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import slurm_board_collect as SC  # noqa: E402
import slurm_board_merge as SM  # noqa: E402
import campaign_board_dashboard as DASH  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


SQ = """40|sw_tagrpo_21|labuser|RUNNING|node1|4|5500M|2026-11-22T06:43:18|2026-11-22T07:00:00|2026-11-29T07:00:00|1:02:03|7-00:00:00|node1|N/A
41|sw_tagrpo_22|labuser|PENDING||4|5500M|2026-11-22T06:43:18|N/A|N/A|0:00|7-00:00:00|(Dependency)|N/A
junk line"""
SI = """node1|allocated|4|4/0/0/4|6000|641|2.34|(null)|none
skybot|idle|4|0/4/0/4|6000|3200|0.10|(null)|none"""


def main() -> int:
    print("[slurm-board] OPS-012 section 7")
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    jobs, nodes = SC.parse_squeue(SQ), SC.parse_sinfo(SI)
    r, p = jobs[0], jobs[1]
    check("A", len(jobs) == 2 and r["start"] == "2026-11-22T12:00:00Z" and r["end"] is None and p["start"] is None and p["node"] is None
          and nodes[0]["cpus_alloc"] == 4 and nodes[1]["cpus_idle"] == 4 and nodes[0]["reason"] is None,
          f"running start {r['start']} (07:00 New York), its limit-end dropped {r['end']}; pending start {p['start']}; "
          f"node1 alloc {nodes[0]['cpus_alloc']}, skybot idle {nodes[1]['cpus_idle']}")

    db = os.path.join(tempfile.mkdtemp(prefix="slurm_board_"), "h.db")
    cx = sqlite3.connect(db)
    cx.execute('CREATE TABLE runs (stage TEXT, start TEXT, "end" TEXT, outcome TEXT, duration_text TEXT)')
    cx.execute("INSERT INTO runs VALUES ('ft_20261120_wave', '2026-11-20T22:11:11Z', NULL, 'running', '2 d')")
    cx.execute("CREATE TABLE calendar (title TEXT, start TEXT, \"end\" TEXT, outcome TEXT, runs INTEGER, category TEXT, details TEXT)")
    cx.execute("CREATE TABLE calendar_done AS SELECT * FROM calendar")
    cx.execute("CREATE TABLE meta (system_state TEXT, generated TEXT)")
    s1 = {"generated": "2026-11-22T12:10:00Z", "controller": "skybot", "jobs": jobs, "nodes": nodes}
    m1 = SM.merge(s1, cx)
    done = dict(r, state="COMPLETED", end="2026-11-22T15:00:00Z", elapsed="3:00:00")
    s2 = {"generated": "2026-11-22T15:02:00Z", "controller": "skybot", "jobs": [done], "nodes": nodes[:1]}
    m2 = SM.merge(s2, cx)
    old = SM.merge(dict(s1, jobs=[]), cx)
    rows = {k: (st, e) for k, st, e in cx.execute('SELECT jobid, state, "end" FROM slurm_jobs')}
    check("B", m1["jobs_added"] == 2 and rows["40"] == ("COMPLETED", "2026-11-22T15:00:00Z")
          and rows["41"] == ("ENDED (not seen)", "2026-11-22T12:10:00Z") and m2["ended_unseen"] == 1
          and cx.execute("SELECT COUNT(*) FROM slurm_nodes").fetchone()[0] == 1 and "refused" in old
          and cx.execute("SELECT generated FROM slurm_meta").fetchone()[0] == "2026-11-22T15:02:00Z",
          f"jobs {rows}; nodes replaced to 1; an older snapshot: {old.get('refused', 'ACCEPTED')}")

    d = DASH.build()
    var = next((v for v in d["templating"]["list"] if v["name"] == "system"), None)
    sec = [p_ for p_ in d["panels"] if "$system" in json.dumps(p_.get("targets", [])) or "slurm_" in json.dumps(p_.get("targets", []))]
    errs, camp = [], {}
    for h in ("main", "skybot", "node1", "node2"):
        for p_ in sec:
            sql = p_["targets"][0]["queryText"].replace("$system", h)
            try:
                res = cx.execute(sql).fetchall()
            except sqlite3.Error as e:
                errs.append(f"{h}: {p_['title']}: {e}")
                continue
            if p_["title"].startswith("Jobs on"):
                camp[h] = sum(1 for row in res if row[2] == "campaign")
    check("C", var is not None and [o["value"] for o in var["options"]] == ["main", "skybot", "node1", "node2"]
          and var["current"]["value"] == "main" and len(sec) >= 8 and not errs and camp.get("main") == 1 and camp.get("skybot") == 0,
          f"menu {[o['value'] for o in var['options']] if var else None}; {len(sec)} panels run for every machine, errors {errs[:2]}; "
          f"campaign rows on main {camp.get('main')}, on skybot {camp.get('skybot')}")
    paused = SC.parse_squeue(SQ.replace("|RUNNING|", "|SUSPENDED|"))[0]
    snap = lambda t, js: {"generated": t, "controller": "skybot", "jobs": js, "nodes": nodes}
    get = lambda i: cx.execute('SELECT state, "end" FROM slurm_jobs WHERE jobid = ?', [i]).fetchone()
    j = lambda i, st, start, end=None, node="node1": dict(r, jobid=i, name="run" + i, state=st, start=start, end=end, node=node)
    limit = "2026-11-29T12:00:00Z"                     # what the old collector stored for a paused job
    SM.merge(snap("2026-11-22T16:00:00Z", [j("50", "SUSPENDED", "2026-11-22T15:30:00Z"), j("51", "RUNNING", "2026-11-22T15:30:00Z")]), cx)
    cx.execute('UPDATE slurm_jobs SET "end" = ? WHERE jobid IN (?, ?)', [limit, "50", "51"])
    SM.merge(snap("2026-11-22T16:02:00Z", [j("50", "RUNNING", "2026-11-22T15:30:00Z")]), cx)
    check("D", paused["state"] == "SUSPENDED" and paused["end"] is None and get("50") == ("RUNNING", None)
          and get("51") == ("ENDED (not seen)", "2026-11-22T16:00:00Z") and get("40")[1] == "2026-11-22T15:00:00Z",
          f"paused: end {paused['end']}; resumed: {get('50')}; lost from view: {get('51')}; a finished job keeps its end {get('40')[1]}")

    now = time.time()
    at = lambda m: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 60 * m))
    SM.merge(snap(at(0), [j("60", "RUNNING", at(90)), j("61", "SUSPENDED", at(80)), j("62", "COMPLETED", at(70), at(30)), j("63", "OUT_OF_MEMORY", at(60), at(50)),
                          j("64", "COMPLETED", at(40), at(38)), j("65", "RUNNING", at(2)), j("66", "COMPLETED", at(40), at(10), "skybot"),
                          j("68", "CONFIGURING", at(20)), j("69", "COMPLETED", "2026-12-29T12:00:00Z", "2026-12-29T12:05:00Z"), j("70", "RUNNING", at(45)), dict(p, jobid="67")]), cx)
    SM.merge(snap(at(0), [dict(j("70", "PENDING", None), node=None)]), cx)         # sent back to wait: it keeps the start of its last try, and is no failure
    cx.execute("INSERT INTO calendar VALUES ('old', ?, ?, 'done', 1, 'c', 'd'), ('claim', ?, NULL, 'running', 1, 'c', 'd'), ('plan', ?, ?, 'planned', 1, 'c', 'd')",
               [at(900), at(800), at(20), at(-10), at(-60)])
    cx.execute("INSERT INTO calendar_done SELECT * FROM calendar WHERE outcome = 'done'")
    cx.execute("INSERT INTO meta VALUES ('unavailable', ?)", [at(0)])
    cal = next(p_ for p_ in d["panels"] if p_["type"] == "marcusolsson-calendar-panel")["targets"][0]["queryText"]
    show = lambda h: {row[0]: (row[3], row[2]) for row in cx.execute(cal.replace("$system", h)) if row[1] > at(1000)}
    n1, sk, mn = show("node1"), show("skybot"), show("main")
    check("E", {k: v[0] for k, v in n1.items()} == {"run60 (60)": "running", "run61 (61)": "paused", "run62 (62)": "done", "run63 (63)": "failed", "run65 (65)": "running",
                       "run68 (68)": "running", "run69 (69)": "done"}      # 69 ran exactly 5 minutes; 70 waits again
          and n1["run60 (60)"][1] == at(0) and list(sk) == ["run66 (66)"] and mn == {"old": ("done", at(800))},
          f"node1 {[(k, v[0]) for k, v in n1.items()]}; skybot {list(sk)}; main with the campaign stopped {list(mn)}")
    print(f"[slurm-board] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
