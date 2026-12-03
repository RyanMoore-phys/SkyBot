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
    print(f"[slurm-board] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
