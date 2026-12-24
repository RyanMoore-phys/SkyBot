"""Merge one Slurm snapshot (tools/slurm_board_collect.py) into the board's PERMANENT history database (owner 2026-11-21: the board
shows main's jobs and every other machine's, switchable like node exporter's host menu; OPS-012 section 7). Standard library only;
it runs inside the monitor stack's ingest container, piped over by scripts/slurm_board_push.sh, like campaign_history_merge.py.

    python - SNAPSHOT.json HISTORY.db  < tools/slurm_board_merge.py

  slurm_jobs   every Slurm job ever seen, keyed jobid@submit (Slurm reuses ids after a controller reset). Inserted, or updated as
               it starts and ends. NEVER deleted. A job that was pending or running and is missing from a later snapshot ended
               more than MinJobAge before the poll (a gap in polling): it is marked `ENDED (not seen)`, its end the last time it
               was seen, never invented. A job that has not ended has no end; one stored by mistake (its time limit, while gaming
               mode had it suspended, until 2026-12-24) is cleared or set to the last time it was seen.
  slurm_nodes  the latest state of each node (replaced by each snapshot).
  slurm_meta   the latest snapshot's time and counts (one row).
A snapshot older than the one already merged is refused. Contracts: tests/campaign/_slurm_board_smoke.py.
"""
import json
import sqlite3
import sys

ACTIVE = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING", "REQUEUED")
NOT_ENDED = tuple(s for s in ACTIVE if s != "COMPLETING")
JOB_COLS = ["jobid", "name", "user", "state", "node", "cpus", "mem", "submit", "start", "end", "elapsed", "limit", "reason", "gres"]


def ensure(cx):
    cx.execute('CREATE TABLE IF NOT EXISTS slurm_jobs (job_key TEXT PRIMARY KEY, jobid TEXT, name TEXT, user TEXT, state TEXT, node TEXT, '
               'cpus INTEGER, mem TEXT, submit TEXT, start TEXT, "end" TEXT, elapsed TEXT, "limit" TEXT, reason TEXT, gres TEXT, '
               'first_seen TEXT, last_seen TEXT)')
    cx.execute("CREATE TABLE IF NOT EXISTS slurm_nodes (node TEXT PRIMARY KEY, state TEXT, cpus INTEGER, cpus_alloc INTEGER, "
               "cpus_idle INTEGER, mem_mb INTEGER, free_mem_mb INTEGER, load REAL, gres TEXT, reason TEXT, seen TEXT)")
    cx.execute("CREATE TABLE IF NOT EXISTS slurm_meta (id INTEGER PRIMARY KEY CHECK (id = 1), generated TEXT, controller TEXT, "
               "running INTEGER, pending INTEGER, nodes INTEGER)")


def merge(snap, cx):
    ensure(cx)
    gen = snap["generated"]
    prev = cx.execute("SELECT generated FROM slurm_meta WHERE id = 1").fetchone()
    if prev and prev[0] and prev[0] > gen:
        return {"refused": f"snapshot {gen} is older than the merged {prev[0]}"}
    seen = set()
    added = 0
    for j in snap.get("jobs", []):
        key = f"{j['jobid']}@{j.get('submit') or ''}"
        seen.add(key)
        vals = [j.get(c) for c in JOB_COLS]
        cur = cx.execute("INSERT OR IGNORE INTO slurm_jobs (job_key, " + ", ".join(f'"{c}"' for c in JOB_COLS) + ", first_seen, last_seen) "
                         "VALUES (" + ", ".join("?" * (len(JOB_COLS) + 3)) + ")", [key] + vals + [gen, gen])
        added += cur.rowcount
        cx.execute('UPDATE slurm_jobs SET state = ?, node = COALESCE(?, node), start = COALESCE(?, start), "end" = CASE WHEN ? THEN NULL ELSE COALESCE(?, "end") END, '
                   'elapsed = ?, reason = ?, cpus = COALESCE(?, cpus), last_seen = ? WHERE job_key = ?',
                   [j.get("state"), j.get("node"), j.get("start"), j.get("state") in NOT_ENDED, j.get("end"), j.get("elapsed"), j.get("reason"), j.get("cpus"), gen, key])
    gone = 0
    for key, last in cx.execute("SELECT job_key, last_seen FROM slurm_jobs WHERE state IN (" + ",".join("?" * len(ACTIVE)) + ")",
                                ACTIVE).fetchall():
        if key not in seen and (last or "") < gen:
            cx.execute('UPDATE slurm_jobs SET state = ?, "end" = COALESCE("end", last_seen) WHERE job_key = ?', ["ENDED (not seen)", key])
            gone += 1
    cx.execute('UPDATE slurm_jobs SET "end" = last_seen WHERE state = ? AND "end" > last_seen', ["ENDED (not seen)"])
    cx.execute("DELETE FROM slurm_nodes")
    for n in snap.get("nodes", []):
        cx.execute("INSERT INTO slurm_nodes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   [n.get("node"), n.get("state"), n.get("cpus"), n.get("cpus_alloc"), n.get("cpus_idle"), n.get("mem_mb"),
                    n.get("free_mem_mb"), n.get("load"), n.get("gres"), n.get("reason"), gen])
    js = snap.get("jobs", [])
    cx.execute("INSERT OR REPLACE INTO slurm_meta VALUES (1,?,?,?,?,?)",
               [gen, snap.get("controller"), sum(j.get("state") == "RUNNING" for j in js), sum(j.get("state") == "PENDING" for j in js),
                len(snap.get("nodes", []))])
    cx.commit()
    return {"generated": gen, "jobs_seen": len(seen), "jobs_added": added, "ended_unseen": gone, "nodes": len(snap.get("nodes", []))}


def main(argv):
    snap = json.load(open(argv[1]))
    cx = sqlite3.connect(argv[2], timeout=60)
    print(json.dumps(merge(snap, cx)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
