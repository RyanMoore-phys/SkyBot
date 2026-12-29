"""Merge one campaign-board snapshot into the PERMANENT history database on the monitor host (owner request 2026-11-04:
"make sure that the history of these tasks is stored on an appropriate database ... such that previous tasks can be viewed";
ASS-013 section 20). Standard library only: it runs inside the monitor stack's ingest container (python:3.11-alpine), piped
over ssh by scripts/campaign_board_push.sh, so nothing is installed on the monitor host.

    python - SNAPSHOT.db HISTORY.db  < tools/campaign_history_merge.py

  runs      every run ever seen, keyed by stage@start. Inserted, or updated when the same run's end or outcome becomes
            known (a running run that later ends). NEVER deleted, so a run stays viewable after the driver's log is pruned.
  crashes   every crash or info row ever seen (deduplicated). Never deleted.
  stages    the current queue: replaced by each snapshot (it is the driver's present plan, not history).
  meta      the latest snapshot's status row: replaced by each snapshot.
  merges    one row per merge (when, snapshot time, rows added).
  calendar  the runs as NON-OVERLAPPING blocks for the calendar panel, rebuilt from all of `runs` at every merge (below),
            PLUS THE PLANNED QUEUE (owner request 2026-11-04): the running task gets its allotted window (its start plus the
            driver's estimate, or until now if it is overrunning), then every task the driver will run on its own, in the
            driver's order, gets a window of exactly its estimated hours, back to back. Nothing here is maintained by hand:
            the order, the estimates and the statuses come from the active driver's `build_stages` in every snapshot, so
            whatever changes the driver (a person, Claude, a repository release) changes the calendar at the next push.
            Tasks that wait for a person or are blocked are NOT placed (the driver will not run them by itself). While a
            pause is pending nothing after the running task is placed.
            A window is a PLAN, never a limit (owner, 2026-11-04): no task is stopped for running long; a task that runs past
            its window keeps running, its block stretches to now and every later window moves back. When the running task
            keeps its own progress record (the wave `progress.txt`), the exporter forecasts its end from the jobs done so far
            and, if that is later, the running block ends there and the whole queue is pushed back AT ONCE, not five minutes
            at a time as the overrun grows.
A snapshot older than the one already merged is refused, so an out-of-order copy can never roll the board back.
Contracts: tests/campaign/_campaign_board_smoke.py (H).
"""
import datetime as dt
import os
import sqlite3
import sys
import time

RUN_COLS = ["run_key", "stage", "start", "end", "outcome", "rc", "pid", "detail", "category", "type", "description", "technical_title",
            "hours", "duration_text"]


GAP_MIN = 15                     # the calendar puts two events side by side if their starts are < 15 min apart (its rule)
SEVERITY = ["running", "failed", "host went down", "stopped by owner", "no end recorded", "done", "planned"]   # a block's colour: the first present
MIN_WINDOW_H = 1 / 60              # a task the driver estimates at 0 still gets a one-minute window


def _fmt(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _dur(h):
    m = int(round(h * 60))
    return f"{max(1, round(h * 3600))} s" if m < 1 else (f"{m} min" if m < 60 else f"{m // 60} h" + (f" {m % 60} min" if m % 60 else ""))


def planned_runs(stages, meta, now):
    """The queue as allotted windows: [(run dict)], from the driver's own stage rows (priority 0 = running, 1.. = queued)."""
    rows = sorted([r for r in stages if r.get("priority") is not None], key=lambda r: r["priority"])
    out, cursor = [], now.replace(second=0, microsecond=0) + dt.timedelta(minutes=1 if now.second else 0)
    running = [r for r in rows if r["priority"] == 0]
    for r in running:
        st = _t(r["last_started"]) if r.get("last_started") else now
        allot = st + dt.timedelta(hours=max(float(r.get("est_hours") or 0), MIN_WINDOW_H))
        fc = _t(r["forecast_end"]) if r.get("forecast_end") else None
        if fc:                                         # the task's own progress record (campaign_board.stage_progress)
            fc = fc.replace(second=0, microsecond=0) + dt.timedelta(minutes=1 if fc.second else 0)
        end = max([allot, cursor] + ([fc] if fc else []))
        cursor = end
        why = ""
        if fc and fc > allot:
            why = (f" Its own progress ({r.get('progress_text') or 'jobs done'}) forecasts the end at {_fmt(fc)} UTC, later than "
                   "its estimate, so its window and every task after it are pushed back to there.")
        elif now > allot:
            why = " It has run past its allotted time, so its window stretches to now and every task after it moves back."
        elif r.get("progress_text"):
            why = f" Progress: {r['progress_text']}."
        out.append({"stage": r["id"], "start": _fmt(st), "end": _fmt(end), "outcome": "running", "category": r.get("category") or "",
                    "duration_text": f"allotted {_dur(float(r.get('est_hours') or 0))}", "running_override": True,
                    "description": f"Running now. Planned window {_fmt(st)} to {_fmt(allot)} UTC (the driver's estimate; not a limit, it runs until it finishes).{why} "
                                   + (r.get("description") or "")})
    if meta.get("system_state") == "pausing":
        return out
    for r in rows:
        if r["priority"] == 0:
            continue
        h = max(float(r.get("est_hours") or 0), MIN_WINDOW_H)
        st, en = cursor, cursor + dt.timedelta(hours=h)
        cursor = en
        out.append({"stage": r["id"], "start": _fmt(st), "end": _fmt(en), "outcome": "planned", "category": r.get("category") or "",
                    "duration_text": f"allotted {_dur(h)}",
                    "description": f"Planned, number {r['priority']} in the driver's queue. Allotted {_dur(h)} (the driver's estimate"
                                   + ("; none given, so one minute" if not float(r.get("est_hours") or 0) else "")
                                   + "; a plan, not a limit). It starts when the task before it ends, so the window moves earlier or later as tasks finish. "
                                   + (r.get("description") or "")})
    return out


def _t(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def _pacific_midnights(a, b):
    """US Pacific local midnights in (a, b], as UTC times (the owner's time zone; no tzdata needed in the container)."""
    def offset(t):                                     # PDT from the 2nd Sunday of March to the 1st Sunday of November, 2 a.m.
        y = t.year
        mar = dt.datetime(y, 3, 8, 10, tzinfo=dt.timezone.utc)
        mar += dt.timedelta(days=(6 - mar.weekday()) % 7)
        nov = dt.datetime(y, 11, 1, 9, tzinfo=dt.timezone.utc)
        nov += dt.timedelta(days=(6 - nov.weekday()) % 7)
        return -7 if mar <= t < nov else -8
    out, d = [], (a + dt.timedelta(hours=offset(a))).date()
    while True:
        d += dt.timedelta(days=1)
        m = dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc)
        m -= dt.timedelta(hours=offset(m))
        if m > b:
            return out
        out.append(m)


def calendar_blocks(runs, now):
    """Runs (dicts with stage, start, end, outcome, duration_text) -> blocks that the calendar cannot draw side by side:
    a block takes the next run while that run starts < GAP_MIN after the block's last start, or < GAP_MIN after a local
    midnight the block runs across; shown times are whole minutes and a block ends no later than the next one starts.
    Nothing is hidden: a block's details list every run in it with its exact times."""
    runs = sorted(runs, key=lambda r: r["start"])
    blocks = []
    for r in runs:
        st = _t(r["start"])
        en = _t(r["end"]) if r["end"] else now
        if blocks:
            b = blocks[-1]
            near = (st - b["last_start"]) < dt.timedelta(minutes=GAP_MIN)
            near = near or any(m <= st < m + dt.timedelta(minutes=GAP_MIN) for m in _pacific_midnights(b["start"], b["end"]))
            if near:
                b["runs"].append(r)
                b["last_start"], b["end"] = st, max(b["end"], en)
                continue
        blocks.append({"start": st, "end": en, "last_start": st, "runs": [r]})
    out = []
    for i, b in enumerate(blocks):
        start = b["start"].replace(second=0)
        end = b["end"].replace(second=0) + (dt.timedelta(minutes=1) if b["end"].second else dt.timedelta())
        if i + 1 < len(blocks):
            end = min(end, blocks[i + 1]["start"].replace(second=0))
        end = max(end, start + dt.timedelta(minutes=1))
        rs = b["runs"]
        main = max(rs, key=lambda r: (_t(r["end"]) if r["end"] else now) - _t(r["start"]))
        outcome = next(o for o in SEVERITY if any(r["outcome"] == o for r in rs)) if any(r["outcome"] in SEVERITY for r in rs) else rs[0]["outcome"]
        title = main["stage"] if len(rs) == 1 else f"{main['stage']} + {len(rs) - 1} more"
        lines = [f"{r['stage']}: {r['outcome']}, {r['duration_text']} ({r['start']} to {r['end'] or 'now'} UTC)" for r in rs]
        if any(r["outcome"] == "planned" for r in rs) and all(r["outcome"] == "planned" for r in rs):
            title = title + " (planned)"
        out.append({"title": title, "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "outcome": outcome, "runs": len(rs), "category": main.get("category") or "",
                    "details": ("One task. " if len(rs) == 1 else f"{len(rs)} tasks back to back, shown as one block so none overlap. ")
                               + " | ".join(lines) + (". " + (main.get("description") or "") if len(rs) == 1 else "")})
    return out


def merge(snap_path: str, hist_path: str) -> str:
    snap = sqlite3.connect(snap_path)
    meta_cols = [r[1] for r in snap.execute("PRAGMA table_info(meta)")]
    meta = dict(zip(meta_cols, snap.execute("SELECT * FROM meta").fetchone()))
    h = sqlite3.connect(hist_path)
    h.execute("CREATE TABLE IF NOT EXISTS runs (" + ", ".join(c + (" TEXT PRIMARY KEY" if c == "run_key" else "") for c in RUN_COLS)
              + ", first_seen TEXT, last_seen TEXT)")
    h.execute("CREATE TABLE IF NOT EXISTS crashes (ts TEXT, severity TEXT, kind TEXT, stage TEXT, rc INTEGER, detail TEXT, first_seen TEXT, "
              "UNIQUE(ts, kind, stage, detail))")
    h.execute("CREATE TABLE IF NOT EXISTS merges (merged_at TEXT, snapshot TEXT, runs_new INTEGER, runs_updated INTEGER, crashes_new INTEGER)")
    prev = None
    if h.execute("SELECT name FROM sqlite_master WHERE name='meta'").fetchone():
        prev = h.execute("SELECT generated FROM meta").fetchone()
    if prev and prev[0] and meta["generated"] < prev[0]:
        return f"refused: snapshot {meta['generated']} is older than the merged {prev[0]}"
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    new = upd = 0
    for row in snap.execute(f"SELECT {', '.join(RUN_COLS)} FROM runs"):
        d = dict(zip(RUN_COLS, row))
        old = h.execute("SELECT end, outcome, detail FROM runs WHERE run_key = ?", (d["run_key"],)).fetchone()
        if old is None:
            h.execute(f"INSERT INTO runs ({', '.join(RUN_COLS)}, first_seen, last_seen) VALUES ({', '.join('?' * (len(RUN_COLS) + 2))})",
                      tuple(d[c] for c in RUN_COLS) + (now, now))
            new += 1
        else:
            if (old[0], old[1], old[2]) != (d["end"], d["outcome"], d["detail"]):
                upd += 1
            h.execute(f"UPDATE runs SET {', '.join(c + ' = ?' for c in RUN_COLS[1:])}, last_seen = ? WHERE run_key = ?",
                      tuple(d[c] for c in RUN_COLS[1:]) + (now, d["run_key"]))
    # a NULL stage would make every row "unique" (SQLite treats NULLs as distinct): store '' instead, and repair old rows
    h.execute("DELETE FROM crashes WHERE rowid NOT IN (SELECT MIN(rowid) FROM crashes GROUP BY ts, kind, COALESCE(stage, ''), COALESCE(detail, ''))")
    h.execute("UPDATE crashes SET stage = COALESCE(stage, ''), detail = COALESCE(detail, '') WHERE stage IS NULL OR detail IS NULL")
    cn = 0
    for ts, sev, kind, stage, rc, detail in snap.execute("SELECT ts, severity, kind, stage, rc, detail FROM crashes"):
        cur = h.execute("INSERT OR IGNORE INTO crashes VALUES (?, ?, ?, ?, ?, ?, ?)", (ts, sev, kind, stage or "", rc, detail or "", now))
        cn += cur.rowcount
    for table in ("stages", "meta"):                   # the present plan and status: replaced, not accumulated
        h.execute(f"DROP TABLE IF EXISTS {table}")
        cols = snap.execute(f"PRAGMA table_info({table})").fetchall()
        h.execute(f"CREATE TABLE {table} ({', '.join(c[1] + ' ' + (c[2] or 'TEXT') for c in cols)})")
        h.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(cols))})", snap.execute(f"SELECT * FROM {table}").fetchall())
    cols = ["stage", "start", "end", "outcome", "duration_text", "category", "description"]
    allruns = [dict(zip(cols, r)) for r in h.execute(f"SELECT {', '.join(cols)} FROM runs")]
    scols = [r[1] for r in h.execute("PRAGMA table_info(stages)")]
    stage_rows = [dict(zip(scols, r)) for r in h.execute("SELECT * FROM stages")]
    gen = _t(meta["generated"])
    plan = planned_runs(stage_rows, meta, gen)
    live = {p["stage"] for p in plan if p["outcome"] == "running"}
    # the running task is drawn once, as its allotted window; its open history row is replaced, not duplicated
    allruns = [r for r in allruns if not (r["outcome"] == "running" and r["stage"] in live)] + plan
    # calendar_done: only what has ended, blocked by itself. Shown while the campaign's state is not known: one block of `calendar` can hold a finished and a planned task
    for table, runs in (("calendar", allruns), ("calendar_done", [r for r in allruns if r["outcome"] not in ("running", "planned")])):
        h.execute(f"DROP TABLE IF EXISTS {table}")
        h.execute(f"CREATE TABLE {table} (title TEXT, start TEXT, \"end\" TEXT, outcome TEXT, runs INTEGER, category TEXT, details TEXT)")
        h.executemany(f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, ?)",
                      [(b["title"], b["start"], b["end"], b["outcome"], b["runs"], b["category"], b["details"]) for b in calendar_blocks(runs, gen)])
    h.execute("INSERT INTO merges VALUES (?, ?, ?, ?, ?)", (now, meta["generated"], new, upd, cn))
    h.commit()
    h.close()
    snap.close()
    try:
        os.chmod(hist_path, 0o644)
    except OSError:
        pass
    return f"merged snapshot {meta['generated']}: runs +{new} new, {upd} updated; crashes +{cn}"


if __name__ == "__main__":
    print(merge(sys.argv[1], sys.argv[2]))
