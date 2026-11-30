#!/usr/bin/env python3
"""A small restart-safe job queue for the CPU node (GOV-027 section 4; owner, 2026-11-09: "Build all four node2 blocks and
queue them"). It is NOT the campaign driver: nothing here touches `main`; it runs one item at a time on the node it lives on.

    python tools/node_queue.py run    --queue DIR      # cron, every 10 min, under flock: picks up where it stopped
    python tools/node_queue.py status --queue DIR      # read-only

DIR holds `plan.json` (written by tools/node2_program.py), `state.json` (this tool's record), `logs/<item>.log`, and the pause
file `PAUSE` (touch it: the runner starts nothing new and exits after the running item; remove it to resume).

An item is {id, title, kind, cmd, cwd, env, requires, est_hours}:
  job    runs once to its end. rc 0 = done; any other rc (or a launch error) = an attempt failed; the item then waits `--backoff`
         seconds (default 1800) before it is tried again, and after `max_attempts` (default 3) it is `failed` and the queue goes on
         (items that require it run anyway and see its absence: no item can latch the queue).
  watch  a recurring item (the snapshot watcher, the frame sets): rc 0 = complete, rc 3 = nothing new yet (run again later; its
         failed-attempt count is reset), anything else = an attempt failed (counted and backed off like a job's). A watch is offered
         BEFORE the next job each round, so a new day's snapshot is scored within one job's length of arriving.
An item still `running` under a LIVE pid (a child that outlived its runner) is never started a second time (review of 2026-11-09,
GOV-027 section 7.2).
A round: every incomplete watch whose requirements are met; then the first pending job whose requirements are met. When no job
is left and only watches are waiting, the runner sleeps `--idle` seconds (default 600) between rounds, and exits when everything
is done or failed. A runner killed mid-item (host restart) leaves the item `running` with a dead pid: the next runner records the
interruption (not a failed attempt) and runs it again; every item here is restart-safe by design (finished parts are kept).
No item has a time limit (owner, 2026-11-04).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


class Queue:
    def __init__(self, d, max_attempts=3, backoff=1800.0, clock=time.time):
        self.d = d
        self.max_attempts = max_attempts
        self.backoff = backoff
        self.clock = clock
        self.plan = json.load(open(os.path.join(d, "plan.json")))
        self.items = {it["id"]: it for it in self.plan["items"]}
        self.order = [it["id"] for it in self.plan["items"]]
        try:
            self.state = json.load(open(os.path.join(d, "state.json")))
        except (OSError, ValueError):
            self.state = {"items": {}, "events": []}
        for i in self.order:
            self.state["items"].setdefault(i, {"status": "pending", "attempts": 0})

    def save(self):
        p = os.path.join(self.d, "state.json")
        with open(p + ".tmp", "w") as f:
            json.dump(self.state, f, indent=1)
        os.replace(p + ".tmp", p)

    def event(self, msg):
        self.state["events"].append(f"{now()} {msg}")
        self.state["events"] = self.state["events"][-400:]
        with open(os.path.join(self.d, "queue.log"), "a") as f:
            f.write(f"{now()} {msg}\n")

    def st(self, i):
        return self.state["items"][i]

    def settled(self, i):
        return self.st(i)["status"] in ("done", "failed")

    def ready(self, i):
        return all(r not in self.items or self.settled(r) for r in self.items[i].get("requires", []))

    def due(self, i):
        """Ready, not running under a live pid, and past its back-off."""
        s = self.st(i)
        if self.settled(i) or not self.ready(i):
            return False
        if s["status"] == "running" and alive(s.get("pid")):
            return False
        return self.clock() >= s.get("retry_after", 0)

    def recover(self):
        for i in self.order:
            s = self.st(i)
            if s["status"] == "running" and s.get("pid") and not alive(s.get("pid")):
                s["status"] = "pending" if self.items[i].get("kind", "job") == "job" else "waiting"
                s["interrupted"] = s.get("interrupted", 0) + 1
                s.pop("pid", None)
                self.event(f"RECOVER {i}: its runner died mid-item (interruption {s['interrupted']}, not a failed attempt)")
        self.save()

    def run_item(self, i):
        it, s = self.items[i], self.st(i)
        os.makedirs(os.path.join(self.d, "logs"), exist_ok=True)
        env = dict(os.environ, **{k: str(v) for k, v in (it.get("env") or {}).items()})
        log = open(os.path.join(self.d, "logs", f"{i}.log"), "a")
        log.write(f"\n=== {now()} {i}: {' '.join(it['cmd'])}\n")
        log.flush()
        t0 = time.time()
        try:
            p = subprocess.Popen(it["cmd"], cwd=it.get("cwd") or None, env=env, stdout=log, stderr=subprocess.STDOUT)
        except OSError as e:                 # a missing directory or interpreter: an attempt, never a crash of every round
            log.write(f"launch error: {e}\n")
            p = None
            rc = -999
        if p is not None:
            s.update(status="running", pid=p.pid, started=s.get("started") or now(), last_start=now())
            self.save()
            rc = p.wait()
        log.close()
        s.pop("pid", None)
        secs = round(time.time() - t0)
        s["seconds"] = s.get("seconds", 0) + secs
        kind = it.get("kind", "job")
        if rc == 0:
            s.update(status="done", ended=now(), rc=0)
            self.event(f"END {i} rc=0 {secs}s")
        elif kind == "watch" and rc == 3:
            s.update(status="waiting", rc=3, last_check=now(), attempts=0)
            s.pop("retry_after", None)
        else:
            s["attempts"] = s.get("attempts", 0) + 1
            s["rc"] = rc
            if s["attempts"] >= self.max_attempts:
                s.update(status="failed", ended=now())
                self.event(f"FAILED {i} rc={rc} after {s['attempts']} attempts; the queue goes on")
            else:
                s["status"] = "pending" if kind == "job" else "waiting"
                s["retry_after"] = self.clock() + self.backoff
                self.event(f"END {i} rc={rc} (attempt {s['attempts']} of {self.max_attempts}; retry after {self.backoff:.0f} s)")
        self.save()
        return rc

    def paused(self):
        return os.path.exists(os.path.join(self.d, "PAUSE"))

    def loop(self, idle=600.0, once=False, sleep=time.sleep):
        self.event("RUN runner started")
        while True:
            self.recover()                  # every round: an orphaned child that has since ended frees its item
            if self.paused():
                self.event("PAUSE file present: nothing new is started")
                return 0
            did = False
            for i in self.order:
                if self.items[i].get("kind") == "watch" and self.due(i):
                    if self.st(i)["status"] == "pending":
                        self.event(f"START {i} (watch)")
                    self.run_item(i)
                    did = True
                    if self.paused():
                        break
            nxt = next((i for i in self.order if self.items[i].get("kind", "job") == "job" and self.due(i)), None)
            if nxt and not self.paused():
                self.event(f"START {nxt}")
                self.run_item(nxt)
                did = True
            open_items = [i for i in self.order if not self.settled(i)]
            if not open_items:
                self.event("DONE every item is done or failed")
                return 0
            if once:
                return 0
            if not did or (nxt is None):
                if not any(self.ready(i) for i in open_items):
                    self.event(f"STUCK nothing runnable: {open_items}")
                    return 1
                sleep(idle)


def status(d):
    q = Queue(d)
    rows = []
    for i in q.order:
        s, it = q.st(i), q.items[i]
        extra = f" pid={s['pid']}{'' if alive(s.get('pid')) else ' (dead)'}" if s.get("pid") else ""
        rows.append(f"{s['status']:8s} {i:44s} attempts={s.get('attempts', 0)} rc={s.get('rc', '-')} "
                    f"h={s.get('seconds', 0) / 3600:.1f}/{it.get('est_hours', 0):g}{extra}")
    print("\n".join(rows))
    print(f"paused: {q.paused()}")
    for e in q.state["events"][-8:]:
        print("  " + e)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("run", "status"))
    ap.add_argument("--queue", required=True)
    ap.add_argument("--idle", type=float, default=600.0)
    ap.add_argument("--once", action="store_true", help="one round, then exit (tests)")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--backoff", type=float, default=1800.0, help="seconds before a failed item is tried again")
    a = ap.parse_args(argv)
    if a.action == "status":
        return status(a.queue)
    return Queue(a.queue, a.max_attempts, a.backoff).loop(a.idle, a.once)


if __name__ == "__main__":
    sys.exit(main())
