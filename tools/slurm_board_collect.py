#!/usr/bin/env python3
"""Snapshot of the Slurm cluster for the SkyBot Tests board (owner 2026-11-21: "I want the grafana board to show main's jobs as well
as the jobs of any other skybot, node1, node2 job through a button like in node exporter that allows me to switch which system I
am viewing"; OPS-012 section 7). Standard library only; runs on node1 (the monitor host, also a Slurm node with the client
commands; `skybot` has no cron) every 2 minutes from the owner's crontab, just before scripts/slurm_board_push.sh:

    python3 tools/slurm_board_collect.py --out ~/.slurm_board/slurm_snapshot.json

Reads `squeue -t all` (running, pending, and jobs that ended within the controller's MinJobAge, 300 s here, so a 2-minute poll
sees every end) and `sinfo -N`. Slurm prints the controller's LOCAL time; every time is converted to UTC here. The file is
written atomically (a reader never sees half of it). Contracts: tests/campaign/_slurm_board_smoke.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

SQ_FMT = "%i|%j|%u|%T|%N|%C|%m|%V|%S|%e|%M|%l|%R|%b"
SQ_KEYS = ["jobid", "name", "user", "state", "node", "cpus", "mem", "submit", "start", "end", "elapsed", "limit", "reason", "gres"]
# A job in one of these states has not ended: the end squeue prints for it is start + time limit. SUSPENDED is how gaming mode
# pauses a job (2026-12-24: three paused jobs were stored as ending a week later).
NOT_ENDED = ("RUNNING", "SUSPENDED", "CONFIGURING", "RESIZING", "SIGNALING", "STAGE_OUT", "STOPPED", "REQUEUED")
SI_FMT = "%N|%T|%c|%C|%m|%e|%O|%G|%E"
SI_KEYS = ["node", "state", "cpus", "cpus_aiot", "mem_mb", "free_mem_mb", "load", "gres", "reason"]


def utc(s: str):
    """Slurm's local 'YYYY-MM-DDTHH:MM:SS' -> UTC ISO with Z; N/A, Unknown, None -> None."""
    s = (s or "").strip()
    if not s or s in ("N/A", "Unknown", "None", "(null)"):
        return None
    try:
        t = time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_squeue(text: str):
    out = []
    for ln in text.splitlines():
        p = ln.split("|")
        if len(p) != len(SQ_KEYS):
            continue
        r = dict(zip(SQ_KEYS, (x.strip() for x in p)))
        for k in ("submit", "start", "end"):
            r[k] = utc(r[k])
        if r["state"] == "PENDING":
            r["start"] = r["end"] = None
        if r["state"] in NOT_ENDED:
            r["end"] = None
        r["node"] = r["node"] or None
        r["cpus"] = int(r["cpus"]) if r["cpus"].isdigit() else None
        r["gres"] = None if r["gres"] in ("N/A", "(null)") else r["gres"]
        out.append(r)
    return out


def parse_sinfo(text: str):
    out = []
    for ln in text.splitlines():
        p = ln.split("|")
        if len(p) != len(SI_KEYS):
            continue
        r = dict(zip(SI_KEYS, (x.strip() for x in p)))
        a, i = (r.pop("cpus_aiot").split("/") + ["", ""])[:2]
        r.update(cpus_alloc=int(a) if a.isdigit() else None, cpus_idle=int(i) if i.isdigit() else None)
        for k in ("cpus", "mem_mb", "free_mem_mb"):
            r[k] = int(r[k]) if r[k].isdigit() else None
        try:
            r["load"] = float(r["load"])
        except ValueError:
            r["load"] = None
        r["gres"] = None if r["gres"] in ("(null)", "N/A") else r["gres"]
        r["reason"] = None if r["reason"] in ("none", "(null)") else r["reason"]
        out.append(r)
    return out


def snapshot(run=subprocess.run):
    sq = run(["squeue", "-h", "-t", "all", "-o", SQ_FMT], capture_output=True, text=True)
    si = run(["sinfo", "-h", "-N", "-o", SI_FMT], capture_output=True, text=True)
    if sq.returncode != 0 or si.returncode != 0:
        raise RuntimeError(f"squeue rc {sq.returncode}, sinfo rc {si.returncode}: {(sq.stderr + si.stderr).strip()[:300]}")
    return {"generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "controller": os.uname().nodename,
            "jobs": parse_squeue(sq.stdout), "nodes": parse_sinfo(si.stdout)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    snap = snapshot()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(snap, f)
    os.replace(tmp, a.out)
    print(f"{snap['generated']} jobs {len(snap['jobs'])} nodes {len(snap['nodes'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
