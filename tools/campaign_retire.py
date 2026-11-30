#!/usr/bin/env python3
"""The owner's RETIRE register for the test campaign (owner, 2026-11-20: "a manual option for me to remove / subsugate these
denied tests so that they don't appear on the main page and not on the grafana counter ... deny tasks (either tasks that will
happen, waiting, or stopped)"; ASS-013 section 39).

A retired task is one the owner has decided is no longer relevant to the current SkyBot. Retiring is a RECORD, never a deletion:
  * the driver never starts a retired task (its `block_reason` reads this register: "retired by the owner: <reason>"), so a
    task that would have run later is denied;
  * the board (tools/campaign_board.py) shows it as `retired`, outside the queue, the "wait for a person or blocked" table and
    every counter, and a task that can only follow a retired one (it requires it, and it is not done) is retired with it;
  * nothing is deleted: the stage's state, logs, results and history stay, and `restore` brings it back exactly as it was.
A RUNNING task cannot be retired (stop or pause it first): retiring must never change what a live process does.

The register is `<campaign root>/retired_stages.json`:
    {"entries": [{"pattern": "<stage id, or a prefix ending in *>", "reason": "...", "at": "<UTC>", "by": "..."}]}
Written atomically under a lock; every change is also a line in campaign.log (RETIRE / RESTORE) and retire.log.

    python tools/campaign_retire.py --root ROOT list
    python tools/campaign_retire.py --root ROOT retire 'cat_*' --reason "categorical program closed (ASS-031)"
    python tools/campaign_retire.py --root ROOT restore 'cat_*'
Contracts: tests/campaign/_campaign_retire_smoke.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import sys
from typing import Dict, Iterable, List, Optional

REGISTER = "retired_stages.json"
PATTERN_RE = re.compile(r"^[A-Za-z0-9_]{2,120}\*?$")
MAX_REASON = 300


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def matches(pattern: str, sid: str) -> bool:
    return sid.startswith(pattern[:-1]) if pattern.endswith("*") else sid == pattern


def load(root: str) -> Dict[str, list]:
    """The register; an absent file is an empty register. An unreadable one RAISES: it must not silently un-retire tasks."""
    p = os.path.join(root, REGISTER)
    if not os.path.exists(p):
        return {"entries": []}
    d = json.load(open(p))
    if not (isinstance(d, dict) and isinstance(d.get("entries"), list)):
        raise ValueError(f"{p} is not a retire register")
    return d


def reason_map(register: Dict[str, list], stage_ids: Iterable[str]) -> Dict[str, str]:
    """Stage id -> the reason of the FIRST register entry that matches it (explicit retirements only, no cascade)."""
    out = {}
    entries = register.get("entries", [])
    for sid in stage_ids:
        for e in entries:
            if matches(str(e.get("pattern", "")), sid):
                out[sid] = str(e.get("reason", "")) or "no reason given"
                break
    return out


def cascade(stages: List[dict], explicit: Dict[str, str], status: Dict[str, str], ok: Iterable[str]) -> Dict[str, str]:
    """Explicit retirements plus every task that can only follow one: it requires a retired task, it is not finished and not
    running. A finished (done) task is never relabelled. Returns id -> the reason shown."""
    ok = set(ok)
    out = {sid: f"retired by the owner: {r}" for sid, r in explicit.items()
           if status.get(sid) != "running" and status.get(sid) not in ok}
    for _ in range(3):                                   # requirements normally precede their dependents; tolerate odd orders
        for s in stages:
            sid = s["id"]
            if sid in out or status.get(sid) in ok or status.get(sid) == "running":
                continue
            dead = next((r for r in s.get("requires", []) if r in out), None)
            if dead:
                out[sid] = f"follows a retired task ({dead})"
    return out


def _write(root: str, d: dict) -> None:
    p = os.path.join(root, REGISTER)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _log(root: str, line: str) -> None:
    for name in ("campaign.log", "retire.log"):
        with open(os.path.join(root, name), "a") as f:
            f.write(f"{now()} {line}\n")


def _status(root: str) -> Dict[str, str]:
    """Every task the driver has a record of (each plan it ran adds its stages), with its status."""
    st = json.load(open(os.path.join(root, "campaign_state.json")))["stages"]
    return {k: v.get("status", "pending") for k, v in st.items()}


def _clean_reason(reason: str) -> str:
    reason = " ".join(str(reason or "").split())
    if not reason or len(reason) > MAX_REASON or any(ord(ch) < 32 for ch in reason):
        raise ValueError(f"a reason is required: plain text, at most {MAX_REASON} characters")
    return reason


def retire(root: str, pattern: str, reason: str, by: str = "owner", status: Optional[Dict[str, str]] = None) -> dict:
    pattern = str(pattern or "").strip()
    if not PATTERN_RE.match(pattern):
        raise ValueError("a pattern is a stage id, or a prefix ending in * (letters, digits, underscores)")
    reason = _clean_reason(reason)
    status = status if status is not None else _status(root)
    hit = sorted(s for s in status if matches(pattern, s))
    if not hit:
        raise ValueError(f"no task matches {pattern!r}")
    running = [s for s in hit if status[s] == "running"]
    if running:
        raise ValueError(f"refused: {', '.join(running)} is running; pause or stop it first")
    with open(os.path.join(root, REGISTER + ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = load(root)
        d["entries"] = [e for e in d["entries"] if e.get("pattern") != pattern]
        d["entries"].append({"pattern": pattern, "reason": reason, "at": now(), "by": by})
        _write(root, d)
    _log(root, f"RETIRE {pattern} ({len(hit)} tasks, by {by}): {reason}")
    return {"pattern": pattern, "tasks": hit, "already_done": [s for s in hit if status[s] in ("done", "done_with_failures")]}


def restore(root: str, pattern: str, by: str = "owner") -> dict:
    pattern = str(pattern or "").strip()
    if not PATTERN_RE.match(pattern):
        raise ValueError("a pattern is a stage id, or a prefix ending in * (letters, digits, underscores)")
    with open(os.path.join(root, REGISTER + ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = load(root)
        keep = [e for e in d["entries"] if e.get("pattern") != pattern]
        if len(keep) == len(d["entries"]):
            raise ValueError(f"{pattern!r} is not in the register (`list` shows the exact patterns)")
        d["entries"] = keep
        _write(root, d)
    _log(root, f"RESTORE {pattern} (by {by})")
    return {"pattern": pattern, "restored": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="/workspace/experiments/campaign_20261022")
    ap.add_argument("--by", default="owner")
    ap.add_argument("cmd", choices=["list", "retire", "restore"])
    ap.add_argument("pattern", nargs="?")
    ap.add_argument("--reason", default="")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "list":
            d = load(a.root)
            status = _status(a.root)
            for e in d["entries"]:
                n = sum(1 for s in status if matches(e["pattern"], s))
                print(f"{e['pattern']:<40} {n:>3} tasks  {e.get('at', '')}  {e.get('reason', '')}")
            print(f"{len(d['entries'])} entries")
            return 0
        out = retire(a.root, a.pattern, a.reason, a.by) if a.cmd == "retire" else restore(a.root, a.pattern, a.by)
        print(json.dumps(out))
        return 0
    except (ValueError, OSError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
