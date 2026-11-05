"""Campaign board: a READ-ONLY, TRUE snapshot of the unattended test campaign on `main`, written as SQLite for Grafana
(dashboard "SkyBot Tests"; owner requests of 2026-11-04; ASS-013 section 20). Contracts: tests/campaign/_campaign_board_smoke.py.

WHERE EVERY NUMBER COMES FROM (owner: "these results cannot be lied ... pulled directly from the queue on driver"):
  queue, status, order, estimates   the ACTIVE driver's own `build_stages` and classification rules (its campaign.py, found
                                    from the systemd unit) and its `campaign_state.json`. Estimates are the driver's
                                    `est_hours`, unchanged. This exporter invents no start or end time; the merge on the monitor host lays the
                                    queue out from these rows (ASS-013 section 20.2).
  history (what ran, when)          the driver's own log `campaign.log`: every START, END, owner stop and interruption, plus
                                    the host journal's boot list for runs a host restart ended. Runs are serial by the
                                    driver's design; the board checks it and flags any run it had to clip.
  "running"                         only when the state file says running, that process is alive, and the campaign service
                                    is active with no stop requested. Otherwise nothing is shown as running.
  crashes                           failed stages, runs ended by a host restart or an interruption, OOM kills from the
                                    kernel journal, wave jobs that left no result.
The only text this file adds is a plain-language glossary of categories and task types, and the provenance (driver path,
file hashes) of every snapshot. The driver's `Campaign.__init__` writes overlay files, so it is never called.

SYSTEM STATE: `available` only while the campaign service is active, no stop is requested and the campaign is not paused.
Otherwise `unavailable` with the reason; the dashboard then leaves the calendar empty and shows the last known counts. If
`main` itself is down nothing is written, and the dashboard notices the snapshot's age (more than 15 minutes = unavailable).

Run on `main`: python tools/campaign_board.py --root /workspace/experiments/campaign_20261022 --out board.db
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

ISO = "%Y-%m-%dT%H:%M:%SZ"
HOST = "main"
SERVICE = "skybot-campaign"

# (id prefix, category); first match wins. A label for grouping, read from the stage's id.
CATEGORIES = [
    ("port_20261104_", "Brain portability & lifelong memory"),
    ("pol_20261102_", "Policy learning"),
    ("lrn_20261101_", "Learning ladder"),
    ("rssmfast_", "World-model experiments"), ("rssmexp_", "World-model experiments"),
    ("wmfix_", "World-model fixes"), ("wm2", "World-model options"), ("wm_", "World-model options"),
    ("pc_", "Predictive-coding world model"),
    ("t1_", "Building-block A/B tests"), ("t2_", "Connection A/B tests"),
    ("an_", "A/B test analysis"),
    ("pilot_cat", "Ability-category tests"), ("cat_", "Ability-category tests"),
    ("gov015", "Fix verification"), ("gov014", "Fix verification"),
    ("arm_boot", "Start-up checks"), ("tests_", "Code test tiers"),
    ("aa", "Baseline runs"), ("ab", "Baseline runs"),
]
CATEGORY_PLAIN = {
    "Brain portability & lifelong memory": "Checks that SkyBot's saved brain can move between games without losing anything, and "
                                           "tests a longer-lasting memory so it forgets earlier games less.",
    "Policy learning": "Tests changes to how SkyBot chooses its actions in Doom, by running it with and without each change and "
                       "comparing how it plays.",
    "Learning ladder": "Step-by-step checks that each part of SkyBot's learning works, from its prediction of the world up to "
                       "its behaviour.",
    "World-model experiments": "Tests variations of SkyBot's world model (the part that predicts what it will see next) to find "
                               "which predict better.",
    "World-model fixes": "Re-tests the world model after bug fixes, with control runs, before any behaviour test.",
    "World-model options": "Tests optional changes to how the world model is trained.",
    "Predictive-coding world model": "Tests an alternative, more brain-like learning rule for the world model.",
    "Building-block A/B tests": "Runs SkyBot with and without one new building block, over several seeds, to see whether it helps.",
    "Connection A/B tests": "Runs SkyBot with and without a connection between two building blocks, to see whether it helps.",
    "A/B test analysis": "Reads the results of a finished A/B test and records its verdict. No agent runs.",
    "Ability-category tests": "System-level checks of one area of SkyBot's abilities (seeing, memory, planning, motivation, ...).",
    "Fix verification": "Re-runs checks after fixes to problems earlier tests found.",
    "Start-up checks": "Checks that each test setting can start the agent at all.",
    "Code test tiers": "Runs the automated code checks.",
    "Baseline runs": "Runs SkyBot unchanged, as the reference the tests compare against.",
    "Other": "A task of the test campaign.",
}
TYPE_PLAIN = {
    "test suites": "Automated code checks (minutes; no agent runs).",
    "dry run": "A short real run that proves everything starts and logs correctly; never used as evidence.",
    "dry-run check": "Reads the dry run's logs and holds the long run back if anything is missing.",
    "agent runs": "Runs the agent in Doom for hours, one setting at a time, on the GPU.",
    "model screen": "Trains several world-model variants and compares how well each predicts.",
    "analysis": "Reads finished results and writes a report.",
    "pilot": "A short trial before a full test.",
    "measurement wave": "Many short jobs on the CPU that measure the brain on small games.",
    "check": "An automatic pass/fail check.",
    "waits for a person": "Does nothing until a person approves; the tasks behind it wait too.",
    "command": "A scripted task.",
}
CRASH_KINDS = ("stage failed", "host went down", "out of memory", "wave job failed", "process reaped")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def parse(ts: Optional[str]) -> Optional[dt.datetime]:
    if not ts:
        return None
    try:
        return dt.datetime.strptime(ts, ISO).replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def fmt(t: Optional[dt.datetime]) -> Optional[str]:
    return t.strftime(ISO) if t else None


def duration_text(hours: Optional[float]) -> Optional[str]:
    """Hours as a person writes them: 36 s, 6 min, 2 h 30 min (no 0.0100)."""
    if hours is None:
        return None
    s = int(round(float(hours) * 3600))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{int(round(s / 60))} min"
    h, m = divmod(int(round(s / 60)), 60)
    return f"{h} h" if m == 0 else f"{h} h {m} min"


def category(sid: str) -> str:
    for p, c in CATEGORIES:
        if sid.startswith(p):
            return c
    return "Other"


def task_type(s: Dict[str, Any]) -> str:
    sid, kind = s["id"], s.get("kind", "")
    if kind == "gate":
        return "waits for a person"
    for key, name in (("dryrun_check", "dry-run check"), ("dryrun", "dry run"), ("tests", "test suites"), ("screen", "model screen"),
                      ("pilot", "pilot"), ("report", "analysis"), ("read", "analysis"), ("rescore", "analysis"), ("an_", "analysis"),
                      ("check", "check"), ("replicate", "measurement wave"), ("forget", "measurement wave")):
        if key in sid:
            return name
    return "agent runs" if kind == "eval" else "command"


def plain(cat: str, typ: str) -> str:
    return f"{TYPE_PLAIN.get(typ, '')} {CATEGORY_PLAIN.get(cat, CATEGORY_PLAIN['Other'])}".strip()


def system_of(s: Dict[str, Any], driver: str) -> str:
    kind, env = s.get("kind", ""), s.get("env") or {}
    if kind == "eval":
        res = "GPU (agent trainer)"
    elif kind == "gate":
        res = "a person"
    elif env.get("CUDA_VISIBLE_DEVICES", None) == "" or s["id"].startswith("port_20261104_"):
        res = "CPU"
    else:
        res = "CPU/GPU"
    return f"{HOST} · {res} · driver {driver}"


def sha12(path: str) -> Optional[str]:
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    except OSError:
        return None


# ---------------------------------------------------------------- the host and the driver, read-only
def _run(cmd: List[str], timeout: float = 15) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def active_driver() -> Optional[str]:
    for cmd in (["systemctl", "cat", SERVICE], ["sudo", "-n", "systemctl", "cat", SERVICE]):
        m = re.findall(r"^ExecStart=/bin/bash (\S+)/scripts/campaign_start\.sh", _run(cmd), re.M)
        if m:
            return m[-1]
    return None


def service_active() -> bool:
    return _run(["systemctl", "is-active", SERVICE]).strip() == "active"


def pid_alive(pid) -> bool:
    try:
        return bool(pid) and os.path.exists(f"/proc/{int(pid)}")
    except (TypeError, ValueError):
        return False


def load_driver(driver: str):
    tools = os.path.join(driver, "tools")
    sys.path.insert(0, tools)
    spec = importlib.util.spec_from_file_location("campaign_driver", os.path.join(tools, "campaign.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plan(mod, root: str, venv: str, state: Dict[str, Any]):
    """The driver's own stage list and classification, without its constructor's side effects."""
    a = argparse.Namespace(root=root, code=os.path.join(root, "code"), venv=venv, ab00_root="/workspace/experiments/doom_ab00_20261022",
                           poll=getattr(mod, "POLL_S", 20), idle=getattr(mod, "IDLE_S", 300), min_free_gb=30.0, sweep_every=600.0)
    cfg = mod.Cfg(a)
    stages = mod.build_stages(cfg)
    camp = mod.Campaign.__new__(mod.Campaign)
    camp.c, camp.stages, camp.procs = cfg, stages, {}
    camp.by_id = {s["id"]: s for s in stages}
    camp.state = json.loads(json.dumps(state))         # a private copy: classify never writes back
    for s in stages:
        camp.state["stages"].setdefault(s["id"], {"status": "pending", "attempts": 0})
    classes, reasons = {}, {}
    for s in stages:
        try:
            classes[s["id"]] = camp.classify(s)
        except Exception as e:                         # one odd stage must not blank the board
            classes[s["id"]] = f"unknown ({type(e).__name__})"
        if classes[s["id"]] == "blocked":
            try:
                reasons[s["id"]] = camp.block_reason(s)
            except Exception:
                reasons[s["id"]] = "blocked"
    return stages, classes, reasons, set(getattr(mod, "OK", ("done", "done_with_failures")))


# ---------------------------------------------------------------- history from the driver's own log
LOG_RE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) (\S+)\s+(.*)$")
START_RE = re.compile(r"^([A-Za-z0-9_]+) pid (\d+)")
END_RE = re.compile(r"^([A-Za-z0-9_]+): ([a-z_]+)(?: \(rc=(-?\d+)\))?")


def read_log(root: str) -> List[Tuple[str, str, str]]:
    try:
        lines = open(os.path.join(root, "campaign.log"), errors="replace").read().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        m = LOG_RE.match(ln)
        if m:
            out.append(m.groups())
    return out


def boots() -> List[Tuple[str, str]]:
    """(first, last) journal entry of each boot, oldest first."""
    res = []
    for ln in _run(["journalctl", "--list-boots", "--no-pager"]).splitlines():
        m = re.findall(r"\w{3} (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC", ln)
        if len(m) == 2:
            res.append(tuple(t.replace(" ", "T") + "Z" for t in m))
    return res


def runs_from_log(log, boot_list, live: Dict[str, Any], now: dt.datetime) -> List[Dict[str, Any]]:
    """Every run segment of every stage, from the driver's log and the host's boot list.

    A segment opens at the stage's START line and closes at:
      its END line (outcome done/failed, with the return code);
      an owner stop of the stage's process group (HALT 'stopped the stage process group');
      a host restart: the previous boot's last journal entry ('host went down'; never earlier than the segment's start,
        because the journal can lag the driver's last lines by seconds);
      the next stage's START ('no end recorded'; the driver runs one stage at a time).
    After a host restart the driver resumes a stage without a new START (it logs INTERRUPTED/ATTACH/RECOVER for it, then
    END): that opens a CONTINUATION segment at its first line after the boot, so the END is not lost and nothing overlaps.
    A segment still open at the end is `running` only if `live` confirms it."""
    runs: List[Dict[str, Any]] = []
    open_: Dict[str, Dict[str, Any]] = {}
    resumable: Dict[str, str] = {}                     # stages cut by a host restart, which the driver may resume
    boot_starts = [(parse(b[0]), boot_list[i - 1][1]) for i, b in enumerate(boot_list) if i > 0]
    last_ts = None

    def close(sid, ts, outcome, rc=None, detail=""):
        r = open_.pop(sid)
        if ts < r["start"]:
            ts = r["start"]
        r.update(end=ts, outcome=outcome, rc=rc, detail=detail)
        runs.append(r)

    def open_run(sid, ts, pid, detail=""):
        open_[sid] = {"stage": sid, "start": ts, "end": None, "outcome": None, "rc": None, "pid": pid, "detail": detail}

    for ts, kind, rest in log:
        t = parse(ts)
        if last_ts is not None:                        # a host restart since the previous line closes every open segment
            for bs, prev_last in boot_starts:
                if parse(last_ts) < bs <= t:
                    for o in list(open_):
                        close(o, max(prev_last, open_[o]["start"]), "host went down",
                              detail="the host went down (its journal ends here); the driver may resume this task after the restart")
                        resumable[o] = prev_last
        last_ts = ts
        m = re.match(r"([A-Za-z0-9_]+)", rest)
        named = m.group(1) if m else None
        if kind == "START":
            m = START_RE.match(rest)
            if not m:                                  # e.g. "START after an owner stop of ...": not a stage
                continue
            sid, pid = m.group(1), int(m.group(2))
            for o in [o for o in open_ if open_[o]["detail"].startswith("resumed by the driver")]:
                open_.pop(o)                           # a continuation that ends in a START, not its own END, never ran
            for other in list(open_):
                close(other, ts, "no end recorded", detail="the driver started " + ("this task again" if other == sid else "the next task"))
            resumable.clear()
            open_run(sid, ts, pid)
            continue
        if named in resumable and named not in open_ and kind in ("INTERRUPTED", "ATTACH", "RECOVER", "END"):
            open_run(named, ts, None, detail="resumed by the driver after a host restart")
            resumable.pop(named)
        if kind == "END":
            m = END_RE.match(rest)
            if m and m.group(1) in open_:
                close(m.group(1), ts, m.group(2), int(m.group(3)) if m.group(3) else None, open_[m.group(1)]["detail"])
        elif kind == "HALT" and rest.startswith("stopped the stage process group"):
            for o in list(open_):
                close(o, ts, "stopped by owner")
    for sid, r in list(open_.items()):
        if live.get(sid):
            r.update(outcome="running", detail="running now (state file, live process and active service agree)")
            runs.append(r)
            open_.pop(sid)
        else:
            down = [prev_last for bs, prev_last in boot_starts if parse(r["start"]) < bs <= now]
            close(sid, down[0] if down else (log[-1][0] if log else fmt(now)), "host went down" if down else "no end recorded",
                  detail="no END line, and nothing is running it now")
    runs.sort(key=lambda r: r["start"])
    for a, b in zip(runs, runs[1:]):                    # serial by design: enforce, and say so if it ever had to
        if a["end"] and a["end"] > b["start"]:
            a["detail"] = (a["detail"] + "; " if a["detail"] else "") + f"end clipped from {a['end']} to the next task's start"
            a["end"] = b["start"]
    return runs


# ---------------------------------------------------------------- crashes
def ooms(days: int = 14) -> List[Tuple[str, str]]:
    res = []
    for ln in _run(["journalctl", "-k", "--since", f"-{days} days", "--no-pager", "-o", "short-iso", "--utc"], 30).splitlines():
        if "Out of memory: Killed process" in ln:          # one line per OOM kill (the kernel prints three)
            res.append((ln.split(" ", 1)[0][:19] + "Z", ln.split("kernel: ", 1)[-1].strip()[:200]))
    return res


def stage_progress(folder: str, now: dt.datetime) -> Optional[Dict[str, Any]]:
    """A running task's OWN progress record, if it keeps one: the wave format of `progress.txt` (tools/portability_wave.py and
    any program that writes the same lines): `<ts> START <wave>: <N> jobs, <P> at a time`, then one `<ts> <job> rc=<rc> ... <S>s`
    line per finished job. Only the lines after the newest START count (a restarted wave starts again). The forecast is
    remaining jobs x the mean seconds of the finished jobs / P, from now. It is a PLAN for the calendar (ASS-013 section 20.2),
    never a limit; with no record, or no finished job yet, there is no forecast and the calendar falls back to the estimate."""
    paths = sorted(glob.glob(os.path.join(folder, "progress.txt")) + glob.glob(os.path.join(folder, "*", "progress.txt")))
    best = None
    for p in paths:
        try:
            lines = open(p, errors="replace").read().splitlines()
        except OSError:
            continue
        starts = [i for i, ln in enumerate(lines) if " START " in ln and " jobs" in ln]
        if not starts:
            continue
        head = lines[starts[-1]]
        m = re.search(r"START [^:]*:\s*(\d+) jobs(?:,\s*(\d+) at a time)?", head)
        if not m:
            continue
        total, par = int(m.group(1)), max(1, int(m.group(2) or 1))
        secs = []
        for ln in lines[starts[-1] + 1:]:
            if " rc=" in ln:
                s = re.search(r"\s(\d+(?:\.\d+)?)s\s*$", ln)
                secs.append(float(s.group(1)) if s else None)
        done = len(secs)
        known = [x for x in secs if x is not None]
        fc = None
        if known and done < total:
            fc = now + dt.timedelta(seconds=(total - done) * (sum(known) / len(known)) / par)
        elif done >= total:
            fc = now
        best = {"done": done, "total": total, "par": par, "forecast_end": fmt(fc) if fc else None}
    return best


def progress_fields(folder: Optional[str], now: dt.datetime) -> Dict[str, Any]:
    pr = stage_progress(folder, now) if folder else None
    return {"progress_done": pr["done"] if pr else None, "progress_total": pr["total"] if pr else None,
            "progress_text": f"{pr['done']} of {pr['total']} jobs done" if pr else None,
            "forecast_end": pr["forecast_end"] if pr else None}


def wave_failures(root: str) -> List[Tuple[str, str, str]]:
    res = []
    for p in glob.glob(os.path.join(root, "stages", "*", "wave", "progress.txt")):
        stage = p.split(os.sep)[-3]
        try:
            for ln in open(p, errors="replace"):
                if "result=NO" in ln:
                    parts = ln.split()
                    res.append((parts[0], stage, f"job {parts[1]} left no result ({' '.join(parts[2:4])})"))
        except OSError:
            pass
    return res


def crashes(runs, log, oom_list, waves) -> List[Dict[str, Any]]:
    out = []
    for r in runs:
        if r["outcome"] in ("failed", "host went down") or (r["rc"] not in (None, 0)):
            kind = {"failed": "stage failed", "host went down": "host went down"}.get(r["outcome"], "stage failed")
            out.append({"ts": r["end"] or r["start"], "kind": kind, "stage": r["stage"], "rc": r["rc"],
                        "detail": r["detail"] or f"ended {r['outcome']}" + (f", return code {r['rc']}" if r["rc"] is not None else "")})
        elif r["outcome"] == "stopped by owner":
            out.append({"ts": r["end"], "kind": "owner stop", "stage": r["stage"], "rc": None, "detail": "stopped with campaign_ctl.sh stop"})
    for ts, kind, rest in log:
        if kind in ("REAPED", "PAUSED", "RECOVER", "RETRY", "INTERRUPTED"):
            out.append({"ts": ts, "kind": {"REAPED": "process reaped", "PAUSED": "campaign paused", "RECOVER": "recovered after a restart",
                                           "RETRY": "retried", "INTERRUPTED": "seed restarted after a host restart"}[kind],
                        "stage": None, "rc": None, "detail": rest[:200]})
    for ts, text in oom_list:
        out.append({"ts": ts, "kind": "out of memory", "stage": None, "rc": None, "detail": text})
    for ts, stage, text in waves:
        out.append({"ts": ts, "kind": "wave job failed", "stage": stage, "rc": None, "detail": text})
    for c in out:
        c["severity"] = "crash" if c["kind"] in CRASH_KINDS else "info"
    out.sort(key=lambda x: x["ts"] or "", reverse=True)
    return out


# ---------------------------------------------------------------- the board
def build(root: str, driver: Optional[str], venv: str, now: Optional[dt.datetime] = None, host_probe: bool = True,
          service_up: Optional[bool] = None) -> Dict[str, Any]:
    now = now or utcnow()
    state_path = os.path.join(root, "campaign_state.json")
    state = json.load(open(state_path))
    driver = driver or active_driver()
    if not driver:
        raise SystemExit("no active driver found (pass --driver)")
    mod = load_driver(driver)
    stages, classes, reasons, ok = plan(mod, root, venv, state)
    dname = os.path.basename(driver.rstrip("/"))
    rec = state["stages"]
    up = service_active() if service_up is None else service_up
    stop_requested = os.path.exists(os.path.join(root, "CAMPAIGN_STOP"))
    paused = bool(state.get("paused"))
    running_now = {sid for sid, r in rec.items() if r.get("status") == "running" and (pid_alive(r.get("pid")) or not host_probe)}
    # the dashboard's Pause button is `campaign_ctl.sh stop-after` (CAMPAIGN_STOP with the service up): the running task
    # finishes ("pausing", still live), then nothing new starts ("paused", unavailable). Stop is the service going down.
    if not up:
        sys_state, reason = "unavailable", ("stopped by the owner (press Start to resume)" if stop_requested
                                            else "the campaign service is not running")
    elif paused:
        sys_state, reason = "unavailable", f"campaign paused by the driver: {state.get('paused')}"
    elif stop_requested and running_now:
        sys_state, reason = "pausing", "pause requested: the running task finishes, then nothing new starts (press Start to cancel)"
    elif stop_requested:
        sys_state, reason = "unavailable", "paused by the owner (press Start to resume)"
    else:
        sys_state, reason = "available", None
    live = {sid: sys_state in ("available", "pausing") and sid in running_now for sid in rec}
    log = read_log(root)
    boot_list = boots() if host_probe else []
    runs = runs_from_log(log, boot_list, live, now)
    # who waits for a person: a non-terminal stage whose requirements lead to a waiting-human gate
    by_id = {s["id"]: s for s in stages}
    memo: Dict[str, bool] = {}

    def behind_gate(sid, seen=()):
        if sid in memo:
            return memo[sid]
        if classes.get(sid) == "waiting-human":
            return True
        if sid in seen or sid not in by_id:
            return False
        memo[sid] = any(rec.get(r, {}).get("status") not in ok and behind_gate(r, seen + (sid,)) for r in by_id[sid].get("requires", []))
        return memo[sid]
    rows, rank = [], 0
    for idx, s in enumerate(stages):
        sid = s["id"]
        r = rec.get(sid, {})
        cls = classes.get(sid, r.get("status", "pending"))
        if r.get("status") == "running":
            cls = "running" if live.get(sid) else "running (not confirmed)"
        waits = cls in ("queued", "runnable", "waiting-human") and behind_gate(sid)
        prio = None
        if cls in ("runnable", "queued") and not waits:
            rank += 1
            prio = rank
        if cls == "running":
            prio = 0
        cat, typ = category(sid), task_type(s)
        st, en = parse(r.get("started")), parse(r.get("ended"))
        est = float(s.get("est_hours") or 0)
        rows.append({
            "id": sid, "plan_order": idx, "category": cat, "type": typ, "status": "waits for a person" if waits else cls,
            "driver_status": cls, "priority": prio, "est_hours": round(est, 4), "est_text": duration_text(est),
            "elapsed_text": duration_text((now - st).total_seconds() / 3600) if (cls == "running" and st) else None,
            "description": plain(cat, typ), "technical_title": s.get("title", ""),
            "why": reasons.get(sid) or ("waits for a person to release a gate it depends on" if waits else None),
            "requires": ", ".join(s.get("requires", [])), "system": system_of(s, dname), "rc": r.get("rc"), "attempts": r.get("attempts"),
            "last_started": fmt(st), "last_ended": fmt(en), "folder": os.path.join(root, "stages", sid),
            **progress_fields(os.path.join(root, "stages", sid) if cls == "running" else None, now)})
    titles = {s["id"]: s.get("title", "") for s in stages}
    for rr in runs:
        cat = category(rr["stage"])
        typ = task_type(by_id[rr["stage"]]) if rr["stage"] in by_id else "command"
        end = rr["end"] or fmt(now)
        rr.update(category=cat, type=typ, description=plain(cat, typ), technical_title=titles.get(rr["stage"], "(no longer in the plan)"),
                  hours=round((parse(end) - parse(rr["start"])).total_seconds() / 3600, 4),
                  duration_text=duration_text((parse(end) - parse(rr["start"])).total_seconds() / 3600),
                  run_key=f"{rr['stage']}@{rr['start']}")
    cr = crashes(runs, log, ooms() if host_probe else [], wave_failures(root))
    queued = [r for r in rows if r["priority"] not in (None, 0)]

    def recent(c, hours):
        t = parse(c["ts"])
        return bool(t and now - t < dt.timedelta(hours=hours))
    running = [r for r in rows if r["status"] == "running"]
    meta = {
        "generated": fmt(now), "system_state": sys_state, "unavailable_reason": reason or "",
        "running": ", ".join(r["id"] for r in running) or "nothing",
        "running_elapsed": (running[0]["elapsed_text"] or "") + (", " + running[0]["progress_text"] if running and running[0].get("progress_text") else "")
        if running else "",
        "queued_stages": len(queued), "queued_hours": round(sum(r["est_hours"] for r in queued), 2),
        "queued_text": duration_text(sum(r["est_hours"] for r in queued)),
        "waiting_person_stages": sum(1 for r in rows if r["status"] == "waits for a person"),
        "blocked_stages": sum(1 for r in rows if r["status"] == "blocked"),
        "blocked_text": duration_text(sum(r["est_hours"] for r in rows if r["status"] == "blocked")),
        "done_stages": sum(1 for r in rows if r["driver_status"] in ok), "failed_stages": sum(1 for r in rows if r["driver_status"] == "failed"),
        "crashes_24h": sum(1 for c in cr if c["severity"] == "crash" and recent(c, 24)),
        "crashes_7d": sum(1 for c in cr if c["severity"] == "crash" and recent(c, 24 * 7)),
        "last_crash": next((c["ts"] for c in cr if c["severity"] == "crash"), "") or "",
        "source_driver": driver, "source_driver_sha": sha12(os.path.join(driver, "tools", "campaign.py")) or "",
        "source_state_sha": sha12(state_path) or "", "source_log_lines": len(log), "source_runs": len(runs)}
    return {"stages": rows, "runs": runs, "crashes": cr, "meta": meta}


SCHEMA = {
    "stages": ["id TEXT PRIMARY KEY", "plan_order INTEGER", "category TEXT", "type TEXT", "status TEXT", "driver_status TEXT",
               "priority INTEGER", "est_hours REAL", "est_text TEXT", "elapsed_text TEXT", "description TEXT", "technical_title TEXT",
               "why TEXT", "requires TEXT", "system TEXT", "rc INTEGER", "attempts INTEGER", "last_started TEXT", "last_ended TEXT",
               "folder TEXT", "progress_done INTEGER", "progress_total INTEGER", "progress_text TEXT", "forecast_end TEXT"],
    "runs": ["run_key TEXT PRIMARY KEY", "stage TEXT", "start TEXT", "end TEXT", "outcome TEXT", "rc INTEGER", "pid INTEGER",
             "detail TEXT", "category TEXT", "type TEXT", "description TEXT", "technical_title TEXT", "hours REAL", "duration_text TEXT"],
    "crashes": ["ts TEXT", "severity TEXT", "kind TEXT", "stage TEXT", "rc INTEGER", "detail TEXT"],
}


def write_db(board: Dict[str, Any], out: str) -> None:
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    con = sqlite3.connect(tmp)
    for t, cols in SCHEMA.items():
        con.execute(f"CREATE TABLE {t} ({', '.join(cols)})")
        names = [c.split()[0] for c in cols]
        con.executemany(f"INSERT INTO {t} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                        [tuple(r.get(n) for n in names) for r in board[t]])
    m = board["meta"]
    con.execute(f"CREATE TABLE meta ({', '.join(k + (' REAL' if isinstance(v, (int, float)) else ' TEXT') for k, v in m.items())})")
    con.execute(f"INSERT INTO meta VALUES ({', '.join('?' * len(m))})", tuple(m.values()))
    con.commit()
    con.close()
    os.chmod(tmp, 0o644)
    os.replace(tmp, out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace/experiments/campaign_20261022")
    ap.add_argument("--driver", default=None, help="driver directory (default: the one the systemd unit runs)")
    ap.add_argument("--venv", default="/workspace/devai/venv_mc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", action="store_true", help="also print the meta row")
    a = ap.parse_args(argv)
    board = build(a.root, a.driver, a.venv)
    write_db(board, a.out)
    if a.json:
        print(json.dumps(board["meta"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
