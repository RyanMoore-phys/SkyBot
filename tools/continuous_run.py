#!/usr/bin/env python3
"""ONE long continuous training run with evaluation-only checkpoints (GOV-027; owner, 2026-11-09: "please pursue option 1, one
long continuous run with lots of checkpoints set up (never rewards to literally check things as they are happening").

The brain trains on the SOURCE maps for `--days` days in a row, in daily phases of the SAME root (tools/eval_run.sh: `source`
on day 1, `cont_dNN` after it). After each day, three things happen while the brain is stopped (about 3 minutes plus the probe):

  1. SNAPSHOT  the brain's weights (replay excluded) are kept in STAGE/snapshots/day_NN, and copied to the CPU node if
               `--push` is given (best effort: a failed copy never stops the run).
  2. PROBE     every `--probe-every` days, a COPY of the whole brain (weights and replay) plays the HELD-OUT maps for
               `--probe-minutes` in its own root (runs/probe_dNN, `target` phase), and is then deleted (results kept). The
               main brain never sees the probe's data, and nothing the probe measures is ever paid to anyone: it is how fast
               the brain, at that age, learns a place it has never seen (the end goal: learning in any new environment).
  3. REPORT    tools/continuous_report.py rewrites STAGE/progression.{md,json} from the kept logs.

Restart-safe: STAGE/continuous_state.json records what is done; a restart continues the interrupted day as a continuation
of the same brain (a crashed day is retried once, then the run stops and says so). A probe that fails is recorded and the
run goes on. The final brain (weights AND replay) is kept in STAGE/snapshots/final, outside runs/, so a later stage can
extend the run. Writes STAGE/wave/progress.txt in the wave format the campaign board forecasts from.

    python tools/continuous_run.py --stage STAGE --code CODE --venv VENV --overlay FILE|- --days 7 [--seed 1]
        [--day-minutes 1440] [--probe-minutes 30] [--probe-every 1] [--push user@host:dir] [--phase-cmd CMD]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

MAIN = "main"


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Run:
    def __init__(self, a):
        self.a = a
        self.stage = os.path.abspath(a.stage)
        self.runs = os.path.join(self.stage, "runs")
        self.snaps = os.path.join(self.stage, "snapshots")
        self.state_path = os.path.join(self.stage, "continuous_state.json")
        self.progress = os.path.join(self.stage, "wave", "progress.txt")
        for d in (self.runs, self.snaps, os.path.dirname(self.progress)):
            os.makedirs(d, exist_ok=True)
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {
            "started": now(), "days_done": [], "probes": {}, "attempts": {}, "events": []}
        self.phase_cmd = shlex.split(a.phase_cmd) if a.phase_cmd else ["bash", os.path.join(a.code, "tools", "eval_run.sh")]

    # ---- bookkeeping ------------------------------------------------------------------------------------------------
    def save(self):
        tmp = self.state_path + ".tmp"
        json.dump(self.state, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def event(self, msg):
        self.state["events"].append(f"{now()} {msg}")
        self.save()
        print(msg, flush=True)

    def wave_line(self, text):
        jobs = self.a.days + len(range(self.a.probe_every, self.a.days + 1, self.a.probe_every))
        new = not os.path.exists(self.progress)
        with open(self.progress, "a") as f:
            if new:
                f.write(f"{now()} START continuous: {jobs} jobs, 1 at a time\n")
            f.write(f"{now()} {text}\n")

    def env(self):
        e = dict(os.environ, EVAL_EXP=self.stage, EVAL_CODE=self.a.code, EVAL_VENV=self.a.venv)
        return e

    def phase(self, name, rid, minutes):
        t0 = time.time()
        rc = subprocess.call(self.phase_cmd + [name, rid, str(self.a.seed), self.a.overlay, "doom", str(minutes)], env=self.env())
        return rc, time.time() - t0

    # ---- the three after-day steps ---------------------------------------------------------------------------------------
    def snapshot(self, day, full=False):
        src = os.path.join(self.runs, MAIN, "devai", "brain_universal")
        dst = os.path.join(self.snaps, "final" if full else f"day_{day:02d}")
        if not os.path.isdir(src):
            self.event(f"snapshot day {day}: no brain at {src}")
            return None
        if os.path.exists(dst):
            shutil.rmtree(dst)
        ignore = None if full else shutil.ignore_patterns("*replay*")
        shutil.copytree(src, dst, ignore=ignore, symlinks=True)
        if self.a.push and not full:
            rc = subprocess.call(["rsync", "-a", "--timeout=120", dst + "/", f"{self.a.push.rstrip('/')}/day_{day:02d}/"])
            self.event(f"snapshot day {day}: pushed to the CPU node rc={rc}")
        return dst

    def probe(self, day):
        rid = f"probe_d{day:02d}"
        src = os.path.join(self.runs, MAIN, "devai")
        root = os.path.join(self.runs, rid)
        if os.path.exists(root):
            shutil.rmtree(root)
        os.makedirs(root)
        # the WHOLE brain (weights and replay), but none of the main run's logs: the probe's results must be its own
        shutil.copytree(src, os.path.join(root, "devai"), symlinks=True, ignore=shutil.ignore_patterns("runlogs"))
        os.makedirs(os.path.join(root, "devai", "runlogs"), exist_ok=True)
        rc, secs = self.phase("target", rid, self.a.probe_minutes)
        devai = os.path.join(root, "devai")
        if os.path.islink(os.path.join(devai, "venv_mc")):
            os.unlink(os.path.join(devai, "venv_mc"))
        shutil.rmtree(devai, ignore_errors=True)
        open(os.path.join(root, ".pruned"), "w").write(f"{now()} probe copy removed by continuous_run\n")
        self.state["probes"][str(day)] = {"rc": rc, "seconds": round(secs)}
        self.event(f"probe day {day}: rc={rc} {secs / 60:.1f} min")
        self.wave_line(f"{rid} rc={rc} result={'yes' if rc == 0 else 'NO'} {round(secs)}s")

    def report(self):
        tool = os.path.join(self.a.code, "tools", "continuous_report.py")
        if os.path.exists(tool):
            rc = subprocess.call([sys.executable, tool, "--stage", self.stage, "--out", os.path.join(self.stage, "progression")],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            if rc != 0:
                self.event(f"report rc={rc} (the run goes on)")

    # ---- GOV-029 OP-2 (ASS-033 A-06): retry rule v2 ---------------------------------------------------------------------
    def boot_id(self):
        """The kernel's boot id (a new one after every host restart); unreadable = the same boot (never excuses a crash)."""
        try:
            return open(self.a.boot_id_file).read().strip() or "unknown"
        except OSError:
            return "unknown"

    def alert(self, msg):
        """A stop is never silent: an ALERT file beside the state and an explicit progress line (the board reads both)."""
        open(os.path.join(self.stage, "ALERT"), "w").write(f"{now()} {msg}\n")
        self.wave_line(f"ALERT {msg}")

    def go_v2(self):
        """Rule v2: the attempt is written BEFORE the phase; an attempt ended by a host restart (the boot id changed, at
        start-up or across the phase) is logged and not counted; two code crashes in one day stop; every relaunch counts
        against a per-run budget; phase names stay unique (a launch counter, not the crash count)."""
        a, st = self.a, self.state
        for k in ("launches", "crashes", "restarts"):
            st.setdefault(k, {} if k != "restarts" else [])
        st.setdefault("retries_total", 0)
        cur = st.pop("current", None)
        if cur is not None:
            if cur.get("boot") != self.boot_id():
                st["restarts"].append(dict(cur, seen=now()))
                self.event(f"day {cur['day']}: phase {cur['name']} was interrupted by a host restart (boot id changed); not counted")
            else:
                st["crashes"][str(cur["day"])] = st["crashes"].get(str(cur["day"]), 0) + 1
                self.event(f"day {cur['day']}: phase {cur['name']} ended without a return on the same boot; counted as a crash")
            st["retries_total"] += 1
            self.save()
        for day in range(1, a.days + 1):
            if day in st["days_done"]:
                continue
            while True:
                if st["crashes"].get(str(day), 0) >= 2 or st["retries_total"] > a.retry_budget:
                    why = "two code crashes in one day" if st["crashes"].get(str(day), 0) >= 2 else f"retry budget {a.retry_budget} spent"
                    self.event(f"day {day}: stopping the run ({why}; rule v2)")
                    self.wave_line(f"day_{day:02d} rc=3 result=NO 0s")
                    self.alert(f"continuous run stopped on day {day}: {why}")
                    self.report()
                    return 3
                brain = os.path.isdir(os.path.join(self.runs, MAIN, "devai", "brain_universal"))
                n = st["launches"].get(str(day), 0)
                if day == 1 and not brain:
                    name = "source"                  # eval_run.sh knows only this name for a first phase (as in v1)
                else:
                    name = f"cont_d{day:02d}" + (f"_r{n}" if n else "")
                boot = self.boot_id()
                st["launches"][str(day)] = n + 1
                st["attempts"][str(day)] = n + 1
                st["current"] = {"day": day, "name": name, "boot": boot, "start": now()}
                self.save()
                self.event(f"day {day}: phase {name} for {a.day_minutes} min (launch {n + 1}, rule v2)")
                rc, secs = self.phase(name, MAIN, a.day_minutes)
                st.pop("current", None)
                if rc == 0:
                    self.save()
                    break
                st["retries_total"] += 1
                if self.boot_id() != boot:
                    st["restarts"].append({"day": day, "name": name, "boot": boot, "rc": rc, "seen": now()})
                    self.event(f"day {day}: phase {name} rc={rc} across a host restart; not counted, relaunching")
                else:
                    st["crashes"][str(day)] = st["crashes"].get(str(day), 0) + 1
                    self.event(f"day {day}: phase {name} rc={rc}; crash {st['crashes'][str(day)]} of 2 today")
                    if not os.path.isdir(os.path.join(self.runs, MAIN, "devai", "brain_universal")) and day > 1:
                        st["crashes"][str(day)] = 2           # no brain to continue from: nothing a retry can fix
                self.save()
            self.after_day(day, secs)
        return self.finish()

    def after_day(self, day, secs):
        a = self.a
        self.state["days_done"].append(day)
        self.save()
        self.wave_line(f"day_{day:02d} rc=0 result=yes {round(secs)}s")
        self.snapshot(day)
        if day % a.probe_every == 0 and str(day) not in self.state["probes"]:
            self.probe(day)
        self.report()

    def finish(self):
        a = self.a
        self.snapshot(a.days, full=True)
        self.event(f"run complete: {a.days} days; final brain kept in snapshots/final")
        self.wave_line(f"DONE results={len(self.state['days_done'])} missing={a.days - len(self.state['days_done'])}")
        self.report()
        return 0

    # ---- the loop -----------------------------------------------------------------------------------------------------
    def go(self):
        a = self.a
        if getattr(a, "retry_rule", "v1") == "v2":
            return self.go_v2()
        for day in range(1, a.days + 1):
            if day in self.state["days_done"]:
                continue
            brain = os.path.isdir(os.path.join(self.runs, MAIN, "devai", "brain_universal"))
            tries = self.state["attempts"].get(str(day), 0)
            while True:
                name = "source" if (day == 1 and not brain) else f"cont_d{day:02d}" + (f"_r{tries}" if tries else "")
                self.event(f"day {day}: phase {name} for {a.day_minutes} min (attempt {tries + 1})")
                rc, secs = self.phase(name, MAIN, a.day_minutes)
                tries += 1
                self.state["attempts"][str(day)] = tries
                self.save()
                if rc == 0:
                    break
                brain = os.path.isdir(os.path.join(self.runs, MAIN, "devai", "brain_universal"))
                if tries >= 2 or not brain:
                    self.event(f"day {day}: phase {name} rc={rc}; stopping the run (crash rule: one retry)")
                    self.wave_line(f"day_{day:02d} rc={rc} result=NO {round(secs)}s")
                    self.report()
                    return 3
                self.event(f"day {day}: phase {name} rc={rc}; retrying once as a continuation")
            self.state["days_done"].append(day)
            self.save()
            self.wave_line(f"day_{day:02d} rc=0 result=yes {round(secs)}s")
            self.snapshot(day)
            if day % a.probe_every == 0 and str(day) not in self.state["probes"]:
                self.probe(day)
            self.report()
        self.snapshot(a.days, full=True)
        self.event(f"run complete: {a.days} days; final brain kept in snapshots/final")
        self.wave_line(f"DONE results={len(self.state['days_done'])} missing={a.days - len(self.state['days_done'])}")
        self.report()
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--venv", default="/workspace/devai/venv_mc")
    ap.add_argument("--overlay", default="-")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--day-minutes", type=float, default=1440)
    ap.add_argument("--probe-minutes", type=float, default=30)
    ap.add_argument("--probe-every", type=int, default=1)
    ap.add_argument("--push", default=None, help="rsync target for weight snapshots (the CPU node), best effort")
    ap.add_argument("--push-file", default=None, help="an UNTRACKED file whose first line is the --push target (no address in the repo)")
    ap.add_argument("--phase-cmd", default=None, help="the phase command (default: bash CODE/tools/eval_run.sh); tests inject one")
    ap.add_argument("--retry-rule", choices=("v1", "v2"), default="v1",
                    help="v1 = one retry per day, a host restart counts (today); v2 = GOV-029 OP-2 (restarts not counted)")
    ap.add_argument("--retry-budget", type=int, default=12, help="rule v2: relaunches allowed over the whole run")
    ap.add_argument("--boot-id-file", default="/proc/sys/kernel/random/boot_id", help="rule v2: the boot id source; tests inject one")
    a = ap.parse_args(argv)
    if a.push is None and a.push_file and os.path.exists(a.push_file):
        a.push = next((ln.strip() for ln in open(a.push_file) if ln.strip() and not ln.startswith("#")), None)
    if a.overlay != "-" and not os.path.exists(a.overlay):
        print(f"overlay {a.overlay} does not exist")
        return 2
    return Run(a).go()


if __name__ == "__main__":
    sys.exit(main())
