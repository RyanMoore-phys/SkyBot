"""Owner stop and start of the campaign, and the failures of 2026-10-31 (ASS-013 section 14, ASS-026 RX-20..RX-24).

The stop must free the GPU without costing a seed its retry or a feature its comparison; a stop must survive a reboot; a log must
survive a power cut; a false alarm must not be able to hide. Each case names what happened on `main`. Fake processes only: no trainer,
engine or host job. Run: PYTHONPATH=. venv/bin/python tests/campaign/_campaign_stop_start_smoke.py
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools import campaign as C


def make(td, stages):
    root = Path(td) / "root"
    code = Path(td) / "code"
    code.mkdir()
    args = SimpleNamespace(root=str(root), code=str(code), venv="", ab00_root="", poll=.02, idle=.05, min_free_gb=0.0, sweep_every=600.0)
    with patch.object(C.Campaign, "write_overlays", lambda self: None):
        app = C.Campaign(C.Cfg(args), stages=stages)
    app._supervisors = lambda: []
    app._trainers = lambda: []
    app.trainer_alive = lambda: False       # this suite also runs on `main`, where a real trainer may be alive
    return app, root


def stage(sid, kind="cmd", requires=(), hours=1.0, **kw):
    return dict(id=sid, title=sid, kind=kind, requires=list(requires), est_hours=hours, on_fail="continue", cmd=["true"], blocked=None, **kw)


def session(seconds=60):
    p = subprocess.Popen(["bash", "-c", f"sleep {seconds} & wait"], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # On Linux a dead, unreaped child still answers kill(-group, 0). On `main` the stopped driver's stage is reaped by init; here, by this.
    threading.Thread(target=p.wait, daemon=True).start()
    return p


def eval_state(path, in_progress=True, attempts=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": {
        "a_s1": {"status": "pending", "attempts": attempts, "phase_done": ["source"], "crashes": [],
                 "in_progress": {"phase": "target", "t": 100.0} if in_progress else None},
        "a_s2": {"status": "done", "attempts": 1, "phase_done": ["source", "target"], "crashes": [], "in_progress": None}}}))


class Stop(unittest.TestCase):
    def test_refuses_while_the_driver_holds_the_lock(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [stage("s")])
            with patch.object(C.fcntl, "flock", side_effect=OSError):
                self.assertEqual(app.halt(wait_s=0, poll=.01), 2)
            self.assertFalse((root / "CAMPAIGN_HALT.json").exists(), "a refused stop must change nothing")

    def test_eval_stage_stops_now_keeps_its_retry_and_is_not_a_crash(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [])
            run_root = root / "stages" / "t2"
            s = stage("t2", kind="eval", root=str(run_root))
            app, root = make(tempfile.mkdtemp(dir=td), [s])
            eval_state(run_root / "eval_state.json")
            p = session()
            app.set("t2", status="running", pid=p.pid, attempts=1)
            self.assertEqual(app.halt(wait_s=10, poll=.05), 0)
            p.wait(timeout=5)
            self.assertTrue((root / "CAMPAIGN_STOP").exists())
            state = json.load(open(run_root / "eval_state.json"))["runs"]
            self.assertIsNone(state["a_s1"]["in_progress"])
            self.assertEqual(state["a_s1"]["phase_done"], [], "the seed repeats from its beginning")
            self.assertEqual(state["a_s1"]["attempts"], 1, "an owner stop must not spend the seed's one retry")
            self.assertEqual(state["a_s1"]["crashes"], [], "an owner stop is not a crash")
            self.assertEqual(state["a_s1"]["interruptions"][0]["kind"], "owner_stop")
            self.assertEqual(state["a_s2"]["status"], "done", "finished runs are untouched")
            self.assertEqual(app.st("t2")["status"], "pending")
            self.assertEqual(app.st("t2")["attempts"], 0, "the stage's own retry is not spent either")

    def test_falsifier_the_runner_alone_would_have_counted_a_crash(self):
        from developmental_ai.evaluator import runner
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "eval_state.json"
            eval_state(path)
            state = runner.EvalState.__new__(runner.EvalState)
            state.path = str(path)
            state.data = json.load(open(path))
            state.save = lambda: None
            self.assertEqual(state.recover(), ["a_s1"])
            self.assertEqual(len(state.data["runs"]["a_s1"]["crashes"]), 1)

    def test_a_stopped_wave_restarts_unfinished_workers_and_keeps_finished_ones(self):
        with tempfile.TemporaryDirectory() as td:
            s = stage("wave")
            app, root = make(td, [s])
            base = root / "stages" / "wave" / "jobs"
            done, open_job = base / "s1" / "baseline", base / "s1" / "feature"
            for d in (done, open_job):
                d.mkdir(parents=True)
                (d / "process.json").write_text(json.dumps({"pid": 999999, "out": str(d), "request": {}}))
            (done / "complete.json").write_text("{}")
            budget = root / "stages" / "wave" / "budget.json"
            budget.write_text(json.dumps({"started": 1000.0, "seconds": 5.0}))
            nested = root / "stages" / "wave" / "seed_1" / "eval_state.json"
            eval_state(nested)
            p = session()
            app.set("wave", status="running", pid=p.pid, attempts=1)
            self.assertEqual(app.halt(wait_s=10, poll=.05), 0)
            p.wait(timeout=5)
            self.assertTrue((done / "process.json").exists(), "a finished worker keeps its receipt")
            self.assertFalse((open_job / "process.json").exists(), "else launch() reads it as an interrupted, failed comparison")
            self.assertTrue(list(open_job.glob("process.interrupted.*.json")), "the interruption stays on record")
            self.assertIn("owner_stop", (open_job / "interruptions.jsonl").read_text())
            self.assertIsNone(json.load(open(nested))["runs"]["a_s1"]["in_progress"])
            self.assertEqual(json.load(open(budget))["started"], 1000.0, "the budget moves on start, not on stop")

    def test_supervisors_get_their_stop_file_and_only_ours(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [stage("s")])
            mine, other = root / "stages" / "s" / "runs" / "x" / "devai", Path(td) / "elsewhere"
            mine.mkdir(parents=True)
            other.mkdir()
            app._supervisors = lambda: [(1, str(mine)), (2, str(other))]
            calls = {"n": 0}
            def supervisors():
                calls["n"] += 1
                return [(1, str(mine)), (2, str(other))] if calls["n"] <= 2 else [(2, str(other))]
            app._supervisors = supervisors
            self.assertEqual(app.halt(wait_s=5, poll=.01), 0)
            self.assertTrue((mine / "runlogs" / "STOP").exists())
            self.assertFalse((other / "runlogs" / "STOP").exists(), "a process outside the campaign is never touched")

    def test_a_trainer_that_will_not_stop_is_escalated_and_reported(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [stage("s")])
            d = root / "stages" / "s" / "runs" / "x" / "devai"
            d.mkdir(parents=True)
            stubborn = subprocess.Popen(["bash", "-c", "trap '' TERM; sleep 30"])
            app._trainers = lambda: [(stubborn.pid, str(d))]
            with patch.object(C.time, "sleep", lambda s: None):
                real = time.time
                ticks = iter(range(10 ** 6))
                with patch.object(C.time, "time", lambda: real() + next(ticks) * 10):
                    self.assertEqual(app.halt(wait_s=20, poll=.01), 1, "a stop that did not finish must say so")
            self.assertIn("did not stop", (root / "campaign.log").read_text())
            stubborn.kill()
            stubborn.wait()


class Start(unittest.TestCase):
    def test_a_stop_survives_a_reboot_until_start_is_called(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [stage("s")])
            (root / "CAMPAIGN_STOP").touch()
            (root / "CAMPAIGN_HALT.json").write_text(json.dumps({"at": time.time(), "stages": ["s"]}))
            self.assertEqual(app.run(), 0)
            self.assertEqual(app.st("s")["status"], "pending", "the service restarting at boot starts nothing")
            self.assertTrue((root / "CAMPAIGN_HALT.json").exists(), "the record of the stop is kept until the real start")

    def test_start_moves_the_budget_by_the_pause_and_runs_the_stage_again(self):
        with tempfile.TemporaryDirectory() as td:
            s = stage("wave")
            s["cmd"] = ["bash", "-c", "exit 0"]
            app, root = make(td, [s])
            app.set("wave", status="running", pid=None, attempts=1)
            budget = root / "stages" / "wave" / "budget.json"
            budget.parent.mkdir(parents=True)
            budget.write_text(json.dumps({"started": 1000.0, "seconds": 5.0}))
            at = time.time() - 3600
            (root / "CAMPAIGN_HALT.json").write_text(json.dumps({"at": at, "stages": ["wave"]}))
            with patch.object(app, "sweep", lambda: 0):
                self.assertEqual(app.run(), 0)
            self.assertAlmostEqual(json.load(open(budget))["started"], 1000.0 + 3600, delta=30)
            self.assertFalse((root / "CAMPAIGN_HALT.json").exists())
            self.assertEqual(app.st("wave")["status"], "done")
            self.assertEqual(app.st("wave")["attempts"], 1)
            self.assertIn("START after an owner stop", (root / "campaign.log").read_text())

    def test_a_host_restart_during_a_wave_restarts_workers_instead_of_failing_them(self):
        with tempfile.TemporaryDirectory() as td:
            s = stage("wave")
            s["cmd"] = ["bash", "-c", "exit 0"]
            app, root = make(td, [s])
            job = root / "stages" / "wave" / "jobs" / "s1" / "feature"
            job.mkdir(parents=True)
            (job / "process.json").write_text(json.dumps({"pid": 999999, "out": str(job), "request": {}}))
            app.set("wave", status="running", pid=999999, attempts=1, started="2026-10-28T02:00:00Z")
            with patch.object(app, "sweep", lambda: 0), patch.object(C.Campaign, "host_boot_time", staticmethod(lambda: time.time())):
                self.assertEqual(app.run(), 0)
            self.assertFalse((job / "process.json").exists())
            self.assertIn("host_restart", (job / "interruptions.jsonl").read_text())

    def test_a_driver_death_without_a_restart_is_still_not_retried_silently(self):
        with tempfile.TemporaryDirectory() as td:
            s = stage("wave")
            s["cmd"] = ["bash", "-c", "exit 0"]
            app, root = make(td, [s])
            job = root / "stages" / "wave" / "jobs" / "s1" / "feature"
            job.mkdir(parents=True)
            (job / "process.json").write_text(json.dumps({"pid": 999999, "out": str(job), "request": {}}))
            app.set("wave", status="running", pid=999999, attempts=1, started="2026-10-31T02:00:00Z")
            with patch.object(app, "sweep", lambda: 0), patch.object(C.Campaign, "host_boot_time", staticmethod(lambda: 1000.0)):
                app.run()
            self.assertTrue((job / "process.json").exists(), "the program's no-silent-retry rule stands for a real crash")


class Durability(unittest.TestCase):
    def test_logs_are_on_disk_before_the_originals_go(self):
        """2026-10-28 03:00:10: originals removed, power lost at 03:00:12, both logs of t1_wp12_peers changed_s5 are zero bytes."""
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "run.log"
            log.write_bytes(b"x" * 8192)
            order = []
            real_fsync, real_unlink = os.fsync, Path.unlink
            with patch.object(C.os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1]), \
                    patch.object(Path, "unlink", lambda self, *a, **k: (order.append("unlink"), real_unlink(self, *a, **k))[1]):
                C.Campaign.compress_logs(td)
            self.assertFalse(log.exists())
            self.assertIn("unlink", order)
            self.assertGreaterEqual(order.index("unlink"), 2, f"file and directory must be synced first: {order}")

    def test_eval_run_writes_the_phase_record_atomically_and_syncs(self):
        text = (REPO / "tools" / "eval_run.sh").read_text()
        self.assertIn('phase_$PHASE.json.tmp', text)
        self.assertIn('mv -f "$ROOT/phase_$PHASE.json.tmp" "$ROOT/phase_$PHASE.json"', text)
        self.assertRegex(text, r'phase_\$PHASE\.json"\n#[^\n]*\nsync\n')


class Supervisors(unittest.TestCase):
    def test_prune_stops_the_supervisor_before_deleting_its_directory(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [])
            runs = root / "stages" / "t" / "runs"
            (runs / "a_s1" / "devai").mkdir(parents=True)
            p = subprocess.Popen(["sleep", "30"])
            app._supervisors = lambda: [(p.pid, str(runs / "a_s1" / "devai"))]
            app.prune_runs(str(runs), {"a_s1"})
            self.assertEqual(p.wait(timeout=5), -signal.SIGTERM)
            self.assertFalse((runs / "a_s1" / "devai").exists())

    def test_a_supervisor_left_in_a_deleted_directory_is_reaped_and_a_live_one_is_not(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [])
            stale, live = subprocess.Popen(["sleep", "30"]), subprocess.Popen(["sleep", "30"])
            app._supervisors = lambda: [(stale.pid, str(root / "x" / "devai") + " (deleted)"), (live.pid, str(root / "y" / "devai"))]
            self.assertEqual(app.reap_stale_supervisors(), 1)
            self.assertEqual(stale.wait(timeout=5), -signal.SIGTERM)
            self.assertIsNone(live.poll())
            live.kill()
            live.wait()


class Status(unittest.TestCase):
    def test_a_false_alarm_cannot_hide(self):
        """2026-10-31 06:07: one row among 170, under an estimate that still counted the lost hours as remaining."""
        with tempfile.TemporaryDirectory() as td:
            stages = [stage("check", hours=.05), stage("wave", requires=["check"], hours=100.), stage("later", requires=["wave"], hours=300.),
                      stage("other", hours=2.)]
            app, root = make(td, stages)
            log = root / "stages" / "check" / "stage.log"
            log.parent.mkdir(parents=True)
            log.write_text("noise\nSTOP: snapshot drift: _vizdoom.ini\n")
            app.set("check", status="failed", rc=4)
            text = (root / "CAMPAIGN_STATUS.md").read_text()
            self.assertIn("Runnable or queued: 2.0 host-hours. Blocked: 400.0 host-hours", text)
            self.assertIn("FAILED STAGES HOLDING WORK BACK", text)
            self.assertIn("INFRASTRUCTURE FAULT, not a result", text)
            self.assertIn("snapshot drift", text)
            self.assertLess(text.index("FAILED STAGES"), text.index("| stage | state |"), "above the table, not inside it")

    def test_a_gate_decision_reads_differently_and_a_leaf_failure_blocks_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [stage("gate"), stage("behaviour", requires=["gate"], hours=40.), stage("leaf")])
            app.set("gate", status="failed", rc=3)
            app.set("leaf", status="failed", rc=1)
            text = (root / "CAMPAIGN_STATUS.md").read_text()
            self.assertIn("gate decision or stop (rc=3)", text)
            self.assertNotIn("| leaf |", text.split("| stage | state |")[0])

    def test_stopped_and_finished_are_stated(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [stage("only")])
            (root / "CAMPAIGN_STOP").touch()
            app.write_status()
            self.assertIn("STOPPED by the owner", (root / "CAMPAIGN_STATUS.md").read_text())
            app.set("only", status="done")
            self.assertIn("NOTHING LEFT TO RUN", (root / "CAMPAIGN_STATUS.md").read_text())

    def test_failure_is_logged_with_its_cost(self):
        with tempfile.TemporaryDirectory() as td:
            app, root = make(td, [stage("check"), stage("wave", requires=["check"], hours=9.)])
            (root / "stages" / "check").mkdir(parents=True)
            (root / "stages" / "check" / "stage.log").write_text("the cause\n")
            app.finish(app.by_id["check"], 4)
            self.assertIn("BLOCKS check failed and blocks 1 stages (9.0 h): the cause", (root / "campaign.log").read_text())


class Supersession(unittest.TestCase):
    def load(self, td, records):
        path = Path(td) / "campaign_state.json"
        path.write_text(json.dumps({"created": "fixture", "stages": records}))
        c = C.Campaign.__new__(C.Campaign)
        c.c = SimpleNamespace(state_path=str(path))
        c.stages = [{"id": "rssmfast_20261031_contracts"}]
        return c._load()

    def test_a_program_stopped_before_any_comparison_can_be_replaced_and_keeps_its_records(self):
        with tempfile.TemporaryDirectory() as td:
            records = {"rssmfast_20261030_data_check": {"status": "failed", "attempts": 1}, "rssmfast_20261030_w1_screen": {"status": "pending", "attempts": 0}}
            state = self.load(td, records)
            self.assertEqual(state["stages"]["rssmfast_20261030_data_check"]["status"], "failed")
            self.assertEqual(state["superseded_programs"]["rssmfast_20261030"]["replacement"], "rssmfast_20261031")

    def test_a_started_comparison_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                self.load(td, {"rssmfast_20261030_w1_screen": {"status": "done", "attempts": 1}})


class Control(unittest.TestCase):
    """The commands the owner types, against a fake systemctl and python."""
    def run_ctl(self, td, *args):
        td = Path(td)
        calls = td / "calls"
        fake = td / "fake.sh"
        fake.write_text(f'#!/bin/bash\necho "$*" >> {calls}\n[ "$1" = is-active ] && echo "${{FAKE_ACTIVE:-inactive}}"\nexit 0\n')
        fake.chmod(0o755)
        venv = td / "venv" / "bin"
        venv.mkdir(parents=True, exist_ok=True)
        py = venv / "python"
        py.write_text(f'#!/bin/bash\necho "python $*" >> {calls}\ncat >/dev/null\nexit 0\n')
        py.chmod(0o755)
        root = td / "root"
        root.mkdir(exist_ok=True)
        (root / "campaign_state.json").write_text('{"stages":{}}')
        env = dict(os.environ, CAMPAIGN_ROOT=str(root), EVAL_VENV=str(td / "venv"), CAMPAIGN_SYSTEMCTL=str(fake), CAMPAIGN_DRIVER="/driver")
        r = subprocess.run(["bash", str(REPO / "scripts" / "campaign_ctl.sh"), *args], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
        return r, root, calls.read_text() if calls.exists() else ""

    def test_stop_marks_stops_the_driver_then_halts_in_that_order(self):
        with tempfile.TemporaryDirectory() as td:
            r, root, calls = self.run_ctl(td, "stop")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((root / "CAMPAIGN_STOP").exists())
            lines = calls.splitlines()
            self.assertEqual(lines[0], "stop skybot-campaign")
            self.assertIn("/driver/tools/campaign.py", lines[1])
            self.assertTrue(lines[1].endswith("halt"))

    def test_start_clears_the_stop_and_starts_the_service(self):
        with tempfile.TemporaryDirectory() as td:
            self.run_ctl(td, "stop")
            r, root, calls = self.run_ctl(td, "start")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse((root / "CAMPAIGN_STOP").exists())
            self.assertIn("start skybot-campaign", calls)

    def test_stop_after_never_touches_the_running_stage(self):
        with tempfile.TemporaryDirectory() as td:
            r, root, calls = self.run_ctl(td, "stop-after")
            self.assertTrue((root / "CAMPAIGN_STOP").exists())
            self.assertNotIn("stop skybot-campaign", calls)
            self.assertNotIn("halt", calls)

    def test_unknown_command_changes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            r, root, calls = self.run_ctl(td, "pause")
            self.assertEqual(r.returncode, 2)
            self.assertFalse((root / "CAMPAIGN_STOP").exists())
            self.assertEqual(calls, "")


if __name__ == "__main__":
    unittest.main(verbosity=2, warnings="ignore")
