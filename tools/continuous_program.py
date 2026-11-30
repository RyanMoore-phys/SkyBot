"""Stages for GOV-027, the continuous run (owner, 2026-11-09: "please pursue option 1, one long continuous run with lots of
checkpoints set up (never rewards to literally check things as they are happening"; the owner chose: the pre-registered
promotion rule, a daily held-out probe, and node2 for CPU tests). Registered by tools/campaign.py; pure, import starts nothing.

Snapshot SNAPSHOT (= mem_20261108f_code plus this revision's files only). Two groups, placed by tools/campaign.py:

  EARLY, right after `mem_20261108b_live_report` (so a defect shows before the second 22 h A/B, not after it):
    cont_20261109_tests            the continuous-run, stage-lint and live-report suites, CPU, in a copy
    cont_20261109_dryrun           the real loop at small scale: 2 days of 20 minutes, a 10-minute held-out probe after each,
                                   snapshots and the report (GPU, real-time Doom). Never evidence
    cont_20261109_dryrun_check     both days and both probes read the world model, nothing crashed, the final brain was kept

  LATE, right after `mem_20261108c_seam_report`:
    cont_20261109_promote          tools/promote_rule.py: the run's switches from the two live A/B reports (a missing report
                                   turns its switches off)
    cont_20261109_run              7 days, a 30-minute held-out probe after each, weight snapshots pushed to the CPU node
                                   (target read from the untracked observer/node2_push.txt), progression report every day
    cont_20261109_report           the final progression report and checkpoints (tools/continuous_report.py)

The run's length is the experiment's design, not a time limit (owner, 2026-11-04): a later stage can extend it from
snapshots/final with `cont_dNN` phases of the same brain.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Dict, List, Tuple

PREFIX = "cont_20261109"
SNAPSHOT = PREFIX + "_code"
EARLY_AFTER = "mem_20261108b_live_report"
LATE_AFTER = "mem_20261108c_seam_report"
DAYS = 7
DAY_MINUTES = 1440
PROBE_MINUTES = 30
DRY_DAYS, DRY_DAY_MINUTES, DRY_PROBE_MINUTES = 2, 20, 10
DRY_OVERLAY = "experiments/cont_20261109/dry_overlay.yaml"
SUITES = ["tests/campaign/_continuous_run_smoke.py", "tests/campaign/_stage_lint_smoke.py",
          "tests/campaign/_mem1_live_report_smoke.py", "tests/campaign/_power_plan_smoke.py", "tests/_campaign_smoke.py"]


def stages(c) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT)
    sdir = lambda s: str(Path(c.stages) / f"{PREFIX}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    early: List[Dict[str, Any]] = []
    late: List[Dict[str, Any]] = []

    def add(into, suffix, title, cmd, req=(), hours=0.05, gpu=False):
        sid = f"{PREFIX}_{suffix}"
        env = {"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv} if gpu else {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
        into.append(dict(id=sid, title=f"GOV-027 {title}", kind="cmd", cwd=code, cmd=cmd, env=env, requires=list(req),
                         on_fail="continue", est_hours=hours, blocked=None))
        return sid

    t = (f"T={shlex.quote(sdir('tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    sh = "; ".join(f"echo === {x}; {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES)
    tests = add(early, "tests", "continuous run: its suites and the stage-lint and live-report suites, CPU, in a copy",
                ["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], (), .05)
    run_tool = os.path.join(code, "tools", "continuous_run.py")
    rep_tool = os.path.join(code, "tools", "continuous_report.py")
    dry = add(early, "dryrun", f"continuous run, dry: {DRY_DAYS} days of {DRY_DAY_MINUTES} min, a {DRY_PROBE_MINUTES}-min held-out probe "
              "after each, snapshots and the report, real-time Doom. Never evidence",
              [c.py, run_tool, "--stage", sdir("dryrun"), "--code", code, "--venv", c.venv, "--overlay", os.path.join(code, DRY_OVERLAY),
               "--days", str(DRY_DAYS), "--day-minutes", str(DRY_DAY_MINUTES), "--probe-minutes", str(DRY_PROBE_MINUTES)],
              [tests], 1.4, gpu=True)
    add(early, "dryrun_check", "continuous run, dry: both days and probes read the world model, nothing crashed, the final brain was "
        "kept; a failure holds the run", [c.py, rep_tool, "--stage", sdir("dryrun"), "--out", os.path.join(sdir("dryrun"), "progression"),
                                          "--check", str(DRY_DAYS)], [dry], .01)
    promote = add(late, "promote", "the continuous run's switches from the two live A/B reports, by the pre-registered rule",
                  [c.py, os.path.join(code, "tools", "promote_rule.py"),
                   "--mem1", str(Path(c.stages) / "mem_20261108b_live_report" / "report.json"),
                   "--seam", str(Path(c.stages) / "mem_20261108c_seam_report" / "report.json"), "--out", sdir("promote")],
                  [f"{PREFIX}_dryrun_check"], .01)
    run = add(late, "run", f"the continuous run: {DAYS} days on the source maps, a {PROBE_MINUTES}-min held-out probe of a brain copy after "
              "each day, weight snapshots to the CPU node, the progression report and its evaluation-only checkpoints daily",
              [c.py, run_tool, "--stage", sdir("run"), "--code", code, "--venv", c.venv, "--overlay", os.path.join(sdir("promote"), "overlay.yaml"),
               "--days", str(DAYS), "--day-minutes", str(DAY_MINUTES), "--probe-minutes", str(PROBE_MINUTES),
               "--push-file", str(root / "observer" / "node2_push.txt")],
              [promote], DAYS * (DAY_MINUTES + PROBE_MINUTES + 10) / 60.0, gpu=True)
    add(late, "report", "the continuous run's final progression report and checkpoints",
        [c.py, rep_tool, "--stage", sdir("run"), "--out", os.path.join(sdir("report"), "progression")], [run], .01)
    return early, late
