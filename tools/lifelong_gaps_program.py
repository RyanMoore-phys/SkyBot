"""Stages for the lifelong-learning gaps (owner, 2026-11-07: "Approve D1, D2, and D4"; GOV-024 section 3, ASS-013 section 23).

Inserted by tools/campaign.py right after AFTER_STAGE (the last compute stage queued before it), so these run once the short
compute stages are done. Every stage runs from the immutable snapshot SNAPSHOT_DIRECTORY (= cmp_20261105_code_v2 plus this
work's files only); suites run in a throwaway copy (ASS-026 RX-20).

    gap_20261107_tests              the new and touched suites, CPU, in a copy of the snapshot
    gap_20261107_lpd_dryrun         `curiosity.lp_detrend` and its fresh control in the real trainer, 15 min each, MAP01. Never
                                    evidence
    gap_20261107_lpd_dryrun_check   the EFFECT: the gate scored histories in both arms, the detrend branch ran in the `on` arm and
                                    never in the control (tools/lp_detrend_check.py). A failure holds the A/B
    gap_20261107_lpd_dryrun_check2  revision 15: the same check with the repaired tool (the first failed falsely on pruned runs);
                                    the A/B waits on this one
    gap_20261107_lpd                the A/B: the unchanged agent against lp_detrend, 3 seeds x 40 min each, fresh roots
    gap_20261107_lpd_report         the gate's pass rate and income shares per arm and seed; P-LPD-1 scored as written
    gap_20261107_pk_wave            portability tours: {off, l2_init, shrink_perturb, memory} x {fwd, rev} x 3 seeds, CPU, 3 at a
                                    time (`memory` keeps every frame, no remedy: the replay-confound control)
    gap_20261107_pk_report          plasticity by position, each position's end error, forgetting (tools/portability_report.py)

Nothing here trains the live brain, touches `brain_universal/`, or changes a default. The predictions P-LPD-1, P-LPD-2 and
P-PK-1 to 3 were written in GOV-024 section 3 before any of these ran. A behaviour claim would use ASS-007 Amendment 9.
"""
from __future__ import annotations

import copy
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "gap_20261107"
SNAPSHOT_DIRECTORY = PREFIX + "_code"
OVERLAY_DIRECTORY = PREFIX + "_overlays"
AFTER_STAGE = "cmp_20261105_dryrun_check"
NEW_SUITES = ["tests/curiosity/_lp_gate_power_smoke.py", "tests/curiosity/_lp_detrend_check_smoke.py",
              "tests/world_model/_plasticity_keep_smoke.py", "tests/campaign/_power_plan_smoke.py",
              "tests/environments/_portability_report_smoke.py"]
# the snapshot keeps the flat layout for older suites (tools/compute_program.py)
TOUCHED_SUITES = ["tests/_lp_correlated_gate_smoke.py", "tests/_ml_stats_smoke.py", "tests/_telemetry_ingest_smoke.py",
                  "tests/_config_keys_smoke.py", "tests/_no_engine_reward_smoke.py", "tests/_growth_smoke.py"]
_MAP = {"_games": {"doom": {"game": {"held_out_maps": ["MAP01"]}}}}
OVERLAYS: Dict[str, Dict[str, Any]] = {
    "gap_lpd_base": copy.deepcopy(_MAP),
    "gap_lpd_on": dict(copy.deepcopy(_MAP), curiosity={"lp_detrend": True}),
}
DRY_MINUTES = 15
AB_MINUTES = 40
AB_SEEDS = "1,2,3"
PK_PAR = 3


def overlay_files() -> Dict[str, Dict[str, Any]]:
    return {name + ".yaml": copy.deepcopy(value) for name, value in OVERLAYS.items()}


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT_DIRECTORY)
    overlays = root / OVERLAY_DIRECTORY
    stage_root = Path(c.stages)
    sdir = lambda s: str(stage_root / f"{PREFIX}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05, kind="cmd", **extra):
        sid = f"{PREFIX}_{suffix}"
        out.append(dict(id=sid, title=f"GOV-024 {title}", kind=kind, cwd=code, cmd=cmd,
                        env=dict({"PYTHONPATH": code}, **extra.pop("env", {})), requires=list(req), on_fail="continue",
                        est_hours=hours, blocked=None, **extra))
        return sid

    def in_copy(suffix, suites):
        tree = (f"T={shlex.quote(sdir(suffix))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
                f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
        sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in suites)
        return ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"]

    def eval_cmd(suffix, seeds, minutes):
        cmd = [c.py, os.path.join(code, "tools/eval_runner.py"), "--root", sdir(suffix), "--source-games", "doom", "--target-game", "doom",
               "--seeds", seeds, "--total-minutes", str(minutes), "--source-frac", "0.5"]
        for name in OVERLAYS:
            cmd += ["--arm", f"{name}={overlays / (name + '.yaml')}", "--fresh-control", name]
        return cmd + ["--execute"]

    check_tool = os.path.join(code, "tools/lp_detrend_check.py")
    tests = add("tests", "IMP-21 detrend, plasticity remedies, power and portability-report suites and the touched gate, telemetry, "
                "config, reward and growth suites, CPU, in a copy of the snapshot", in_copy("tests", NEW_SUITES + TOUCHED_SUITES),
                (), .1, env={"CUDA_VISIBLE_DEVICES": ""})
    dry = add("lpd_dryrun", f"IMP-21: lp_detrend and its control in the real trainer, {DRY_MINUTES} minutes each. Never evidence",
              eval_cmd("lpd_dryrun", "1", DRY_MINUTES), [tests], len(OVERLAYS) * DRY_MINUTES / 60.0, kind="eval", root=sdir("lpd_dryrun"),
              env={"EVAL_CODE": code, "EVAL_VENV": c.venv})
    chk = add("lpd_dryrun_check", "IMP-21: the gate scored histories in both arms, the detrend branch ran in the on arm and never in the "
              "control; a failure holds the A/B",
              [c.py, check_tool, "--check-stage", sdir("lpd_dryrun"), "--arm", "gap_lpd_on:on", "--arm", "gap_lpd_base:off"], [dry], .01)
    # REVISION 15 (2026-11-07, GOV-025 section 10, ASS-013 section 25): lpd_dryrun_check FAILED FALSELY ('no run log'): the
    # campaign prunes devai/ when a stage ends, and the check read devai/runlogs/ only. The kept gzip copies show the switch
    # working (on arm: detrended 365 of 5,856 scored histories; control: 0 of 6,043). The repaired tool, from revision 15's
    # snapshot, re-checks the SAME dry run; the A/B now waits on that, and still runs from this snapshot, unchanged.
    from memory_program import SNAPSHOT_B
    chk2 = add("lpd_dryrun_check2", "IMP-21: the same dry-run check, with the repaired tool that reads the logs the prune keeps; "
               "a failure holds the A/B",
               [c.py, str(root / SNAPSHOT_B / "tools/lp_detrend_check.py"), "--check-stage", sdir("lpd_dryrun"), "--arm", "gap_lpd_on:on",
                "--arm", "gap_lpd_base:off"], [dry], .01)
    ab = add("lpd", f"IMP-21 A/B: the unchanged agent against lp_detrend, 3 seeds x {AB_MINUTES} min, fresh roots, MAP01",
             eval_cmd("lpd", AB_SEEDS, AB_MINUTES), [chk2], len(OVERLAYS) * 3 * AB_MINUTES / 60.0, kind="eval", root=sdir("lpd"),
             env={"EVAL_CODE": code, "EVAL_VENV": c.venv})
    add("lpd_report", "IMP-21: the gate's pass rate and income shares per arm and seed; P-LPD-1 scored as written",
        [c.py, check_tool, "--report", sdir("lpd"), "--on", "gap_lpd_on", "--off", "gap_lpd_base", "--out",
         os.path.join(sdir("lpd_report"), "report")], [ab], .01)
    wave = add("pk_wave", "plasticity remedies: off, l2_init, shrink_perturb and every-frame memory x forward and reverse four-game tours "
               "x 3 seeds, CPU",
               [c.py, os.path.join(code, "tools/portability_wave.py"), "plasticity", "--out", os.path.join(sdir("pk_wave"), "wave"),
                "--par", str(PK_PAR)], [tests], 3.3, env={"CUDA_VISIBLE_DEVICES": ""})
    add("pk_report", "plasticity by position, each position's end error and forgetting, read from the wave's result files",
        [c.py, os.path.join(code, "tools/portability_report.py"), "--plasticity", os.path.join(sdir("pk_wave"), "wave"), "--out",
         os.path.join(sdir("pk_report"), "report")], [wave], .01, env={"CUDA_VISIBLE_DEVICES": ""})
    return out
