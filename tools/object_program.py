"""Stages for object-centric dynamics alongside the latent (owner, 2026-11-07; GOV-026 OC-1; ASS-032; ASS-013 section 24).

Inserted by tools/campaign.py right after AFTER_STAGE (the last stage of GOV-024's queue at the time), so nothing queued before
moves. Every stage runs from the immutable snapshot SNAPSHOT_DIRECTORY (= gap_20261107_code plus this work's files only); suites
run in a throwaway copy (ASS-026 RX-20).

    obj_20261107_tests          the new suite and the touched world-model, slot and bench suites, CPU, in a copy of the snapshot
    obj_20261107_bench          the COST: base, slots, slots + dynamics (probe), slots + dynamics (joint), 600 steps on the WP-21
                                pilot data: seconds per step, VRAM, acting and imagination ms; probe drift against slots
    obj_20261107_pilot          FUNCTION on real frames: slots + dynamics (probe) for 3,000 steps against base: does the dynamics
                                beat "copy" (od_vs_copy < 1), do slots bind regions (slots_used, slot_peak), does the world model's
                                own quality move
    obj_20261107_dryrun         slots + dynamics in the real trainer for 14 minutes, one seed, a fresh discarded root. Never evidence
    obj_20261107_dryrun_check   the dry arm logged its dynamics read-outs while the world model trained, with no traceback

Nothing here trains the live brain, touches `brain_universal/`, or changes a default. Measurements and function checks only.
"""
from __future__ import annotations

import copy
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "obj_20261107"
SNAPSHOT_DIRECTORY = PREFIX + "_code"
OVERLAY_DIRECTORY = PREFIX + "_overlays"
AFTER_STAGE = "gap_20261107_pk_report"
PILOT_DATA = "stages/wm21_pilot/data.npz"
NEW_SUITES = ["tests/world_model/_object_dynamics_smoke.py"]
# the snapshot keeps the flat layout for older suites (tools/portability_program.py)
TOUCHED_SUITES = ["tests/_config_keys_smoke.py", "tests/_growth_smoke.py", "tests/_posterior_collapse_smoke.py", "tests/_resume_smoke.py",
                  "tests/_wm_objective_smoke.py", "tests/world_model/_wm_report_regressions_smoke.py",
                  "tests/unit/test_spatial_slots_unit.py", "tests/unit/test_foundation_perception_unit.py",
                  "tests/_foundation_perception_smoke.py", "tests/infra/_compute_bench_smoke.py",
                  "tests/world_model/_plasticity_keep_smoke.py"]
OVERLAYS: Dict[str, Dict[str, Any]] = {
    "obj_dry": {"_games": {"doom": {"game": {"held_out_maps": ["MAP01"]}}}, "slots": {"enabled": True},
                "world_model": {"object_dynamics": {"enabled": True}}},
}
DRY_CHECKS = ["obj_dry:object"]
DRY_MINUTES = 14


def overlay_files() -> Dict[str, Dict[str, Any]]:
    return {name + ".yaml": copy.deepcopy(value) for name, value in OVERLAYS.items()}


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT_DIRECTORY)
    overlays = root / OVERLAY_DIRECTORY
    stage_root = Path(c.stages)
    sdir = lambda s: str(stage_root / f"{PREFIX}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    bench = os.path.join(code, "tools/compute_bench.py")
    data = str(root / PILOT_DATA)
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05, kind="cmd", **extra):
        sid = f"{PREFIX}_{suffix}"
        out.append(dict(id=sid, title=f"GOV-026 {title}", kind=kind, cwd=code, cmd=cmd,
                        env=dict({"PYTHONPATH": code}, **extra.pop("env", {})), requires=list(req), on_fail="continue",
                        est_hours=hours, blocked=None, **extra))
        return sid

    tree = (f"T={shlex.quote(sdir('tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
            f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in NEW_SUITES + TOUCHED_SUITES)
    tests = add("tests", "OC-1 object dynamics suite and the touched world-model, slot and bench suites, CPU, in a copy of the snapshot",
                ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], (), .25)
    add("bench", "OC-1 cost: base, slots, slots + object dynamics (probe, joint), 600 steps: s/step, VRAM, acting and imagination ms",
        [c.py, bench, "--data", data, "--out", os.path.join(sdir("bench"), "bench"), "--device", "cuda", "--steps", "600",
         "--warmup", "50", "--variants", "slots,slots_od,slots_od_joint"], [tests], 1.0)
    add("pilot", "OC-1 function on real frames: slots + object dynamics (probe) for 3,000 steps against base: does it beat copy, "
        "do slots bind", [c.py, bench, "--data", data, "--out", os.path.join(sdir("pilot"), "bench"), "--device", "cuda", "--steps", "3000",
                          "--warmup", "50", "--variants", "slots_od"], [tests], 1.5)
    cmd = [c.py, os.path.join(code, "tools/eval_runner.py"), "--root", sdir("dryrun"), "--source-games", "doom", "--target-game", "doom",
           "--seeds", "1", "--total-minutes", str(2 * DRY_MINUTES), "--source-frac", "0.5"]
    for name in OVERLAYS:
        cmd += ["--arm", f"{name}={overlays / (name + '.yaml')}", "--fresh-control", name]
    cmd += ["--execute"]
    dry = add("dryrun", f"OC-1: slots + object dynamics in the real trainer for {DRY_MINUTES} minutes. Never evidence", cmd, [tests],
              len(OVERLAYS) * DRY_MINUTES / 60.0, kind="eval", root=sdir("dryrun"), env={"EVAL_CODE": code, "EVAL_VENV": c.venv})
    add("dryrun_check", "OC-1: the dry arm logged its dynamics read-outs while the world model trained, with no traceback",
        [c.py, bench, "--check-stage", sdir("dryrun")] + [x for a in DRY_CHECKS for x in ("--arm", a)], [dry], .01)
    return out
