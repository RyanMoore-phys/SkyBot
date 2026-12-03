"""Stages for compute throughput (owner, 2026-11-05; GOV-023 CP-1, CP-7, CP-8a; ASS-013 section 22).

Inserted by tools/campaign.py right after AFTER_STAGE (the stage running when this was queued), so these short stages run next.
Every stage runs from the immutable snapshot SNAPSHOT_DIRECTORY (= port_20261104_code_v4 plus this work's files only); suites run
in a throwaway copy (ASS-026 RX-20).

    cmp_20261105_tests         the three new suites and the touched older ones, CPU, in a copy of the snapshot
    cmp_20261105_gpu_checks    the overlap's exactness contracts on CUDA (the training step on its own CUDA stream)
    cmp_20261105_bench         CP-1 on the WP-21 pilot data: world-model speed, VRAM and drift for ckpt_off, tf32, compile_step,
                               compile_step_ro, fp32, batch16; acting and imagination ms; CP-7 on 20,000 real frames
    cmp_20261105_dryrun        each new switch in the real trainer for 14 minutes on MAP01, one seed, a fresh discarded root.
                               Never evidence
    cmp_20261105_dryrun_check  each dry arm did what its switch asks (the effect, not the line); a failure is recorded, nothing
                               waits on it

Nothing here trains the live brain, touches `brain_universal/`, or changes a default. Measurements only: no behaviour claim.
"""
from __future__ import annotations

import copy
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "cmp_20261105"
# Revision 11b (2026-11-05): `cmp_20261105_code` (revision 11) was staged but never activated: its pre-flight on `main` showed the
# replay bench and contract C feeding add() 0..255 frames (add() takes [0, 1] and stores x 255), which saturated every pixel.
# `_code_v2` = `_code` plus that fix, the drifting frames of the bench suite and deterministic CUDA kernels for the GPU check.
SNAPSHOT_DIRECTORY = PREFIX + "_code_v2"
OVERLAY_DIRECTORY = PREFIX + "_overlays"
AFTER_STAGE = "pol_20261102_understand_first"
PILOT_DATA = "stages/wm21_pilot/data.npz"
NEW_SUITES = ["tests/infra/_compute_bench_smoke.py", "tests/world_model/_compressed_replay_smoke.py",
              "tests/curiosity/_train_overlap_smoke.py"]
# the snapshot keeps revision 6's flat layout for older suites (tools/portability_program.py)
TOUCHED_SUITES = ["tests/_replay_budget_smoke.py", "tests/_replay_sampling_smoke.py", "tests/_replay_save_memory_smoke.py",
                  "tests/_config_keys_smoke.py", "tests/_memory_census_smoke.py", "tests/_no_engine_reward_smoke.py",
                  "tests/_collection_path_smoke.py", "tests/world_model/_lifelong_memory_smoke.py"]
_MAP = {"_games": {"doom": {"game": {"held_out_maps": ["MAP01"]}}}}
OVERLAYS: Dict[str, Dict[str, Any]] = {
    "cmp_dry_overlap": dict(copy.deepcopy(_MAP), curiosity={"train_overlap": True}),
    "cmp_dry_compress": dict(copy.deepcopy(_MAP), world_model={"buffer_growth": {"compress": {"enabled": True}}}),
}
DRY_CHECKS = ["cmp_dry_overlap:overlap", "cmp_dry_compress:compress"]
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
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05, kind="cmd", **extra):
        sid = f"{PREFIX}_{suffix}"
        out.append(dict(id=sid, title=f"GOV-023 {title}", kind=kind, cwd=code, cmd=cmd,
                        env=dict({"PYTHONPATH": code}, **extra.pop("env", {})), requires=list(req), on_fail="continue",
                        est_hours=hours, blocked=None, **extra))
        return sid

    def in_copy(suffix, suites, gpu=False, args=""):
        tree = (f"T={shlex.quote(sdir(suffix))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
                f"cd \"$T\"; export PYTHONPATH=\"$T\"" + ("" if gpu else " CUDA_VISIBLE_DEVICES=''"))
        sh = "; ".join(f"echo === {t}; {py} {t} {args} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in suites)
        return ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"]

    tests = add("tests", "CP-1, CP-7, CP-8a suites and the touched replay, config, census and reward suites, CPU, in a copy of the snapshot",
                in_copy("tests", NEW_SUITES + TOUCHED_SUITES), (), .1)
    gpu = add("gpu_checks", "CP-8a on CUDA: the overlapped curiosity step on its own stream gives the same errors and weights as inline",
              in_copy("gpu_checks", ["tests/curiosity/_train_overlap_smoke.py"], gpu=True, args="--device cuda"), [tests], .02)
    add("bench", "CP-1 world-model speed, VRAM and drift (ckpt_off, tf32, compile, fp32, batch16), acting and imagination ms; "
        "CP-7 on 20,000 real frames", [c.py, bench, "--data", str(root / PILOT_DATA), "--out", os.path.join(sdir("bench"), "bench"),
                                       "--device", "cuda", "--steps", "600", "--warmup", "50", "--replay-rows", "20000"], [tests], .7)
    cmd = [c.py, os.path.join(code, "tools/eval_runner.py"), "--root", sdir("dryrun"), "--source-games", "doom", "--target-game", "doom",
           "--seeds", "1", "--total-minutes", str(2 * DRY_MINUTES), "--source-frac", "0.5"]
    for name in OVERLAYS:
        cmd += ["--arm", f"{name}={overlays / (name + '.yaml')}", "--fresh-control", name]
    cmd += ["--execute"]
    dry = add("dryrun", f"CP-7 and CP-8a: each switch in the real trainer for {DRY_MINUTES} minutes. Never evidence", cmd, [tests, gpu],
              len(OVERLAYS) * DRY_MINUTES / 60.0, kind="eval", root=sdir("dryrun"), env={"EVAL_CODE": code, "EVAL_VENV": c.venv})
    add("dryrun_check", "each dry arm did what its switch asks: the overlap submitted and waited; the compressed column held frames while "
        "the world model trained", [c.py, bench, "--check-stage", sdir("dryrun")] + [x for a in DRY_CHECKS for x in ("--arm", a)], [dry], .01)
    # REVISION 15 (2026-11-07, ASS-013 section 25): dryrun_check FAILED FALSELY ('no run log') because the campaign prunes devai/
    # before a check stage runs. The repaired tool (revision 15's snapshot) reads the gzip copies eval_run.sh keeps. It re-checks
    # the overlap arm only: the compress arm's evidence (memory_census.jsonl) was not among the kept files and is gone, so CP-7
    # stays unverified until its next run (eval_run.sh now keeps the census). Nothing waits on this stage.
    from memory_program import SNAPSHOT_B
    add("dryrun_check2", "revision 15: the overlap arm re-checked with the repaired tool that reads the logs the prune keeps "
        "(the compress arm's census was not kept; CP-7 stays unverified)",
        [c.py, os.path.join(str(Path(c.root) / SNAPSHOT_B), "tools/compute_bench.py"), "--check-stage", sdir("dryrun"),
         "--arm", "cmp_dry_overlap:overlap"], [dry], .01)
    return out
