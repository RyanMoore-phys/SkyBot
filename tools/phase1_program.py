"""GOV-030 Phase 1 host run (owner, 2026-11-11: "If there is nothing to improve upon, move onto Phase 1"). Revision 26;
ASS-013 section 37; predictions in ASS-034 Amendment 1, written before this ran.

Spliced into tools/campaign.py right after `p0_20261111_pilot`. From snapshot p1_20261111_code:

    p1_20261111_tests    the minimal-worlds, graduation and curriculum suites, CPU, in a throwaway copy
    p1_20261111_ladder   the world-model curriculum up the ladder (L0 dot, walls, push, hazard; L1 door, chaser, gift), five
                         seeds one after another, CUDA; each rung trained in chunks of 150 steps up to 1500 until it passes
                         the graduation instrument on held-out episodes; earlier rungs re-scored after every pass
    p1_20261111_report   one table: steps to pass each rung per seed, held rungs, and which earlier rungs are kept

No task has a time limit (owner, 2026-11-04): est_hours are planning estimates.
"""
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "p1_20261111"
SNAPSHOT = PREFIX + "_code"
# Revision 26b (owner, 2026-11-11: "Yes please apply the proposed fixes and rerun the ladder to satisfy phase 1 appropriately"):
# the first run's stages stay as they ran; the rerun's stages come from the fixed snapshot (ASS-034 Amendment 2).
PREFIX_B = "p1_20261111b"
SNAPSHOT_B = "p1_20261111_code_v2"
AFTER_STAGE = "p0_20261111_pilot"
SEEDS = (0, 1, 2, 3, 4)
SUITES = ["tests/environments/_minimal_worlds_smoke.py", "tests/world_model/_graduation_smoke.py", "tests/campaign/_curriculum_smoke.py"]


def stages(c) -> List[Dict[str, Any]]:
    return _stages(c, PREFIX, SNAPSHOT, []) + _stages(c, PREFIX_B, SNAPSHOT_B, [PREFIX + "_report"])


def _stages(c, PREFIX, SNAPSHOT, first_req) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []

    def add(sid, title, cmd, req=(), hours=0.05, gpu=False):
        env = ({"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv} if gpu
               else {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""})
        out.append(dict(id=sid, title=f"GOV-030 {title}", kind="cmd", cwd=code, cmd=cmd, env=env, requires=list(req),
                        on_fail="continue", est_hours=hours, blocked=None))
        return sid

    t = (f"T={shlex.quote(sdir(PREFIX + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; mkdir -p \"$T/tmp\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES='' TMPDIR=\"$T/tmp\"")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES)
    tests = add(PREFIX + "_tests", "Phase 1: the minimal-worlds, graduation and curriculum suites, CPU, in a copy",
                ["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], first_req, .15)
    lad = sdir(PREFIX + "_ladder")
    tool = os.path.join(code, "tools", "curriculum.py")
    runs = "; ".join(f"{py} {shlex.quote(tool)} --device cuda --seed {s} --every 150 --budget 1500 --out {shlex.quote(os.path.join(lad, f'seed_{s}.json'))}"
                     f" || rc=1" for s in SEEDS)
    ladder = add(PREFIX + "_ladder", "Phase 1: the world-model curriculum up the ladder (L0 then L1), five seeds, CUDA; a rung passes on "
                 "the graduation instrument (held-out episodes), earlier rungs re-scored after each pass",
                 ["bash", "-c", f"mkdir -p {shlex.quote(lad)}; rc=0; {runs}; exit $rc"], [tests], 3.0, gpu=True)
    add(PREFIX + "_report", "Phase 1: steps to pass each rung per seed, held rungs, earlier rungs kept or lost (ASS-034 Amendment 1)",
        [c.py, tool, "report", "--glob", os.path.join(lad, "seed_*.json"), "--out", os.path.join(sdir(PREFIX + "_report"), "report.md")],
        [ladder], .02)
    return out
