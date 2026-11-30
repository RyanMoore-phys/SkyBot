"""Stages for brain portability on `main` and the lifelong memory (owner, 2026-11-04; ASS-029 Result 3, ASS-030, GOV-022).

Inserted by tools/campaign.py right after AFTER_STAGE (the stage running when this was queued), so these few CPU hours run
next. Every stage runs from the immutable snapshot SNAPSHOT_DIRECTORY; suites run in a throwaway copy (ASS-026 RX-20).

    port_20261104_tests      the new and touched suites, in a copy of the snapshot
    port_20261104_replicate  ASS-029 P1 to P6 on `main` (more seeds, the forgetting matrix, the corrected G-1 check)
    port_20261104_forget     ASS-030: the forgetting tour in eight arms (ring small/full, the memory's parts) x three seeds
    port_20261104_report     both waves read into one report
Revision 7b (2026-11-04, ASS-029 Result 3): the same three waves again as `*_v2`, from SNAPSHOT_V2, which fixes the
`self._lifelong` name collision (the trainer had been running the EPISODIC body, with an extra world-model block per episode).
The v1 waves measure that defective body; their mechanical checks (P1 to P3, P5) do not depend on the body. Set
V1_SUPERSEDED to hold the v1 waves that have not finished.
Revision 7c (2026-11-05, ASS-029 Result 4, ASS-030 Result 1): the v1 waves finished; their report's mean retention was
unusable (a game that barely improved set a seed's mean; the last game read 1.0) and hid that short-episode games trained
12 to 32 x more. SNAPSHOT_V3 = SNAPSHOT_V2 plus the fixed `tools/portability_report.py` and its suite, nothing else.
The `_v2` waves still run SNAPSHOT_V2's code; only their report reads with SNAPSHOT_V3's tool, behind `tests_v3`.
`rereport_v1` reads the finished v1 waves again with it. The `_v2` wave estimates are the v1 waves' measured hours (8.6 h,
3.9 h), an upper bound: the lifelong body drops the per-episode world-model blocks that made FrozenLake and CartPole legs
10 to 15 x slower. The board forecasts the end from each wave's own progress.txt once jobs finish (ASS-013 section 20.2).
Revision 7d (2026-11-05, ASS-029 Result 5): the `_v2` waves trained NOTHING (each 256-iteration leg queued one background
world-model block at the composed cadence of 250 and was measured before the trainer published) and lost one job each to
the OOM killer at four jobs at once. SNAPSHOT_V4 = SNAPSHOT_V3 plus the harness fix (`PORT_WM_EVERY`, `PORT_ASYNC_WM`,
`settle_wm`, a `trained` flag per leg), the waves' sizing (synchronous trainer every 32 iterations, about 7 blocks a leg),
the report's untrained-leg check, and their contracts. The `_v4` stages (named after their snapshot) run three jobs at a time. Its estimates are from the v1
waves' per-block cost on `main` (about 20 s a block): an estimate, which the board's forecast replaces once jobs finish.
Nothing here trains the live brain, touches `brain_universal/`, or changes a default.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "port_20261104"
SNAPSHOT_DIRECTORY = PREFIX + "_code"
SNAPSHOT_V2 = PREFIX + "_code_v2"          # + the lifelong-body fix and its suite
V1_SUPERSEDED = False
SNAPSHOT_V3 = PREFIX + "_code_v3"          # + the robust report and its suite (revision 7c)
REPORT_SUITE = "tests/environments/_portability_report_smoke.py"
SNAPSHOT_V4 = PREFIX + "_code_v4"          # + the training fix for the waves (revision 7d)
PAR_V4 = 3            # four lifelong-body jobs reached 14.1 GB + 3.8 GB swap on the 16 GB host and the OOM killer (Result 5)
AFTER_STAGE = "pol_20261102_bench_paid"
# the snapshot is revision 6's flat test layout plus this work's grouped suites: the touched older suites run from their flat copies
SUITES = ["tests/world_model/_lifelong_memory_smoke.py", "tests/world_model/_lifelong_memory_loop_smoke.py",
          "tests/environments/_brain_portability_smoke.py", "tests/_replay_sampling_smoke.py",
          "tests/_replay_save_memory_smoke.py", "tests/_growth_smoke.py", "tests/_config_keys_smoke.py"]
SUITES_V2 = SUITES + ["tests/loop/_lifelong_body_smoke.py", "tests/curiosity/_novelty_drive_smoke.py"]
SUITES_V4 = SUITES_V2 + [REPORT_SUITE]
PAR = 4               # jobs at a time in a wave: ~1.6 GB each on a 16 GB host with nothing else training


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    stage_root = Path(c.stages)
    sdir = lambda s: str(stage_root / f"{PREFIX}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, code, req=(), hours=0.05, blocked=None):
        sid = f"{PREFIX}_{suffix}"
        out.append(dict(id=sid, title=f"ASS-029/030 {title}", kind="cmd", cwd=code, cmd=cmd, env={"PYTHONPATH": code}, requires=list(req),
                        on_fail="continue", est_hours=hours, blocked=blocked))
        return sid

    def program(tag, code, suites, title_tag, blocked=None, hours=(2.5, 1.5), report_code=None, report_req=(), par=PAR):
        sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in suites)
        tree = (f"T={shlex.quote(sdir('tests' + tag))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
                f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
        tests = add("tests" + tag, f"{title_tag}lifelong-memory, portability, replay and growth suites in the snapshot's own tree",
                    ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], code, (), .15)
        wave = os.path.join(code, "tools/portability_wave.py")
        rep = add("replicate" + tag, f"{title_tag}P1 to P6 on main: 36 + 12 shifts, 20 tours with the forgetting matrix and the corrected G-1 check, 18 transfers",
                  [c.py, wave, "replicate", "--out", os.path.join(sdir("replicate" + tag), "wave"), "--par", str(par)], code, [tests], hours[0], blocked)
        fg = add("forget" + tag, f"{title_tag}forgetting tour, 8 arms x 3 seeds: the ring that overflows as on main against the lifelong memory's parts",
                 [c.py, wave, "forget", "--out", os.path.join(sdir("forget" + tag), "wave"), "--par", str(par)], code, [tests], hours[1], blocked)
        rc = report_code or code
        add("report" + tag, f"{title_tag}both waves, read from their result files", [c.py, os.path.join(rc, "tools/portability_report.py"), "--replicate",
            os.path.join(sdir("replicate" + tag), "wave"), "--forget", os.path.join(sdir("forget" + tag), "wave"), "--out",
            os.path.join(sdir("report" + tag), "report")], rc, [rep, fg, *report_req], .02, blocked)

    program("", str(root / SNAPSHOT_DIRECTORY), SUITES, "",
            "superseded by the *_v2 stages: this snapshot runs the episodic body (ASS-029 Result 3)" if V1_SUPERSEDED else None)
    v3 = str(root / SNAPSHOT_V3)
    tree3 = (f"T={shlex.quote(sdir('tests_v3'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(v3)} \"$T\"; "
             f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    t3 = add("tests_v3", "revision 7c: the robust portability report's suite, in a copy of its snapshot",
             ["bash", "-c", f"{tree3}; {py} {REPORT_SUITE}; rc=$?; cd /; rm -rf \"$T\"; exit $rc"], v3, (), .01)
    add("rereport_v1", "revision 7c: the finished v1 waves read again with the robust report (forgetting where a game improved, "
        "end / learned, the training budget per game)", [c.py, os.path.join(v3, "tools/portability_report.py"), "--replicate",
        os.path.join(sdir("replicate"), "wave"), "--forget", os.path.join(sdir("forget"), "wave"), "--out",
        os.path.join(sdir("rereport_v1"), "report")], v3, [t3, f"{PREFIX}_replicate", f"{PREFIX}_forget"], .01)
    program("_v2", str(root / SNAPSHOT_V2), SUITES_V2, "revision 7b, the lifelong body: ", hours=(8.6, 3.9), report_code=v3, report_req=(t3,))
    program("_v4", str(root / SNAPSHOT_V4), SUITES_V4, "revision 7d, the lifelong body, trained: ", hours=(6.0, 2.5), par=PAR_V4)
    return out
