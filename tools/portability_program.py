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
AFTER_STAGE = "pol_20261102_bench_paid"
# the snapshot is revision 6's flat test layout plus this work's grouped suites: the touched older suites run from their flat copies
SUITES = ["tests/world_model/_lifelong_memory_smoke.py", "tests/world_model/_lifelong_memory_loop_smoke.py",
          "tests/environments/_brain_portability_smoke.py", "tests/_replay_sampling_smoke.py",
          "tests/_replay_save_memory_smoke.py", "tests/_growth_smoke.py", "tests/_config_keys_smoke.py"]
SUITES_V2 = SUITES + ["tests/loop/_lifelong_body_smoke.py", "tests/curiosity/_novelty_drive_smoke.py"]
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

    def program(tag, code, suites, title_tag, blocked=None):
        sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in suites)
        tree = (f"T={shlex.quote(sdir('tests' + tag))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
                f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
        tests = add("tests" + tag, f"{title_tag}lifelong-memory, portability, replay and growth suites in the snapshot's own tree",
                    ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], code, (), .15)
        wave = os.path.join(code, "tools/portability_wave.py")
        rep = add("replicate" + tag, f"{title_tag}P1 to P6 on main: 36 + 12 shifts, 20 tours with the forgetting matrix and the corrected G-1 check, 18 transfers",
                  [c.py, wave, "replicate", "--out", os.path.join(sdir("replicate" + tag), "wave"), "--par", str(PAR)], code, [tests], 2.5, blocked)
        fg = add("forget" + tag, f"{title_tag}forgetting tour, 8 arms x 3 seeds: the ring that overflows as on main against the lifelong memory's parts",
                 [c.py, wave, "forget", "--out", os.path.join(sdir("forget" + tag), "wave"), "--par", str(PAR)], code, [tests], 1.5, blocked)
        add("report" + tag, f"{title_tag}both waves, read from their result files", [c.py, os.path.join(code, "tools/portability_report.py"), "--replicate",
            os.path.join(sdir("replicate" + tag), "wave"), "--forget", os.path.join(sdir("forget" + tag), "wave"), "--out",
            os.path.join(sdir("report" + tag), "report")], code, [rep, fg], .02, blocked)

    program("", str(root / SNAPSHOT_DIRECTORY), SUITES, "",
            "superseded by the *_v2 stages: this snapshot runs the episodic body (ASS-029 Result 3)" if V1_SUPERSEDED else None)
    program("_v2", str(root / SNAPSHOT_V2), SUITES_V2, "revision 7b, the lifelong body: ")
    return out
