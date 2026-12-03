"""GOV-030 Phase 0 host checks (owner, 2026-11-11: "Have SkyBot's own emotion signal become the reward. Please schedule the host
checks to go before the 3-day run"). Revision 25; ASS-013 section 36; GOV-030 section 9.

Spliced into tools/campaign.py right after the replay A/B's report (`seam_20261109_report`), so they run before the continuous
run's promotion and its 3-day run. Three stages, from snapshot p0_20261111_code:

    p0_20261111_tests        the Phase 0 suites (PR-5, OC-2, WP-24, IP-3, MEM-1b, held-out reserve), CPU, in a throwaway copy
    p0_20261111_probe_bank   a fixed Doom probe bank from the held-out episodes of the WP-30 recording (lrn_20261101_data),
                             never trained on by the pilot (tools/probe_bank.py record-npz)
    p0_20261111_pilot        the world-model pilot on that recording, CUDA, 3000 steps an arm: base, 24prec (WP-24 learned
                             precision), slots, slots_mover (OC-2); diagnostics, never gated (tools/wm_pilot.py)

No task has a time limit (owner, 2026-11-04): est_hours are planning estimates.
"""
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "p0_20261111"
SNAPSHOT = PREFIX + "_code_v2"               # v2: test E of _cross_episode_objects_smoke to float rounding (v1 never activated)
AFTER_STAGE = "seam_20261109_report"
# Revision 25c (owner, 2026-11-11: "Pause the 3-day run. We shall await the results of phase 0 once main is done"): the continuous
# run's chain is held until the owner reads Phase 0. To release it, empty HOLD in a new driver revision.
HOLD = ("cont_20261109b_promote", "cont_20261109b_dryrun2", "cont_20261109b_dryrun2_check", "cont_20261109b_run", "cont_20261109b_report")
HOLD_REASON = "paused by the owner (2026-11-11) until GOV-030 Phase 0 is read; release by a new driver revision"
DATA = os.path.join("lrn_20261101_data", "data.npz")
ARMS = "base,24prec,slots,slots_mover"
SUITES = ["tests/world_model/_cross_episode_objects_smoke.py", "tests/world_model/_slot_seed_smoke.py",
          "tests/world_model/_precision_smoke.py", "tests/world_model/_probe_bank_smoke.py",
          "tests/world_model/_cross_episode_smoke.py", "tests/world_model/_heldout_reserve_smoke.py"]


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    data = os.path.join(c.stages, DATA)
    out: List[Dict[str, Any]] = []

    def add(sid, title, cmd, req=(), hours=0.05, gpu=False):
        env = ({"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv} if gpu
               else {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""})
        out.append(dict(id=sid, title=f"GOV-030 {title}", kind="cmd", cwd=code, cmd=cmd, env=env, requires=list(req),
                        on_fail="continue", est_hours=hours, blocked=None))
        return sid

    t = (f"T={shlex.quote(sdir(PREFIX + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    sh = "; ".join(f"echo === {x}; nice -n 19 {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES)
    tests = add(PREFIX + "_tests", "Phase 0: the PR-5, OC-2, WP-24, probe-bank, MEM-1b and held-out-reserve suites, CPU, in a copy",
                ["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], (), .1)
    bank = os.path.join(sdir(PREFIX + "_probe_bank"), "doom_bank.npz")
    add(PREFIX + "_probe_bank", "Phase 0: a fixed Doom probe bank (64 windows) from the WP-30 recording's held-out episodes",
        ["bash", "-c", " && ".join((
            " ".join(shlex.quote(x) for x in [c.py, os.path.join(code, "tools", "probe_bank.py"), "record-npz", "--npz", data,
                                              "--windows", "64", "--seq", "32", "--out", bank]),
            " ".join(shlex.quote(x) for x in [c.py, os.path.join(code, "tools", "probe_bank.py"), "info", bank])))],
        [tests], .05)
    add(PREFIX + "_pilot", "Phase 0 world-model pilot on the WP-30 recording, 3000 steps an arm: base, learned precision (WP-24), "
        "slots, slots seeded from the mover residual (OC-2); diagnostics, never gated",
        [c.py, os.path.join(code, "tools", "wm_pilot.py"), "--data", data, "--out", sdir(PREFIX + "_pilot"), "--arms", ARMS,
         "--steps", "3000", "--device", "cuda"], [tests], 2.5, gpu=True)
    return out
