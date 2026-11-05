#!/usr/bin/env python3
"""The stages of GOV-021 section 11, first instruction (owner, 2026-11-01). Registered by tools/campaign.py; pure, and import starts nothing.

Snapshot `lrn_20261101_code_v2`, immutable, parent `lrn_20261101_code` (revision 1, whose `lrn_20261101_tests` failed on three test defects: ASS-013 section 17; its record stays in the state file). Stage ids carry PREFIX. Arms and predictions: ASS-027. Diagnostic arms: ADR-011 clause 3.
Short checks first, then the diagnostics, then the rate pilot. After the screens, the battery reads their checkpoints. Nothing here decides or promotes (ADR-010).
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "lrn_20261101"
SNAPSHOT_DIRECTORY = PREFIX + "_code_v2"
OVERLAY_DIRECTORY = PREFIX + "_overlays"
SCREENS = [f"rssmfast_20261031_w{w}_screen" for w in (1, 2, 3, 4)]
SUITES = ["tests/world_model/_rate_control_smoke.py", "tests/world_model/_truthful_imagination_smoke.py", "tests/world_model/_learning_ladder_smoke.py",
          "tests/policy/_split_half_smoke.py", "tests/infra/_step_profile_smoke.py", "tests/ops/_diagnostic_arm_guard_smoke.py",
          "tests/world_model/_wp22_falsifier_smoke.py", "tests/_wm_objective_smoke.py", "tests/_wm_latent_target_smoke.py", "tests/_posterior_collapse_smoke.py",
          "tests/_growth_smoke.py", "tests/_config_keys_smoke.py", "tests/world_model/_rssm_experiments_smoke.py", "tests/_imagination_curiosity_smoke.py",
          "tests/_ppo_fixes_smoke.py"]
TELEMETRY = {"policy": {"telemetry": {"split_half": True}}}
# ASS-027 rung 4. Payment is evaluator state, so ADR-011 clause 3 applies: discarded brain, never program evidence. Weights chosen before any run: a kill or exit counts for
# much more than an item, and intrinsic pay is off so nothing else teaches this arm.
OVERLAYS: Dict[str, Dict[str, Any]] = {
    "diag_baseline": dict(TELEMETRY),
    "diag_poscontrol": {**TELEMETRY, "diagnostic": {"enabled": True, "label": "poscontrol"},
                        "_games": {"doom": {"game": {"diagnostic_reward": {"kills": 1.0, "items": 0.2, "exits": 10.0}}}},
                        "policy": {"telemetry": {"split_half": True}, "extrinsic_reward_weight": 1.0, "intrinsic_reward_weight": 0.0}},
    "diag_floor": {"diagnostic": {"enabled": True, "label": "random_floor", "random_policy": True}},
    "profile": {"infra": {"profile_detail": {"enabled": True, "segments": [4, 12]}}},
    "imag_check": {"world_model": {"imagination": {"sampling": "stochastic"}}, "imagination_curiosity": {"report_uncertainty": True},
                   "dream_training": {"trust_mode": "quantile", "distill_measure_only": True}, "policy": {"telemetry": {"split_half": True}}},
}


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT_DIRECTORY)
    tool = str(Path(code) / "tools/learning_ladder.py")
    overlays = root / OVERLAY_DIRECTORY
    sdir = lambda s: str(Path(c.stages) / f"{PREFIX}_{s}")  # noqa: E731
    env = {"PYTHONPATH": code}
    data = os.path.join(sdir("data"), "data.npz")
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05, kind="cmd", **extra):
        sid = f"{PREFIX}_{suffix}"
        out.append(dict(id=sid, title=f"GOV-021 {title}", kind=kind, cwd=code, cmd=cmd, env=dict(env, **extra.pop("env", {})), requires=list(req),
                        on_fail="continue", est_hours=hours, blocked=None, **extra))
        return sid

    py = shlex.quote(c.py)
    sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in SUITES)
    # Suites run in a throwaway copy of the snapshot: a suite that writes a file must not touch the immutable tree (ASS-026 RX-20).
    tree = lambda s: f"T={shlex.quote(sdir(s))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; cd \"$T\"; export PYTHONPATH=\"$T\""  # noqa: E731
    tests = add("tests2", "suites of WP-30, 31, 33, 34, 35, 36 and the world-model, growth, config-key and PPO suites they touch",
                ["bash", "-c", f"{tree('tests2')}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], hours=.3)
    add("contract_info", "contract tier on the new snapshot, informational (required by nothing; the tier has known reds on `main`)",
        ["bash", "-c", f"{tree('contract_info')}; {py} tests/run_all.py contract 2>&1 | tail -60; cd /; rm -rf \"$T\"; exit 0"], [tests], .3)
    collected = add("data", "WP-30 labelled data: real-time random play, evaluator labels beside the frames (never a model input)", [c.py, tool, "collect", "--out", data], [tests], 1.0)
    falsifier = add("wp22_falsifier", "ASS-023 Amendment 8: base, 22free, the collapse falsifier and the constant-target control (rank read)",
                    [c.py, str(Path(code) / "tools/wm_pilot.py"), "--data", data, "--out", sdir("wp22_falsifier"), "--arms", "base,22free,22free_collapse,22free_const"], [collected], 1.2)
    rate = add("rate_pilot", "WP-35 and WP-30: base and six rate arms, three seeds, 3000 steps, the battery on every checkpoint (ASS-027 P-35)",
               [c.py, tool, "pilot", "--data", data, "--out", sdir("rate_pilot"), "--arms", "base,rate_v3,rate_lo,rate_t2,rate_t4,rate_t8,rate_t16", "--seeds", "1,2,3"], [collected], 4.5)
    profile = add("profile", "WP-31: 20 min baseline with host sampling and cProfile on two segments, read from the run log",
                  ["bash", os.path.join(code, "tools/eval_run.sh"), "source", "profile_s98", "98", str(overlays / "profile.yaml"), "doom", "20"], [tests], .45, sample=True,
                  env={"EVAL_EXP": sdir("profile"), "EVAL_CODE": code, "EVAL_VENV": c.venv})
    imag = add("imag_check", "WP-36 and M-07: 15 min live with sampled dreams, the quantile gate in measure mode, the uncertainty report and split-half telemetry",
               ["bash", os.path.join(code, "tools/eval_run.sh"), "source", "imag_s97", "97", str(overlays / "imag_check.yaml"), "doom", "15"], [tests], .35, sample=True,
               env={"EVAL_EXP": sdir("imag_check"), "EVAL_CODE": code, "EVAL_VENV": c.venv})
    diag_root = sdir("diag")
    diag_cmd = [c.py, os.path.join(code, "tools/eval_runner.py"), "--root", diag_root, "--source-games", "doom", "--target-game", "doom", "--seeds", "1,2,3"]
    for arm in ("diag_baseline", "diag_poscontrol", "diag_floor"):
        diag_cmd += ["--arm", f"{arm}={overlays / (arm + '.yaml')}"]
    diag_cmd += ["--execute"]
    add("diag", "WP-33: baseline, positive control and random floor, three seeds each. DIAGNOSTIC, brains discarded, never program evidence (ADR-011)", diag_cmd, [tests], 9.0,
        kind="eval", root=diag_root, env={"EVAL_CODE": code, "EVAL_VENV": c.venv})
    audit = add("reward_audit", "M-17: per-channel reward audit of kept runs (rw5, rw7 and the diagnostic baseline)",
                [c.py, str(Path(code) / "tools/reward_channel_audit.py"), "--runs", str(Path(c.stages) / "t2_rw5_executive"), str(Path(c.stages) / "t2_rw7_motivation"), diag_root,
                 "--out", os.path.join(sdir("reward_audit"), "audit.json")], [f"{PREFIX}_diag"], .05)
    add("battery_screens", "WP-59: the battery on every checkpoint the four RSSM screens kept. E06's admission verdict is void (ASS-025 Amendment 3); its numbers are read",
        [c.py, tool, "scan", "--data", data, "--out", sdir("battery_screens")] + [x for s in SCREENS for x in ("--root", str(Path(c.stages) / s))], [collected, *SCREENS], 2.0,
        after_screens=True)
    return out


def overlay_files() -> Dict[str, Dict[str, Any]]:
    return {name + ".yaml": value for name, value in OVERLAYS.items()}
