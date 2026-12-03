"""Stages for GOV-025 step 1, the human-like memory plan's instruments and its replay-mix experiment (owner, 2026-11-07: "Approve
M1 and M2, build and queue step 1"; ASS-013 section 24).

Inserted by tools/campaign.py right after AFTER_STAGE (the last GOV-024 stage), so it runs once the queued lifelong-gap stages
are done. Every stage runs from the immutable snapshot SNAPSHOT_DIRECTORY (= gap_20261107_code plus this work's files only);
suites run in a throwaway copy (ASS-026 RX-20).

    mem_20261107_tests            the new suite and the touched portability suites, CPU, in a copy of the snapshot
    mem_20261107_replaymix_wave   weights (toured | fresh) x old games' replay (kept | removed) + an A/A twin on a held-out game,
                                  FrozenLake and CliffWalking at the tour's leg length and FrozenLake with a 3 x longer leg,
                                  seeds 1-5, CPU, 3 at a time (15 jobs)
    mem_20261107_replaymix_report the predictions of GOV-025 section 8 scored as written (tools/replaymix_report.py), including
                                  the M2 gate that decides whether MEM-1 is built next

Measurement only: nothing here changes how any brain learns, touches `brain_universal/`, or changes a default.

REVISION 15 (owner, 2026-11-07: "Stage the next revision, just explain exact what is happening. Make sure to keep this well
documented."; GOV-025 sections 10 and 11, ASS-013 section 25). Snapshot SNAPSHOT_B (= mem_20261107_code plus this revision's
files only). Inserted after REV15_AFTER_STAGE (the step-1 report), so these run once the stage running at activation and the
stages queued ahead of them are done:

    mem_20261107b_tests            the MEM-1 suite and every touched suite, CPU, in a copy of the snapshot
    mem_20261107b_relong_wave      the 3 long FrozenLake seeds lost to the 07:10 host restart, re-run (3 jobs, CPU)
    mem_20261107b_replaymix_rereport step 1's report over both waves (5 long seeds instead of 2); P-RM-5 becomes scorable
    mem_20261107b_newshare_wave    GOV-025 step 2, MEM-1: control, A/A twin, share 25 % / 50 % over the newest 256 rows, 50 %
                                   over 512 rows, and no-replay reference; CliffWalking and FrozenLake, seeds 1-5 (10 jobs, CPU)
    mem_20261107b_newshare_report  GOV-025 section 11's predictions scored as written (tools/newshare_report.py)

MEM-1 itself is a default-OFF switch (world_model.new_data_share); only the harness's arms turn it on.

REVISION 16 (owner, 2026-11-08: "Approve M5, build and queue it. Can you move the MEM-1 tests all 10 jobs up to first
priority and push all of the other tests back?"; GOV-025 section 13, ASS-013 section 26). Two changes:

  1. Queue order: FIRST_PRIORITY (revision 15's suite, the 10-job MEM-1 wave and its report; snapshot SNAPSHOT_B, unchanged)
     moves to the FRONT of the plan, so it is the next stage to start once the stage running at activation ends (a running
     stage is re-attached first and is not interrupted). Every other pending stage keeps its relative order behind them.
  2. MEM-1b (owner decision M5): world_model.cross_episode_windows, default OFF. From snapshot SNAPSHOT_C (= SNAPSHOT_B plus
     this revision's files only), placed right after the MEM-1 stages:

    mem_20261108_tests        the MEM-1b suite and every touched suite, CPU, in a copy of the snapshot
    mem_20261108_xep_wave     GOV-025 step 3: control, A/A twin, MEM-1b, MEM-1b + the 50 % / 256 share, no-replay reference and
                              no-replay with the reset; FrozenLake and CliffWalking, seeds 1-5 (10 jobs, CPU)
    mem_20261108_xep_report   GOV-025 section 13's predictions scored as written (tools/xep_report.py)

REVISION 17 (owner, 2026-11-08: "Queue a live A/B of MEM-1 on main", then option 2, MEM-1 live as it is; GOV-025 section 15,
ASS-013 section 27). Snapshot SNAPSHOT_D (= SNAPSHOT_C plus this revision's files only: MEM-1's per-segment telemetry line, the
live report and its suite, the arm's overlay). Placed right after LIVE_AFTER_STAGE (the paused Doom stage), real-time Doom on
the GPU:

    mem_20261108b_tests             the live report suite and the touched suites, CPU, in a copy of the snapshot
    mem_20261108b_live_dryrun       the 50 % share in the real trainer, 20 minutes, one fresh arm. Never evidence
    mem_20261108b_live_dryrun_check the share must have DRAWN rows (tools/mem1_live_report.py check); a failure holds the A/B
    mem_20261108b_live              control, MEM-1 and an A/A twin, seeds 1-5, 30 min source maps then 30 min held-out maps
    mem_20261108b_live_report       GOV-025 section 15's predictions scored as written (tools/mem1_live_report.py report)

REVISION 17b (2026-11-08, under the same instruction): revision 17's dry run crashed at start-up because its loop carried two
unstaged GOV-026 lines (my defect; ASS-013 section 27). Snapshot SNAPSHOT_D2 (= SNAPSHOT_D with the loop rebuilt as the parent's
plus only the telemetry hunk). New stages mem_20261108b_tests_v2, _live_dryrun_v2 and _live_dryrun_check_v2; `_live` and
`_live_report`, which never started, run from SNAPSHOT_D2 and wait for _live_dryrun_check_v2. Revision 17's three stages keep
their records.

REVISION 18 (owner, 2026-11-08: "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6. Do all
of them, document, create tests and wait"; GOV-025 section 17, ASS-013 section 28). Snapshot SNAPSHOT_E (= SNAPSHOT_D2 plus this
revision's files only). Revision 17b's three stages never started and are marked superseded (`blocked`), records kept.

    obj_20261107_dryrun_check3    GOV-026's dry-run check re-read from the KEPT logs with the repaired compute_bench
    gap_20261107_lpd_report2      GOV-024's IMP-21 report re-read from the KEPT logs with the repaired lp_detrend_check
    mem_20261108c_tests           the seam-margin, live-report and gate-power suites and the touched suites, CPU, in a copy
    mem_20261108c_live_dryrun     mem1_nds50 and mem1_pair, 20 minutes each, fresh. Never evidence
    mem_20261108c_live_dryrun_check   MEM-1 drew in both; MEM-1b sampled episode starts in the pair; holds the A/B
    mem_20261108c_seam_dryrun     seam_m256, 40 minutes (a ring fills in about 30), fresh. Never evidence
    mem_20261108c_seam_dryrun_check   the margin arm trained on windows newer than the default allowed; holds the margin A/B
    mem_20261108b_live            (redefined, never started) 4 arms: control, MEM-1, MEM-1 + MEM-1b, A/A twin; 5 seeds x 1 h
    mem_20261108b_live_report     section 15 with Amendment 1, scored as written
    mem_20261108c_seam            control, margin 256, A/A twin; 5 seeds x 1 h
    mem_20261108c_seam_report     section 17, scored as written

REVISION 19 (owner, 2026-11-08: "Build the tail guard and queue its A/B. Follow what you think is best"; GOV-025 section 18,
ASS-013 section 29). Snapshot SNAPSHOT_F (= SNAPSHOT_E plus this revision's files only: world_model.replay_tail_guard, its
measurement and telemetry, its suite, the report's tail arm, the overlays). The tail guard joins the margin A/B, which had not
started, as a fourth arm sharing its control and A/A twin; every arm carries the splice measurement (replay_tail_guard false,
which changes no sample). Revision 18's margin dry run and check are marked superseded (records kept if they ran).

    mem_20261108d_tests           the tail-guard suite and the touched suites, CPU, in a copy
    mem_20261108d_dryrun          seam_m256 and seam_tail, 40 minutes each, fresh. Never evidence
    mem_20261108d_dryrun_check    the margin arm trained newer rows and measured splices; the guard arm refused starts and
                                  sampled no splice; holds the A/B
    mem_20261108c_seam            (redefined, never started) control, margin 256, tail guard, A/A twin; 5 seeds x 1 h
    mem_20261108c_seam_report     sections 17 and 18, scored as written

REVISION 20 (2026-11-08; ASS-013 section 30). Revision 18's dry run found MEM-1 never asking for a row live: each stream samples
one window per call (batch 8 over 8 streams) and int(1 x 0.5) = 0. Snapshot SNAPSHOT_G (= SNAPSHOT_F plus the stochastic
quota in replay_buffer.py and contract K of its suite). New mem_20261108e_tests, _live_dryrun and _live_dryrun_check; the MEM-1
live A/B and its report (never started) run from this tree behind that check. The replay A/B stays on revision 19 (no MEM-1).

REVISION 21 (2026-11-08; GOV-025 section 18 Amendment 2, ASS-013 section 31). The replay dry run measured 335 of 47,103 windows
spliced in the unguarded arm (0.71 %) and 1 of 57,431 in the guarded one; its check asked for exactly zero and held the A/B.
Snapshot SNAPSHOT_H (= SNAPSHOT_G plus the amended report tool and its suite): the instrument now asks for a cut to <= 1 % of
the unguarded share. mem_20261108f_tests and mem_20261108d_dryrun_check2 (a re-read of the kept dry run, no re-run); the replay
A/B (arms and tree unchanged) waits for it, and its report scores the amendment.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "mem_20261107"
SNAPSHOT_DIRECTORY = PREFIX + "_code"
AFTER_STAGE = "gap_20261107_pk_report"
NEW_SUITES = ["tests/environments/_replaymix_smoke.py"]
TOUCHED_SUITES = ["tests/environments/_portability_report_smoke.py", "tests/campaign/_power_plan_smoke.py"]
PAR = 3
# revision 15
PREFIX_B = "mem_20261107b"
SNAPSHOT_B = PREFIX_B + "_code"
REV15_AFTER_STAGE = PREFIX + "_replaymix_report"
NEW_SUITES_B = ["tests/world_model/_new_data_share_smoke.py"]
# the snapshot keeps the FLAT layout for the older suites (tools/lifelong_gaps_program.py); the pre-flight on `main` found the
# grouped paths missing there (ASS-013 section 25)
TOUCHED_SUITES_B = ["tests/environments/_replaymix_smoke.py", "tests/environments/_portability_report_smoke.py",
                    "tests/_replay_sampling_smoke.py", "tests/_replay_budget_smoke.py",
                    "tests/curiosity/_lp_detrend_check_smoke.py", "tests/_config_keys_smoke.py",
                    "tests/environments/_brain_portability_smoke.py", "tests/campaign/_power_plan_smoke.py"]


# revision 16
PREFIX_C = "mem_20261108"
SNAPSHOT_C = PREFIX_C + "_code"
FIRST_PRIORITY = (PREFIX_B + "_tests", PREFIX_B + "_newshare_wave", PREFIX_B + "_newshare_report")
NEW_SUITES_C = ["tests/world_model/_cross_episode_smoke.py"]
# paths as they are in the snapshot (the older suites are FLAT there; found with `find` in mem_20261107b_code, 2026-11-08)
TOUCHED_SUITES_C = ["tests/world_model/_new_data_share_smoke.py", "tests/_replay_sampling_smoke.py", "tests/_replay_budget_smoke.py",
                    "tests/_posterior_collapse_smoke.py", "tests/_perspective_smoke.py", "tests/_growth_smoke.py",
                    "tests/_config_keys_smoke.py", "tests/environments/_brain_portability_smoke.py",
                    "tests/environments/_replaymix_smoke.py", "tests/environments/_portability_report_smoke.py",
                    "tests/campaign/_power_plan_smoke.py"]


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT_DIRECTORY)
    sdir = lambda s: str(Path(c.stages) / f"{PREFIX}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05):
        sid = f"{PREFIX}_{suffix}"
        out.append(dict(id=sid, title=f"GOV-025 {title}", kind="cmd", cwd=code, cmd=cmd,
                        env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=list(req), on_fail="continue",
                        est_hours=hours, blocked=None))
        return sid

    tree = (f"T={shlex.quote(sdir('tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
            f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in NEW_SUITES + TOUCHED_SUITES)
    tests = add("tests", "step 1: the replay-mix suite and the touched portability and power suites, CPU, in a copy of the snapshot",
                ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], (), .05)
    wave = add("replaymix_wave", "step 1: weights x old replay on a held-out game, with an A/A twin; FrozenLake, CliffWalking and a "
               "3 x longer FrozenLake leg; 5 seeds; old games' errors, open-loop error and batch mix recorded, CPU",
               [c.py, os.path.join(code, "tools/portability_wave.py"), "replaymix", "--out", os.path.join(sdir("replaymix_wave"), "wave"),
                "--par", str(PAR)], [tests], 4.0)
    add("replaymix_report", "step 1: the predictions of section 8 scored as written, and the M2 gate for MEM-1",
        [c.py, os.path.join(code, "tools/replaymix_report.py"), os.path.join(sdir("replaymix_wave"), "wave"), "--out",
         os.path.join(sdir("replaymix_report"), "report")], [wave], .01)
    return out


def stages_b(c) -> List[Dict[str, Any]]:
    """Revision 15 (see the module docstring)."""
    root = Path(c.root)
    code = str(root / SNAPSHOT_B)
    sdir = lambda s: str(Path(c.stages) / f"{PREFIX_B}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05):
        sid = f"{PREFIX_B}_{suffix}"
        out.append(dict(id=sid, title=f"GOV-025 {title}", kind="cmd", cwd=code, cmd=cmd,
                        env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=list(req), on_fail="continue",
                        est_hours=hours, blocked=None))
        return sid

    tree = (f"T={shlex.quote(sdir('tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
            f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in NEW_SUITES_B + TOUCHED_SUITES_B)
    tests = add("tests", "revision 15: the MEM-1 suite and the touched replay, portability, check and power suites, CPU, in a copy",
                ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], (), .05)
    wave_py = os.path.join(code, "tools/portability_wave.py")
    relong = add("relong_wave", "step 1: the 3 long FrozenLake seeds lost to the host restart, re-run (restart-safe jobs), CPU",
                 [c.py, wave_py, "replaymix_relong", "--out", os.path.join(sdir("relong_wave"), "wave"), "--par", str(PAR)], [tests], 1.2)
    add("replaymix_rereport", "step 1 re-read over both waves (5 long seeds); the predictions of section 8 scored as written",
        [c.py, os.path.join(code, "tools/replaymix_report.py"), os.path.join(c.stages, f"{PREFIX}_replaymix_wave", "wave"),
         os.path.join(sdir("relong_wave"), "wave"), "--out", os.path.join(sdir("replaymix_rereport"), "report")], [relong], .01)
    wave = add("newshare_wave", "step 2, MEM-1: the new-data share against its control and A/A twin, after a three-game tour, on "
               "CliffWalking and FrozenLake, 5 seeds, usable windows and batch mix recorded, CPU",
               [c.py, wave_py, "newshare", "--out", os.path.join(sdir("newshare_wave"), "wave"), "--par", str(PAR)], [tests], 2.6)
    add("newshare_report", "step 2: the predictions of section 11 scored as written, and the MEM-1 candidate gate",
        [c.py, os.path.join(code, "tools/newshare_report.py"), os.path.join(sdir("newshare_wave"), "wave"), "--out",
         os.path.join(sdir("newshare_report"), "report")], [wave], .01)
    return out


def stages_c(c) -> List[Dict[str, Any]]:
    """Revision 16, MEM-1b (see the module docstring)."""
    root = Path(c.root)
    code = str(root / SNAPSHOT_C)
    sdir = lambda s: str(Path(c.stages) / f"{PREFIX_C}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05):
        sid = f"{PREFIX_C}_{suffix}"
        out.append(dict(id=sid, title=f"GOV-025 {title}", kind="cmd", cwd=code, cmd=cmd,
                        env={"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}, requires=list(req), on_fail="continue",
                        est_hours=hours, blocked=None))
        return sid

    tree = (f"T={shlex.quote(sdir('tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
            f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in NEW_SUITES_C + TOUCHED_SUITES_C)
    tests = add("tests", "revision 16: the MEM-1b suite and the touched world-model, replay, portability and power suites, CPU, in a copy",
                ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], (), .05)
    wave = add("xep_wave", "step 3, MEM-1b: world-model windows across episode ends (state reset at each start) against its control "
               "and A/A twin, with and without MEM-1's share, after a three-game tour, on FrozenLake and CliffWalking, 5 seeds, CPU",
               [c.py, os.path.join(code, "tools/portability_wave.py"), "xep", "--out", os.path.join(sdir("xep_wave"), "wave"),
                "--par", str(PAR)], [tests], 2.6)
    add("xep_report", "step 3: the predictions of section 13 scored as written, and the MEM-1b candidate gate",
        [c.py, os.path.join(code, "tools/xep_report.py"), os.path.join(sdir("xep_wave"), "wave"), "--out",
         os.path.join(sdir("xep_report"), "report")], [wave], .01)
    return out


# revision 17: the live A/B of MEM-1 (owner, 2026-11-08: "Queue a live A/B of MEM-1 on main", then option 2, "MEM-1 live as-is")
PREFIX_D = "mem_20261108b"
SNAPSHOT_D = PREFIX_D + "_code"
# revision 17b (2026-11-08): revision 17's loop carried two unstaged GOV-026 lines and the dry run crashed at start-up; this tree is
# the parent's loop plus ONLY the telemetry hunk (ASS-013 section 27). The A/B and its report run from here.
SNAPSHOT_D2 = PREFIX_D + "_code_v2"
# revision 18 (owner, 2026-11-08: "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6. Do all
# of them, document, create tests and wait"; GOV-025 section 17, ASS-013 section 28)
PREFIX_E = "mem_20261108c"
SNAPSHOT_E = PREFIX_E + "_code"
NEW_SUITES_E = ["tests/world_model/_seam_margin_smoke.py", "tests/campaign/_mem1_live_report_smoke.py",
                "tests/curiosity/_lp_gate_power_smoke.py"]
TOUCHED_SUITES_E = ["tests/world_model/_new_data_share_smoke.py", "tests/world_model/_cross_episode_smoke.py",
                    "tests/_replay_sampling_smoke.py", "tests/_replay_budget_smoke.py", "tests/_config_keys_smoke.py",
                    "tests/_no_engine_reward_smoke.py", "tests/curiosity/_lp_detrend_check_smoke.py",
                    "tests/campaign/_power_plan_smoke.py", "tests/infra/_compute_bench_smoke.py"]
# revision 19 (owner, 2026-11-08: "Build the tail guard and queue its A/B. Follow what you think is best"; GOV-025 section 18,
# ASS-013 section 29)
PREFIX_F = "mem_20261108d"
SNAPSHOT_F = PREFIX_F + "_code"
# revision 20 (2026-11-08, ASS-013 section 30): MEM-1's quota rounded stochastically (it was int(1 x 0.5) = 0 at one window per
# stream live); the MEM-1 live A/B and its report run from this tree behind a new dry run.
PREFIX_G = "mem_20261108e"
SNAPSHOT_G = PREFIX_G + "_code"
# revision 21 (2026-11-08, GOV-025 section 18 Amendment 2, ASS-013 section 31): the tail guard's instrument asks for a 99 % cut of
# the spliced share, not zero (the dry run read 1 of 57,431 guarded against 335 of 47,103 unguarded); the dry run is re-read, not
# re-run; the replay A/B waits for that check and its report scores the amended P-TG-2.
PREFIX_H = "mem_20261108f"
SNAPSHOT_H = PREFIX_H + "_code"
NEW_SUITES_H = ["tests/campaign/_mem1_live_report_smoke.py"]
TOUCHED_SUITES_H = ["tests/world_model/_tail_guard_smoke.py", "tests/campaign/_power_plan_smoke.py", "tests/_campaign_smoke.py"]
NEW_SUITES_G = ["tests/world_model/_new_data_share_smoke.py"]
TOUCHED_SUITES_G = ["tests/world_model/_tail_guard_smoke.py", "tests/world_model/_seam_margin_smoke.py",
                    "tests/campaign/_mem1_live_report_smoke.py", "tests/world_model/_cross_episode_smoke.py",
                    "tests/_replay_sampling_smoke.py", "tests/_replay_budget_smoke.py", "tests/_config_keys_smoke.py",
                    "tests/campaign/_power_plan_smoke.py"]
NEW_SUITES_F = ["tests/world_model/_tail_guard_smoke.py"]
TOUCHED_SUITES_F = ["tests/world_model/_seam_margin_smoke.py", "tests/campaign/_mem1_live_report_smoke.py",
                    "tests/world_model/_new_data_share_smoke.py", "tests/world_model/_cross_episode_smoke.py",
                    "tests/_replay_sampling_smoke.py", "tests/_replay_budget_smoke.py", "tests/_config_keys_smoke.py",
                    "tests/_no_engine_reward_smoke.py", "tests/campaign/_power_plan_smoke.py"]
LIVE_AFTER_STAGE = "pol_20261102_pain"      # after the paused Doom stage's last seed, so its report is not pushed back further
LIVE_ARMS = ("mem1_base", "mem1_nds50", "mem1_pair", "mem1_base_aa")    # seed-major, arms interleaved (tools/eval_runner.py)
SEAM_ARMS = ("seam_base", "seam_m256", "seam_tail", "seam_base_aa")     # revision 19: the tail arm joins (GOV-025 section 18)
LIVE_OVERLAYS = {n: f"experiments/mem_20261107/live_overlays/{n}.yaml"
                 for n in ("mem1_nds50", "mem1_pair", "seam_m256", "seam_base", "seam_tail")}
LIVE_OVERLAYS["seam_base_aa"] = LIVE_OVERLAYS["seam_base"]                  # the A/A twin is the control, twice
LIVE_SEEDS = "1,2,3,4,5"
LIVE_MINUTES = 60                          # one hour = one complete seed: 30 minutes on the source maps, 30 on the held-out maps
DRY_MINUTES = 20
SEAM_DRY_MINUTES = 40
NEW_SUITES_D = ["tests/campaign/_mem1_live_report_smoke.py"]
# paths as they are in the snapshot (found with `find` in mem_20261108_code, 2026-11-08)
TOUCHED_SUITES_D = ["tests/world_model/_new_data_share_smoke.py", "tests/_replay_sampling_smoke.py", "tests/_config_keys_smoke.py",
                    "tests/_no_engine_reward_smoke.py", "tests/campaign/_power_plan_smoke.py"]


def stages_d(c) -> List[Dict[str, Any]]:
    """Revisions 17, 17b, 18, 19, 20 and 21 (see the module docstring)."""
    root = Path(c.root)
    code1 = str(root / SNAPSHOT_D)
    code2 = str(root / SNAPSHOT_D2)
    code = str(root / SNAPSHOT_E)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []

    def add(sid, title, cmd, req=(), hours=0.05, kind="cmd", tree=code, blocked=None, **extra):
        env = {"PYTHONPATH": tree, "CUDA_VISIBLE_DEVICES": ""} if kind == "cmd" else \
            {"PYTHONPATH": tree, "EVAL_CODE": tree, "EVAL_VENV": c.venv}
        out.append(dict(id=sid, title=f"GOV-025 {title}", kind=kind, cwd=tree, cmd=cmd, env=env, requires=list(req),
                        on_fail="continue", est_hours=hours, blocked=blocked, **extra))
        return sid

    def arms(sid, title, names, minutes, seeds, req, fresh, hours, tree=code, blocked=None):
        cmd = [c.py, os.path.join(tree, "tools/eval_runner.py"), "--root", sdir(sid), "--source-games", "doom",
               # a fresh arm has only its target phase, which is (1 - source_frac) of the total (as in policy_bench_program.arms)
               "--target-game", "doom", "--seeds", seeds, "--total-minutes", str(2 * minutes if fresh else minutes),
               "--source-frac", "0.5"]
        for name in names:
            cmd += ["--arm", f"{name}={os.path.join(tree, LIVE_OVERLAYS[name]) if name in LIVE_OVERLAYS else '-'}"]
            if fresh:
                cmd += ["--fresh-control", name]
        cmd += ["--execute"]
        return add(sid, title, cmd, req, hours, kind="eval", tree=tree, root=sdir(sid), blocked=blocked)

    def suites(sid, tree, names):
        t = (f"T={shlex.quote(sdir(sid))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(tree)} \"$T\"; "
             f"cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
        sh = "; ".join(f"echo === {x}; {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in names)
        return ["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"]

    def check(sid, title, stage, arm_needs, req, tree=code, blocked=None):
        tool = os.path.join(tree, "tools/mem1_live_report.py")
        parts = []
        for arm, needs in arm_needs:
            argv = [c.py, tool, "check", "--stage", sdir(stage), "--arm", arm] + (["--needs", needs] if tree not in (code1, code2) else [])
            parts.append(" ".join(shlex.quote(x) for x in argv))
        cmd = ["bash", "-c", " && ".join(parts)] if len(parts) > 1 else shlex.split(parts[0])
        return add(sid, title, cmd, req, .01, tree=tree, blocked=blocked)

    p = PREFIX_D + "_"
    # Revision 17 as activated (records kept): its dry run crashed at start-up on a defect of mine (ASS-013 section 27).
    t1 = add(p + "tests", "revision 17: the MEM-1 live report suite and the touched MEM-1, replay, config, reward and power suites, "
             "CPU, in a copy", suites(p + "tests", code1, NEW_SUITES_D + TOUCHED_SUITES_D), (), .05, tree=code1)
    d1 = arms(p + "live_dryrun", "MEM-1 live: the share in the real Doom trainer for 20 minutes, one fresh arm. Never evidence",
              ["mem1_nds50"], DRY_MINUTES, "1", [t1], True, .45, tree=code1)
    check(p + "live_dryrun_check", "MEM-1 live: the dry arm's share DREW rows and the autoscale reading exists; a failure holds the "
          "A/B", p + "live_dryrun", [("mem1_nds50", "nds")], [d1], tree=code1)
    # Revision 17b: never started; superseded by revision 18, which carries the same tree plus this revision's additions.
    sup = "superseded by revision 18 (GOV-025 section 17, ASS-013 section 28): the A/B now runs from mem_20261108c_code"
    t2 = add(p + "tests_v2", "revision 17b: the same suites in the corrected tree, CPU, in a copy",
             suites(p + "tests_v2", code2, NEW_SUITES_D + TOUCHED_SUITES_D), (), .05, tree=code2, blocked=sup)
    d2 = arms(p + "live_dryrun_v2", "MEM-1 live (17b): the share in the real Doom trainer for 20 minutes, one fresh arm. Never "
              "evidence", ["mem1_nds50"], DRY_MINUTES, "1", [t2], True, .45, tree=code2, blocked=sup)
    check(p + "live_dryrun_check_v2", "MEM-1 live (17b): the dry arm's share DREW rows; a failure holds the A/B", p + "live_dryrun_v2",
          [("mem1_nds50", "nds")], [d2], tree=code2, blocked=sup)
    # Revision 18 (owner, 2026-11-08: "Go with your order: fix the tools, queue the margin A/B. Then follow through with 1-6.
    # Do all of them, document, create tests and wait").
    # 1. The two stages that read the pruned log copy, re-run with the repaired tools from this tree (ASS-013 section 27).
    add("obj_20261107_dryrun_check3", "GOV-026 OC-1: the dry arm logged its dynamics read-outs, re-read from the kept logs with the "
        "repaired tool (the first check read the pruned copy)",
        [c.py, os.path.join(code, "tools/compute_bench.py"), "--check-stage", sdir("obj_20261107_dryrun"), "--arm", "obj_dry:object"])
    add("gap_20261107_lpd_report2", "GOV-024 IMP-21: the gate's pass rate and income shares, re-read from the kept logs with the "
        "repaired tool (the first report read the pruned copy); P-LPD-1 scored as written",
        [c.py, os.path.join(code, "tools/lp_detrend_check.py"), "--report", sdir("gap_20261107_lpd"), "--on", "gap_lpd_on", "--off",
         "gap_lpd_base", "--out", os.path.join(sdir("gap_20261107_lpd_report2"), "report")])
    q = PREFIX_E + "_"
    t3 = add(q + "tests", "revision 18: the seam-margin, live-report and gate-power suites and the touched MEM-1, MEM-1b, replay, "
             "config, reward, detrend and power suites, CPU, in a copy", suites(q + "tests", code, NEW_SUITES_E + TOUCHED_SUITES_E),
             (), .1)
    d3 = arms(q + "live_dryrun", "MEM-1 and the MEM-1 + MEM-1b pair in the real Doom trainer for 20 minutes each, fresh arms. "
              "Never evidence", ["mem1_nds50", "mem1_pair"], DRY_MINUTES, "1", [t3], True, .9)
    k3 = check(q + "live_dryrun_check", "MEM-1 live: MEM-1 DREW rows in both dry arms and MEM-1b sampled windows holding an episode "
               "start in the pair; a failure holds the A/B", q + "live_dryrun", [("mem1_nds50", "nds"), ("mem1_pair", "nds,xep")], [d3])
    sup19 = ("superseded by revision 19 (GOV-025 section 18, ASS-013 section 29): the replay A/B, with the tail-guard arm, runs "
             "from mem_20261108d_code behind its own dry run")
    d4 = arms(q + "seam_dryrun", "write-seam margin 256 in the real Doom trainer for 40 minutes (a ring fills in about 30), one "
              "fresh arm. Never evidence", ["seam_m256"], SEAM_DRY_MINUTES, "1", [t3], True, .8, blocked=sup19)
    check(q + "seam_dryrun_check", "write-seam margin: the dry arm trained on windows newer than the default margin allowed; "
          "a failure holds the margin A/B", q + "seam_dryrun", [("seam_m256", "seam")], [d4], blocked=sup19)
    # Revision 19: the tail guard. Its suites, one dry run of the margin and guard arms (40 minutes each, so a ring fills), and
    # the replay A/B (renamed in effect only by its arms: the stage ids stay) from the revision-19 tree.
    code19 = str(root / SNAPSHOT_F)
    r = PREFIX_F + "_"
    t5 = add(r + "tests", "revision 19: the tail-guard suite and the touched seam-margin, live-report, MEM-1, MEM-1b, replay, "
             "config, reward and power suites, CPU, in a copy", suites(r + "tests", code19, NEW_SUITES_F + TOUCHED_SUITES_F),
             (), .1, tree=code19)
    d5 = arms(r + "dryrun", "the replay A/B's margin and tail-guard arms in the real Doom trainer, 40 minutes each (a ring fills in "
              "about 30), fresh. Never evidence", ["seam_m256", "seam_tail"], SEAM_DRY_MINUTES, "1", [t5], True, 1.6, tree=code19)
    k5 = check(r + "dryrun_check", "replay A/B: the margin arm trained on windows newer than the default allowed and measured "
               "splices; the guard arm refused starts and sampled no spliced window; a failure holds the A/B", r + "dryrun",
               [("seam_m256", "seam,tailseen"), ("seam_tail", "tail")], [d5], tree=code19)
    # Revision 20 (ASS-013 section 30): revision 18's dry run showed MEM-1 never asking for a row live (one window per stream,
    # int(1 x 0.5) = 0). The corrected tree, its suites and a new dry run; the A/B and its report run from it.
    code20 = str(root / SNAPSHOT_G)
    g = PREFIX_G + "_"
    t6 = add(g + "tests", "revision 20: the MEM-1 suite (one window per stream) and the touched replay, guard, margin, report and "
             "power suites, CPU, in a copy", suites(g + "tests", code20, NEW_SUITES_G + TOUCHED_SUITES_G), (), .1, tree=code20)
    d6 = arms(g + "live_dryrun", "MEM-1 (stochastic quota) and the MEM-1 + MEM-1b pair in the real Doom trainer for 20 minutes each, "
              "fresh arms. Never evidence", ["mem1_nds50", "mem1_pair"], DRY_MINUTES, "1", [t6], True, .9, tree=code20)
    k6 = check(g + "live_dryrun_check", "MEM-1 live: MEM-1 DREW rows in both dry arms and MEM-1b sampled windows holding an episode "
               "start in the pair; a failure holds the A/B", g + "live_dryrun", [("mem1_nds50", "nds"), ("mem1_pair", "nds,xep")],
               [d6], tree=code20)
    # Revision 21: the amended instrument re-reads the kept dry run (no re-run); the A/B (arms unchanged, revision-19 tree)
    # waits for it, and its report scores Amendment 2 from the revision-21 tree.
    code21 = str(root / SNAPSHOT_H)
    h = PREFIX_H + "_"
    tool21 = os.path.join(code21, "tools/mem1_live_report.py")
    t7 = add(h + "tests", "revision 21: the live-report suite (the amended tail cut) and the guard, power and campaign suites, CPU, "
             "in a copy", suites(h + "tests", code21, NEW_SUITES_H + TOUCHED_SUITES_H), (), .05, tree=code21)
    k7 = add(r + "dryrun_check2", "replay A/B (Amendment 2): the margin arm trained newer rows and measured splices; the guard arm "
             "cut the spliced share to <= 1 % of the margin arm's; re-read from the kept dry run; a failure holds the A/B",
             ["bash", "-c", " && ".join(" ".join(shlex.quote(x) for x in argv) for argv in (
                 [c.py, tool21, "check", "--stage", sdir(r + "dryrun"), "--arm", "seam_m256", "--needs", "seam,tailseen"],
                 [c.py, tool21, "check", "--stage", sdir(r + "dryrun"), "--arm", "seam_tail", "--needs", "tailcut", "--ref", "seam_m256"]))],
             [t7, d5], .01, tree=code21)
    live = arms(p + "live", "MEM-1 live A/B: control, MEM-1 (50 % share, newest 8192 rows), MEM-1 + MEM-1b, and an A/A twin; 30 min "
                "source maps then 30 min held-out maps; 5 seeds", list(LIVE_ARMS), LIVE_MINUTES, LIVE_SEEDS, [k6], False,
                len(LIVE_ARMS) * len(LIVE_SEEDS.split(",")) * 1.1, tree=code20)
    add(p + "live_report", "MEM-1 live: the predictions of section 15 (Amendment 1) scored as written",
        [c.py, os.path.join(code20, "tools/mem1_live_report.py"), "report", "--kind", "mem1", "--stage", sdir(p + "live"), "--out",
         os.path.join(sdir(p + "live_report"), "report")], [live], .01, tree=code20)
    seam = arms(q + "seam", "replay live A/B: control, write-seam margin 256, tail guard, and an A/A twin (every arm measures "
                "splices); 30 min source maps then 30 min held-out maps; 5 seeds", list(SEAM_ARMS), LIVE_MINUTES, LIVE_SEEDS,
                [k7], False, len(SEAM_ARMS) * len(LIVE_SEEDS.split(",")) * 1.1, tree=code19)
    add(q + "seam_report", "replay A/B: the predictions of sections 17 and 18 (with Amendment 2) scored as written",
        [c.py, tool21, "report", "--kind", "seam", "--stage", sdir(q + "seam"), "--out",
         os.path.join(sdir(q + "seam_report"), "report")], [seam], .01, tree=code21)
    return out
