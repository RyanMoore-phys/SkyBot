"""Stages for GOV-028 (owner, 2026-11-09): the simple-world-to-Doom transfer A/B of MEM-1 + MEM-1b, the replay fix's live A/B,
and the continuous run with MEM-1 + MEM-1b on. Registered by tools/campaign.py; pure, import starts nothing.

Owner's words: "Choose a smaller env to Doom but similar from which SkyBot can learn ... compare 2 runs (one with both MEM-1
changes starting from the lesser complicated env then moving that brain to doom, then another run with neither MEM-1 change
...) Make sure to keep the seeds the same", then "Yes to all three, run it before the seam A/B. Also find a way to fix the replay
skipping ... Turn both MEM-1 changes on for the 7 day run. Add a third arm, run these tests before the 7day run".

Snapshot SNAPSHOT (= cont_20261109_code plus this revision's files only). Inserted right after AFTER_STAGE (the continuous run's
first dry-run check), so they run before the replay A/B and the 7-day run, whose old stages are marked superseded (SUPERSEDES):

    xfer_20261109_tests            the new and touched suites, CPU, in a copy (Freedoom linked in, so the real-engine contracts run)
    xfer_20261109_dryrun           the real path at small scale: 25 min on the three scenarios, then 25 min on Doom with the same
                                   brain, the MEM arm, one seed (long enough for a ring to fill, so the fix can show). Never evidence
    xfer_20261109_dryrun_check     the source phase played the scenarios; the target phase restored the whole brain; MEM-1 drew,
                                   MEM-1b crossed, the fix trained newer windows with no splice; a failure holds the A/B
    xfer_20261109_ab               xfer_base, xfer_mem, xfer_base_aa; seeds 1-5 (the same seeds in every arm); 30 min scenarios
                                   then 30 min Doom's held-out maps; about 16.5 h
    xfer_20261109_report           GOV-028 section 3's predictions scored as written (tools/xfer_report.py --kind xfer)
    seam_20261109_ab               the replay A/B (Amendment 3 to GOV-025 sections 17 and 18): seam_base (measuring), seam_fix
                                   (margin 256 + guard), seam_tail (guard alone), seam_base_aa; seeds 1-5; about 22 h
    seam_20261109_report           GOV-028 section 4's predictions (tools/xfer_report.py --kind seam2)
    cont_20261109b_promote         tools/promote_rule.py --rule v2: MEM-1 + MEM-1b ON (owner); the fix by its instrument
    cont_20261109b_dryrun2         the promoted overlay in the continuous run's real loop: one 45-minute day (a ring fills) and a
                                   10-minute probe. Never evidence
    cont_20261109b_dryrun2_check   every switch the rule turned on shows its effect (tools/xfer_report.py check --decision) and the
                                   day and probe read the world model (continuous_report --check 1); a failure holds the run
    cont_20261109b_run             the 7-day continuous run (as cont_20261109_run, with the v2 overlay)
    cont_20261109b_report          its final progression report

No task has a time limit (owner, 2026-11-04): est_hours are planning estimates.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "xfer_20261109"
SEAM = "seam_20261109"
CONT = "cont_20261109b"
SNAPSHOT = PREFIX + "_code_v3"            # revision 23c (GOV-028 section 8); 23 and 23b never ran a stage
AFTER_STAGE = "cont_20261109_dryrun_check"
SUPERSEDES = ("mem_20261108c_seam", "mem_20261108c_seam_report", "cont_20261109_promote", "cont_20261109_run",
              "cont_20261109_report")
SCENARIO_GAMES = "doom_center,doom_health,doom_corridor"
OV = "experiments/xfer_20261109/overlays"
LIVE_OV = "experiments/mem_20261107/live_overlays"
XFER_ARMS = {"xfer_base": f"{OV}/xfer_base.yaml", "xfer_mem": f"{OV}/xfer_mem.yaml", "xfer_base_aa": f"{OV}/xfer_base.yaml"}
SEAM_ARMS = {"seam_base": f"{LIVE_OV}/seam_base.yaml", "seam_fix": f"{OV}/seam_fix.yaml", "seam_tail": f"{LIVE_OV}/seam_tail.yaml",
             "seam_base_aa": f"{LIVE_OV}/seam_base.yaml"}
SEEDS = "1,2,3,4,5"
MINUTES = 60                    # one hour = one complete seed (ASS-007 section 12): 30 min source, 30 min target
DRY_MINUTES = 50                # 25 + 25: a stream's ~9,400-row ring fills after about 37 minutes of play
DAYS, DAY_MINUTES, PROBE_MINUTES = 7, 1440, 30
DRY2_DAY_MINUTES, DRY2_PROBE_MINUTES = 45, 10
SUITES = ["tests/environments/_doom_scenario_smoke.py", "tests/campaign/_xfer_report_smoke.py",
          "tests/world_model/_seam_margin_smoke.py", "tests/world_model/_tail_guard_smoke.py",
          "tests/world_model/_new_data_share_smoke.py", "tests/world_model/_cross_episode_smoke.py",
          "tests/campaign/_continuous_run_smoke.py", "tests/campaign/_mem1_live_report_smoke.py",
          "tests/campaign/_stage_lint_smoke.py", "tests/_vizdoom_smoke.py", "tests/_universal_smoke.py",
          "tests/_config_keys_smoke.py", "tests/_no_engine_reward_smoke.py", "tests/_campaign_smoke.py"]   # the snapshot's (mixed) layout


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT)
    sdir = lambda s: str(Path(c.stages) / s)  # noqa: E731
    py = shlex.quote(c.py)
    out: List[Dict[str, Any]] = []
    tool = os.path.join(code, "tools", "xfer_report.py")

    def add(sid, title, cmd, req=(), hours=0.05, kind="cmd", gpu=False, **extra):
        if kind == "eval":
            env = {"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv}
        elif gpu:
            env = {"PYTHONPATH": code, "EVAL_CODE": code, "EVAL_VENV": c.venv}
        else:
            env = {"PYTHONPATH": code, "CUDA_VISIBLE_DEVICES": ""}
        out.append(dict(id=sid, title=f"GOV-028 {title}", kind=kind, cwd=code, cmd=cmd, env=env, requires=list(req),
                        on_fail="continue", est_hours=hours, blocked=None, **extra))
        return sid

    def arms(sid, title, overlays, source_games, minutes, seeds, req, hours):
        cmd = [c.py, os.path.join(code, "tools/eval_runner.py"), "--root", sdir(sid), "--source-games", source_games,
               "--target-game", "doom", "--seeds", seeds, "--total-minutes", str(minutes), "--source-frac", "0.5"]
        for name, ov in overlays.items():
            cmd += ["--arm", f"{name}={os.path.join(code, ov)}"]
        cmd += ["--execute"]
        return add(sid, title, cmd, req, hours, kind="eval", root=sdir(sid))

    def q(argv):
        return " ".join(shlex.quote(x) for x in argv)

    # 1. suites, in a throwaway copy, with Freedoom linked in so the real-engine contracts run (they skip with a note otherwise)
    t = (f"T={shlex.quote(sdir(PREFIX + '_tests'))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(code)} \"$T\"; "
         f"[ -e \"$T/roms\" ] || ln -s /workspace/devai/roms \"$T/roms\"; cd \"$T\"; export PYTHONPATH=\"$T\" CUDA_VISIBLE_DEVICES=''")
    sh = "; ".join(f"echo === {x}; {py} {x} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for x in SUITES)
    tests = add(PREFIX + "_tests", "transfer A/B: the scenario, report, replay-fix, MEM and continuous-run suites, CPU, in a copy",
                ["bash", "-c", f"{t}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"], (), .08)

    # 2. the transfer A/B
    dry = arms(PREFIX + "_dryrun", f"transfer A/B, dry: the MEM arm, {DRY_MINUTES // 2} min on the three scenarios then "
               f"{DRY_MINUTES // 2} min on Doom with the same brain, one seed. Never evidence",
               {"xfer_mem": XFER_ARMS["xfer_mem"]}, SCENARIO_GAMES, DRY_MINUTES, "1", [tests], .95)
    g = sdir(PREFIX + "_dryrun")
    chk = add(PREFIX + "_dryrun_check", "transfer A/B, dry: the scenarios played, the whole brain moved, MEM-1 drew, MEM-1b crossed "
              "episode ends, the replay fix trained newer windows without splicing; a failure holds the A/B",
              ["bash", "-c", " && ".join((
                  q([c.py, tool, "check", "--glob", f"{g}/runs/xfer_mem_s*/results/source", "--needs", "readings,scenarios,nds,xep"]),
                  q([c.py, tool, "check", "--glob", f"{g}/runs/xfer_mem_s*/results/target", "--needs", "readings,nds,xep,fix,moved"])))],
              [dry], .01)
    ab = arms(PREFIX + "_ab", "transfer A/B: control, MEM-1 + MEM-1b, and an A/A twin (all with the replay fix and the portable "
              "brain); the same seeds 1-5 in every arm; 30 min on three ViZDoom scenarios then 30 min on Doom's held-out maps",
              XFER_ARMS, SCENARIO_GAMES, MINUTES, SEEDS, [chk], len(XFER_ARMS) * 5 * 1.1)
    add(PREFIX + "_report", "transfer A/B: section 3's predictions scored as written",
        [c.py, tool, "report", "--kind", "xfer", "--stage", sdir(PREFIX + "_ab"), "--out",
         os.path.join(sdir(PREFIX + "_report"), "report")], [ab], .01)

    # 3. the replay A/B (Amendment 3: the fix replaces the 256-row margin arm), after the transfer A/B in plan order
    seam = arms(SEAM + "_ab", "replay A/B: control (measuring splices), the replay fix (margin 256 + tail guard), the tail guard "
                "alone, and an A/A twin; 30 min source maps then 30 min held-out maps; seeds 1-5",
                SEAM_ARMS, "doom", MINUTES, SEEDS, [chk], len(SEAM_ARMS) * 5 * 1.1)
    add(SEAM + "_report", "replay A/B: section 4's predictions scored as written",
        [c.py, tool, "report", "--kind", "seam2", "--stage", sdir(SEAM + "_ab"), "--out",
         os.path.join(sdir(SEAM + "_report"), "report")], [seam], .01)

    # 4. the continuous run with MEM-1 + MEM-1b on (owner) and the fix by its instrument; a dry run of THAT overlay first
    run_tool = os.path.join(code, "tools", "continuous_run.py")
    rep_tool = os.path.join(code, "tools", "continuous_report.py")
    promote = add(CONT + "_promote", "the continuous run's switches by rule v2: MEM-1 + MEM-1b on (owner), the replay fix by its "
                  "instrument, cost and safety", [c.py, os.path.join(code, "tools", "promote_rule.py"), "--rule", "v2", "--seam2",
                                                  os.path.join(sdir(SEAM + "_report"), "report.json"), "--out", sdir(CONT + "_promote")],
                  ["cont_20261109_dryrun_check", SEAM + "_report"], .01)    # R-3: never before both A/Bs are scored
    ov = os.path.join(sdir(CONT + "_promote"), "overlay.yaml")
    d2 = add(CONT + "_dryrun2", f"continuous run, dry, with the promoted switches: one {DRY2_DAY_MINUTES}-min day and a "
             f"{DRY2_PROBE_MINUTES}-min held-out probe, real-time Doom. Never evidence",
             [c.py, run_tool, "--stage", sdir(CONT + "_dryrun2"), "--code", code, "--venv", c.venv, "--overlay", ov,
              "--days", "1", "--day-minutes", str(DRY2_DAY_MINUTES), "--probe-minutes", str(DRY2_PROBE_MINUTES)],
             [promote], 1.0, gpu=True)
    d2c = add(CONT + "_dryrun2_check", "continuous run, dry: every switch the rule turned on shows its effect, and the day and the "
              "probe read the world model; a failure holds the run",
              ["bash", "-c", " && ".join((
                  q([c.py, tool, "check", "--glob", f"{sdir(CONT + '_dryrun2')}/runs/*/results/*", "--decision",
                     os.path.join(sdir(CONT + "_promote"), "decision.json")]),
                  q([c.py, rep_tool, "--stage", sdir(CONT + "_dryrun2"), "--out",
                     os.path.join(sdir(CONT + "_dryrun2"), "progression"), "--check", "1"])))],
              [d2], .01)
    run = add(CONT + "_run", f"the continuous run: {DAYS} days on the source maps with MEM-1 + MEM-1b (and the replay fix if "
              f"promoted), a {PROBE_MINUTES}-min held-out probe of a brain copy after each day, weight snapshots to the CPU node, "
              "the progression report daily",
              [c.py, run_tool, "--stage", sdir(CONT + "_run"), "--code", code, "--venv", c.venv, "--overlay", ov,
               "--days", str(DAYS), "--day-minutes", str(DAY_MINUTES), "--probe-minutes", str(PROBE_MINUTES),
               "--push-file", str(root / "observer" / "node2_push.txt")],
              [d2c], DAYS * (DAY_MINUTES + PROBE_MINUTES + 10) / 60.0, gpu=True)
    add(CONT + "_report", "the continuous run's final progression report and checkpoints",
        [c.py, rep_tool, "--stage", sdir(CONT + "_run"), "--out", os.path.join(sdir(CONT + "_report"), "progression")], [run], .01)
    return out
