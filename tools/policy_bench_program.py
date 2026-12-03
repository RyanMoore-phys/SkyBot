#!/usr/bin/env python3
"""The stages of RES-015's first named items (owner, 2026-11-02). Registered by tools/campaign.py; pure, and import starts nothing.

Snapshot `pol_20261102_code`, immutable, parent `lrn_20261101_code_v2`; the graded stages run from revision 2, `pol_20261102_code_v2`, parent `pol_20261102_code` (ASS-013 section 18). The novelty stages (IMP-39 to IMP-43, GOV-021 section 17) run from revision 3, `pol_20261102_code_v3`, parent revision 2, and the long novelty stage from revision 4, `pol_20261102_code_v4`, parent revision 3 (its telemetry fix). Plan: GOV-021 section 16. Designs: RES-013 section 15. Predictions: ASS-027. Diagnostic arms: ADR-011 clause 3, brains discarded, never program
evidence. Short checks, then a dry run of every switch, and only then the long stages, so a defect costs about an hour and not fifty. Cheapest and most decisive first. Nothing here decides or promotes (ADR-010).

Every behaviour stage plays one map on all eight streams, built as a fresh control whose held-out list is that map, so the budget is one phase, read per map, with the crash rule of tools/eval_runner.py. Pay is the player's
own damage, not kills, because KILLCOUNT credits deaths the player did not cause (RES-015 PF-18). Weights chosen before any run: 20 damage, one weak enemy, is worth about a kill in `diag`.
"""
from __future__ import annotations

import copy
import os
import shlex
from pathlib import Path
from typing import Any, Dict, List

PREFIX = "pol_20261102"
SNAPSHOT_DIRECTORY = PREFIX + "_code"
OVERLAY_DIRECTORY = PREFIX + "_overlays"
# Revision 2 (owner, 2026-11-02): the dry run showed the aim bin reading the screen's left edge (ASS-013 section 18). The stages that read the fire grade
# and had not started run from this tree, which differs from the first only in that evaluator-only line, its test and this file. The rest stay on the first.
GRADED_SNAPSHOT_DIRECTORY = PREFIX + "_code_v2"
GRADED_STAGES = ("input", "bench_paid", "bench_floor", "understand_first", "understand_control")
GRADED_SUITES = ["tests/environments/_vizdoom_counters_smoke.py", "tests/_vizdoom_smoke.py", "tests/campaign/_policy_bench_program_smoke.py"]
# Revision 3 (owner, 2026-11-02): RES-015 IMP-39 to IMP-43, lives that build on each other. Its own tree and its own suites; stages before it are untouched.
NOVELTY_SNAPSHOT_DIRECTORY = PREFIX + "_code_v3"
NOVELTY_STAGES = ("nov_tests", "nov_dryrun", "nov_dryrun_check")
# Revision 4 (2026-11-02): revision 3's dry run ran, but its check failed because the summary lines were keyed on a counter the progress
# printer resets every segment, so they never printed (ASS-013 section 18). Fixed in this tree, which differs from revision 3 only in that
# counter, its contract and this file. Its own suites, dry run and check; `novelty`, which had not started, runs from here. Revision 3's
# stages keep their records.
NOVELTY_V4_SNAPSHOT_DIRECTORY = PREFIX + "_code_v4"
NOVELTY_V4_STAGES = ("nov_tests_v4", "nov_dryrun_v4", "nov_dryrun_check_v4")
# Revision 5 (2026-11-02): revision 4's dry run passed, but its surprise rule fired on 0 of about 1,000 probes. It read the imagination
# BONUS, which is clipped, so an 8x surprise reads like a 2x one, and which for a stream's first ~40 probes is raw / running max; the rule
# now reads the probe's unclipped uncertainty ratio, and the reward is unchanged (ASS-013 section 18). `novelty`, stopped 40 minutes into its
# first run, restarts from this tree behind a 20-minute surprise dry run that must spike. Revision 4's stages keep their records.
NOVELTY_V5_SNAPSHOT_DIRECTORY = PREFIX + "_code_v5"
NOVELTY_V5_STAGES = ("nov_tests_v5", "nov_dryrun_v5", "nov_dryrun_check_v5", "novelty")
NOVELTY_SUITES = ["tests/curiosity/_novelty_drive_smoke.py", "tests/policy/_policy_bench_smoke.py", "tests/policy/_policy_bench_loop_smoke.py", "tests/campaign/_policy_bench_program_smoke.py",
                  "tests/_config_keys_smoke.py", "tests/_no_engine_reward_smoke.py", "tests/_ppo_fixes_smoke.py", "tests/_realtime_credit_smoke.py", "tests/_vizdoom_smoke.py",
                  "tests/environments/_vizdoom_counters_smoke.py", "tests/ops/_diagnostic_arm_guard_smoke.py"]
# Paths as they are in the snapshot, whose tests are partly still flat (the imagination suite is grouped only in the working tree).
NOVELTY_V5_SUITES = NOVELTY_SUITES + ["tests/_imagination_curiosity_smoke.py", "tests/world_model/_truthful_imagination_smoke.py"]
# Revision 6 (owner, 2026-11-04): RES-015 IMP-44 to IMP-46. The agent's own prediction of its remaining life, the pain of its falling and the
# fear of a fall foreseen in imagination, all universal; and, for analysis only, how close each life came to the map's exit. Built on the arm
# the owner liked, persistent memory with the lifetime multiplier (`nov_lifelong`). After `report`, so the learner tests read first.
PAIN_SNAPSHOT_DIRECTORY = PREFIX + "_code_v6"
PAIN_STAGES = ("pain_tests", "pain_dryrun", "pain_dryrun_check", "pain")
PAIN_SUITES = NOVELTY_V5_SUITES + ["tests/curiosity/_life_value_smoke.py", "tests/environments/_doom_exit_track_smoke.py"]
PAIN_WEIGHT = 0.5     # a death costs about w * log(v(start) / (1 - g)) ~ 0.5 * 5.3 = 2.7, about half of a 50 s life's novelty pay (~0.02 x 275)
FEAR_WEIGHT = 0.1     # per decision per log unit of foreseen drop beyond the usual: about the pain's size per life if the drop is 0.1 on average
LIFE_SHIFT = 600      # decisions, about 110 s: longer than a typical life, so a shifted value comes from another moment, usually another life
LIVES = {"evaluator_life_summary": True}
PERSISTENT_CAPACITY = 20000      # views a stream remembers: about an hour of decisions, so nothing a run saw is forgotten within it
BEFORE_STAGE = "rssmfast_20261031_w3_screen"
DATA = "lrn_20261101_data/data.npz"
BASE_CHECKPOINTS = [f"lrn_20261101_rate_pilot/base_s{s}.pt" for s in (1, 2, 3)]
SUITES = ["tests/policy/_policy_bench_smoke.py", "tests/policy/_policy_bench_loop_smoke.py", "tests/environments/_vizdoom_counters_smoke.py", "tests/campaign/_policy_bench_program_smoke.py", "tests/ops/_diagnostic_arm_guard_smoke.py", "tests/policy/_split_half_smoke.py",
          "tests/world_model/_learning_ladder_smoke.py", "tests/_realtime_credit_smoke.py", "tests/_config_keys_smoke.py", "tests/_ppo_fixes_smoke.py", "tests/_vizdoom_smoke.py"]
TELEMETRY = {"split_half": True}
PAY = {"damage": 0.05, "items": 0.2, "exits": 10.0}
LABELS = {"evaluator_labels": True, "evaluator_action_grade": True}


def _overlay(mapname: str, diagnostic: Dict[str, Any] = None, paid: bool = False, policy: Dict[str, Any] = None, grade: bool = False) -> Dict[str, Any]:
    game: Dict[str, Any] = {"held_out_maps": [mapname]}
    if grade:
        game.update(LABELS)
    pol: Dict[str, Any] = {"telemetry": dict(TELEMETRY), **(policy or {})}
    if paid:
        game["diagnostic_reward"] = dict(PAY)
        pol.update(extrinsic_reward_weight=1.0, intrinsic_reward_weight=0.0)
    out: Dict[str, Any] = {"_games": {"doom": {"game": game}}, "policy": pol}
    if diagnostic is not None:
        out["diagnostic"] = {"enabled": True, **diagnostic}
    return out


def _nov(memory: str = "life", lifelong: bool = False, explore: Dict[str, Any] = None, mapname: str = "MAP01") -> Dict[str, Any]:
    """IMP-39 to IMP-42: an ordinary-reward arm (no diagnostic block, a fresh discarded root) that changes only how novelty is remembered,
    weighed and acted on, with the evaluator's per-life line on."""
    episodic: Dict[str, Any] = {"memory": memory}
    if memory == "persistent":
        episodic["capacity"] = PERSISTENT_CAPACITY
    cur: Dict[str, Any] = {"episodic": episodic}
    if lifelong:
        cur["lifelong"] = {"enabled": True}
    out: Dict[str, Any] = {"_games": {"doom": {"game": {"held_out_maps": [mapname], **LIVES}}}, "policy": {"telemetry": dict(TELEMETRY)}, "curiosity": cur}
    if explore:
        out["explore"] = dict(explore)
    return out


def _pain(pain: float = 0.0, fear: float = 0.0, shift: int = 0, fear_shift: int = 0) -> Dict[str, Any]:
    """IMP-44/45 on `nov_lifelong`: the life value always trains (a measurement at weight 0); pain and fear and their shifted controls on top."""
    out = _nov("persistent", lifelong=True)
    lv: Dict[str, Any] = {"enabled": True}
    for k, v in (("pain_weight", pain), ("fear_weight", fear), ("shift", shift), ("fear_shift", fear_shift)):
        if v:
            lv[k] = v
    out["life_value"] = lv
    return out


def _mix(label, weights=None):
    d = {"label": label, "random_policy": True}
    if weights:
        d["action_weights"] = dict(weights)
    return d


NO_FIRE = {5: 0.0, 6: 0.0}
OVERLAYS: Dict[str, Dict[str, Any]] = {
    # IMP-07: are the kills the agent's? With firing removed, they cannot be.
    "k32_fire": _overlay("MAP32", _mix("k32_fire")), "k32_nofire": _overlay("MAP32", _mix("k32_nofire", NO_FIRE)),
    "k01_fire": _overlay("MAP01", _mix("k01_fire")), "k01_nofire": _overlay("MAP01", _mix("k01_nofire", NO_FIRE)),
    # IMP-08: can the normal reward be climbed by any state-blind preference? `still` is the control: if it earns the same, the pay does not depend on acting at all.
    "mix_uniform": _overlay("MAP01", _mix("mix_uniform")), "mix_walk": _overlay("MAP01", _mix("mix_walk", {1: 6.0, 12: 6.0})), "mix_turnwalk": _overlay("MAP01", _mix("mix_turnwalk", {10: 6.0, 11: 6.0})),
    "mix_fire": _overlay("MAP01", _mix("mix_fire", {5: 6.0, 6: 6.0})), "mix_still": _overlay("MAP01", _mix("mix_still", {0: 12.0})),
    # IMP-03: what does an update do with no signal in it?
    "null_real": _overlay("MAP01"), "null_shuffled": _overlay("MAP01", {"label": "null_shuffled", "shuffle_advantages": True}),
    # IMP-10: what does the policy read? Paid, because that is the arm with a clear signal to find.
    "in_sample": _overlay("MAP01", {"label": "in_sample"}, paid=True, grade=True), "in_h": _overlay("MAP01", {"label": "in_h"}, paid=True, grade=True, policy={"input": "h"}),
    "in_probs": _overlay("MAP01", {"label": "in_probs"}, paid=True, grade=True, policy={"input": "probs"}),
    # IMP-05: does the paid agent keep rising, and does it aim?
    "bench_paid": _overlay("MAP01", {"label": "bench_paid"}, paid=True, grade=True), "bench_floor": _overlay("MAP01", _mix("bench_floor"), grade=True),
    # IMP-09: the owner's hypothesis. Does a world model two hours older make the same learner, on either reward, learn faster?
    "wu_paid": _overlay("MAP01", {"label": "wu_paid", "warmup_updates": 30}, paid=True, grade=True), "wu_norm": _overlay("MAP01", {"label": "wu_norm", "warmup_updates": 30}, grade=True),
    "norm_fresh": _overlay("MAP01", grade=True),
    # Every switch, once, briefly.
    "dry_weights": _overlay("MAP32", _mix("dry_weights", NO_FIRE)), "dry_shuffle": _overlay("MAP01", {"label": "dry_shuffle", "shuffle_advantages": True}),
    "dry_h": _overlay("MAP01", {"label": "dry_h"}, paid=True, grade=True, policy={"input": "h"}), "dry_probs": _overlay("MAP01", {"label": "dry_probs"}, paid=True, grade=True, policy={"input": "probs"}),
    "dry_warmup": _overlay("MAP01", {"label": "dry_warmup", "warmup_updates": 1}, grade=True),
    # IMP-39 to IMP-42, the owner's "lives that build on each other". One difference from the arm above it, except where stated.
    "nov_life": _nov(),                                                                   # today's rule: this life's novelty only
    "nov_persist": _nov("persistent"),                                                    # IMP-39: the memory outlives the life
    "nov_lifelong_only": _nov("life", lifelong=True),                                     # IMP-40 alone, against nov_life
    "nov_lifelong": _nov("persistent", lifelong=True),                                    # IMP-40 on IMP-39: NGU's product of both terms
    "nov_bored": _nov("persistent", True, {"mode": "boredom", "trigger": "act"}),         # IMP-41: stuck -> curious -> try things
    "nov_bored_shift": _nov("persistent", True, {"mode": "boredom", "trigger": "shifted"}),    # its control: same randomness, unrelated timing
    "nov_surprise": _nov("persistent", True, {"mode": "surprise", "trigger": "act"}),      # IMP-42: imagination spike -> near-random burst
    "nov_surprise_shift": _nov("persistent", True, {"mode": "surprise", "trigger": "shifted"}),
    "nov_dry_life": _nov(), "nov_dry_bored": _nov("persistent", True, {"mode": "boredom", "trigger": "act"}),
    "nov_dry_surprise_shift": _nov("persistent", True, {"mode": "surprise", "trigger": "shifted"}),
    "nov_dry_surprise": _nov("persistent", True, {"mode": "surprise", "trigger": "act"}),     # revision 5: the rule must fire and act
    # IMP-44 to IMP-46 (owner, 2026-11-04). One difference from the arm named in each comment.
    "lv_base": _pain(),                                                                    # nov_lifelong + the life value as a measurement
    "lv_pain": _pain(PAIN_WEIGHT),                                                         # IMP-44: pain, against lv_base
    "lv_pain_shift": _pain(PAIN_WEIGHT, shift=LIFE_SHIFT),                                 # its control: the same pain, 600 decisions late
    "lv_fear": _pain(PAIN_WEIGHT, FEAR_WEIGHT),                                            # IMP-45: fear on pain, against lv_pain (T2)
    "lv_fear_shift": _pain(PAIN_WEIGHT, FEAR_WEIGHT, fear_shift=LIFE_SHIFT),               # its control: real pain, the same fear late
    "lv_dry_base": _pain(), "lv_dry_fear": _pain(PAIN_WEIGHT, FEAR_WEIGHT),
    "lv_dry_shift": _pain(PAIN_WEIGHT, FEAR_WEIGHT, shift=LIFE_SHIFT, fear_shift=LIFE_SHIFT),  # both controls' delay, once
}
PAIN_ARMS = ["lv_base", "lv_pain", "lv_pain_shift", "lv_fear", "lv_fear_shift"]
# Each asks for the effect: the head trained and was scored on finished lives, pain and fear were paid (or not), the delay is the one asked
# for, and the life lines carry the exit distances. 20 minutes: the warm-up is 25,000 trained transitions, about 5 minutes.
PAIN_DRY_CHECKS = ["lv_dry_base:life,persist,lifelong,life_value,no_pain,exit", "lv_dry_fear:life,life_value,pain,fear,exit,shift=0,fear_shift=0",
                   "lv_dry_shift:life,life_value,pain,fear,exit,shift=600,fear_shift=600"]
NOV_ARMS = ["nov_life", "nov_persist", "nov_lifelong_only", "nov_lifelong", "nov_bored", "nov_bored_shift", "nov_surprise", "nov_surprise_shift"]
# A surprise burst needs an imagination spike, and imagination pays nothing while the world model is still learning fast, so in 14 minutes the
# surprise arm is only required to run its drive; the boredom arm must actually explore and weight its rows.
NOV_DRY_CHECKS = ["nov_dry_life:life", "nov_dry_bored:life,persist,lifelong,explore=boredom,trigger=act,weighted", "nov_dry_surprise_shift:life,persist,lifelong,drive=surprise,trigger=shifted"]
# Revision 5: 20 minutes, because the ratio exists from a stream's 40th probe (its baseline) and the rule judges from its 20th ratio, at about 7
# probes a minute per stream; a spike, a burst that acted and weighted PPO rows are all required.
NOV_DRY_CHECKS_V5 = ["nov_dry_surprise:life,persist,lifelong,explore=surprise,trigger=act,weighted,spiked"]
DRY_CHECKS = ["dry_weights:no_fire", "dry_shuffle:telemetry", "dry_h:telemetry,input=h,grade,paid", "dry_probs:telemetry,input=probs,grade,paid", "dry_warmup:telemetry,grade,late_policy"]


def stages(c) -> List[Dict[str, Any]]:
    root = Path(c.root)
    code = str(root / SNAPSHOT_DIRECTORY)
    graded = str(root / GRADED_SNAPSHOT_DIRECTORY)
    novelty = str(root / NOVELTY_SNAPSHOT_DIRECTORY)
    novelty4 = str(root / NOVELTY_V4_SNAPSHOT_DIRECTORY)
    novelty5 = str(root / NOVELTY_V5_SNAPSHOT_DIRECTORY)
    pain6 = str(root / PAIN_SNAPSHOT_DIRECTORY)
    overlays = root / OVERLAY_DIRECTORY
    stage_root = Path(c.stages)
    sdir = lambda s: str(stage_root / f"{PREFIX}_{s}")  # noqa: E731
    py = shlex.quote(c.py)
    env = {"PYTHONPATH": code}
    tool = os.path.join(code, "tools/policy_bench.py")
    out: List[Dict[str, Any]] = []

    def add(suffix, title, cmd, req=(), hours=0.05, kind="cmd", tree=code, **extra):
        sid = f"{PREFIX}_{suffix}"
        out.append(dict(id=sid, title=f"RES-015 {title}", kind=kind, cwd=tree, cmd=cmd, env=dict(env, PYTHONPATH=tree, **extra.pop("env", {})), requires=list(req), on_fail="continue", est_hours=hours, blocked=None, **extra))
        return sid

    def arms(suffix, title, names, minutes, seeds, req):
        """Each arm a fresh control: one phase of `minutes` on its one map, seeds interleaved by tools/eval_runner.py."""
        tree = graded if suffix in GRADED_STAGES else (novelty if suffix in NOVELTY_STAGES else (novelty4 if suffix in NOVELTY_V4_STAGES else
                                                                                                  (novelty5 if suffix in NOVELTY_V5_STAGES else
                                                                                                   (pain6 if suffix in PAIN_STAGES else code))))
        if suffix in GRADED_STAGES:
            req = list(req) + [graded_tests]
        cmd = [c.py, os.path.join(tree, "tools/eval_runner.py"), "--root", sdir(suffix), "--source-games", "doom", "--target-game", "doom", "--seeds", seeds,
               "--total-minutes", str(2 * minutes), "--source-frac", "0.5"]
        for name in names:
            cmd += ["--arm", f"{name}={overlays / (name + '.yaml')}", "--fresh-control", name]
        cmd += ["--execute"]
        hours = len(names) * len(seeds.split(",")) * minutes / 60.0
        return add(suffix, title, cmd, req, hours, kind="eval", tree=tree, root=sdir(suffix), env={"EVAL_CODE": tree, "EVAL_VENV": c.venv})

    def novelty_block(after_req):
        """IMP-39 to IMP-43: own suites in a copy of revision 3, a 14-minute dry run whose check holds the long stage, then 8 arms x 3 seeds x 1 hour."""
        t = add("nov_tests", "IMP-39 to IMP-43 suites in revision 3's own tree", suites("nov_tests", novelty, NOVELTY_SUITES), (), .1, tree=novelty)
        d = arms("nov_dryrun", "IMP-39 to IMP-43: each new switch in the real trainer for 14 minutes. Never evidence", ["nov_dry_life", "nov_dry_bored", "nov_dry_surprise_shift"], 14, "1", [t])
        add("nov_dryrun_check", "each novelty dry arm logged what its switches should produce; a failure holds the long stage",
            [c.py, os.path.join(novelty, "tools/policy_bench.py"), "check", "--stage", sdir("nov_dryrun")] + [x for a in NOV_DRY_CHECKS for x in ("--arm", a)], [d], .01, tree=novelty)
        # Revision 4: the same suites, dry run and check from the fixed tree; the long stage waits for this check, not revision 3's.
        t4 = add("nov_tests_v4", "IMP-39 to IMP-43 suites in revision 4's own tree", suites("nov_tests_v4", novelty4, NOVELTY_SUITES), (), .1, tree=novelty4)
        d4 = arms("nov_dryrun_v4", "IMP-39 to IMP-43, revision 4: each new switch in the real trainer for 14 minutes. Never evidence",
                  ["nov_dry_life", "nov_dry_bored", "nov_dry_surprise_shift"], 14, "1", [t4])
        g = add("nov_dryrun_check_v4", "revision 4: each novelty dry arm logged what its switches should produce; a failure holds the long stage",
                [c.py, os.path.join(novelty4, "tools/policy_bench.py"), "check", "--stage", sdir("nov_dryrun_v4")] + [x for a in NOV_DRY_CHECKS for x in ("--arm", a)], [d4], .01, tree=novelty4)
        # Revision 5: the surprise rule reads the unclipped ratio. Its suites, a 20-minute surprise dry run that must spike, then `novelty` from this tree.
        t5 = add("nov_tests_v5", "IMP-39 to IMP-43 suites in revision 5's own tree", suites("nov_tests_v5", novelty5, NOVELTY_V5_SUITES), [g], .1, tree=novelty5)
        d5 = arms("nov_dryrun_v5", "IMP-42, revision 5: the surprise rule on the unclipped ratio in the real trainer for 20 minutes. Never evidence",
                  ["nov_dry_surprise"], 20, "1", [t5])
        g = add("nov_dryrun_check_v5", "revision 5: the surprise dry arm spiked, explored and weighted its rows; a failure holds the long stage",
                [c.py, os.path.join(novelty5, "tools/policy_bench.py"), "check", "--stage", sdir("nov_dryrun_v5")] + [x for a in NOV_DRY_CHECKS_V5 for x in ("--arm", a)], [d5], .01, tree=novelty5)
        return arms("novelty", "IMP-39 to IMP-42: do lives build on each other? Life or persistent memory, lifetime familiarity, boredom and surprise exploration with their "
                    "time-shifted controls. Ordinary reward, fresh discarded roots", NOV_ARMS, 60, "1,2,3", [g] + list(after_req))

    # Suites in a throwaway copy of the snapshot: a suite that writes a file must not touch the immutable tree (ASS-026 RX-20).
    def suites(suffix, src, names):
        sh = "; ".join(f"echo === {t}; {py} {t} 2>&1 | tail -40; [ ${{PIPESTATUS[0]}} -eq 0 ] || rc=1" for t in names)
        tree = f"T={shlex.quote(sdir(suffix))}/tree; rm -rf \"$T\"; mkdir -p \"$(dirname \"$T\")\"; cp -a {shlex.quote(src)} \"$T\"; cd \"$T\"; export PYTHONPATH=\"$T\""
        return ["bash", "-c", f"{tree}; rc=0; {sh}; cd /; rm -rf \"$T\"; exit $rc"]

    tests = add("tests", "suites of IMP-01, 02, 03, 04, 05, 06, 07, 08, 09, 10 and those they touch", suites("tests", code, SUITES), hours=.1)
    add("rescore", "IMP-06: every kept A/B, per map and within budget, against the same map's A/A noise. Reads logs only",
        [c.py, tool, "rescore", "--campaign", str(stage_root), "--aa", os.path.join(c.ab00_root, "runs"), "--out", os.path.join(sdir("rescore"), "rescore")], [tests], .1)
    add("read_diag", "IMP-06: `lrn_20261101_diag` per map and within budget", [c.py, tool, "read", "--stage", str(stage_root / "lrn_20261101_diag"), "--out", os.path.join(sdir("read_diag"), "diag")], [tests], .02)
    add("acting_input", "IMP-04: what the policy reads against what the probes have been reading, on the rate pilot's base checkpoints",
        [c.py, os.path.join(code, "tools/learning_ladder.py"), "acting", "--data", str(stage_root / DATA), "--out", os.path.join(sdir("acting_input"), "acting.json")] + [x for p in BASE_CHECKPOINTS for x in ("--checkpoint", str(stage_root / p))], [tests], .3)
    dry = arms("dryrun", "every new switch in the real trainer for 14 minutes, long enough for a held-back policy's first update. Never evidence", [n for n in OVERLAYS if n.startswith("dry_")], 14, "1", [tests])
    gate = add("dryrun_check", "each dry arm logged what its switch should produce; a failure here holds every long stage", [c.py, tool, "check", "--stage", sdir("dryrun")] + [x for a in DRY_CHECKS for x in ("--arm", a)], [dry], .01)
    long_req = [gate]
    graded_tests = add("tests_v2", "revision 2's suites, in its own tree: the aim bin's fix, the engine suite and this program", suites("tests_v2", graded, GRADED_SUITES), long_req, .05, tree=graded)
    kills = arms("kills", "IMP-07: uniform policy with and without firing, on MAP32 and MAP01. DIAGNOSTIC", ["k32_fire", "k32_nofire", "k01_fire", "k01_nofire"], 15, "1,2", long_req)
    mixes = arms("mixes", "IMP-08: income under fixed action mixes. DIAGNOSTIC", ["mix_uniform", "mix_walk", "mix_turnwalk", "mix_fire", "mix_still"], 20, "1,2", long_req)
    null = arms("null", "IMP-03: PPO on shuffled advantages beside the real thing. DIAGNOSTIC", ["null_real", "null_shuffled"], 40, "1,2,3", long_req)
    nov = novelty_block([])
    inp = arms("input", "IMP-10: policy input, sampled prior against h alone and prior probabilities, paid. DIAGNOSTIC", ["in_sample", "in_h", "in_probs"], 60, "1,2,3", long_req)
    paid = arms("bench_paid", "IMP-05: paid agent for 4 hours, on damage and items. DIAGNOSTIC", ["bench_paid"], 240, "1,2,3", long_req)
    floor = arms("bench_floor", "IMP-05: uniform floor for 2 hours beside it. DIAGNOSTIC", ["bench_floor"], 120, "1,2,3", long_req)
    first = arms("understand_first", "IMP-09: two hours of world-model training under uniform play, then the policy starts: paid and normal reward. DIAGNOSTIC", ["wu_paid", "wu_norm"], 180, "1,2,3", long_req)
    fresh = arms("understand_control", "IMP-09: the normal reward's control, from a fresh brain", ["norm_fresh"], 60, "1,2,3", long_req)
    done = [kills, mixes, null, nov, inp, paid, floor, first, fresh]
    report = add("report", "all of the above, read per map and within budget", [c.py, tool, "read", "--out", os.path.join(sdir("report"), "report")] + [x for s in done for x in ("--stage", str(stage_root / s))], done, .05)
    # IMP-44 to IMP-46 (owner, 2026-11-04): after the report, in revision 6's tree, behind its own suites and a dry run that must show each effect.
    t6 = add("pain_tests", "IMP-44 to IMP-46 suites in revision 6's own tree", suites("pain_tests", pain6, PAIN_SUITES), [report], .1, tree=pain6)
    d6 = arms("pain_dryrun", "IMP-44 to IMP-46: the life value, pain, fear and both controls' delay in the real trainer for 20 minutes. Never evidence",
              ["lv_dry_base", "lv_dry_fear", "lv_dry_shift"], 20, "1", [t6])
    g6 = add("pain_dryrun_check", "each life-value dry arm trained, was scored, paid what it should and logged the exit; a failure holds the long stage",
             [c.py, os.path.join(pain6, "tools/policy_bench.py"), "check", "--stage", sdir("pain_dryrun")] + [x for a in PAIN_DRY_CHECKS for x in ("--arm", a)], [d6], .01, tree=pain6)
    arms("pain", "IMP-44 to IMP-46: does the agent's own predicted life, as pain and as imagined fear, change how it lives? With time-shifted "
         "controls. Ordinary reward, fresh discarded roots", PAIN_ARMS, 60, "1,2,3", [g6])
    return out


def overlay_files() -> Dict[str, Dict[str, Any]]:
    return {name + ".yaml": copy.deepcopy(value) for name, value in OVERLAYS.items()}
