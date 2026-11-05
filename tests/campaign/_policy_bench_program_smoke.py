"""RES-015's stages: registered, ordered, guarded, and unable to spend a long stage before a dry run has shown each switch working.

Run: PYTHONPATH=. python tests/campaign/_policy_bench_program_smoke.py
"""
import importlib.util
import os
import sys
import tempfile
import unittest
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
warnings.filterwarnings("ignore")

from types import SimpleNamespace

import yaml

import policy_bench_program as P
from developmental_ai.core.diagnostic import check
from developmental_ai.environments.data_diversity import configure_stream


def cfg():
    return SimpleNamespace(root="/c", stages="/c/stages", py="/v/bin/python", venv="/v", ab00_root="/ab00")


def sid(s):
    return f"{P.PREFIX}_{s}"


class Program(unittest.TestCase):
    def setUp(self):
        self.st = {s["id"]: s for s in P.stages(cfg())}

    def test_every_long_stage_waits_for_the_dry_runs_verdict(self):
        for s in ("kills", "mixes", "null"):
            self.assertEqual(self.st[sid(s)]["requires"], [sid("dryrun_check")], s)
        for s in P.GRADED_STAGES:
            self.assertEqual(self.st[sid(s)]["requires"], [sid("dryrun_check"), sid("tests_v2")], s)
        self.assertEqual(self.st[sid("tests_v2")]["requires"], [sid("dryrun_check")])
        self.assertEqual(self.st[sid("dryrun_check")]["requires"], [sid("dryrun")])
        self.assertEqual(self.st[sid("dryrun")]["requires"], [sid("tests")])

    def test_revision_2_runs_only_the_graded_stages_that_had_not_started(self):
        """The aim bin read the left edge in the first tree (ASS-013 section 18). Stages that do not read the grade, or had begun, keep the first tree."""
        v1, v2, v3 = "/c/" + P.SNAPSHOT_DIRECTORY, "/c/" + P.GRADED_SNAPSHOT_DIRECTORY, "/c/" + P.NOVELTY_SNAPSHOT_DIRECTORY
        v4, v5 = "/c/" + P.NOVELTY_V4_SNAPSHOT_DIRECTORY, "/c/" + P.NOVELTY_V5_SNAPSHOT_DIRECTORY
        v6 = "/c/" + P.PAIN_SNAPSHOT_DIRECTORY
        for k, s in self.st.items():
            suffix = k[len(P.PREFIX) + 1:]
            want = v2 if suffix in P.GRADED_STAGES + ("tests_v2",) else (v3 if suffix in P.NOVELTY_STAGES else (v4 if suffix in P.NOVELTY_V4_STAGES else
                                                                                                               (v5 if suffix in P.NOVELTY_V5_STAGES else
                                                                                                                (v6 if suffix in P.PAIN_STAGES else v1))))
            self.assertEqual((s["cwd"], s["env"]["PYTHONPATH"]), (want, want), k)
            if s["kind"] == "eval":
                self.assertEqual(s["env"]["EVAL_CODE"], want, k)
                self.assertTrue(s["cmd"][1].startswith(want + "/"), k)
        graded = {n for k in P.GRADED_STAGES for n in [c[i + 1].split("=")[0] for c in [self.st[sid(k)]["cmd"]] for i, x in enumerate(c) if x == "--arm"]}
        self.assertTrue(all(P.OVERLAYS[n]["_games"]["doom"]["game"].get("evaluator_action_grade") for n in graded) and len(graded) == 8, graded)
        for k in ("kills", "mixes", "null"):
            for i, x in enumerate(self.st[sid(k)]["cmd"]):
                if x == "--arm":
                    self.assertNotIn("evaluator_action_grade", P.OVERLAYS[self.st[sid(k)]["cmd"][i + 1].split("=")[0]]["_games"]["doom"]["game"])
        self.assertIn("tests/environments/_vizdoom_counters_smoke.py", " ".join(self.st[sid("tests_v2")]["cmd"]))

    def test_revision_3_novelty_stages_are_gated_and_shaped_as_planned(self):
        """IMP-39 to IMP-43 (RES-015, owner 2026-11-02): own suites, a dry run that holds the long stage, 8 arms x 3 seeds x 1 hour, read by the report."""
        st = self.st
        self.assertEqual(st[sid("nov_dryrun")]["requires"], [sid("nov_tests")])
        self.assertEqual(st[sid("nov_dryrun_check")]["requires"], [sid("nov_dryrun")])
        self.assertEqual(st[sid("nov_dryrun_v4")]["requires"], [sid("nov_tests_v4")])
        self.assertEqual(st[sid("nov_dryrun_check_v4")]["requires"], [sid("nov_dryrun_v4")])
        # revision 4: revision 3's check failed on a telemetry defect; revision 5: revision 4's surprise rule never fired
        self.assertEqual(st[sid("nov_tests_v5")]["requires"], [sid("nov_dryrun_check_v4")])
        self.assertEqual(st[sid("nov_dryrun_v5")]["requires"], [sid("nov_tests_v5")])
        self.assertEqual(st[sid("nov_dryrun_check_v5")]["requires"], [sid("nov_dryrun_v5")])
        self.assertEqual(st[sid("novelty")]["requires"], [sid("nov_dryrun_check_v5")])
        d5 = st[sid("nov_dryrun_v5")]["cmd"]
        self.assertEqual([d5[i + 1].split("=")[0] for i, x in enumerate(d5) if x == "--arm"], ["nov_dry_surprise"])
        self.assertEqual(st[sid("nov_dryrun_v5")]["est_hours"], 20 / 60)
        self.assertIn("spiked", " ".join(st[sid("nov_dryrun_check_v5")]["cmd"]))
        self.assertEqual(P.OVERLAYS["nov_dry_surprise"], P.OVERLAYS["nov_surprise"])           # the dry arm is the long arm, briefly
        self.assertIn("tests/_imagination_curiosity_smoke.py", " ".join(st[sid("nov_tests_v5")]["cmd"]))   # the snapshot's flat path
        d3, d4 = st[sid("nov_dryrun")]["cmd"], st[sid("nov_dryrun_v4")]["cmd"]
        self.assertEqual([x for x in d3 if "=" in x], [x for x in d4 if "=" in x])         # the same dry arms and overlays
        self.assertNotEqual(st[sid("nov_dryrun")]["root"], st[sid("nov_dryrun_v4")]["root"])
        self.assertIn(sid("nov_dryrun_v4"), " ".join(st[sid("nov_dryrun_check_v4")]["cmd"]))
        self.assertEqual(st[sid("novelty")]["est_hours"], 24.0)
        self.assertEqual(st[sid("nov_dryrun")]["est_hours"], 3 * 14 / 60)
        self.assertIn(sid("novelty"), st[sid("report")]["requires"])
        c = st[sid("novelty")]["cmd"]
        self.assertEqual([c[i + 1].split("=")[0] for i, x in enumerate(c) if x == "--arm"], P.NOV_ARMS)
        self.assertEqual(c[c.index("--seeds") + 1], "1,2,3")
        self.assertIn("tests/curiosity/_novelty_drive_smoke.py", " ".join(st[sid("nov_tests")]["cmd"]))
        order = [s["id"] for s in P.stages(cfg())]
        self.assertLess(order.index(sid("null")), order.index(sid("novelty")))
        self.assertLess(order.index(sid("novelty")), order.index(sid("input")))

    def test_revision_6_life_value_stages_come_after_the_report_and_are_gated(self):
        """IMP-44 to IMP-46 (RES-015, owner 2026-11-04): own suites after the report, a 20-minute dry run whose check asks for each effect, then 5 arms x 3 seeds x 1 hour."""
        st = self.st
        self.assertEqual(st[sid("pain_tests")]["requires"], [sid("report")])
        self.assertEqual(st[sid("pain_dryrun")]["requires"], [sid("pain_tests")])
        self.assertEqual(st[sid("pain_dryrun_check")]["requires"], [sid("pain_dryrun")])
        self.assertEqual(st[sid("pain")]["requires"], [sid("pain_dryrun_check")])
        self.assertEqual((st[sid("pain_dryrun")]["est_hours"], st[sid("pain")]["est_hours"]), (1.0, 15.0))
        c = st[sid("pain")]["cmd"]
        self.assertEqual([c[i + 1].split("=")[0] for i, x in enumerate(c) if x == "--arm"], P.PAIN_ARMS)
        self.assertEqual(c[c.index("--seeds") + 1], "1,2,3")
        chk = " ".join(st[sid("pain_dryrun_check")]["cmd"])
        for key in ("life_value", "no_pain", "pain", "fear", "exit", "shift=600", "fear_shift=600"):
            self.assertIn(key, chk)
        tests = " ".join(st[sid("pain_tests")]["cmd"])
        self.assertIn("tests/curiosity/_life_value_smoke.py", tests)
        self.assertIn("tests/environments/_doom_exit_track_smoke.py", tests)
        order = [s["id"] for s in P.stages(cfg())]
        self.assertLess(order.index(sid("report")), order.index(sid("pain_tests")))
        self.assertNotIn(sid("pain"), st[sid("report")]["requires"], "the report reads the queued learner tests; the pain stage reads after")
        O = P.OVERLAYS

        def lv(name):
            return {k: v for k, v in O[name]["life_value"].items()}
        base = {k: v for k, v in O["lv_base"].items() if k != "life_value"}
        for n in P.PAIN_ARMS + ["lv_dry_base", "lv_dry_fear", "lv_dry_shift"]:
            self.assertEqual({k: v for k, v in O[n].items() if k != "life_value"}, base, "every arm is nov_lifelong underneath")
            self.assertNotIn("diagnostic", O[n])
        self.assertEqual({k: v for k, v in O["lv_base"].items() if k != "life_value"}, O["nov_lifelong"])
        for a, b, d in (("lv_pain", "lv_base", {"pain_weight": P.PAIN_WEIGHT}), ("lv_pain_shift", "lv_pain", {"shift": P.LIFE_SHIFT}),
                        ("lv_fear", "lv_pain", {"fear_weight": P.FEAR_WEIGHT}), ("lv_fear_shift", "lv_fear", {"fear_shift": P.LIFE_SHIFT})):
            self.assertEqual({k: v for k, v in lv(a).items() if lv(b).get(k) != v}, d, (a, b))
            self.assertEqual(set(lv(b)) - set(lv(a)), set(), (a, b))
        self.assertEqual(O["lv_dry_fear"], O["lv_fear"])

    def test_each_novelty_comparison_changes_one_thing(self):
        O = P.OVERLAYS

        def flat(name):
            ov = O[name]
            return {"memory": ov["curiosity"]["episodic"]["memory"], "lifelong": "lifelong" in ov["curiosity"], **{f"x_{k}": v for k, v in (ov.get("explore") or {}).items()}}

        def diff(a, b):
            fa, fb = flat(a), flat(b)
            return {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
        for a, b, d in (("nov_persist", "nov_life", {"memory"}), ("nov_lifelong_only", "nov_life", {"lifelong"}), ("nov_lifelong", "nov_persist", {"lifelong"}),
                        ("nov_bored", "nov_bored_shift", {"x_trigger"}), ("nov_surprise", "nov_surprise_shift", {"x_trigger"}),
                        ("nov_bored", "nov_lifelong", {"x_mode", "x_trigger"}), ("nov_surprise", "nov_lifelong", {"x_mode", "x_trigger"})):
            self.assertEqual(diff(a, b), d, (a, b))
        for n in P.NOV_ARMS:
            g = O[n]["_games"]["doom"]["game"]
            self.assertEqual((g["held_out_maps"], g["evaluator_life_summary"]), (["MAP01"], True), n)
            self.assertNotIn("diagnostic", O[n], "ordinary reward: what these arms learn is learned, never paid by the evaluator")
            self.assertNotIn("diagnostic_reward", g, n)
        self.assertEqual(O["nov_persist"]["curiosity"]["episodic"]["capacity"], P.PERSISTENT_CAPACITY)

    def test_the_cheap_questions_come_first(self):
        order = [s["id"] for s in P.stages(cfg())]
        for a, b in (("tests", "rescore"), ("rescore", "dryrun"), ("kills", "mixes"), ("mixes", "null"), ("null", "input"), ("input", "bench_paid"), ("bench_floor", "understand_first")):
            self.assertLess(order.index(sid(a)), order.index(sid(b)), (a, b))

    def test_hours_are_what_the_plan_says(self):
        h = {k[len(P.PREFIX) + 1:]: s["est_hours"] for k, s in self.st.items()}
        self.assertEqual((h["kills"], h["null"], h["input"], h["bench_paid"], h["bench_floor"], h["understand_first"], h["understand_control"]), (2.0, 4.0, 9.0, 12.0, 6.0, 18.0, 3.0))
        self.assertLess(abs(h["mixes"] - 10 / 3), 1e-9)

    def test_every_behaviour_arm_is_a_fresh_control_on_a_budget_of_one_phase(self):
        for s in self.st.values():
            if s["kind"] == "eval":
                c = s["cmd"]
                arms = [c[i + 1].split("=")[0] for i, x in enumerate(c) if x == "--arm"]
                self.assertEqual(arms, [c[i + 1] for i, x in enumerate(c) if x == "--fresh-control"])
                self.assertEqual(c[c.index("--source-frac") + 1], "0.5")
                self.assertTrue(set(arms) <= set(P.OVERLAYS), arms)

    def test_nothing_is_read_from_outside_the_stage_list_but_kept_data(self):
        self.assertIn("--data", self.st[sid("acting_input")]["cmd"])
        self.assertIn("/ab00/runs", self.st[sid("rescore")]["cmd"])


class Overlays(unittest.TestCase):
    def test_they_survive_yaml(self):
        for name, ov in P.overlay_files().items():
            self.assertEqual(yaml.safe_load(yaml.safe_dump(ov, sort_keys=False)), ov, name)

    def test_every_arm_with_evaluator_pay_or_a_diagnostic_policy_passes_the_guard(self):
        with tempfile.TemporaryDirectory() as td:
            for name, ov in P.OVERLAYS.items():
                merged = {k: v for k, v in ov.items() if k != "_games"}
                merged["games"] = ov["_games"]
                self.assertEqual(check(merged, os.path.join(td, name), cwd=td, live_roots=()), "diagnostic" in ov, name)

    def test_pay_is_the_players_own_never_kills(self):
        paid = [n for n, ov in P.OVERLAYS.items() if ov["_games"]["doom"]["game"].get("diagnostic_reward")]
        self.assertEqual(sorted(paid), sorted(["in_sample", "in_h", "in_probs", "bench_paid", "wu_paid", "dry_h", "dry_probs"]))
        for n in paid:
            self.assertNotIn("kills", P.OVERLAYS[n]["_games"]["doom"]["game"]["diagnostic_reward"])
            self.assertEqual(P.OVERLAYS[n]["policy"]["intrinsic_reward_weight"], 0.0)
            self.assertEqual(P.OVERLAYS[n]["policy"]["extrinsic_reward_weight"], 1.0)

    def test_a_normal_arm_has_no_diagnostic_block_and_keeps_its_kept_brain_rule(self):
        for n in ("null_real", "norm_fresh"):
            self.assertNotIn("diagnostic", P.OVERLAYS[n])
            self.assertNotIn("diagnostic_reward", P.OVERLAYS[n]["_games"]["doom"]["game"])

    def test_one_difference_per_comparison(self):
        def diff(a, b):
            ga, gb = P.OVERLAYS[a]["_games"]["doom"]["game"], P.OVERLAYS[b]["_games"]["doom"]["game"]
            return ga == gb, {k: v for k, v in P.OVERLAYS[a]["policy"].items() if P.OVERLAYS[b]["policy"].get(k) != v}
        self.assertEqual(diff("in_h", "in_sample"), (True, {"input": "h"}))
        self.assertEqual(diff("in_probs", "in_sample"), (True, {"input": "probs"}))
        self.assertEqual(P.OVERLAYS["k32_nofire"]["diagnostic"]["action_weights"], {5: 0.0, 6: 0.0})
        self.assertNotIn("action_weights", P.OVERLAYS["k32_fire"]["diagnostic"])

    def test_the_warmup_is_about_two_hours_of_segments(self):
        self.assertEqual(P.OVERLAYS["wu_paid"]["diagnostic"]["warmup_updates"], P.OVERLAYS["wu_norm"]["diagnostic"]["warmup_updates"])
        self.assertEqual(P.OVERLAYS["wu_paid"]["diagnostic"]["warmup_updates"], 30)

    def test_the_composer_puts_all_eight_streams_on_the_one_map(self):
        for mapname in ("MAP01", "MAP32"):
            for k in range(8):
                g = configure_stream({"maps": ["MAP01", "MAP02", "MAP32"], "held_out_maps": [mapname]}, k, 8, "target")
                self.assertEqual(g["stream_maps"], [mapname])


class Driver(unittest.TestCase):
    def test_campaign_places_it_before_the_third_screen_and_keeps_the_rest(self):
        spec = importlib.util.spec_from_file_location("campaign_for_test", os.path.join(ROOT, "tools/campaign.py"))
        c = importlib.util.module_from_spec(spec)
        sys.modules["campaign_for_test"] = c
        spec.loader.exec_module(c)
        with tempfile.TemporaryDirectory() as td:
            ids = [s["id"] for s in c.build_stages(c.Cfg(SimpleNamespace(root=td, code=None, venv="/v", ab00_root="/ab00", poll=1, idle=1)))]
        for a, b in ((sid("report"), P.BEFORE_STAGE), ("rssmfast_20261031_w2_screen", sid("tests")), (sid("tests"), "rssmfast_20261031_w4_screen")):
            self.assertLess(ids.index(a), ids.index(b), (a, b))
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main(verbosity=1)
