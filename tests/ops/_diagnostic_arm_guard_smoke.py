"""WP-33 contracts (GOV-021, ADR-011 clause 3): a diagnostic arm cannot reach a kept brain.

ADR-002 keeps engine state out of learning. The owner allowed one exception on 2026-11-01: a positive control and a random floor, in discarded brains, to learn whether the machinery can
learn at all. These contracts are what makes that an exception and not a leak.

Run: PYTHONPATH=. python tests/ops/_diagnostic_arm_guard_smoke.py
"""
import os
import sys
import tempfile
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

from developmental_ai.core.diagnostic import MARKER, DiagnosticGuardError, check, is_diagnostic

DIAG = {"diagnostic": {"enabled": True, "label": "poscontrol"}}


class Guard(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.ck = os.path.join(self.td.name, "checkpoints")

    def tearDown(self):
        self.td.cleanup()

    def test_an_ordinary_run_is_untouched(self):
        self.assertFalse(check({}, self.ck, cwd=self.td.name))
        self.assertFalse(os.path.exists(os.path.join(self.ck, MARKER)))

    def test_evaluator_reward_anywhere_needs_the_diagnostic_block(self):
        for cfg in ({"games": {"doom": {"game": {"diagnostic_reward": {"kills": 1.0}}}}}, {"parallel_envs": {"streams": [{"diagnostic_reward": {"kills": 1.0}}]}}):
            with self.assertRaises(DiagnosticGuardError):
                check(cfg, self.ck, cwd=self.td.name)

    def test_a_uniform_policy_needs_it_too(self):
        with self.assertRaises(DiagnosticGuardError):
            check({"diagnostic": {"random_policy": True}}, self.ck, cwd=self.td.name)

    def test_it_needs_a_label(self):
        with self.assertRaises(DiagnosticGuardError):
            check({"diagnostic": {"enabled": True}}, self.ck, cwd=self.td.name)

    def test_it_refuses_the_live_root(self):
        with self.assertRaises(DiagnosticGuardError):
            check(DIAG, self.ck, cwd=self.td.name, live_roots=(self.td.name,))
        sub = os.path.join(self.td.name, "brain")
        os.makedirs(sub)
        with self.assertRaises(DiagnosticGuardError):
            check(DIAG, self.ck, cwd=sub, live_roots=(self.td.name,))

    def test_it_marks_its_brain_and_an_ordinary_run_refuses_that_brain(self):
        self.assertTrue(check(DIAG, self.ck, cwd=self.td.name, live_roots=()))
        self.assertTrue(os.path.exists(os.path.join(self.ck, MARKER)))
        with self.assertRaises(DiagnosticGuardError):
            check({}, self.ck, cwd=self.td.name)

    def test_the_arm_may_resume_itself_from_source_to_target(self):
        self.assertTrue(check(DIAG, self.ck, cwd=self.td.name, live_roots=()))
        self.assertTrue(check(DIAG, self.ck, cwd=self.td.name, live_roots=()))

    def test_is_diagnostic(self):
        self.assertTrue(is_diagnostic(DIAG))
        self.assertFalse(is_diagnostic({}))
        self.assertFalse(is_diagnostic(None))


class Adapter(unittest.TestCase):
    """The reward itself, off a stub, without an engine."""

    def reward(self, cfg, rows):
        from developmental_ai.environments.vizdoom_env import ViZDoomEnvAdapter as A
        s = A.__new__(A)
        s._diag_reward, s._diag_prev = dict(cfg), None
        return [A._diagnostic_reward(s, {"evaluator": r}) for r in rows]

    def test_zero_unless_configured(self):
        self.assertEqual(self.reward({}, [{"kills_total": 1}, {"kills_total": 5}]), [0.0, 0.0])

    def test_pays_increments_at_the_stated_weights_and_never_a_counter_restart(self):
        rows = [{"kills_total": 0, "items_total": 0, "exits": 0}, {"kills_total": 2, "items_total": 1, "exits": 0}, {"kills_total": 2, "items_total": 1, "exits": 1}, {"kills_total": 0, "items_total": 0, "exits": 0}]
        self.assertEqual(self.reward({"kills": 1.0, "items": 0.2, "exits": 10.0}, rows), [0.0, 2.2, 10.0, 0.0])


class Composed(unittest.TestCase):
    def test_the_real_overlays_pass_the_guard_and_the_default_config_is_ordinary(self):
        import yaml
        from tools import learning_ladder_program as P
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        with open(os.path.join(root, "configs/universal.yaml"), encoding="utf-8") as f:
            base = yaml.safe_load(f)
        self.assertFalse(base["diagnostic"]["enabled"])
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(check(base, os.path.join(td, "a"), cwd=td))
            for name in ("diag_poscontrol", "diag_floor"):
                self.assertTrue(check(P.OVERLAYS[name], os.path.join(td, name), cwd=td, live_roots=()), name)
            self.assertFalse(check(P.OVERLAYS["diag_baseline"], os.path.join(td, "b"), cwd=td))


if __name__ == "__main__":
    unittest.main(verbosity=1)
