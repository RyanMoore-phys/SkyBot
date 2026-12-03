"""WP-35 contracts (GOV-021, RES-013 section 1, ASS-027 P-35): the price of a nat in the world model's KL.

Reading from the code on 2026-11-01: the KL is a MEAN over categoricals times 0.3 while reconstruction is a SUM over pixels, so a nat costs 0.019 / 0.0019 at tiny size
against DreamerV3's 1.0 / 0.1; reconstruction was 654 of a total of 657. This suite checks the switch is what it claims, not that it helps.

Run: PYTHONPATH=. python tests/world_model/_rate_control_smoke.py
"""
import math
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from developmental_ai.world_model import rate_control as RC
from developmental_ai.world_model.rssm import StraightThroughCategorical
from tools import rssm_size_experiment as X, wm_pilot as W


def batch(T, n=2, seed=0, size=64):
    rng = np.random.default_rng(seed)
    obs = rng.integers(0, 255, (T + 8, 3, size, size), dtype=np.uint8)
    act = rng.integers(0, 16, T + 8)
    st = X.windows(np.zeros(T + 8, int), T, {0})[:n]
    return X.make_batch(obs, act, st, T, torch.device("cpu"))


def build(wm=None, seed=0):
    return X.build("tiny", 64, torch.device("cpu"), wm=wm, seed=seed)


class Parse(unittest.TestCase):
    def test_off_builds_nothing(self):
        for c in (None, {}, {"mode": "off"}, {"mode": False}):
            self.assertIsNone(RC.parse(c))
        m, _, _ = build()
        self.assertIsNone(m.rate)
        self.assertFalse([k for k in m.state_dict() if k.startswith("rate")])

    def test_refuses_bad_values(self):
        for bad in ({"mode": "x"}, {"mode": "fixed", "zzz": 1}, {"mode": "target", "rep_scale": 100.0}, {"mode": "fixed", "lo": 2.0, "hi": 1.0}, {"mode": "fixed", "dyn_scale": 0.0}):
            with self.assertRaises(ValueError):
                RC.parse(bad)

    def test_refuses_other_packages_in_one_arm(self):
        with self.assertRaises(ValueError):
            build({"rate": {"mode": "fixed"}, "unimix": 0.01})
        with self.assertRaises(ValueError):
            build({"rate": {"mode": "fixed"}, "experimental": "burn_in"})


class OffIdentical(unittest.TestCase):
    def test_off_equals_absent_after_real_steps(self):
        a, _, T = build(seed=3)
        b, _, _ = build({"rate": {"mode": "off"}}, seed=3)
        o, ac, r, c = batch(T)
        for m in (a, b):
            torch.manual_seed(5)
            m.train_step(o, ac, r, c)
        for (k, v), (k2, v2) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertEqual(k, k2)
            self.assertTrue(torch.equal(v, v2), k)


class Price(unittest.TestCase):
    def setUp(self):
        self.cat = StraightThroughCategorical(4, 8)
        torch.manual_seed(0)
        self.pri, self.post = torch.randn(6, 32), torch.randn(6, 32)

    def raw(self):
        p = torch.softmax(self.pri.view(6, 4, 8), -1)
        q = torch.softmax(self.post.view(6, 4, 8), -1)
        return (q * (q.log() - p.log())).sum((-1, -2))

    def test_the_form_is_a_per_frame_sum_at_the_stated_prices(self):
        rc = RC.RateControl(RC.parse({"mode": "fixed", "dyn_scale": 1.0, "rep_scale": 0.1, "free_nats": 0.0}))
        got = rc.kl(self.pri, self.post, self.cat, 4, 8)
        self.assertAlmostEqual(float(got), 1.1 * float(self.raw().mean()), places=3)

    def test_a_frame_floor_binds_on_the_sum_not_per_categorical(self):
        rc = RC.RateControl(RC.parse({"mode": "fixed", "dyn_scale": 1.0, "rep_scale": 0.1, "free_nats": 1e6}))
        self.assertAlmostEqual(float(rc.kl(self.pri, self.post, self.cat, 4, 8)), 1.1e6, delta=1.0)

    def test_gradient_paths(self):
        pri, post = self.pri.clone().requires_grad_(), self.post.clone().requires_grad_()
        rc = RC.RateControl(RC.parse({"mode": "fixed", "dyn_scale": 1.0, "rep_scale": 0.0001, "free_nats": 0.0}))
        rc.kl(pri, post, self.cat, 4, 8).backward()
        self.assertGreater(float(pri.grad.abs().sum()), 0.0)
        self.assertGreater(float(post.grad.abs().sum()), 0.0)


class Controller(unittest.TestCase):
    def run_to(self, raw, start, steps=4000):
        rc = RC.RateControl(RC.parse({"mode": "target", "target_nats": 8.0, "rep_scale": start, "eta": 0.05, "lo": 0.001, "hi": 10.0}))
        for _ in range(steps):
            rc._raw = raw
            rc.update()
        return float(rc.rep_scale)

    def test_too_much_information_raises_the_price_and_too_little_lowers_it(self):
        self.assertGreater(self.run_to(40.0, 0.1), 0.1)
        self.assertLess(self.run_to(1.0, 0.1), 0.1)

    def test_neither_bound_is_a_latch(self):
        at_hi = self.run_to(40.0, 0.1)
        self.assertAlmostEqual(at_hi, 10.0, places=3)
        self.assertLess(self.run_to(1.0, at_hi, steps=50), at_hi)         # escapes the top
        at_lo = self.run_to(1.0, 0.1)
        self.assertAlmostEqual(at_lo, 0.001, places=4)
        self.assertGreater(self.run_to(40.0, at_lo, steps=50), at_lo)     # escapes the bottom

    def test_fixed_never_moves_and_nonfinite_is_ignored(self):
        rc = RC.RateControl(RC.parse({"mode": "fixed"}))
        rc._raw = 100.0
        rc.update()
        self.assertAlmostEqual(float(rc.rep_scale), 0.1, places=6)
        rc = RC.RateControl(RC.parse({"mode": "target"}))
        rc._raw = math.nan
        rc.update()
        self.assertAlmostEqual(float(rc.rep_scale), 0.1, places=6)


class Wiring(unittest.TestCase):
    def test_every_rate_arm_builds_trains_and_reports(self):
        for arm in W.RATE_ARMS[1:]:
            m, _, T = build(W.ARMS[arm])
            o, a, r, c = batch(T)
            met = m.train_step(o, a, r, c)
            self.assertIn("rate_raw_kl", met, arm)
            self.assertTrue(math.isfinite(met["total"]), arm)

    def test_the_arm_prices_differ_as_named(self):
        self.assertEqual(W.ARMS["rate_v3"]["rate"]["dyn_scale"], 1.0)
        self.assertEqual(W.ARMS["rate_lo"]["rate"]["rep_scale"], 0.01)
        self.assertEqual(W.ARMS["rate_t4"]["rate"]["target_nats"], 4.0)

    def test_the_price_reaches_the_posterior_falsifier(self):
        """A much higher price lowers the KL. If it did not, the module would not be doing what the docstring says."""
        results = {}
        for name, wm in (("free", {"rate": {"mode": "fixed", "dyn_scale": 1e-4, "rep_scale": 1e-4, "free_nats": 0.0}}),
                         ("priced", {"rate": {"mode": "fixed", "dyn_scale": 100.0, "rep_scale": 100.0, "free_nats": 0.0}})):
            m, _, T = build(wm, seed=2)
            o, a, r, c = batch(T, seed=4)
            for _ in range(12):
                met = m.train_step(o, a, r, c)
            results[name] = met["rate_raw_kl"]
        self.assertLess(results["priced"], results["free"])

    def test_growth_refuses_it(self):
        from developmental_ai.world_model import growth
        import inspect
        self.assertIn('kw.get("rate")', inspect.getsource(growth))

    def test_checkpoint_keeps_the_controller(self):
        m, _, T = build({"rate": {"mode": "target", "rep_scale": 0.5}})
        self.assertAlmostEqual(float(m.state_dict()["rate.rep_scale"]), 0.5, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=1)
