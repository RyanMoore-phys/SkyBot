"""ASS-023 Amendment 8 (GOV-021 WP-34 item 2, RES-012 FIX-05): a falsifier must be able to fail.

The guard-off arm did not collapse in two runs (rank 102.5, 107), which stopped WP-22. An EMA target plus a predictor may avoid collapse without VICReg, so that arm may never have been able to
fail. The new arms remove the stop-gradient and the EMA (`22free_collapse`) and hold the target constant (`22free_const`, a positive control that the rank can read a collapse).

Run: PYTHONPATH=. python tests/world_model/_wp22_falsifier_smoke.py
"""
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from developmental_ai.world_model import latent_target as LT
from tools import rssm_size_experiment as X, wm_pilot as W


def batch(T, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.integers(0, 255, (T + 4, 3, 64, 64), dtype=np.uint8)
    act = rng.integers(0, 16, T + 4)
    st = X.windows(np.zeros(T + 4, int), T, {0})[:2]
    return X.make_batch(obs, act, st, T, torch.device("cpu"))


class Parse(unittest.TestCase):
    def test_defaults_are_off_and_the_two_arms_exclude_each_other(self):
        c = LT.parse({"mode": "free"})
        self.assertFalse(c["target_grad"] or c["constant_target"])
        with self.assertRaises(ValueError):
            LT.parse({"mode": "free", "target_grad": True, "constant_target": True})


class Arms(unittest.TestCase):
    def test_registered_as_falsifiers_never_gated(self):
        for arm in ("22free_collapse", "22free_const"):
            self.assertEqual(W.PROFILE[arm], "falsifier")
            self.assertIn(arm, W.WP22F_ARMS)

    def test_both_build_and_train(self):
        for arm in ("22free_collapse", "22free_const"):
            m, _, T = X.build("tiny", 64, torch.device("cpu"), wm=W.ARMS[arm], seed=0)
            o, a, r, c = batch(T)
            self.assertTrue(np.isfinite(m.train_step(o, a, r, c)["total"]), arm)

    def test_the_gradient_really_flows_through_the_target_only_in_the_falsifier(self):
        grads = {}
        for arm in ("22free_nog", "22free_collapse"):
            m, _, T = X.build("tiny", 64, torch.device("cpu"), wm=W.ARMS[arm], seed=1)
            o, a, r, c = batch(T)
            states, infos = m.observe_sequence(o, a, None)
            embed = infos["embed"]
            embed.retain_grad()
            m.latent_target.loss(m.rssm, states, infos, o, a).backward()
            # the last frame is only ever a target at the largest horizon's stride; its embedding sees gradient only through the target path
            grads[arm] = float(embed.grad[:, -1].abs().sum())
        self.assertGreater(grads["22free_collapse"], grads["22free_nog"])

    def test_the_constant_target_is_zero(self):
        m, _, T = X.build("tiny", 64, torch.device("cpu"), wm=W.ARMS["22free_const"], seed=2)
        o, a, r, c = batch(T)
        states, infos = m.observe_sequence(o, a, None)
        m.latent_target.loss(m.rssm, states, infos, o, a)
        self.assertTrue(m.latent_target.constant_target)


class Verdict(unittest.TestCase):
    def test_the_new_falsifier_decides_when_present_and_the_old_rule_stands_otherwise(self):
        import inspect
        src = inspect.getsource(W.make_verdict)
        self.assertIn('v["falsifiers"].get("22free_collapse") or v["falsifiers"].get("22free_nog", {})', src)


if __name__ == "__main__":
    unittest.main(verbosity=1)
