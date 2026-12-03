"""WP-30, ASS-027 M-07 and M-08: split-half preference agreement (RES-012 INS-07, FIX-14), and WP-33's uniform policy.

ASS-003, offline: two independent rollouts agreed on average preference at r = +0.50 with no critic and about +0.1 with one. This measures the same thing live, once per update. It must be
measurement only: a copy of the actor, no RNG drawn, the live update untouched. Falsifiers: a planted action preference is agreed on and shuffled advantages are not.

Run: PYTHONPATH=. python tests/policy/_split_half_smoke.py
"""
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from developmental_ai.policy.actor_critic import StandaloneActorCritic


def policy(**kw):
    torch.manual_seed(0)
    return StandaloneActorCritic(obs_dim=8, action_dim=6, hidden_dim=32, **kw)


def rows(n=480, seed=0, planted=True):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, 8, generator=g)
    act = torch.randint(0, 6, (n,), generator=g)
    adv = (act == 2).float() * 2.0 - 1.0 if planted else torch.randn(n, generator=g)
    streams = np.arange(n) % 8
    return obs, act, adv, streams


def placed(p, **kw):
    """On the policy's own device, as the live update has them: the GPU on `main`, where a CPU fixture failed (ASS-013 section 17)."""
    obs, act, adv, st = rows(**kw)
    return obs.to(p.device), act.to(p.device), adv.to(p.device), st


class Agreement(unittest.TestCase):
    def stats(self, p, planted, **kw):
        obs, act, adv, st = placed(p, planted=planted, **kw)
        ret = adv.cpu().numpy()
        return p._split_half_stats(None, obs, None, None, None, act, adv, st, np.zeros_like(ret), ret)

    def test_a_planted_preference_is_agreed_on(self):
        r = self.stats(policy(split_half=True), True)
        self.assertGreater(r["split_half_mean_pref_r"], .8)
        self.assertGreater(r["split_half_r"], .2)

    def test_noise_is_not(self):
        vals = [self.stats(policy(split_half=True), False, seed=s)["split_half_mean_pref_r"] for s in range(1, 6)]
        self.assertLess(abs(float(np.mean(vals))), .7)
        self.assertLess(float(np.mean(vals)), self.stats(policy(split_half=True), True)["split_half_mean_pref_r"])

    def test_it_leaves_the_policy_and_the_rng_alone(self):
        p = policy(split_half=True)
        before = {k: v.clone() for k, v in p.actor.state_dict().items()}
        state = torch.get_rng_state()
        self.stats(p, True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for k, v in p.actor.state_dict().items():
            self.assertTrue(torch.equal(before[k], v), k)

    def test_too_few_streams_reports_nothing(self):
        p = policy(split_half=True)
        obs, act, adv, _ = placed(p)
        self.assertEqual(p._split_half_stats(None, obs, None, None, None, act, adv, np.zeros(len(obs), int), np.zeros(len(obs)), adv.cpu().numpy()), {})

    def test_explained_variance_is_the_pre_fit_one(self):
        p = policy(split_half=True)
        obs, act, adv, st = placed(p)
        ret = adv.cpu().numpy()
        self.assertAlmostEqual(p._split_half_stats(None, obs, None, None, None, act, adv, st, ret.copy(), ret)["ev_before_fit"], 1.0, places=5)
        self.assertAlmostEqual(p._split_half_stats(None, obs, None, None, None, act, adv, st, np.zeros_like(ret), ret)["ev_before_fit"], 0.0, places=5)


class UniformPolicy(unittest.TestCase):
    def test_off_by_default(self):
        self.assertFalse(policy().diagnostic_random)
        self.assertFalse(policy().split_half)

    def test_uniform_over_the_valid_actions_only(self):
        p = policy(diagnostic_random=True)
        mask = np.array([1, 1, 0, 1, 0, 0], dtype=bool)
        seen = {int(p.select_action(np.zeros(8, np.float32), action_mask=mask)[0]) for _ in range(120)}
        self.assertEqual(seen, {0, 1, 3})
        self.assertAlmostEqual(p.select_action(np.zeros(8, np.float32), action_mask=mask)[1]["log_prob"], -np.log(3), places=5)


if __name__ == "__main__":
    unittest.main(verbosity=1)
