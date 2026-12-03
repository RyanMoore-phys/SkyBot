"""WP-36 contracts (GOV-021, RES-013 section 2, RES-012 FIX-01, FIX-02, FIX-03): imagination does what it says.

Read in the code on 2026-11-01: every dream consumer calls world_model.eval(), and in eval the sampler takes the argmax, so dreams never sampled and "disagreement" measured only
the spread of the policy's sampled actions. And the distillation trust gate compared a per-frame KL with 6 nats while z-info is 19 to 25, so `eff_weight` sat near 0.02, below the floor
of 0.05, in every log read: no step was ever taken. CLAUDE.md 4.1, guard-becomes-latch. These contracts pin both, with the old behaviour kept as witnesses.

Run: PYTHONPATH=. python tests/world_model/_truthful_imagination_smoke.py
"""
import inspect
import os
import sys
import unittest
import warnings
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from developmental_ai.curiosity.imagination_curiosity import ImaginationCuriosity
from tools import rssm_size_experiment as X

# Identical rows through a batched layer differ in the last bits on some CPUs: 3.4e-08 on `main`, exactly 0 on the Mac (ASS-013 section 17). Not sampling.
ROUNDING = 1e-6


def model(seed=0):
    m, _, _ = X.build("tiny", 64, torch.device("cpu"), seed=seed)
    return m


def start(m, n=1):
    return {"h": torch.randn(n, m.rssm.deterministic_size), "z": torch.softmax(torch.randn(n, m.rssm.stoch_dim), -1)}


def rollouts(m, mode, K=6, H=4, same_actions=True):
    m.eval()
    s = {k: v.repeat(K, 1) for k, v in start(m).items()}
    a = torch.zeros(K, m.rssm.action_dim)
    a[:, 1] = 1.0
    out = []
    with torch.no_grad(), m.rssm.sampling(mode):
        for _ in range(H):
            s = m.rssm.imagine_step(s, a)
            out.append(torch.cat([s["h"], s["z"]], -1))
    return float(torch.stack(out, 1).std(0).mean())


class Sampling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.m = model()

    def test_the_old_behaviour_witness_eval_mode_never_sampled(self):
        self.assertLess(rollouts(self.m, "default"), ROUNDING)

    def test_mode_is_zero_and_stochastic_is_not(self):
        self.assertLess(rollouts(self.m, "mode"), ROUNDING)
        self.assertGreater(rollouts(self.m, "stochastic"), 1000 * ROUNDING)

    def test_restores_after_an_exception(self):
        self.assertIsNone(self.m.rssm.categorical.force_sampling)
        with self.assertRaises(RuntimeError):
            with self.m.rssm.sampling("stochastic"):
                self.assertTrue(self.m.rssm.categorical.force_sampling)
                raise RuntimeError("x")
        self.assertIsNone(self.m.rssm.categorical.force_sampling)

    def test_refuses_an_unknown_mode(self):
        with self.assertRaises(ValueError):
            with self.m.rssm.sampling("sometimes"):
                pass

    def test_default_leaves_training_mode_sampling_and_rng_alone(self):
        self.m.train()
        logits = torch.randn(3, self.m.rssm.stoch_dim)
        torch.manual_seed(9)
        a = self.m.rssm.categorical(logits)
        with self.m.rssm.sampling("default"):
            torch.manual_seed(9)
            b = self.m.rssm.categorical(logits)
        self.assertTrue(torch.equal(a, b))

    def test_every_dream_consumer_goes_through_the_switch(self):
        import developmental_ai.core.developmental_loop as L
        src = inspect.getsource(L)
        self.assertEqual(src.count("self.world_model.rssm.sampling(self._imag_sampling())"), 2)
        self.assertIn("rssm.sampling(sampling or self.sampling)", inspect.getsource(ImaginationCuriosity))


class Uncertainty(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.m = model()
        # FiLM starts at identity, so an untrained model's actions change nothing: give the action path a real effect.
        with torch.no_grad():
            for q in self.m.rssm.film.parameters():
                q.add_(0.2 * torch.randn_like(q))
        self.state = start(self.m)

    def policy(self, lat):
        a = torch.zeros(lat.shape[0], self.m.rssm.action_dim)
        a[torch.arange(lat.shape[0]), torch.randint(0, 16, (lat.shape[0],))] = 1.0
        return a

    def test_the_three_quantities_mean_what_they_say(self):
        ic = ImaginationCuriosity(enabled=True, rollouts=6, horizon=4, sampling="default", report_uncertainty=True)
        imagined = ic._imagine(self.m, self.state, self.policy, None)
        u = ic._measure_uncertainty(self.m, self.state, self.policy, None, imagined)
        self.assertGreater(u["U_action"], 1000 * ROUNDING, "sampled actions give spread even with an argmax latent: FIX-03")
        self.assertLess(u["U_mode"], ROUNDING, "one action sequence and an argmax latent cannot spread: this is the falsifier")
        self.assertGreater(u["U_outcome"], 1000 * ROUNDING)

    def test_off_reports_nothing_extra(self):
        ic = ImaginationCuriosity(enabled=True, rollouts=4, horizon=2)
        self.assertFalse(ic.report_uncertainty)
        self.assertEqual(ic.sampling, "default")
        self.assertEqual(ic.bonus_source, "action")

    def test_refuses_an_unknown_source(self):
        with self.assertRaises(ValueError):
            ImaginationCuriosity(bonus_source="vibes")


class TrustGate(unittest.TestCase):
    def test_the_old_gate_is_a_latch_on_a_twenty_nat_stream(self):
        kl = torch.full((64,), 20.0) + torch.randn(64)
        self.assertEqual(float((kl <= 6.0).float().mean()), 0.0)

    def test_the_quantile_gate_opens_at_its_rate_and_follows_the_stream(self):
        hist = deque(maxlen=4096)
        for level in (20.0, 200.0, 2.0):
            for _ in range(60):
                kl = torch.full((64,), level) + torch.randn(64)
                hist.extend(kl.tolist())
                thr = float(np.quantile(np.fromiter(hist, dtype=np.float64), 0.5))
            # after the window turns over, about half of the stream's own states pass, at any level
            frac = float((torch.full((512,), level) + torch.randn(512) <= thr).float().mean())
            self.assertGreater(frac, 0.2, level)
            self.assertLess(frac, 0.8, level)
            hist.clear()
            hist.extend((torch.full((4096,), level) + torch.randn(4096)).tolist())

    def test_the_loop_keeps_the_fixed_ema_for_its_other_readers_and_measure_mode_takes_no_step(self):
        import developmental_ai.core.developmental_loop as L
        src = inspect.getsource(L)
        self.assertIn('getattr(self, "dream_distill_measure_only", False) or eff_w < self.dream_distill_min_weight', src)
        i = src.index("trust = (kl_ps <= self.dream_distill_trust_kl_max).float()")
        j = src.index('if getattr(self, "dream_distill_trust_mode", "fixed") == "quantile":', i)
        self.assertIn("self._wm_trust_ema += self._wm_trust_beta", src[i:j])


if __name__ == "__main__":
    unittest.main(verbosity=1)
