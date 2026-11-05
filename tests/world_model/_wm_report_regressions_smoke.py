"""Regressions from the 2026-10-30 reports: updates, memory policy and verdicts.

CPU pre-flight only; synthetic tensors, no trainer/pilot/engine/provider.
Run: PYTHONPATH=. venv/bin/python tests/world_model/_wm_report_regressions_smoke.py
"""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from developmental_ai.world_model.rssm import WorldModel
from tools import wm_pilot as P, wm_calibration as C


def tiny(**kw):
    torch.manual_seed(17)
    return WorldModel(obs_dim=48, action_dim=3, stochastic_size=2, stochastic_classes=3,
                      deterministic_size=12, hidden_dim=16, **kw)


def data():
    g = torch.Generator().manual_seed(9)
    return (torch.rand(2, 5, 48, generator=g), torch.rand(2, 5, 3, generator=g),
            torch.zeros(2, 5), torch.ones(2, 5))


def run(profile='wp21', rank=20):
    return dict(profile=profile, params=100, s_per_step=1., act_ms_2_streams=1.,
                embedding={'eff_rank': rank}, inverse_probe={'acc': .5},
                curve=[dict(step=0, z_info=5.), dict(step=1, z_info=5., open_loop_mse=1., recon=1.)])


class ReportRegressions(unittest.TestCase):
    def test_diagnostic_construction_does_not_change_learner_rng(self):
        tiny()
        expected = torch.get_rng_state()
        for kw in ({'confidence': {'mode': 'both'}}, {'anchored_cycle': {'mode': 'back'}}):
            tiny(**kw)
            self.assertTrue(torch.equal(expected, torch.get_rng_state()), str(kw))

    def test_confidence_cannot_rescale_learner_gradients_or_updates(self):
        base, instrumented = tiny(), tiny(confidence={'mode': 'both', 'weight': 1e6})
        for i in range(3):
            torch.manual_seed(100 + i)
            base.train_step(*data())
            torch.manual_seed(100 + i)
            instrumented.train_step(*data())
            for name, p in base.named_parameters():
                q = dict(instrumented.named_parameters())[name]
                if p.grad is not None:
                    self.assertTrue(torch.allclose(p.grad, q.grad, atol=1e-7, rtol=1e-5), name)
                self.assertTrue(torch.allclose(p, q, atol=1e-7, rtol=1e-5), name)

    def test_broken_diagnostic_does_not_block_finite_learner(self):
        base, instrumented = tiny(), tiny(confidence={'mode': 'err'})
        before = {n: p.clone() for n, p in instrumented.confidence.named_parameters()}
        hooks = [p.register_hook(lambda g: torch.full_like(g, float('nan')))
                 for p in instrumented.confidence.parameters()]
        try:
            for m in (base, instrumented):
                torch.manual_seed(111)
                m.train_step(*data())
        finally:
            for h in hooks:
                h.remove()
        for name, p in base.named_parameters():
            self.assertTrue(torch.equal(p, dict(instrumented.named_parameters())[name]), name)
        for name, p in instrumented.confidence.named_parameters():
            self.assertTrue(torch.equal(p, before[name]), name)

    def test_reverse_only_control_has_identical_learner_updates(self):
        base, reverse = tiny(), tiny(anchored_cycle={'mode': 'back', 'back_weight': 1e6})
        for m in (base, reverse):
            torch.manual_seed(12)
            m.train_step(*data())
        for name, p in base.named_parameters():
            q = dict(reverse.named_parameters())[name]
            if p.grad is not None:
                self.assertTrue(torch.allclose(p.grad, q.grad, atol=1e-7, rtol=1e-5), name)
            self.assertTrue(torch.allclose(p, q, atol=1e-7, rtol=1e-5), name)

    def test_detached_decoder_keeps_checkpointing(self):
        m = WorldModel(obs_dim=3*32*32, action_dim=3, stochastic_size=2, stochastic_classes=3,
                       deterministic_size=12, hidden_dim=16, pixel_obs=True, image_size=32,
                       grad_checkpoint=True, latent_target={'mode': 'free', 'horizons': [1]})
        import torch.utils.checkpoint as ck
        with patch.object(ck, 'checkpoint', wraps=ck.checkpoint) as checkpoint:
            m.train_step(torch.rand(2, 4, 3*32*32), torch.rand(2, 4, 3), torch.zeros(2, 4), torch.ones(2, 4))
        self.assertTrue(checkpoint.called, 'free mode must retain the decoder memory policy')
        self.assertTrue(any(p.grad is not None for p in m.decoder.parameters()))

    def test_detached_decoder_loss_cannot_rescale_latent_learning(self):
        def model():
            torch.manual_seed(5)
            return WorldModel(obs_dim=3*32*32, action_dim=3, stochastic_size=2, stochastic_classes=3,
                              deterministic_size=12, hidden_dim=16, pixel_obs=True, image_size=32,
                              latent_target={'mode': 'free', 'horizons': [1]})
        base, amplified = model(), model()
        original = amplified.compute_loss
        def large_probe(*args, **kwargs):
            losses = original(*args, **kwargs)
            losses['total'] = losses['total'] + 1e6 * losses['reconstruction']
            return losses
        fixture = (torch.rand(2, 4, 3*32*32), torch.rand(2, 4, 3), torch.zeros(2, 4), torch.ones(2, 4))
        with patch.object(amplified, 'compute_loss', side_effect=large_probe):
            for m in (base, amplified):
                torch.manual_seed(22)
                m.train_step(*fixture)
        for name, p in base.named_parameters():
            if not name.startswith('decoder.') and p.grad is not None:
                q = dict(amplified.named_parameters())[name]
                self.assertTrue(torch.allclose(p.grad, q.grad, atol=1e-7, rtol=1e-5), name)

    def test_nonfinite_learner_still_refuses_update(self):
        m = tiny(confidence={'mode': 'err'})
        before = {n: p.clone() for n, p in m.named_parameters()}
        fixture = list(data())
        fixture[0].fill_(float('nan'))
        m.train_step(*fixture)
        self.assertEqual(m.nonfinite_steps, 1)
        for name, p in m.named_parameters():
            self.assertTrue(torch.equal(p, before[name]), name)

    def test_failed_collapse_falsifier_stops_package(self):
        verdict = P.make_verdict({'base': run(), '22aux': run('wp22_aux'),
                                  '22free_nog': run('falsifier')}, 100, C)
        self.assertFalse(verdict['passed'])
        self.assertNotIn('22aux', verdict['passed_arms'])
        self.assertIn('22aux', verdict['eligible_arms'])

    def test_missing_falsifier_cannot_license_wp22(self):
        verdict = P.make_verdict({'base': run(), '22aux': run('wp22_aux')}, 100, C)
        self.assertFalse(verdict['passed'])

    def test_invalid_falsifier_and_invalid_baseline_cannot_license(self):
        bad = run('falsifier', rank=1)
        bad['s_per_step'] = float('nan')
        verdict = P.make_verdict({'base': run(), '22aux': run('wp22_aux'), '22free_nog': bad}, 100, C)
        self.assertFalse(verdict['passed'])
        bad = run()
        bad['s_per_step'] = float('nan')
        self.assertFalse(P.make_verdict({'base': bad, '21a': run()}, 100, C)['passed'])

    def test_valid_collapse_falsifier_allows_numeric_gates_to_decide(self):
        verdict = P.make_verdict({'base': run(), '22aux': run('wp22_aux'),
                                  '22free_nog': run('falsifier', rank=1)}, 100, C)
        self.assertEqual(verdict['passed_arms'], ['22aux'])
        self.assertFalse(verdict['package_stops'])

    def test_falsifier_without_collapse_measurement_never_counts_as_pass(self):
        falsifier = run('falsifier')
        del falsifier['embedding']
        verdict = P.make_verdict({'base': run(), '22aux': run('wp22_aux'), '22free_nog': falsifier}, 100, C)
        self.assertFalse(verdict['passed'])
        self.assertEqual(verdict['passed_arms'], [])

    def test_unrelated_package_keeps_valid_pass(self):
        verdict = P.make_verdict({'base': run(), '21a': run(), '22aux': run('wp22_aux'),
                                  '22free_nog': run('falsifier')}, 100, C)
        self.assertEqual(verdict['passed_arms'], ['21a'])
        self.assertTrue(verdict['passed'])

    def test_a_run_of_only_diagnostic_arms_cannot_read_as_a_failed_gate(self):
        # wm29_pilot2 (2026-10-30): titled "diagnostics, never gated", ended `failed` rc=1 because nothing had passed.
        self.assertTrue(P.diagnostic_only({'arms': {'29noinv': {'profile': 'diag'}, '29cyc_noinv': {'profile': 'diag'}}}))
        self.assertFalse(P.diagnostic_only({'arms': {'29noinv': {'profile': 'diag'}, '29cyc': {'profile': 'wp29'}}}))
        self.assertFalse(P.diagnostic_only({'arms': {}}), 'no arms at all is not a clean diagnostic')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
