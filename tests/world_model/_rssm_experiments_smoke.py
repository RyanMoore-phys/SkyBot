"""GOV-020/ASS-025 contracts and deliberate counterexamples; CPU pre-flight.
No trainer, pilot, environment or network is started.
"""
import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from unittest.mock import patch
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from developmental_ai.world_model.rssm import WorldModel,StraightThroughCategorical
from developmental_ai.world_model.experiments import NAMES,parse,GroupedPrior,pcgrad
from developmental_ai.world_model.growth import build_from_arch,Dims
from developmental_ai.world_model.replay_buffer import ReplayBuffer,MultiStreamReplayBuffer


def model(name=None,**kwargs):
    torch.manual_seed(17)
    cfg=None if name is None else dict(name=name,burn_in=2,blocks=2,refresh_every=1)
    return WorldModel(obs_dim=12,action_dim=3,deterministic_size=16,stochastic_size=4,
                      stochastic_classes=4,hidden_dim=16,experimental=cfg,**kwargs)


def fixture():
    g=torch.Generator().manual_seed(29)
    return torch.rand(2,7,12,generator=g),torch.rand(2,7,3,generator=g),torch.zeros(2,7),torch.ones(2,7)


class Experiments(unittest.TestCase):
    def test_off_is_bit_identical(self):
        a,b=model(),model('off')
        self.assertEqual(set(a.state_dict()),set(b.state_dict()))
        for n,p in a.state_dict().items():self.assertTrue(torch.equal(p,b.state_dict()[n]),n)
        torch.manual_seed(6);x=a.train_step(*fixture());rng=torch.get_rng_state()
        torch.manual_seed(6);y=b.train_step(*fixture())
        self.assertEqual(x,y);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for n,p in a.state_dict().items():self.assertTrue(torch.equal(p,b.state_dict()[n]),n)

    def test_validation(self):
        for bad in ({'name':'bad'},{'name':'burn_in','burn_in':0},{'name':'elapsed_time','mystery':1},
                    {'name':'adaptive_capacity','capacity_target':float('nan')}, {'name':'masked_observations','mask_probability':1}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):parse(bad)

    def test_all_fifteen_real_optimizer_steps_and_strict_persistence(self):
        for name in NAMES:
            with self.subTest(name=name):
                m=model(name);kw={'elapsed':torch.full((2,7),.1)} if name=='elapsed_time' else {}
                metrics=m.train_step(*fixture(),**kw)
                self.assertTrue(all(math.isfinite(x) for x in metrics.values()))
                clone=build_from_arch(m.init_kwargs)
                clone.load_state_dict(m.state_dict(),strict=True)
                for n,p in m.state_dict().items():self.assertTrue(torch.equal(p,clone.state_dict()[n]),n)
                with self.assertRaisesRegex(ValueError,'experimental'):build_from_arch(m.init_kwargs,Dims(32,4,4))

    def test_burn_in_prefix_has_no_gradient_suffix_does(self):
        m=model('burn_in');o,a,r,c=fixture();o.requires_grad_()
        m.compute_loss(o,a,r,c)['total'].backward()
        self.assertEqual(float(o.grad[:,:2].abs().sum()),0.)
        self.assertGreater(float(o.grad[:,2:].abs().sum()),0.)
        with self.assertRaises(ValueError):m.compute_loss(o[:,:2],a[:,:2],r[:,:2],c[:,:2])

    def test_pcgrad_arithmetic_and_no_conflict_control(self):
        x=torch.nn.Parameter(torch.zeros(2))
        grads,f=pcgrad([x[0],-x[0]+x[1]],[x]);self.assertTrue(torch.allclose(grads[0],torch.tensor([.5,1.5])))
        self.assertGreater(f,0.)
        grads,f=pcgrad([x[0],2*x[0]],[x]);self.assertTrue(torch.equal(grads[0],torch.tensor([3.,0.])))
        self.assertEqual(f,0.)

    def test_blocked_gru_external_state_width(self):
        m=model('blocked_core');s,info=m.observe_sequence(*fixture()[:2])
        self.assertEqual(s['h'].shape,(2,7,16));self.assertEqual(len(m.rssm.gru.cells),2)

    def test_dependent_prior_can_represent_correlated_categories(self):
        base=torch.nn.Linear(1,4);base.weight.data.zero_();base.bias.data.zero_()
        prior=GroupedPrior(base,1,2,2,2)
        prior.prefix[0].weight.data.copy_(torch.tensor([[10.,-10.],[-10.,10.]]))
        sampler=StraightThroughCategorical(2,2)
        z,_=prior.sample(torch.zeros(4000,1),sampler)
        choices=z.reshape(-1,2,2).argmax(-1)
        self.assertGreater(float((choices[:,0]==choices[:,1]).float().mean()),.99)
        self.assertLess(abs(float(choices[:,0].float().mean())-.5),.04)
        # Falsifier: removing the coupling restores independent choices.
        prior.prefix[0].weight.data.zero_();z,_=prior.sample(torch.zeros(4000,1),sampler)
        choices=z.reshape(-1,2,2).argmax(-1)
        self.assertLess(float((choices[:,0]==choices[:,1]).float().mean()),.56)

    def test_slow_context_updates_but_at_bounded_rate(self):
        m=model('slow_context');s=m.rssm.initial_state(2,torch.device('cpu'))
        out=m.rssm.imagine_step(s,torch.ones(2,3))
        self.assertGreater(float(out['h'][:,-4:].abs().sum()),0.)
        self.assertLessEqual(float(out['h'][:,-4:].abs().max()),.05+1e-7)

    def test_capacity_controller_both_bounds_have_escape(self):
        ex=model('adaptive_capacity').rssm.experiment
        ex.kl_coefficient.fill_(.01);ex.update_capacity(100.);self.assertGreater(float(ex.kl_coefficient),.01)
        ex.kl_coefficient.fill_(100.);ex.update_capacity(0.);self.assertLess(float(ex.kl_coefficient),100.)

    def test_plasticity_refresh_is_bounded_or_rolled_back(self):
        m=model('plasticity');m.train_step(*fixture());ex=m.rssm.experiment
        ex.utilization.fill_(1);ex.utilization[0]=0
        before={n:p.detach().clone() for n,p in m.rssm.prior_net.named_parameters()}
        probe=ex.probe_h;old=m.rssm.prior_net(probe).detach()
        ex.update_plasticity(m.rssm,m.optimizer)
        change=float((m.rssm.prior_net(probe)-old).abs().max())
        self.assertLessEqual(change,1e-3+1e-7)
        if ex.last.get('refresh_refused'):
            for n,p in m.rssm.prior_net.named_parameters():self.assertTrue(torch.equal(p,before[n]))

    def test_elapsed_metadata_and_real_clock_boundary(self):
        m=model('elapsed_time');o,a,_,_=fixture()
        for elapsed in (None,torch.zeros(2,7),torch.full((2,7),float('nan'))):
            with self.assertRaises(ValueError):m.observe_sequence(o,a,elapsed=elapsed)
        with patch('time.monotonic',side_effect=[10.,10.2]):
            state=m.rssm.initial_state(2,torch.device('cpu'))
            state,_=m.rssm.observe_step(state,a[:,0],m.embed(o[:,0]))
        self.assertTrue(torch.allclose(state['elapsed'],torch.full((2,),.2)))
        h1=m.observe_sequence(o,a,elapsed=torch.full((2,7),.1))[0]['h']
        h2=m.observe_sequence(o,a,elapsed=torch.full((2,7),.8))[0]['h']
        self.assertFalse(torch.allclose(h1,h2))

    def test_residual_posterior_prior_is_detached(self):
        m=model('residual_posterior');h=torch.randn(2,16);e=torch.randn(2,16)
        prior=m.rssm.prior_net(h);q=m.rssm.experiment.posterior(m.rssm,h,e,prior)
        m.zero_grad();q.sum().backward()
        self.assertTrue(all(p.grad is None for p in m.rssm.prior_net.parameters()))
        self.assertTrue(any(p.grad is not None for p in m.rssm.posterior_net.parameters()))

    def test_action_residual_zero_center_and_action_effect(self):
        m=model('action_residual');ex=m.rssm.experiment;s=m.rssm.initial_state(2,torch.device('cpu'))
        x=torch.cat([s['h'],s['z']],-1)
        z=ex.transition(m.rssm,s,torch.zeros(2,3),torch.zeros(2,16))
        self.assertTrue(torch.equal(z,ex.passive(x)))
        self.assertFalse(torch.equal(z,ex.transition(m.rssm,s,torch.ones(2,3),torch.zeros(2,16))))

    def test_masked_posterior_uses_prior_only_on_explicit_mask(self):
        m=model('masked_observations');ex=m.rssm.experiment;h=torch.randn(2,16);e=torch.randn(2,16);p=m.rssm.prior_net(h)
        with patch.object(ex,'random',return_value=torch.zeros(2,1)):
            self.assertTrue(torch.equal(ex.posterior(m.rssm,h,e,p),p))
            self.assertTrue(torch.equal(ex.posterior(m.rssm,h,e,p),p))
            self.assertTrue(torch.equal(ex.posterior(m.rssm,h,e,p),m.rssm.posterior_net(torch.cat([h,e],-1))))
        with torch.no_grad():self.assertTrue(torch.equal(ex.posterior(m.rssm,h,e,p),m.rssm.posterior_net(torch.cat([h,e],-1))))
        m.eval();self.assertTrue(torch.equal(ex.posterior(m.rssm,h,e,p),m.rssm.posterior_net(torch.cat([h,e],-1))))

    def test_random_starts_reproducible_after_restore_and_cover_offsets(self):
        m=model('randomized_starts');ex=m.rssm.experiment
        seen=set(int(ex.horizon_starts(4,20,torch.device('cpu'))[0]) for _ in range(100))
        self.assertEqual(seen,set(range(4)))
        state=copy.deepcopy(m.state_dict());clone=model('randomized_starts');clone.load_state_dict(state)
        self.assertTrue(torch.equal(ex.horizon_starts(4,20,torch.device('cpu')),
                                    clone.rssm.experiment.horizon_starts(4,20,torch.device('cpu'))))

    def test_coupled_queries_restore_rng_and_keep_equal_branches_equal(self):
        m=model('coupled_sampling').eval();s=m.rssm.initial_state(1,torch.device('cpu'));a=torch.ones(16,3)
        before=torch.get_rng_state();coupled=m.compare_actions(s,a,seed=14)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertTrue(torch.equal(coupled['z'],coupled['z'][:1].expand_as(coupled['z'])))
        independent=m.compare_actions(s,a,seed=14,coupled=False)
        self.assertGreater(int(independent['z'].unique(dim=0).shape[0]),1)
        self.assertFalse(m.rssm.categorical._coupled)
        self.assertFalse(m.rssm.categorical.training)

    def test_coupled_sampler_preserves_unequal_branch_marginals(self):
        torch.manual_seed(500)
        sampler=StraightThroughCategorical(1,3);sampler._coupled=True
        logits=torch.tensor([[1.,-.2,.5],[-1.,.6,.2]])
        with torch.no_grad():draws=torch.stack([sampler(logits) for _ in range(3000)]).mean(0)
        self.assertTrue(torch.allclose(draws,logits.softmax(-1),atol=.035),draws)

    def test_random_horizon_work_is_matched_at_every_offset(self):
        ex=model('randomized_starts').rssm.experiment
        for T in (17,18,19,20):
            for k in (2,4):
                for _ in range(12):
                    starts=ex.horizon_starts(k,T,torch.device('cpu'))
                    self.assertEqual(len(starts),len(range(0,T-k,k)))
                    self.assertEqual(len(starts.unique()),len(starts))
                    self.assertTrue(((starts>=0)&(starts<T-k)).all())

    def test_read_only_gradient_audit_leaves_updates_and_rng_alone(self):
        x=torch.nn.Parameter(torch.tensor([1.,2.]));losses=[x.square().sum(),-x.sum()]
        x.grad=torch.tensor([3.,4.]);before=x.grad.clone();rng=torch.get_rng_state()
        pcgrad(losses,[x])
        self.assertTrue(torch.equal(x.grad,before));self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_observable_diagnostics_respect_active_dynamics_and_timing(self):
        from developmental_ai.foundation.runtime.observable import sequence_loss,transition,prior_step
        o,a,_,c=fixture()
        for name in NAMES:
            m=model(name).eval();batch={'observations':o,'actions':a,'continues':c,'elapsed':torch.full((2,7),.2)}
            with torch.no_grad():self.assertTrue(math.isfinite(sequence_loss(m,batch)),name)
        m=model('action_residual');s=m.rssm.initial_state(2,torch.device('cpu'))
        h=transition(m.rssm,s,a[:,0]);expected=m.rssm.experiment.transition(m.rssm,s,a[:,0],torch.zeros_like(h))
        self.assertTrue(torch.equal(h,expected))
        m=model('elapsed_time')
        with self.assertRaises(ValueError):sequence_loss(m,{'observations':o,'actions':a})

    def test_hindsight_teacher_never_called_by_causal_observer(self):
        m=model('hindsight_teacher').eval();o,a,_,_=fixture()
        with patch.object(m.rssm.experiment.teacher,'forward',side_effect=AssertionError('future teacher called')):
            x=m.observe_sequence(o,a)[0]
            o2=o.clone();o2[:,4:]=torch.randn_like(o2[:,4:])*100
            y=m.observe_sequence(o2,a)[0]
        self.assertTrue(torch.equal(x['h'][:,:4],y['h'][:,:4]))
        self.assertTrue(torch.equal(x['z'][:,:4],y['z'][:,:4]))

    def test_omitting_prior_draw_preserves_logits_and_imagination_draw(self):
        m=model('skip_prior_sample');s=m.rssm.initial_state(2,torch.device('cpu'))
        with patch.object(m.rssm.categorical,'forward',wraps=m.rssm.categorical.forward) as sample:
            out,info=m.rssm.observe_step(s,torch.ones(2,3),torch.ones(2,16));self.assertEqual(sample.call_count,1)
            self.assertIsNone(info['prior_z']);self.assertEqual(info['prior_logits'].shape,(2,16))
            m.rssm.imagine_step(out,torch.ones(2,3));self.assertEqual(sample.call_count,2)

    def test_timed_replay_rejects_missing_and_roundtrips(self):
        with tempfile.TemporaryDirectory() as d:
            m=ReplayBuffer(100,12,3,store_timing=True)
            with self.assertRaises(ValueError):m.add(torch.zeros(12).numpy(),0,0.,False)
            for i in range(30):m.add(torch.zeros(12).numpy(),0,0.,False,elapsed=.1+i*.001)
            m.save(d);n=ReplayBuffer(100,12,3,store_timing=True);n.load(d)
            batch=n.sample_sequences(2,4);self.assertTrue(torch.isfinite(batch['elapsed']).all())
            self.assertTrue((batch['elapsed']>0).all())
            ms=MultiStreamReplayBuffer(2,2000,12,3,store_timing=True)
            for stream in range(2):
                for _ in range(30):ms.add(torch.zeros(12).numpy(),0,0.,False,stream=stream,elapsed=.2)
            self.assertEqual(ms.sample_sequences(2,4)['elapsed'].shape,(2,4))
            self.assertEqual(ms.newest_sequences(4)['elapsed'].shape,(2,4))
            ms.save(d+'/multi');one=MultiStreamReplayBuffer(1,2000,12,3,store_timing=True)
            self.assertEqual(one.load(d+'/multi'),60)
            self.assertTrue(torch.allclose(one.newest_sequences(4)['elapsed'],torch.full((1,4),.2)))
            np.save(d+'/elapsed.npy',np.ones(3,np.float32))
            empty=ReplayBuffer(100,12,3,store_timing=True)
            with self.assertRaises(ValueError):empty.load(d)
            self.assertEqual(empty.size,0)

    def test_timing_growth_accounts_for_every_byte(self):
        from developmental_ai.world_model import replay_buffer as rb
        old=(rb.MEMORY_BUDGET.limit,rb.MEMORY_BUDGET.reserved,rb.MEMORY_BUDGET.source)
        try:
            rb.MEMORY_BUDGET.limit=0;rb.MEMORY_BUDGET.reserved=0;rb.MEMORY_BUDGET.source='unset'
            m=ReplayBuffer(1000,12,3,store_timing=True,growth={'enabled':True,'block_transitions':1000,'hard_max_gb':.01})
            self.assertEqual(m._row_bytes(),rb.bytes_per_row(12,3,0,False,False)+4)
            before=m.capacity;m._grow_pending=True;self.assertTrue(m.maybe_grow())
            self.assertGreater(m.capacity,before);self.assertEqual(len(m.elapsed),m.capacity)
            self.assertEqual(m.elapsed[np.arange(m.capacity)].shape,(m.capacity,))
            self.assertEqual(rb.MEMORY_BUDGET.reserved,m.capacity*m._row_bytes())
        finally:rb.MEMORY_BUDGET.limit,rb.MEMORY_BUDGET.reserved,rb.MEMORY_BUDGET.source=old

if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)
