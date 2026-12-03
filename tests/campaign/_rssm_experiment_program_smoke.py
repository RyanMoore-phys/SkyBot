"""ASS-025 schedule, estimands and deliberate statistical counterexamples.
Pure synthetic evidence; no model pilot, game or network is started.
"""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import rssm_experiment_program as P


def records(feature='residual_posterior',phase='confirm',ratio=.90):
    seeds=[1,2,3] if phase=='screen' else list(range(201,211))
    result=[]
    for seed in seeds:
        b={'seed':seed,'steps':3000 if phase=='screen' else 9000,
           'primary':{'C2':1.,'reconstruction':1.,'raw_information':10.,'posterior_entropy':1.},'retention':{'C2':1.},'shift':{'C2':1.},'seconds_per_step':1.,'peak_memory':100.,'parameters':100,
           'mechanism':{'units_refreshed':3.,'gradient_conflict_mean':.3},'utility':{'variance_ratio':.5,'same_marginal_mean':True}}
        c=copy.deepcopy(b);c['primary']['C2']=ratio
        if feature=='skip_prior_sample':c['seconds_per_step']=.95
        result.append({'feature':feature,'seed':seed,'steps':b['steps'],'arms':{'baseline':b,'changed':c},
                       'dataset_sha256':'a'*64,'snapshot':'b'*64,'evaluation_windows':[0,32,64]})
    return result


class Program(unittest.TestCase):
    def test_complete_fifteen_feature_registry_and_graph(self):
        from developmental_ai.world_model.experiments import NAMES
        self.assertEqual(P.FEATURES,NAMES)
        c=SimpleNamespace(root='/tmp/protocol',stages='/tmp/protocol/stages',py=sys.executable,venv='/tmp/venv')
        stages=P.stages(c);seen=set()
        for s in stages:
            self.assertNotIn(s['id'],seen);self.assertTrue(set(s['requires'])<=seen,s['id']);seen.add(s['id'])
            self.assertEqual(s['cwd'],'/tmp/protocol/'+P.PREFIX+'_code')
        for i in range(1,16):self.assertIn(P.PREFIX+f'_e{i:02}_confirm',seen)
        self.assertEqual(len([s for s in stages if s['kind']=='eval' and s['id'].endswith('_ab')]),13)
        for s in stages:
            if s['kind']=='eval' and s['id'].endswith('_ab'):
                self.assertEqual(s['cmd'][s['cmd'].index('--seeds')+1],','.join(map(str,range(1,11))))
                self.assertEqual(s['cmd'][s['cmd'].index('--total-minutes')+1],'120')
                self.assertTrue(s['requires'][0].endswith('_boot'))

    def test_screens_cannot_be_confirmation(self):
        r=records(phase='screen')
        with self.assertRaises(ValueError):P.decide(r,'residual_posterior','confirm')
        self.assertEqual(P.decide(r,'residual_posterior','screen')['status'],'screen_pass')

    def test_ten_independent_positive_seeds_and_fixed_family_correction(self):
        d=P.decide(records(),'residual_posterior','confirm')
        self.assertTrue(d['admit']);self.assertEqual(d['unanimous_directional_p'],1/1024)
        self.assertLess(d['unanimous_directional_p'],d['family_alpha'])
        self.assertFalse(d['automatic_promotion'])

    def test_one_bad_seed_small_gain_cost_and_retention_reject(self):
        cases=[]
        r=records();r[-1]['arms']['changed']['primary']['C2']=1.01;cases.append(r)
        cases.append(records(ratio=.99))
        r=records();r[0]['arms']['changed']['seconds_per_step']=1.3;cases.append(r)
        r=records();r[0]['arms']['changed']['retention']['C2']=1.2;cases.append(r)
        for r in cases:self.assertFalse(P.decide(r,'residual_posterior','confirm')['admit'])

    def test_missing_duplicate_wrong_feature_wrong_budget_and_nan_fail(self):
        original=records()
        cases=[original[:-1],original+[original[0]],list(reversed(original))]
        r=records();r[0]['feature']='blocked_core';cases.append(r)
        r=records();r[0]['steps']=3000;cases.append(r)
        r=records();r[0]['arms']['changed']['primary']['C2']=float('nan');cases.append(r)
        r=records();r[0]['arms']['changed']['seed']=202;cases.append(r)
        r=records();r[0]['snapshot']='c'*64;cases.append(r)
        r=records();r[0]['dataset_sha256']='d'*64;cases.append(r)
        r=records();r[0]['evaluation_windows']=[1,33,65];cases.append(r)
        r=records();r[0]['arms']['baseline']['primary']['C2']=0.;cases.append(r)
        for r in cases:
            with self.assertRaises(ValueError):P.decide(r,'residual_posterior','confirm')

    def test_equivalence_and_regression_are_distinct_from_adoption(self):
        d=P.decide(records(ratio=1.),'residual_posterior','confirm')
        self.assertEqual(d['status'],'practical_equivalence');self.assertFalse(d['admit'])
        r=records(ratio=1.06)
        self.assertEqual(P.decide(r,'residual_posterior','confirm')['status'],'regression')

    def test_engineering_uses_own_estimator_and_time_outcomes(self):
        for name in ('coupled_sampling','skip_prior_sample'):
            r=records(feature=name,ratio=1.01)
            d=P.decide(r,name,'confirm');self.assertTrue(d['admit']);self.assertIn('engineering',d['scope'])
            if name=='coupled_sampling':r[0]['arms']['changed']['utility']['same_marginal_mean']=False
            else:r[0]['arms']['changed']['seconds_per_step']=1.
            self.assertFalse(P.decide(r,name,'confirm')['admit'])

    def test_plasticity_without_refresh_and_pcgrad_without_conflicts_reject(self):
        for name,key in (('plasticity','units_refreshed'),('gradient_balance','gradient_conflict_mean')):
            r=records(feature=name);r[0]['arms']['changed']['mechanism'][key]=0
            self.assertFalse(P.decide(r,name,'confirm')['admit'])

    def test_collapse_and_utility_quality_regression_are_rejected(self):
        r=records();r[0]['arms']['changed']['primary']['raw_information']=.5
        self.assertFalse(P.decide(r,'residual_posterior','confirm')['admit'])
        for name in P.UTILITY:
            self.assertFalse(P.decide(records(feature=name,ratio=1.03),name,'confirm')['admit'])

    def test_data_qualification_rejects_misalignment_and_bad_credit(self):
        import numpy as np
        class Archive(dict):
            @property
            def files(self):return list(self)
            def __enter__(self):return self
            def __exit__(self,*args):return False
        d=Archive(obs=np.broadcast_to(np.zeros((1,3,128,128),np.uint8),(18000,3,128,128)),
                  act=np.zeros(18000,np.int64),ep=np.repeat(np.arange(72),250),domain=np.repeat(np.arange(3),6000),
                  continues=np.ones(18000,np.float32),purity=np.ones(18000,np.float32),elapsed=np.full(18000,.1,np.float32))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'synthetic_fixture';path.write_bytes(b'fixture, never training evidence')
            with patch('numpy.load',return_value=d):self.assertEqual(P.qualify(path)['frames'],18000)
            for key,bad in [('elapsed',0.),('purity',float('nan')),('purity',.5),('act',48),('ep',100),('continues',0.)]:
                old=d[key][0];d[key][0]=bad
                with self.subTest(key=key,bad=bad),patch('numpy.load',return_value=d),self.assertRaises(ValueError):P.qualify(path)
                d[key][0]=old

    def test_model_queries_are_stochastic_and_restore_rng(self):
        import numpy as np,torch
        from developmental_ai.world_model.rssm import WorldModel
        torch.set_num_threads(1)
        m=WorldModel(obs_dim=12,action_dim=48,deterministic_size=16,stochastic_size=4,stochastic_classes=4,
                     hidden_dim=16,experimental={'name':'coupled_sampling'})
        d={'obs':np.zeros((64,12),np.uint8),'act':np.zeros(64,np.int64),'continues':np.ones(64,np.float32),'elapsed':np.full(64,.1,np.float32)}
        rng=torch.get_rng_state();private=m.rssm.experiment._rng_state.clone()
        stats=P.evaluate(m,d,[0,32],torch.device('cpu'))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(m.training)
        self.assertTrue(torch.equal(private,m.rssm.experiment._rng_state));self.assertGreater(stats['C2'],0)
        u=P.utility(m,'coupled_sampling',torch.device('cpu'))
        self.assertGreater(u['variance_ratio'],0.);self.assertTrue(u['same_marginal_mean'])

if __name__=='__main__':unittest.main(verbosity=2)
