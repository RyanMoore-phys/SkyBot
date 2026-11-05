"""Pure host-scheduling/gating pre-flight. No pilot, trainer or GPU is started."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import wm_followup as W


def arm(seed,value=1.,profile='wp21'):
    return dict(seed=seed,eval_windows=256,profile=profile,params=100,s_per_step=1.,act_ms_2_streams=1.,
                calibration={'C2_sampled_mse':value},
                curve=[{'step':0,'z_info':5.},{'step':9000,'z_info':5.,'open_loop_mse':1.,'recon':1.}])


def fixtures():
    records=[{'steps':9000,'runs':{'base':arm(s),'21d':arm(s,.8),'29cyc':arm(s,.9,'wp29')}} for s in W.SEEDS]
    controls={'runs':{n:arm(1) for n in ('base','29back','conf_ens','conf_err')}}
    return records,controls


class Followup(unittest.TestCase):
    def test_independent_reproducible_model_initializations(self):
        import torch
        from tools import rssm_size_experiment as X
        with patch.object(X,'wm_cfg',return_value={}), patch.dict(X.SIZES,{'fixture':(32,4,4,32)}):
            models=[X.build('fixture',32,torch.device('cpu'),seed=s)[0] for s in (1,1,2)]
        weights=[next(m.encoder.parameters()).detach() for m in models]
        self.assertTrue(torch.equal(weights[0],weights[1]))
        self.assertFalse(torch.equal(weights[0],weights[2]))

    def test_serial_graph_and_budgets(self):
        c=SimpleNamespace(root='/tmp/fixture',stages='/tmp/fixture/stages',py=sys.executable,venv='/tmp/venv')
        plan=W.stages(c)
        seen=set()
        for s in plan:
            self.assertNotIn(s['id'],seen)
            self.assertTrue(set(s['requires'])<=seen,s['id'])
            seen.add(s['id'])
            self.assertEqual(s['cwd'],'/tmp/fixture/'+W.PREFIX+'_code')
            if s['kind']=='eval':
                self.assertEqual(s['cmd'][s['cmd'].index('--total-minutes')+1],'120')
                self.assertIn('--execute',s['cmd'])
        self.assertEqual(sum(s['est_hours'] for s in plan if s['kind']=='eval'),84.)
        for n in ('instrument','aa','ab_21d','ab_29cyc'):
            stage=next(s for s in plan if s['id']==W.PREFIX+'_'+n)
            self.assertTrue(stage['requires'])
        self.assertEqual(len([s for s in plan if '_model_s' in s['id'] and s['id'].rsplit('_s',1)[-1].isdigit()]),5)

    def test_positive_model_result_and_one_negative_seed(self):
        records,controls=fixtures()
        self.assertTrue(W.model_summary(records,controls)['arms']['21d']['eligible_for_behavior'])
        records[-1]['runs']['21d']['calibration']['C2_sampled_mse']=1.1
        self.assertFalse(W.model_summary(records,controls)['arms']['21d']['eligible_for_behavior'])

    def test_control_interference_and_numeric_cost_block_behavior(self):
        records,controls=fixtures()
        controls['runs']['conf_err']['calibration']['C2_sampled_mse']=1.5
        self.assertFalse(W.model_summary(records,controls)['arms']['21d']['eligible_for_behavior'])
        records,controls=fixtures()
        records[0]['runs']['21d']['s_per_step']=2.
        self.assertFalse(W.model_summary(records,controls)['arms']['21d']['eligible_for_behavior'])

    def test_short_missing_or_unpaired_replicas_rejected(self):
        records,controls=fixtures()
        for bad in (records[:-1],list(reversed(records))):
            with self.assertRaises(ValueError):W.model_summary(bad,controls)
        records[0]['steps']=3000
        with self.assertRaises(ValueError):W.model_summary(records,controls)
        records,controls=fixtures()
        records[0]['runs']['21d']['seed']=2
        with self.assertRaises(ValueError):W.model_summary(records,controls)

    def test_snapshot_tampering_rejected(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'a.py';p.write_text('original')
            (root/'WMFIX_MANIFEST.json').write_text(json.dumps({'files':{'a.py':hashlib.sha256(p.read_bytes()).hexdigest()}}))
            W.verify_snapshot(root)
            p.write_text('modified')
            with self.assertRaises(ValueError):W.verify_snapshot(root)

    def test_all_new_stage_ids_registered(self):
        from tools.campaign import build_stages
        c=SimpleNamespace(root='/tmp/fixture',stages='/tmp/fixture/stages',py=sys.executable,venv='/tmp/venv',
                          code='/tmp/fixture/code',ab00_root='/tmp/ab00',overlays='/tmp/fixture/overlays',
                          analysis='/tmp/fixture/analysis',gates='/tmp/fixture/gates')
        ids={s['id'] for s in build_stages(c)}
        self.assertTrue({s['id'] for s in W.stages(c)}<=ids)


if __name__=='__main__':unittest.main(verbosity=2)
