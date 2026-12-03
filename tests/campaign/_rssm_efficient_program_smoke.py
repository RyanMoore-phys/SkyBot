"""ASS-025 A1: sharing, futility, concurrency, persistence and ten-seed wiring.
Short CPU fixtures only; never starts a trainer, engine, host job or network.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import rssm_efficient_program as F
from tools import rssm_experiment_program as P

spec=importlib.util.spec_from_file_location('old_contract',Path(__file__).with_name('_rssm_experiment_program_smoke.py'))
fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)


class Efficient(unittest.TestCase):
    def test_fixed_small_groups_cover_all_fifteen_once(self):
        self.assertEqual(tuple(f for group in F.GROUPS for f in group),P.FEATURES)
        self.assertEqual([len(g) for g in F.GROUPS],[4,4,4,3])
        self.assertEqual(sum(len(g)+1 for g in F.GROUPS),19)
        self.assertEqual(sum(1+sum(f not in P.UTILITY for f in g) for g in F.GROUPS),17)

    def test_graph_complete_and_prerequisites_preserved(self):
        c=SimpleNamespace(root='/tmp/campaign',stages='/tmp/campaign/stages',py=sys.executable,venv='/tmp/venv')
        stages=F.stages(c);seen=set()
        for s in stages:
            self.assertNotIn(s['id'],seen);self.assertTrue(set(s['requires'])<=seen,s['id']);seen.add(s['id'])
            self.assertEqual(s['cwd'],'/tmp/campaign/'+F.SNAPSHOT_DIRECTORY)
        self.assertEqual(len(stages),27)
        self.assertAlmostEqual(sum(s['est_hours'] for s in stages),478.0833333333)
        for w in range(1,5):
            b=next(s for s in stages if s['id']==F.PREFIX+f'_w{w}_behavior')
            self.assertEqual(b['requires'],[F.PREFIX+f'_w{w}_boot',F.PREFIX+'_aa_check'])
        self.assertEqual(len(F.SEEDS['confirm']),10);self.assertEqual(F.STEPS,{'screen':3000,'confirm':9000})

    def test_order_reproducible_and_counterbalances_control(self):
        arms=['baseline',*F.GROUPS[0]]
        self.assertEqual(F.ordered(arms,201,1),F.ordered(arms,201,1))
        self.assertGreaterEqual(len({F.ordered(arms,s,1).index('baseline') for s in range(201,211)}),3)
        self.assertEqual(arms[0],'baseline')

    def test_futility_cannot_reject_a_complete_positive_confirmation(self):
        for name in P.FEATURES:
            rows=fixtures.records(feature=name)
            if name=='skip_prior_sample':
                for r in rows:r['arms']['changed']['primary']['C2']=1.01
            if name=='coupled_sampling':
                for r in rows:r['arms']['changed']['primary']['C2']=1.01
            self.assertTrue(P.decide(rows,name,'confirm')['admit'],name)
            self.assertTrue(all(F.seed_ineligible(r,name,'confirm') is None for r in rows),name)

    def test_one_failed_seed_prevents_unanimity_without_regression_claim(self):
        rows=fixtures.records();rows[3]['arms']['changed']['primary']['C2']=.96
        self.assertIsNotNone(F.seed_ineligible(rows[3],'residual_posterior','confirm'))
        self.assertFalse(P.decide(rows,'residual_posterior','confirm')['admit'])
        # A primary miss in a SCREEN is not by itself a proof that its mean fails.
        self.assertIsNone(F.seed_ineligible(rows[3],'residual_posterior','screen'))

    def test_futility_and_full_guards_agree_on_counterexamples(self):
        changes=[('seconds_per_step',1.3),('peak_memory',130.),('parameters',130)]
        for key,value in changes:
            rows=fixtures.records();rows[0]['arms']['changed'][key]=value
            self.assertIsNotNone(F.seed_ineligible(rows[0],'residual_posterior','confirm'))
            self.assertFalse(P.decide(rows,'residual_posterior','confirm')['admit'])
        for part in ('primary','retention','shift'):
            rows=fixtures.records();rows[0]['arms']['changed'][part]['C2']=float('nan')
            self.assertIsNotNone(F.seed_ineligible(rows[0],'residual_posterior','confirm'))
        for name,key in [('plasticity','units_refreshed'),('gradient_balance','gradient_conflict_mean')]:
            row=fixtures.records(feature=name)[0];row['arms']['changed']['mechanism'][key]=0
            self.assertIsNotNone(F.seed_ineligible(row,name,'screen'))

    def test_concurrency_requires_speed_fingerprint_and_memory(self):
        base={'seconds':10.,'fingerprint':'base'};changed={'seconds':10.,'fingerprint':'changed'}
        self.assertTrue(F.concurrency_admission(base,changed,[base,changed],15,6000,8151)['enabled'])
        for pair,wall,used in [([base,changed],19,6000),([base,changed],15,7500),([base,dict(changed,fingerprint='bad')],15,6000)]:
            self.assertFalse(F.concurrency_admission(base,changed,pair,wall,used,8151)['enabled'])
        huge=[dict(base,peak_reserved=4*1024**3),dict(changed,peak_reserved=4*1024**3)]
        self.assertFalse(F.concurrency_admission(base,changed,huge,15,6000,8151)['enabled'])

    def test_only_measured_baseline_feature_pairs_can_overlap(self):
        allow={n:{'enabled':True} for n in P.FEATURES}
        self.assertEqual(F.batches(['baseline','burn_in','blocked_core','slow_context'],allow),
                         [['baseline','burn_in'],['blocked_core'],['slow_context']])
        self.assertEqual(F.batches(['blocked_core','slow_context','baseline'],allow),[['blocked_core'],['slow_context','baseline']])
        self.assertEqual(F.batches(['baseline','burn_in'],{}),[['baseline'],['burn_in']])
        self.assertEqual(F.batches(['baseline','skip_prior_sample'],allow),[['baseline'],['skip_prior_sample']])

    def test_read_receipt_refuses_failed_request_and_corrupt_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);request=dict(kind='learn',feature='baseline',seed=201,steps=9000,snapshot='b'*64,dataset_sha256='a'*64)
            checkpoint=root/'baseline_s201.pt';checkpoint.write_bytes(b'fixture')
            raw={'seed':201,'steps':9000,'snapshot':'b'*64,'dataset_sha256':'a'*64,
                 'arms':{'baseline':{'architecture':{'experimental':None}}},'checkpoint_hashes':{'baseline':F.sha(checkpoint)}}
            F.dump(root/'seed_201.json',raw);F.dump(root/'complete.json',{'ok':True,'request':request})
            self.assertEqual(F.load_job(root,request)[1],'baseline')
            checkpoint.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):F.load_job(root,request)
            with self.assertRaises(ValueError):F.load_job(root,dict(request,seed=202))

    def test_pair_records_reference_one_control_and_require_same_queries(self):
        with tempfile.TemporaryDirectory() as td:
            bp=Path(td)/'base';cp=Path(td)/'changed';bp.write_bytes(b'b');cp.write_bytes(b'c')
            r=fixtures.records()[0]
            shared={k:r[k] for k in ('seed','steps','snapshot','dataset_sha256','evaluation_windows')}
            shared.update(retention_windows=[0],shift_windows=[32],joint_evaluation=True)
            b=dict(shared,arms={'baseline':r['arms']['baseline']});c=dict(shared,arms={'changed':r['arms']['changed']})
            p=F.paired_record((b,'baseline',bp),(c,'changed',cp),'residual_posterior',3,201,'confirm')
            self.assertTrue(p['shared_control']);self.assertEqual(p['baseline_replicates'],1)
            c['evaluation_windows']=[100]
            with self.assertRaises(ValueError):F.paired_record((b,'baseline',bp),(c,'changed',cp),'residual_posterior',3,201,'confirm')

    def test_joint_queries_deduplicate_without_changing_set_membership(self):
        import torch,numpy as np
        from developmental_ai.world_model.rssm import WorldModel
        torch.set_num_threads(1);m=WorldModel(obs_dim=12,action_dim=48,deterministic_size=16,stochastic_size=4,stochastic_classes=4,hidden_dim=16)
        d={'obs':np.zeros((64,12),np.uint8),'act':np.zeros(64,np.int64),'continues':np.ones(64,np.float32),'elapsed':np.full(64,.1,np.float32)}
        before=torch.get_rng_state()
        with patch.object(P,'evaluate',wraps=P.evaluate) as call:
            result=P.evaluate_sets(m,d,{'primary':[0,32],'retention':[0],'shift':[32]},torch.device('cpu'))
            self.assertEqual(call.call_count,1);self.assertEqual(call.call_args.args[2],[0,32])
        self.assertEqual(result['primary']['windows'],2)
        self.assertAlmostEqual(result['primary']['C2'],(result['retention']['C2']+result['shift']['C2'])/2)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_analysis_uses_ten_seeds_for_power_and_shared_controls(self):
        from developmental_ai.evaluator import analysis,record,stats
        from tools import eval_analyze as E
        scores={s:{'checkpoints':['first_exit']} for s in range(11,21)}
        response={'power':{'min_detectable_effect':.2}}
        with tempfile.TemporaryDirectory() as td,patch.object(E,'_load',return_value=scores),\
             patch.object(stats,'uninformative_checkpoints',return_value=[]),\
             patch.object(analysis,'paired_from_results',return_value={'pairs':[]}),\
             patch.object(analysis,'analyse',return_value=response) as call,patch.object(record,'render',return_value='fixture'):
            F.shared_analysis('base','changed','aa1','aa2',td)
            self.assertEqual(call.call_args.kwargs['required_seeds'],10)
            self.assertIn('Ten-seed',F.read(Path(td)/'record.json')['power']['statement'])

    def test_online_futility_rejects_nonfinite_floor_and_bounds(self):
        self.assertTrue(F.positive({'d':.3,'lo':.2},.1))
        for row,floor in [({'d':.3,'lo':.05},.1),({'d':.3,'lo':float('nan')},0),({'d':.3,'lo':.2},float('nan'))]:
            self.assertFalse(F.positive(row,floor))

    def test_worker_launch_never_restarts_completed_or_interrupted_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            req={'fixture':True};F.dump(Path(td)/'complete.json',{'ok':True,'request':req})
            with patch.object(F.subprocess,'Popen',side_effect=AssertionError('must not rerun')):
                self.assertIsNone(F.launch(['unused'],td,req))
            (Path(td)/'complete.json').unlink();F.dump(Path(td)/'process.json',{'pid':99999999,'out':td,'request':req})
            with patch.object(F,'alive',return_value=False),self.assertRaises(ValueError):F.launch(['unused'],td,req)

    # ---- 2026-10-31: the first real step after collection stopped the whole program on a false alarm (ASS-026 RX-20)
    def snapshot(self,td,extra=None):
        from tools import rssm_snapshot_manifest as M
        root=Path(td)/'code';(root/'tools').mkdir(parents=True);(root/'experiment_overlays').mkdir();(root/'configs/games').mkdir(parents=True);(root/'roms').mkdir()
        (root/'tools/a.py').write_text('code');(root/'configs/games/doom.yaml').write_text('game:\n  rom: roms/d.wad\n');(root/'roms/d.wad').write_text('wad')
        (root/'_vizdoom.ini').write_text('generated Oct 22')
        return root,M.build(root,'fixture',3,extra)

    def test_runtime_files_are_never_part_of_a_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            root,manifest=self.snapshot(td)
            self.assertIn('tools/a.py',manifest['files'])
            self.assertNotIn('_vizdoom.ini',manifest['files'])
            self.assertNotIn('EXPERIMENT_MANIFEST.json',manifest['files'])

    def test_collection_leaves_the_snapshot_verifiable(self):
        """The engine writes _vizdoom.ini into its working directory when it closes. This is the test that would have caught it."""
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            root,_=self.snapshot(td)
            seen=[]
            class Engine:
                def __init__(self,cfg,image_size,seed):seen.append(cfg['rom'])
                def reset(self):return np.zeros(3*128*128),{}
                def step(self,action):return np.zeros(3*128*128),0.,False,False,{'executed_purity':1.,'executed_action':action}
                def close(self):Path('_vizdoom.ini').write_text('generated just now')
            import types
            module=types.ModuleType('developmental_ai.environments.vizdoom_env');module.ViZDoomEnvAdapter=Engine
            out=Path(td)/'stage';out.mkdir()
            before=Path.cwd()
            os.chdir(root)
            try:
                with patch.dict(sys.modules,{'developmental_ai.environments.vizdoom_env':module}),patch.object(P,'ROOT',root),patch.object(P.time,'sleep',lambda s:None),patch.object(P.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)):
                    P.collect(out/'data.npz',frames=6)
                    self.assertEqual(Path.cwd().resolve(),root.resolve(),'the working directory comes back')
                    self.assertEqual((root/'_vizdoom.ini').read_text(),'generated Oct 22','the engine must not write into the snapshot')
                    self.assertTrue((out/'engine_cwd/_vizdoom.ini').exists())
                    self.assertTrue(Path(seen[0]).is_absolute(),'the game file must be found from any working directory')
                    P.verify()
            finally:os.chdir(before)

    def test_real_drift_still_stops_the_program_and_says_it_is_not_a_result(self):
        with tempfile.TemporaryDirectory() as td:
            root,_=self.snapshot(td)
            (root/'tools/a.py').write_text('changed')
            with patch.object(P,'ROOT',root):
                with self.assertRaises(P.InfrastructureStop) as caught:P.verify()
            self.assertIn('tools/a.py',str(caught.exception))
            self.assertIsInstance(caught.exception,ValueError,'existing handlers keep working')

    def test_an_old_manifest_listing_the_ini_does_not_stop_the_program(self):
        with tempfile.TemporaryDirectory() as td:
            root,manifest=self.snapshot(td)
            files=dict(manifest['files'],**{'_vizdoom.ini':'0'*64})
            manifest.update(files=files,snapshot=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest())
            (root/'EXPERIMENT_MANIFEST.json').write_text(json.dumps(manifest))
            with patch.object(P,'ROOT',root),patch.object(P.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)):P.verify()

    def test_infrastructure_stops_exit_4_and_gate_decisions_exit_3(self):
        source=Path(F.__file__).read_text()
        self.assertIn("sys.exit(4)",source);self.assertIn("sys.exit(3)",source)
        self.assertLess(source.index('except P.InfrastructureStop'),source.index('except (ValueError,OSError,KeyError) as error:\n        print('),'the narrower handler must come first')

    def test_candidates_cannot_read_a_missing_wave_as_no_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'out'
            with patch.object(P,'verify',return_value={'snapshot':'x'}):
                with self.assertRaises(P.InfrastructureStop):F.main(['--campaign',str(root),'--out',str(out),'candidates'])
                for w in range(1,5):
                    F.dump(F.stage(root,f'w{w}_confirm')/'decisions.json',{})
                with self.assertRaises(ValueError) as caught:F.main(['--campaign',str(root),'--out',str(out),'candidates'])
                self.assertNotIsInstance(caught.exception,P.InfrastructureStop,'all waves finished and none admitted: that is a decision')

    def test_no_comparison_can_start_before_the_real_path_ran(self):
        stages=F.stages(SimpleNamespace(root='/r',py='py',stages='/r/stages'))
        by={s['id']:s for s in stages}
        for w in range(1,5):self.assertIn(F.PREFIX+'_dryrun',by[F.PREFIX+f'_w{w}_screen']['requires'])
        early={s['id'] for s in stages if s.get('early')}
        self.assertEqual(early,{F.PREFIX+'_'+x for x in ('contracts','data','data_check','concurrency','dryrun')})
        self.assertTrue(all(r in early for s in stages if s.get('early') for r in s['requires']),'an early stage cannot wait for a late one')

    def test_dry_run_tries_everything_lists_every_failure_and_is_never_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'dry';out.mkdir()
            data=F.stage(root,'data')/'data.npz';data.parent.mkdir(parents=True);data.write_bytes(b'data')
            tried=[]
            def job(directory,request):
                tried.append((request['feature'],request['kind']))
                if request['kind']=='cost':return {'seconds_per_step':.1,'peak_memory':1}
                if request['feature']=='plasticity':raise ValueError('broken worker')
                arm='baseline' if request['feature']=='baseline' else 'changed'
                return {'arms':{arm:{}}},arm,data
            scored=root/'scored'
            for arm in ('baseline',F.DRY_RUN_ARM):
                F.dump(scored/arm/f'{arm}_s{F.DRY_RUN_SEED}.json',{'attained':[],'at_entry':[]})
            F.dump(out/'online/descriptive.json',{'a':{'kills':1}})
            F.dump(out/'boot.json',{'baseline':{'ok':True}})
            import types
            boot=types.ModuleType('tools.arm_boot_check');boot.main=lambda args:0
            with patch.dict(sys.modules,{'tools.arm_boot_check':boot}),patch.object(F,'identity',side_effect=lambda feature,seed,steps,data,kind:dict(feature=feature,kind=kind)),patch.object(F,'launch',return_value=None),patch.object(F,'wait_workers'),patch.object(F,'load_job',side_effect=job),\
                 patch.object(F,'paired_record',return_value={}),patch.object(F,'seed_ineligible',return_value=None),patch.object(F,'evaluate_runs',return_value=scored),patch.object(P,'verify'):
                with self.assertRaises(P.InfrastructureStop) as caught:F.dry_run(root,out)
            self.assertIn('learn_plasticity',str(caught.exception))
            report=F.read(out/'dryrun.json')
            self.assertFalse(report['learning_evidence'])
            self.assertEqual(len(report['checks']),len(P.FEATURES)+3,'one bad feature must not hide the others')
            self.assertEqual([k for k,v in report['checks'].items() if not v['ok']],['learn_plasticity'])
            self.assertIn(('skip_prior_sample','learn'),tried,'the last feature still ran')

    def test_schedule_supersession_preserves_records_and_refuses_started_work(self):
        from tools import campaign as C
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'campaign_state.json'
            c=C.Campaign.__new__(C.Campaign);c.c=SimpleNamespace(state_path=str(path))
            c.stages=[{'id':F.PREFIX+'_contracts'}]
            old={'created':'fixture','stages':{'rssmexp_20261030_contracts':{'status':'pending','attempts':0}}}
            F.dump(path,old);state=c._load()
            self.assertEqual(state['stages']['rssmexp_20261030_contracts'],old['stages']['rssmexp_20261030_contracts'])
            self.assertEqual(state['superseded_programs']['rssmexp_20261030']['replacement'],F.PREFIX)
            old['stages']['rssmexp_20261030_contracts']['status']='done';F.dump(path,old)
            with self.assertRaises(SystemExit):c._load()

    def test_pruning_preserves_scientific_results(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ('devai','snap_source_end/logs','results/target'):(root/name).mkdir(parents=True)
            (root/'results/target/proof.json').write_text('kept')
            F.prune_completed(root)
            self.assertFalse((root/'devai').exists());self.assertFalse((root/'snap_source_end/logs').exists())
            self.assertEqual((root/'results/target/proof.json').read_text(),'kept')

    def test_model_wave_shares_control_stops_one_feature_and_resumes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);code=root/'code';code.mkdir();F.dump(code/'EXPERIMENT_MANIFEST.json',{'snapshot':'b'*64})
            data=F.stage(root,'data')/'data.npz';data.parent.mkdir(parents=True);data.write_bytes(b'synthetic fixture only')
            F.dump(data.with_suffix('.json'),{'sha256':F.sha(data)})
            F.dump(F.stage(root,'concurrency')/'admission.json',{'snapshot':'b'*64,'maximum_workers':2,'pairs':{}})
            calls=[]
            def fake_worker(command,out,request):
                directory=Path(out);directory.mkdir(parents=True,exist_ok=True);calls.append(copy.deepcopy(request))
                if request['kind']=='learn':
                    arm='baseline' if request['feature']=='baseline' else 'changed'
                    raw=copy.deepcopy(fixtures.records(phase='screen' if request['steps']==3000 else 'confirm')[0])
                    raw.update(seed=request['seed'],steps=request['steps'],dataset_sha256=request['dataset_sha256'],
                               retention_windows=[0],shift_windows=[32],joint_evaluation=True)
                    stats=raw['arms'][arm];stats.update(seed=request['seed'],steps=request['steps'],architecture={
                        'experimental':None if arm=='baseline' else {'name':request['feature']}})
                    if request['feature']=='dependent_prior' and request['steps']==9000:stats['primary']['C2']=.96
                    raw['arms']={arm:stats};checkpoint=directory/f'{arm}_s{request["seed"]}.pt'
                    checkpoint.write_bytes(str(request).encode());raw['checkpoint_hashes']={arm:F.sha(checkpoint)}
                    F.dump(directory/f'seed_{request["seed"]}.json',raw)
                else:
                    F.dump(directory/'result.json',{'seconds_per_step':1.,'peak_memory':100.,'discarded_probe':True,
                                                  'checkpoint_sha256':request['checkpoint']})
                F.dump(directory/'complete.json',{'ok':True,'request':request})
                return None
            with patch.object(F,'ROOT',code),patch.object(F,'launch',side_effect=fake_worker),patch.object(F,'wait_workers'):
                F.model_wave(root,F.stage(root,'w1_screen'),1,'screen')
                self.assertEqual(sum(c['kind']=='learn' and c['feature']=='baseline' for c in calls),3)
                self.assertTrue(all(v['admit'] for v in F.decisions(root,1,'screen').values()))
                calls.clear();F.model_wave(root,F.stage(root,'w1_confirm'),1,'confirm')
                self.assertEqual(sum(c['kind']=='learn' and c['feature']=='baseline' for c in calls),10)
                self.assertEqual(sum(c['kind']=='learn' and c['feature']=='dependent_prior' for c in calls),1)
                result=F.decisions(root,1,'confirm')
                self.assertTrue(result['burn_in']['admit']);self.assertTrue(result['blocked_core']['admit'])
                self.assertEqual(result['dependent_prior']['status'],'not_eligible_early')
                with patch.object(F,'launch',side_effect=AssertionError('must not rerun completed work')):
                    F.model_wave(root,F.stage(root,'w1_confirm'),1,'confirm')

    def test_online_execution_is_serial_and_keeps_full_phase_budgets(self):
        from tools import eval_analyze as E,descriptive_counts as D
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);code=root/'code';(code/'tools').mkdir(parents=True)
            (code/'tools/eval_run.sh').write_text('fixture, never executed')
            overlay=root/(F.PREFIX+'_overlays');overlay.mkdir();(overlay/'burn_in.yaml').write_text('{}')
            out=root/'online';calls=[]
            def fake_phase(command,**kwargs):
                phase,rid=command[2:4];calls.append((rid,phase,float(command[-1])))
                (out/'runs'/rid/'devai').mkdir(parents=True,exist_ok=True)
                return 0
            def fake_score(argv):
                path=Path(argv[-1]);path.write_text(json.dumps({'seed':int(path.stem.split('_s')[-1])}));return 0
            with patch.object(F,'ROOT',code),patch.object(F.subprocess,'call',side_effect=fake_phase),\
                 patch.object(E,'main',side_effect=fake_score),patch.object(D,'run_counts',return_value={'count':1}):
                F.evaluate_runs(root,out,['baseline','burn_in'],[1,2],1)
                self.assertEqual(len(calls),8)
                for i in range(0,len(calls),2):
                    self.assertEqual(calls[i][0],calls[i+1][0]);self.assertEqual(calls[i][1:],('source',80.))
                    self.assertEqual(calls[i+1][1:],('target',40.))
                self.assertEqual(len(list((out/'scored').glob('*/*.json'))),4)
                self.assertFalse(any((out/'runs').glob('*/devai')))
                calls.clear();F.evaluate_runs(root,out,['baseline','burn_in'],[1,2],1)
                self.assertEqual(calls,[])

    def test_one_unscorable_feature_does_not_discard_other_online_arms(self):
        from tools import eval_analyze as E,descriptive_counts as D
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);code=root/'code';(code/'tools').mkdir(parents=True)
            (code/'tools/eval_run.sh').write_text('fixture')
            overlays=root/(F.PREFIX+'_overlays');overlays.mkdir()
            for f in ('burn_in','blocked_core'):(overlays/(f+'.yaml')).write_text('{}')
            out=root/'online'
            def score(argv):
                target=Path(argv[-1])
                if target.name.startswith('burn_in_'):return 3
                target.write_text(json.dumps({'seed':1}));return 0
            with patch.object(F,'ROOT',code),patch.object(F.subprocess,'call',return_value=0),\
                 patch.object(E,'main',side_effect=score),patch.object(D,'run_counts',return_value={'count':1}):
                scored=F.evaluate_runs(root,out,['baseline','burn_in','blocked_core'],[1],1,allow_incomplete=True)
                self.assertTrue((scored/'baseline/baseline_s1.json').exists())
                self.assertTrue((scored/'blocked_core/blocked_core_s1.json').exists())
                self.assertIn('burn_in_s1',F.read(out/'evaluation_status.json')['scoring_errors'])
                with self.assertRaises(ValueError):F.evaluate_runs(root,out,['baseline','burn_in','blocked_core'],[1],1)

if __name__=='__main__':unittest.main(verbosity=2)
