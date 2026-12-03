#!/usr/bin/env python3
"""ASS-023 corrective host campaign. No work starts on import.

Immutable snapshot, correctness before GPU pilots, and explicit feasibility /
calibration / package gates before any behavioral comparison. See GOV-019 11j.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREFIX = 'wmfix_20261030'
SEEDS = (1, 2, 3, 4, 5)
ARMS = ('21d', '29cyc')


def stages(c):
    """Pure campaign definitions; durations are estimates, never evidence."""
    code = str(Path(c.root) / (PREFIX + '_code'))
    tool = str(Path(code) / 'tools/wm_followup.py')
    data = str(Path(c.stages) / 'pc_pilot/data.npz')
    result = []
    def add(suffix, title, args, requires=(), hours=0.05, **extra):
        sid = PREFIX + '_' + suffix
        result.append(dict(id=sid, title=title, kind='cmd', cwd=code, env={'PYTHONPATH': code},
                           cmd=[c.py, tool, '--campaign', c.root, '--out', str(Path(c.stages)/sid), *args],
                           requires=list(requires), est_hours=hours, on_fail='continue', blocked=None, **extra))
        return sid
    tests = add('tests', 'Corrective CPU suites + CUDA optimizer/checkpoint verification', ['tests'], hours=0.2)
    controls = add('controls', 'Corrected no-feedback controls: base/back/confidence, 3000 steps, seed 1',
                   ['pilot', '--data', data, '--steps', '3000', '--seed', '1', '--arms', 'base,29back,conf_ens,conf_err'], [tests], 1.8)
    reps = [add(f'model_s{s}', f'Paired model-learning replica {s}: base/21d/29cyc, 9000 steps, 256 held-out windows',
                ['pilot', '--data', data, '--steps', '9000', '--seed', str(s), '--arms', 'base,21d,29cyc'],
                [tests, controls], 2.0) for s in SEEDS]
    long_free = add('free_long', 'WP-22 diagnostic: corrected free decoder and guard-off falsifier, 9000 steps (no promotion)',
                    ['pilot', '--data', data, '--steps', '9000', '--seed', '1', '--arms', 'base,22free,22free_nog'], [tests, controls], 2.5)
    summary = add('model_summary', 'Read all five replicas: paired sampled-error estimates, quality/cost and control checks',
                  ['summary'], [controls, *reps, long_free])
    candidate = add('candidate', 'Require a model-learning candidate before spending behavioral time', ['licence'], [summary])
    def evaluation(suffix, arms, seeds, requires, hours):
        sid = PREFIX + '_' + suffix
        out = str(Path(c.stages)/sid)
        cmd = [c.py, str(Path(code)/'tools/eval_runner.py'), '--root', out,
               '--source-games', 'doom', '--target-game', 'doom', '--seeds', ','.join(map(str,seeds)),
               '--total-minutes', '120', '--source-frac', str(2/3)]
        for arm in arms:
            overlay = '-' if arm.startswith('baseline') else str(Path(c.root)/(PREFIX+'_overlays')/(arm+'.yaml'))
            cmd += ['--arm', arm+'='+overlay]
        cmd += ['--execute']
        result.append(dict(id=sid, title=f'ASS-023 two-hour {suffix}: 80 min source + 40 min held-out target, interleaved arms',
                           kind='eval', root=out, cwd=code, env={'EVAL_CODE':code, 'EVAL_VENV':c.venv},
                           cmd=cmd, requires=list(requires), est_hours=hours, on_fail='continue', blocked=None))
        return sid
    viability = evaluation('instrument', ['baseline'], [101,102], [candidate], 4.0)
    viable = add('instrument_check', 'Require a newly attained first_exit before A/A: stop if the two-hour instrument is still empty',
                 ['instrument'], [viability])
    aa = evaluation('aa', ['baseline_a','baseline_b'], range(11,21), [viable], 40.0)
    aa_gate = add('aa_check', 'Require all ten completed A/A pairs and nonempty checkpoint calibration', ['aa'], [aa])
    for arm in ARMS:
        licence = add('licence_'+arm, f'Require five-replica model evidence and quality/cost gates for {arm}',
                      ['licence','--arm',arm], [summary,aa_gate])
        ab = evaluation('ab_'+arm, ['baseline',arm], SEEDS, [licence], 20.0)
        add('analysis_'+arm, f'Canonical five-seed checkpoint record for {arm}, plus descriptive counts (no automatic promotion)',
            ['behavior','--arm',arm], [ab,aa_gate])
    return result


def verify_snapshot(root=ROOT):
    root = Path(root)
    manifest = json.loads((root/'WMFIX_MANIFEST.json').read_text())
    for name, digest in manifest['files'].items():
        p = root/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError('snapshot differs: '+name)
    return manifest


def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def model_summary(records, controls):
    """Pre-registered primary: C2 sampled MSE; all five + paired bootstrap CI.

    These are fixed-data MODEL results. They cannot establish adaptation in play.
    """
    import numpy as np
    if len(records)!=5:
        raise ValueError('five replicas required')
    cr=controls['runs']; cb=cr['base']
    control_ok = all(abs(cr[n]['calibration']['C2_sampled_mse']/cb['calibration']['C2_sampled_mse']-1)<=.10
                     and abs(cr[n]['curve'][-1]['z_info']/cb['curve'][-1]['z_info']-1)<=.03
                     for n in ('29back','conf_ens','conf_err'))
    out={'evidence_class':'fixed-data model learning; no behavioral claim', 'controls_ok':control_ok, 'arms':{}}
    for arm in ARMS:
        if [r['runs']['base']['seed'] for r in records] != list(SEEDS):
            raise ValueError('replica seeds must be 1..5, paired within each result')
        ratios=[]; gates=[]
        from tools import wm_pilot as P, wm_calibration as C
        for r in records:
            if r.get('steps')!=9000:
                raise ValueError('9000-step replicas required')
            b,a=r['runs']['base'],r['runs'][arm]
            if a['seed']!=b['seed'] or a.get('eval_windows')!=b.get('eval_windows'):
                raise ValueError('unpaired replica')
            ratios.append(a['calibration']['C2_sampled_mse']/b['calibration']['C2_sampled_mse'])
            gates.append(P.gate_arm(b,a,C)['passed'] is True)
        x=np.asarray(ratios)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite model result')
        means=x[np.random.default_rng(20261030).integers(0,5,size=(20000,5))].mean(1)
        lo,hi=map(float,np.quantile(means,[.025,.975]))
        out['arms'][arm]={'ratios_C2':ratios,'mean_ratio':float(x.mean()),'paired_bootstrap_95':[lo,hi],
                          'numeric_gates':gates,'eligible_for_behavior':bool(control_ok and all(gates) and (x<1).all() and hi<1)}
    return out


def score_runs(campaign,suffix,arms,seeds):
    from tools import eval_analyze as E
    from types import SimpleNamespace
    root=Path(campaign)/'stages'/(PREFIX+'_'+suffix)
    scored={}
    for arm in arms:
        directory=root/'scored'/arm; directory.mkdir(parents=True,exist_ok=True)
        scored[arm]=directory
        for seed in seeds:
            run=root/'runs'/f'{arm}_s{seed}'
            out=directory/f'{arm}_s{seed}.json'
            rc=E.cmd_score(SimpleNamespace(run_dir=str(run),game='doom',game_filter=None,budget_min=40.,out=str(out)))
            if rc:
                raise ValueError(f'unscorable completed run: {run.name}')
    return scored


def compare_record(scored, aa, out, title, kind='T1'):
    from tools import eval_analyze as E
    argv=['compare','--base',str(scored[0]),'--changed',str(scored[1]),'--aa-base',str(aa[0]),'--aa-changed',str(aa[1]),
          '--test-type',kind,'--dev-baseline',PREFIX,'--title',title,'--out',str(Path(out)/'record.md')]
    E.main(argv)
    record=json.loads((Path(out)/'record.json').read_text())
    if not record['per_seed']:
        raise ValueError('EMPTY comparison; no learning claim and no further automatic extension')
    return record


def cuda_checks():
    import torch
    from developmental_ai.world_model.rssm import WorldModel
    if not torch.cuda.is_available():
        raise ValueError('CUDA required for host verification')
    def model(**kw):
        torch.manual_seed(7)
        return WorldModel(obs_dim=48,action_dim=3,stochastic_size=2,stochastic_classes=3,
                          deterministic_size=12,hidden_dim=16,**kw).cuda()
    for fused in (False,True):
        base=model(fused_adam=fused)
        probe=model(fused_adam=fused,confidence={'mode':'both','weight':1e6})
        for step in range(3):
            torch.manual_seed(11+step)
            fixture=(torch.rand(2,5,48,device='cuda'),torch.rand(2,5,3,device='cuda'),torch.zeros(2,5,device='cuda'),torch.ones(2,5,device='cuda'))
            for m in (base,probe):
                torch.manual_seed(31+step); m.train_step(*fixture)
            for name,p in base.named_parameters():
                if not torch.allclose(p,dict(probe.named_parameters())[name],atol=1e-6,rtol=1e-5):
                    raise ValueError('CUDA diagnostic interference: '+name)
    m=WorldModel(obs_dim=3072,action_dim=3,stochastic_size=2,stochastic_classes=3,deterministic_size=32,
                 hidden_dim=32,pixel_obs=True,image_size=32,grad_checkpoint=True,amp_dtype='bf16',
                 latent_target={'mode':'free','horizons':[1]}).cuda()
    values=m.train_step(torch.rand(2,4,3072,device='cuda'),torch.rand(2,4,3,device='cuda'),
                        torch.zeros(2,4,device='cuda'),torch.ones(2,4,device='cuda'))
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError('CUDA free/checkpoint/bf16 step is nonfinite')
    return {'device':torch.cuda.get_device_name(),'torch':torch.__version__,'fused_and_unfused_isolation':True,'bf16_free_checkpoint':True}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('command',choices=['tests','pilot','summary','licence','instrument','aa','behavior'])
    ap.add_argument('--data'); ap.add_argument('--steps',type=int,default=9000); ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--arms'); ap.add_argument('--arm',choices=ARMS)
    a=ap.parse_args(argv); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    manifest=verify_snapshot()
    campaign=Path(a.campaign); stage=campaign/'stages'
    if a.command=='tests':
        for test in ('world_model/_wm_report_regressions_smoke.py','campaign/_campaign_report_smoke.py','campaign/_wm_followup_smoke.py',
                     'world_model/_wm_confidence_smoke.py','world_model/_wm_objective_smoke.py','world_model/_wm_latent_target_smoke.py',
                     'world_model/_wm_anchored_cycle_smoke.py'):
            subprocess.run([sys.executable,str(ROOT/'tests'/test)],check=True,cwd=ROOT)
        dump(out/'cuda.json',cuda_checks())
    elif a.command=='pilot':
        from tools import wm_pilot as P
        if hashlib.sha256(Path(a.data).read_bytes()).hexdigest()!=manifest['data_sha256']:
            raise ValueError('fixed pilot dataset differs from the staged manifest')
        rc=P.main(['--data',a.data,'--out',str(out),'--steps',str(a.steps),'--seed',str(a.seed),
                   '--eval-windows','256','--arms',a.arms,'--device','cuda'])
        dump(out/'completion.json',{'pilot_exit':rc,'snapshot':manifest['snapshot'],'interpretation':'0/1 is completed evidence, not promotion'})
        if rc not in (0,1):
            return rc
    elif a.command=='summary':
        records=[json.loads((stage/(PREFIX+f'_model_s{s}')/'results.json').read_text()) for s in SEEDS]
        controls=json.loads((stage/(PREFIX+'_controls')/'results.json').read_text())
        report=model_summary(records,controls)
        report['free_diagnostic']=json.loads((stage/(PREFIX+'_free_long')/'verdict.json').read_text())
        dump(out/'summary.json',report); print(json.dumps(report,indent=2))
    elif a.command=='licence':
        report=json.loads((stage/(PREFIX+'_model_summary')/'summary.json').read_text())
        candidates=[k for k,v in report['arms'].items() if v['eligible_for_behavior']]
        dump(out/'licence.json',{'candidates':candidates,'requested':a.arm})
        if (a.arm and a.arm not in candidates) or not candidates:
            raise ValueError('no eligible model evidence for this behavioral stage; do not extend automatically')
    elif a.command=='instrument':
        dirs=score_runs(campaign,'instrument',['baseline'],[101,102])
        rows=[json.loads(p.read_text()) for p in dirs['baseline'].glob('*.json')]
        viable=any('first_exit' in r['attained'] and 'first_exit' not in r['at_entry'] for r in rows)
        dump(out/'viability.json',{'viable':viable,'rule':'at least one new first_exit in two 120-minute runs'})
        if not viable:
            raise ValueError('two-hour checkpoint instrument still uninformative; A/A and A/B remain blocked')
    elif a.command=='aa':
        dirs=score_runs(campaign,'aa',['baseline_a','baseline_b'],range(11,21))
        r=compare_record([dirs['baseline_a'],dirs['baseline_b']],[dirs['baseline_a'],dirs['baseline_b']],out,'Corrected two-hour A/A','A/A')
        if len(r['seeds'])!=10 or not r['aa']['calibrated']:
            raise ValueError('all ten calibrated A/A pairs required')
    elif a.command=='behavior':
        dirs=score_runs(campaign,'ab_'+a.arm,['baseline',a.arm],SEEDS)
        aa=stage/(PREFIX+'_aa')/'scored'
        r=compare_record([dirs['baseline'],dirs[a.arm]],[aa/'baseline_a',aa/'baseline_b'],out,'Corrected two-hour '+a.arm)
        from tools import descriptive_counts as D
        raw=stage/(PREFIX+'_ab_'+a.arm)/'runs'
        counts=D._runs_of(str(raw))
        dump(out/'descriptive.json',{'runs':counts})
        if len(r['seeds'])!=5:
            raise ValueError('all five scored seeds required; no claim')
    print('WM FOLLOW-UP COMPLETED:',a.command,flush=True)
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError) as error:
        print('WM FOLLOW-UP STOP:',error,file=sys.stderr)
        sys.exit(3)
