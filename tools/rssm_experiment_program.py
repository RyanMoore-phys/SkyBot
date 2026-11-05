#!/usr/bin/env python3
"""Fifteen isolated RSSM experiments (GOV-020/ASS-025). Import starts nothing.

Every baseline is retrained in its comparison, with paired minibatches and
initializations. Host-only collection/training is admitted by the campaign.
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
import time
import shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PREFIX='rssmexp_20261030'
FEATURES=('burn_in','gradient_balance','blocked_core','dependent_prior','slow_context','adaptive_capacity','plasticity',
          'elapsed_time','residual_posterior','action_residual','masked_observations','randomized_starts','coupled_sampling','hindsight_teacher','skip_prior_sample')
UTILITY={'coupled_sampling','skip_prior_sample'}
ALPHA=.05/15
# Written by the engine into its working directory every time it closes. Never code, so never part of a snapshot's identity.
RUNTIME_ARTIFACTS={'_vizdoom.ini','_vizdoom'}


class InfrastructureStop(ValueError):
    """The program could not run (exit 4). Not a gate decision (exit 3) and never a result about a feature."""


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify():
    manifest=json.loads((ROOT/'EXPERIMENT_MANIFEST.json').read_text())
    digest=hashlib.sha256(json.dumps(manifest['files'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest!=manifest['snapshot']:raise ValueError('corrupt snapshot manifest')
    for name,digest in manifest['files'].items():
        if name in RUNTIME_ARTIFACTS:continue
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise InfrastructureStop('snapshot drift: '+name)
    for template in (ROOT/'experiment_overlays').glob('*.yaml'):
        deployed=ROOT.parent/(PREFIX+'_overlays')/template.name
        if not deployed.is_file() or template.read_bytes()!=deployed.read_bytes():raise InfrastructureStop('experiment overlay drift: '+template.name)
    if shutil.disk_usage(ROOT).free<30*1024**3:raise InfrastructureStop('less than 30 GiB free; resource gate stops new work')
    return manifest


def stages(c):
    code=str(Path(c.root)/(PREFIX+'_code'));tool=str(Path(code)/'tools/rssm_experiment_program.py')
    result=[]
    def cmd(suffix,title,args,req=(),hours=.05):
        sid=PREFIX+'_'+suffix
        result.append(dict(id=sid,title=title,kind='cmd',cmd=[c.py,tool,'--campaign',c.root,'--out',str(Path(c.stages)/sid),*args],
                           cwd=code,env={'PYTHONPATH':code},requires=list(req),on_fail='continue',est_hours=hours,blocked=None))
        return sid
    tests=cmd('contracts','ASS-025: all fifteen mechanisms, falsifiers and causal/timing/statistical contracts on CPU/CUDA',['contracts'],hours=.25)
    data=cmd('data','Collect fresh own-experience timed Doom data in three domains; executed-action credit only',['collect'],[tests],1.)
    qualified=cmd('data_check','Require timing, episode/domain separation, action purity and complete dataset provenance',['qualify'],[data])
    screens=[];confirm=[]
    for i,feature in enumerate(FEATURES,1):
        tag=f'e{i:02}'
        screen=cmd(tag+'_screen',f'E{i:02} {feature}: three paired seeds, 3000 steps; screening only',
                   ['compare','--feature',feature,'--phase','screen'],[qualified],1.2)
        gate=cmd(tag+'_admit',f'E{i:02}: mechanism/quality/cost screen, no adoption',['admit','--feature',feature],[screen])
        final=cmd(tag+'_confirm',f'E{i:02} {feature}: ten NEW paired seeds, 9000 steps; fixed family alpha .05/15',
                  ['compare','--feature',feature,'--phase','confirm'],[gate],8.)
        summary=cmd(tag+'_decision',f'E{i:02}: preregistered model/engineering decision, with all negative and inconclusive evidence',
                    ['decision','--feature',feature],[final])
        screens.append(screen);confirm.append(summary)
    # A single utility pipeline does not require every independent candidate
    # to pass. Each behavioral licence reads only its own confirmed result.
    viability=PREFIX+'_instrument'
    def evaluate(suffix,arms,seeds,req,hours):
        sid=PREFIX+'_'+suffix;out=str(Path(c.stages)/sid)
        command=[c.py,str(Path(code)/'tools/eval_runner.py'),'--root',out,'--source-games','doom','--target-game','doom',
                 '--seeds',','.join(map(str,seeds)),'--total-minutes','120','--source-frac',str(2/3)]
        for arm in arms:
            overlay='-' if arm.startswith('baseline') else str(Path(c.root)/(PREFIX+'_overlays')/(arm+'.yaml'))
            command+=['--arm',arm+'='+overlay]
        result.append(dict(id=sid,title='ASS-025 '+suffix+': fixed two-hour, same-snapshot, interleaved arms',kind='eval',root=out,
                           cmd=command+['--execute'],cwd=code,env={'EVAL_CODE':code,'EVAL_VENV':c.venv},requires=list(req),
                           on_fail='continue',est_hours=hours,blocked=None))
        return sid
    instrument=evaluate('instrument',['baseline'],[101,102],[qualified],4.)
    viable=cmd('instrument_check','Stop behavioral work if the new snapshot still has an empty checkpoint instrument',['instrument'],[instrument])
    aa=evaluate('aa',['baseline_a','baseline_b'],range(11,21),[viable],40.)
    aa_check=cmd('aa_check','Require ten complete calibrated A/A pairs and useful power before any behavioral comparison',['aa'],[aa])
    for i,feature in enumerate(FEATURES,1):
        if feature in UTILITY:continue
        tag=f'e{i:02}'
        licence=cmd(tag+'_behavior_admit','Require this package model confirmation plus valid calibration; no automatic promotion',
                    ['behavior_admit','--feature',feature],[confirm[i-1],aa_check])
        boot=cmd(tag+'_boot','Boot both arms on the snapshot before committing forty host-hours',
                 ['boot','--feature',feature],[licence],.2)
        ab=evaluate(tag+'_ab',['baseline',feature],range(1,11),[boot],40.)
        cmd(tag+'_analysis','Ten-seed canonical adaptation record with fixed family correction, costs and descriptive counts',
            ['behavior','--feature',feature],[ab,aa_check])
    return result


def collect(path,frames=18000):
    """Real-time collector: returned interval belongs to executed_action,
    not to the newly requested action (the historical real-time lag defect).
    Map/domain metadata grades splits only; it never enters the model.
    """
    import numpy as np,yaml,importlib.metadata
    from developmental_ai.environments.vizdoom_env import ViZDoomEnvAdapter
    cfg=yaml.safe_load((ROOT/'configs/games/doom.yaml').read_text())['game']
    # The engine writes _vizdoom.ini into its working directory when it closes. Inside the snapshot that read as drift and stopped
    # the whole program on 2026-10-31 (ASS-026 RX-20), so it runs in the stage's own directory, with an absolute game path.
    path=Path(path).resolve();engine_cwd=path.parent/'engine_cwd';engine_cwd.mkdir(parents=True,exist_ok=True)
    cfg=dict(cfg,rom=str(ROOT/cfg['rom']),realtime=True,checkpoint={'enabled':False},stuck={'enabled':False})
    previous_cwd=os.getcwd();os.chdir(engine_cwd)
    rng=np.random.default_rng(701);obs=[];act=[];dt=[];eps=[];domains=[];continues=[];purities=[];episode=0;dropped=0;started=time.monotonic()
    for domain,maps in enumerate((['MAP01','MAP02'],['MAP05','MAP06'],['MAP29','MAP30'])):
        env=ViZDoomEnvAdapter(dict(cfg,maps=maps),image_size=128,seed=701+domain)
        try:
            o,_=env.reset();requested=int(rng.integers(16));o,_,_,_,_=env.step(requested);received=time.monotonic();count=0;length=0
            while count<frames//3:
                if time.monotonic()-started>3600:raise ValueError('one-hour timed data collection cap reached')
                time.sleep(float(rng.choice([.05,.10,.20])))
                next_request=requested if rng.random()<.8 else int(rng.integers(16))
                next_o,_,term,trunc,info=env.step(next_request);now=time.monotonic()
                purity=float(info.get('executed_purity',0.));executed=info.get('executed_action')
                if executed is None or purity<.95 or not 0<now-received<5:
                    dropped+=1;episode+=1;length=0
                else:
                    obs.append((np.asarray(o).reshape(3,128,128).clip(0,1)*255).astype(np.uint8))
                    act.append(int(executed));dt.append(now-received);eps.append(episode);domains.append(domain)
                    continues.append(0. if term else 1.);purities.append(purity);count+=1;length+=1
                o,received,requested=next_o,now,next_request
                if term or trunc or length>=256:
                    o,_=env.reset();o,_,_,_,_=env.step(requested);received=time.monotonic();episode+=1;length=0
                if count and count%1000==0:print('collected',domain,count,'discarded mixed intervals',dropped,flush=True)
        finally:env.close();episode+=1
    os.chdir(previous_cwd)
    np.savez_compressed(path,obs=np.stack(obs),act=np.asarray(act,np.int64),elapsed=np.asarray(dt,np.float32),ep=np.asarray(eps,np.int64),
                        domain=np.asarray(domains,np.int64),continues=np.asarray(continues,np.float32),purity=np.asarray(purities,np.float32))
    write(Path(path).with_suffix('.json'),{'frames':len(obs),'dropped_mixed_intervals':dropped,'seed':701,
          'timing':'monotonic frame-delivery intervals; positive measured durations, executed-action labels',
          'domains':'MAP01/02, MAP05/06, held-out MAP29/30; domain metadata never enters model',
          'rom_sha256':hashlib.sha256(Path(cfg['rom']).read_bytes()).hexdigest(),
          'vizdoom':importlib.metadata.version('vizdoom'),'numpy':np.__version__,
          'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()})


def qualify(data):
    import numpy as np
    with np.load(data) as d:
        needed={'obs','act','elapsed','ep','domain','continues','purity'}
        if not needed<=set(d.files):raise ValueError('incomplete timed dataset')
        n=len(d['obs'])
        if n<18000 or any(len(d[k])!=n for k in needed):raise ValueError('dataset lengths incomplete')
        if d['obs'].shape!=(n,3,128,128) or d['obs'].dtype!=np.uint8:raise ValueError('wrong sensory shape or encoding')
        for key in needed-{'obs'}:
            if d[key].shape!=(n,) or not np.isfinite(d[key]).all():raise ValueError('invalid dataset column '+key)
        if not np.issubdtype(d['act'].dtype,np.integer) or ((d['act']<0)|(d['act']>=48)).any():raise ValueError('invalid executed action')
        if not np.issubdtype(d['ep'].dtype,np.integer) or (np.diff(d['ep'])<0).any():raise ValueError('noncontiguous episode identifiers')
        if not np.isin(d['continues'],[0.,1.]).all():raise ValueError('invalid terminal column')
        if ((d['continues'][:-1]==0)&(d['ep'][:-1]==d['ep'][1:])).any():raise ValueError('window crosses terminal observation')
        if not np.isfinite(d['elapsed']).all() or not ((d['elapsed']>0)&(d['elapsed']<5)).all():raise ValueError('invalid timing')
        if ((d['purity']<.95)|(d['purity']>1)).any():raise ValueError('mixed executed-action interval')
        if set(np.unique(d['domain']))!={0,1,2}:raise ValueError('missing distribution shift')
        for e in np.unique(d['ep']):
            if len(np.unique(d['domain'][d['ep']==e]))!=1:raise ValueError('episode crosses evaluation domain')
        for domain in range(3):
            if len(np.unique(d['ep'][d['domain']==domain]))<10:raise ValueError('too few independent episodes')
            # Check usable within-episode windows before spending GPU slots.
            ep=d['ep'][d['domain']==domain]
            windows=sum(max(0,int((ep==e).sum())-39) for e in np.unique(ep))
            if windows<256:raise ValueError('too few valid 40-frame windows in a domain')
        return {'frames':n,'episodes':len(np.unique(d['ep'])),'sha256':hashlib.sha256(Path(data).read_bytes()).hexdigest()}


def batch(d,starts,T,device):
    import numpy as np,torch
    ix=np.asarray(starts)[:,None]+np.arange(T)[None,:]
    o=torch.from_numpy(d['obs'][ix].astype(np.float32).reshape(len(starts),T,-1)/255).to(device)
    a=F_onehot(d['act'][ix],device)
    return o,a,torch.zeros((len(starts),T),device=device),torch.from_numpy(d['continues'][ix]).to(device),torch.from_numpy(d['elapsed'][ix]).to(device)


def F_onehot(a,device):
    import torch
    return torch.nn.functional.one_hot(torch.as_tensor(a,device=device),48).float()


def evaluate(m,d,starts,device,samples=8,return_rows=False):
    """Identical 32-frame sensory queries for every arm, no compute_loss shortcut.
    Time queries specify the measured target interval, not future visual data.
    """
    import torch
    was=m.training;private=None
    ex=m.rssm.experiment
    if ex is not None:private=ex._rng_state.clone()
    results=[];recon=[];deterministic=[];information=[];posterior_entropy=[];prior_entropy=[];rows=[]
    try:
        m.eval()
        with torch.no_grad():
            for k in range(0,len(starts),8):
                o,a,_,_,dt=batch(d,starts[k:k+8],32,device)
                states,infos=m.observe_sequence(o,a,elapsed=dt if ex is not None and ex.name=='elapsed_time' else None)
                latent=torch.cat([states['h'],states['z']],-1)
                re=(m.decoder(latent.reshape(-1,latent.shape[-1])).reshape_as(o)-o).square().mean((1,2))
                recon.append(float(re.mean()))
                shape=(*o.shape[:2],m.rssm.stochastic_size,m.rssm.stochastic_classes)
                lp=torch.log_softmax(infos['prior_logits'].reshape(shape).float(),-1)
                lq=torch.log_softmax(infos['posterior_logits'].reshape(shape).float(),-1)
                inf=(lq.exp()*(lq-lp)).sum(-1).sum(-1).mean(1)
                qe=-(lq.exp()*lq).sum(-1).mean((1,2));pe=-(lp.exp()*lp).sum(-1).mean((1,2))
                information.append(float(inf.mean()));posterior_entropy.append(float(qe.mean()));prior_entropy.append(float(pe.mean()))
                st0={'h':states['h'][:,15],'z':states['z'][:,15]}
                st=dict(st0);mode_predictions=[]
                for j in range(12):
                    if ex is not None and ex.name=='elapsed_time':ex.elapsed=dt[:,15+j]
                    st=m.rssm.imagine_step(st,a[:,15+j])
                    mode_predictions.append(m.decoder(torch.cat([st['h'],st['z']],-1)).clamp(0,1))
                de=torch.stack(mode_predictions,1).sub(o[:,16:28]).square().mean((1,2))
                deterministic.append(float(de.mean()))
                errors=[]
                for sample in range(samples):
                    devices=[device.index or 0] if device.type=='cuda' else []
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(50000+k*17+sample);m.rssm.categorical.train()
                        st=dict(st0);pred=[]
                        for j in range(12):
                            if ex is not None and ex.name=='elapsed_time':ex.elapsed=dt[:,15+j]
                            st=m.rssm.imagine_step(st,a[:,15+j])
                            pred.append(m.decoder(torch.cat([st['h'],st['z']],-1)).clamp(0,1))
                        errors.append(torch.stack(pred,1).sub(o[:,16:28]).square().mean((1,2)))
                    m.rssm.categorical.eval()
                sampled=torch.stack(errors).mean(0).cpu().tolist();results.extend(sampled)
                if return_rows:
                    for i,start in enumerate(starts[k:k+8]):
                        rows.append(dict(start=int(start),C2=sampled[i],reconstruction=float(re[i]),deterministic_mse=float(de[i]),
                                         raw_information=float(inf[i]),posterior_entropy=float(qe[i]),prior_entropy=float(pe[i])))
    finally:
        m.train(was)
        if ex is not None:
            ex.elapsed=None
            ex._rng_state.copy_(private)
    mean=lambda values:sum(values)/len(values)
    result={'C2':mean(results),'deterministic_mse':mean(deterministic),'reconstruction':mean(recon),'windows':len(results),
            'raw_information':mean(information),'posterior_entropy':mean(posterior_entropy),'prior_entropy':mean(prior_entropy),
            'prior_diagnostic':'posterior-prefix conditional estimate' if ex is not None and ex.name=='dependent_prior' else 'factorized'}
    if return_rows:result['rows']=rows
    return result


def evaluate_sets(m,d,queries,device):
    """One forward/query per unique window; seed remains the replicate."""
    union=sorted({int(v) for values in queries.values() for v in values})
    result=evaluate(m,d,union,device,return_rows=True);rows={r['start']:r for r in result['rows']}
    return {name:{**{k:sum(rows[int(s)][k] for s in starts)/len(starts) for k in rows[union[0]] if k!='start'},
                  'windows':len(starts),'unique_windows_evaluated':len(union),'prior_diagnostic':result['prior_diagnostic']}
            for name,starts in queries.items()}


def utility(m,name,device):
    import numpy as np,torch
    if name!='coupled_sampling':return {}
    m.eval();g=torch.Generator().manual_seed(4242)
    state=m.rssm.initial_state(1,device)
    # Fixed linear latent query: expectation is exact from categorical marginals.
    weight=torch.randn(m.rssm.stoch_dim,generator=g).to(device)
    actions=torch.nn.functional.one_hot(torch.tensor([0,1],device=device),48).float()
    values={}
    for coupled in (False,True):
        draws=[]
        with torch.no_grad():
            for seed in range(512):
                prediction=m.compare_actions(state,actions,seed=90000+seed,coupled=coupled)
                score=prediction['z']@weight;draws.append(float(score[1]-score[0]))
        values[coupled]=np.asarray(draws)
    independent,matched=values[False],values[True]
    vi=float(independent.var(ddof=1));vc=float(matched.var(ddof=1))
    if vi<=1e-10:raise ValueError('undefined counterfactual variance comparison')
    se=math.sqrt(vi/512+vc/512)
    return {'variance_ratio':vc/vi,'mean_difference_error':float(abs(matched.mean()-independent.mean())),
            'mean_difference_standard_error':se,'same_marginal_mean':bool(abs(matched.mean()-independent.mean())<=4*se),
            'query':'fixed linear latent projection, not a true environment counterfactual','samples':512}


def train_pair(feature,seed,steps,data,out,device_name='cuda',max_seconds=72000,selected_arms=None,joint_evaluation=False):
    import numpy as np,torch
    from tools import rssm_size_experiment as X
    from developmental_ai.world_model.experiments import IDS
    started=time.monotonic();device=torch.device(device_name)
    if device.type!='cuda':raise ValueError('learning comparisons are host CUDA only')
    with np.load(data) as archive:d={key:archive[key] for key in archive.files}
    T=40;burn=8
    all_windows=X.windows(d['ep'],T,set(np.unique(d['ep'])))
    # Split by whole episode; domain 2 is never trained. Context prefixes are
    # available to both samplers; only the burn-in arm consumes them in training.
    episode=np.unique(d['ep']);held=set(episode[::5]);train=set(episode)-held
    train_starts=all_windows[np.asarray([d['ep'][s] in train and d['domain'][s] in (0,1) for s in all_windows])]
    ev_starts=all_windows[np.asarray([d['ep'][s] in held or d['domain'][s]==2 for s in all_windows])]
    retention_starts=ev_starts[d['domain'][ev_starts]==0]
    shift_starts=ev_starts[d['domain'][ev_starts]==2]
    if min(len(train_starts),len(retention_starts),len(shift_starts))<32:raise ValueError('insufficient disjoint train/shift/retention windows')
    # Nonoverlapping evaluation windows within each episode.
    def independent_windows(values):
        chosen=[];last={}
        for s in values:
            ep=int(d['ep'][s])
            if s-last.get(ep,-1000)>=32:chosen.append(int(s));last[ep]=int(s)
        return np.asarray(chosen,np.int64)
    ev=independent_windows(ev_starts);ev=ev[np.random.default_rng(71).choice(len(ev),min(128,len(ev)),replace=False)]
    ret=independent_windows(retention_starts)[:64];shift=independent_windows(shift_starts)[:64]
    arrays={}
    order=tuple(selected_arms) if selected_arms is not None else (('baseline','changed') if seed%2 else ('changed','baseline'))
    if not order or len(set(order))!=len(order) or not set(order)<={'baseline','changed'}:raise ValueError('invalid selected arms')
    for arm in order:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        overlay={} if arm=='baseline' else {'experimental':{'name':feature}}
        m,B,_=X.build('tiny',128,device,wm=overlay,seed=seed)
        # Match parameter initialization and batches; additional experiment
        # randomness is private, and every update's global seed is paired.
        rng=np.random.default_rng(seed+1234);elapsed=0.;curve=[]
        for step in range(steps):
            if time.monotonic()-started>max_seconds:raise ValueError('predeclared resource cap reached; no automatic extension')
            domain=0 if step<steps*2//3 else 1
            pool=train_starts[d['domain'][train_starts]==domain]
            if not len(pool):raise ValueError('missing sequential training domain')
            picks=pool[rng.integers(len(pool),size=B)]
            o,a,r,c,dt=batch(d,picks,T,device)
            if not (arm=='changed' and feature=='burn_in'):o,a,r,c,dt=[x[:,burn:] for x in (o,a,r,c,dt)]
            torch.manual_seed(seed*100000+step)
            kw={'elapsed':dt} if arm=='changed' and feature=='elapsed_time' else {}
            torch.cuda.synchronize();t=time.perf_counter();metrics=m.train_step(o,a,r,c,**kw);torch.cuda.synchronize()
            duration=time.perf_counter()-t
            if step>=50:elapsed+=duration  # identical warm-up excluded from timing only
            if not all(math.isfinite(v) for v in metrics.values()):raise ValueError('nonfinite real training metric')
            if step in (steps*2//3-1,steps-1):
                probes=(evaluate_sets(m,d,{'retention':ret,'shift':shift,'primary':ev},device) if joint_evaluation else
                        {'retention':evaluate(m,d,ret,device),'shift':evaluate(m,d,shift,device),'primary':evaluate(m,d,ev,device)})
                curve.append({'step':step+1,**probes,'training':metrics})
                print(feature,seed,arm,step+1,curve[-1]['primary'],flush=True)
        stats={'seed':seed,'steps':steps,'curve':curve,'primary':curve[-1]['primary'],
               'retention':curve[-1]['retention'],'shift':curve[-1]['shift'],
               'parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),
               'seconds_per_step':elapsed/(steps-50),'peak_memory':torch.cuda.max_memory_allocated(),
               'mechanism':{} if m.rssm.experiment is None else {k:float(v) for k,v in m.rssm.experiment.last.items()},
               'utility':utility(m,feature,device) if arm=='changed' else {},'torch':torch.__version__,
               'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(),
               'python':sys.version,'device':str(device),'architecture':m.init_kwargs}
        torch.save({'model':m.state_dict(),'optimizer':m.optimizer.state_dict(),'architecture':m.init_kwargs,
                    'seed':seed,'steps':steps,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},out/(arm+f'_s{seed}.pt'))
        arrays[arm]=stats;del m,o,a,r,c,dt,kw
    checkpoints={name:hashlib.sha256((out/(name+f'_s{seed}.pt')).read_bytes()).hexdigest() for name in arrays}
    write(out/f'seed_{seed}.json',{'feature':feature,'id':IDS[feature],'seed':seed,'steps':steps,'arms':arrays,'checkpoint_hashes':checkpoints,
          'snapshot':json.loads((ROOT/'EXPERIMENT_MANIFEST.json').read_text())['snapshot'],
          'dataset_sha256':hashlib.sha256(Path(data).read_bytes()).hexdigest(),'episode_split':'whole episodes; held-out domain 2; sequential train 0 then 1',
          'evaluation_windows':[int(v) for v in ev],'retention_windows':[int(v) for v in ret],'shift_windows':[int(v) for v in shift],
          'arm_order':list(order),'joint_evaluation':joint_evaluation})


def decide(records,feature,phase):
    """Fixed-family exact directional test; no post-hoc seed/metric selection."""
    import numpy as np
    expected=[1,2,3] if phase=='screen' else list(range(201,211))
    if [r['seed'] for r in records]!=expected:raise ValueError('complete preregistered paired seeds required')
    ratios=[];cost=[];memory=[];parameters=[];utility_values=[];valid=True
    for record in records:
        if record['feature']!=feature or record['steps']!=(3000 if phase=='screen' else 9000):raise ValueError('wrong arm or learning budget')
        if (record['dataset_sha256']!=records[0]['dataset_sha256'] or record['snapshot']!=records[0]['snapshot']
                or record['evaluation_windows']!=records[0]['evaluation_windows']):raise ValueError('unmatched dataset, snapshot or evaluation queries')
        b,c=record['arms']['baseline'],record['arms']['changed']
        if any(v['seed']!=record['seed'] or v['steps']!=record['steps'] for v in (b,c)):raise ValueError('unpaired seed or update budget')
        for v in (b,c):
            values=[v['primary']['C2'],v['primary']['reconstruction'],v['primary']['raw_information'],v['primary']['posterior_entropy'],
                    v['retention']['C2'],v['shift']['C2'],v['seconds_per_step'],v['peak_memory'],v['parameters']]
            if not np.isfinite(values).all() or min(values)<=0:raise ValueError('invalid or collapsed learning evidence')
        ratio=c['primary']['C2']/b['primary']['C2'];ratios.append(ratio)
        cost.append(c['seconds_per_step']/b['seconds_per_step']);memory.append(c['peak_memory']/b['peak_memory']);parameters.append(c['parameters']/b['parameters'])
        valid=valid and c['retention']['C2']<=1.10*b['retention']['C2'] and c['shift']['C2']<=1.10*b['shift']['C2']
        valid=valid and c['primary']['reconstruction']<=1.10*b['primary']['reconstruction'] and c['primary']['raw_information']>=max(1.,.5*b['primary']['raw_information'])
        if feature in UTILITY:valid=valid and ratio<=1.02
        if feature=='coupled_sampling':
            u=c['utility'];utility_values.append(u['variance_ratio']);valid=valid and u['same_marginal_mean']
        if feature=='skip_prior_sample':utility_values.append(cost[-1])
        if feature=='plasticity':valid=valid and c['mechanism'].get('units_refreshed',0)>0
        if feature=='gradient_balance':valid=valid and c['mechanism'].get('gradient_conflict_mean',0)>.1
    x=np.asarray(ratios);target=np.asarray(utility_values if feature in UTILITY else ratios)
    if not np.isfinite(np.r_[x,target,cost,memory,parameters]).all():raise ValueError('invalid numerical evidence')
    guard=bool(valid and max(cost)<=1.25 and max(memory)<=1.25 and max(parameters)<=1.25)
    threshold=.8 if feature=='coupled_sampling' else .98 if feature=='skip_prior_sample' else .95
    if phase=='screen':approved=guard and float(x.mean())<=1.05
    else:approved=guard and bool((target<threshold).all()) and 2**(-len(target))<=ALPHA
    # Bonferroni simultaneous approximate paired bootstrap intervals are
    # reported; the exact directional rule, not this approximation, gates.
    samples=target[np.random.default_rng(20261030).integers(0,len(target),size=(50000,len(target)))].mean(1)
    interval=[float(v) for v in np.quantile(samples,[ALPHA/2,1-ALPHA/2])]
    equivalent=phase=='confirm' and guard and bool(((x>.98)&(x<1.02)).all()) and 2**(-len(x))<=ALPHA
    status='screen_pass' if phase=='screen' and approved else 'improvement' if approved else 'practical_equivalence' if equivalent else 'regression' if guard and (x>1.05).all() else 'inconclusive'
    return {'feature':feature,'phase':phase,'seeds':expected,'primary_ratios':ratios,'utility_ratios':utility_values,
            'mean_primary_ratio':float(x.mean()),'simultaneous_bootstrap_interval_approx':interval,'threshold':threshold,
            'median_primary_ratio':float(np.median(x)),'exact_estimand':'median paired seed ratio; all-ten sign test at declared threshold',
            'exact_median_upper_bound':float(target.max()),'upper_bound_confidence':1-2**(-len(target)),
            'family_alpha':ALPHA,'unanimous_directional_p':2**(-len(target)) if (target<threshold).all() else None,
            'numeric_guard':guard,'admit':approved,'status':status,'cost_ratios':cost,'memory_ratios':memory,'parameter_ratios':parameters,
            'scope':'engineering/estimator only' if feature in UTILITY else 'fixed-data model evidence; no behavioral claim',
            'automatic_promotion':False}


def canonical(campaign,suffix,arms,seeds,out,aa=None):
    from tools import eval_analyze as E
    stage=Path(campaign)/'stages'/(PREFIX+'_'+suffix);dirs={}
    for arm in arms:
        directory=stage/'scored'/arm;directory.mkdir(parents=True,exist_ok=True);dirs[arm]=directory
        for seed in seeds:
            rc=E.main(['score','--run-dir',str(stage/'runs'/f'{arm}_s{seed}'),'--game','doom','--budget-min','40','--out',str(directory/f'{arm}_s{seed}.json')])
            if rc:raise ValueError('crashed or missing completed evaluation')
    if len(arms)==1:return dirs
    cal=Path(campaign)/'stages'/(PREFIX+'_aa')/'scored'
    args=['compare','--base',str(dirs[arms[0]]),'--changed',str(dirs[arms[1]]),'--test-type','A/A' if aa is None else 'T1',
          '--aa-base',str(dirs[arms[0]] if aa is None else cal/'baseline_a'),'--aa-changed',str(dirs[arms[1]] if aa is None else cal/'baseline_b'),
          '--dev-baseline',PREFIX,'--title','ASS-025 '+suffix,'--out',str(out/'record.md')]
    E.main(args);record=json.loads((out/'record.json').read_text())
    if len(record['seeds'])!=len(seeds) or record['missing_seeds'] or record['excluded_seeds']:raise ValueError('empty/incomplete adaptation instrument')
    return record


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('command',choices=['contracts','collect','qualify','compare','admit','decision','instrument','aa','behavior_admit','boot','behavior'])
    ap.add_argument('--feature',choices=FEATURES);ap.add_argument('--phase',choices=['screen','confirm']);a=ap.parse_args(argv)
    manifest=verify();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);root=Path(a.campaign);data=root/'stages'/(PREFIX+'_data')/'data.npz'
    tag=None if a.feature is None else f'e{FEATURES.index(a.feature)+1:02}'
    if a.command=='contracts':
        for script in ('tests/world_model/_rssm_experiments_smoke.py','tests/campaign/_rssm_experiment_program_smoke.py'):
            subprocess.run([sys.executable,str(ROOT/script)],check=True,cwd=ROOT)
        import torch
        from developmental_ai.world_model.rssm import WorldModel
        if not torch.cuda.is_available():raise ValueError('CUDA required')
        for feature in FEATURES:
            m=WorldModel(obs_dim=3072,action_dim=48,deterministic_size=32,stochastic_size=4,stochastic_classes=4,hidden_dim=32,
                         pixel_obs=True,image_size=32,amp_dtype='bf16',experimental={'name':feature,'burn_in':2}).cuda()
            kw={'elapsed':torch.full((2,7),.1,device='cuda')} if feature=='elapsed_time' else {}
            metrics=m.train_step(torch.rand(2,7,3072,device='cuda'),torch.rand(2,7,48,device='cuda'),torch.zeros(2,7,device='cuda'),torch.ones(2,7,device='cuda'),**kw)
            if not all(math.isfinite(v) for v in metrics.values()):raise ValueError('CUDA nonfinite '+feature)
            del m
        write(out/'cuda.json',{'all_fifteen':True,'device':torch.cuda.get_device_name(),'torch':torch.__version__})
    elif a.command=='collect':collect(out/'data.npz')
    elif a.command=='qualify':write(out/'qualification.json',qualify(data))
    elif a.command=='compare':
        expected=json.loads((data.with_suffix('.json')).read_text())['sha256']
        if hashlib.sha256(data.read_bytes()).hexdigest()!=expected:raise ValueError('dataset changed')
        seeds=[1,2,3] if a.phase=='screen' else range(201,211);steps=3000 if a.phase=='screen' else 9000
        budget=out/'budget.json'
        if not budget.exists():write(budget,{'started_at':time.time(),'maximum_seconds':14400 if a.phase=='screen' else 72000,
                                            'downtime_counts_conservatively':True})
        clock=json.loads(budget.read_text())
        for seed in seeds:
            receipt=out/f'seed_{seed}.json'
            if receipt.exists():
                old=json.loads(receipt.read_text())
                if old['feature']!=a.feature or old['seed']!=seed or old['steps']!=steps or old['dataset_sha256']!=expected or old['snapshot']!=manifest['snapshot']:
                    raise ValueError('completed seed belongs to another immutable comparison')
                for arm,digest in old['checkpoint_hashes'].items():
                    if hashlib.sha256((out/(arm+f'_s{seed}.pt')).read_bytes()).hexdigest()!=digest:raise ValueError('completed seed checkpoint corrupted')
                print('reused complete seed',seed,flush=True);continue
            remaining=clock['maximum_seconds']-(time.time()-clock['started_at'])
            if remaining<=0:raise ValueError('predeclared comparison resource cap reached')
            train_pair(a.feature,seed,steps,data,out,max_seconds=remaining)
    elif a.command in ('admit','decision'):
        phase='screen' if a.command=='admit' else 'confirm';src=root/'stages'/(PREFIX+'_'+tag+'_'+phase)
        seeds=[1,2,3] if phase=='screen' else range(201,211)
        records=[json.loads((src/f'seed_{s}.json').read_text()) for s in seeds]
        decision=decide(records,a.feature,phase);write(out/'decision.json',decision)
        if a.command=='admit' and not decision['admit']:raise ValueError('screen did not admit confirmation')
    elif a.command=='instrument':
        dirs=canonical(root,'instrument',['baseline'],[101,102],out)
        rows=[json.loads(p.read_text()) for p in dirs['baseline'].glob('*.json')]
        useful=any('first_exit' in r['attained'] and 'first_exit' not in r['at_entry'] for r in rows)
        write(out/'instrument.json',{'useful':useful})
        if not useful:raise ValueError('two-hour instrument empty; behavioral comparisons blocked')
    elif a.command=='aa':
        r=canonical(root,'aa',['baseline_a','baseline_b'],list(range(11,21)),out)
        mde=r['power']['min_detectable_effect']
        if not r['aa']['calibrated'] or mde is None or not 0<=mde<=1:raise ValueError('A/A calibration lacks usable power')
    elif a.command=='behavior_admit':
        d=json.loads((root/'stages'/(PREFIX+'_'+tag+'_decision')/'decision.json').read_text())
        if not d['admit'] or d['scope'].startswith('engineering'):raise ValueError('no learning evidence for behavioral admission')
    elif a.command=='boot':
        from tools.arm_boot_check import main as boot_main
        # Use the established launcher and preserve complete logs, checking
        # both baseline and changed overlays before a long A/B.
        rc=boot_main(['--exp',str(out/'boots'),'--code',str(ROOT),'--venv','/workspace/devai/venv_mc',
                      '--overlays',str(root/(PREFIX+'_overlays')),'--names','baseline,'+a.feature,
                      '--minutes','4','--out',str(out/'boot.json'),'--strict'])
        if rc:return rc
    elif a.command=='behavior':
        from tools import descriptive_counts as D
        counts=D._runs_of(str(root/'stages'/(PREFIX+'_'+tag+'_ab')/'runs'))
        def finite_json(value):
            if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
            if isinstance(value,list):return [finite_json(v) for v in value]
            if isinstance(value,float) and not math.isfinite(value):return None
            return value
        write(out/'descriptive.json',{'scope':'descriptive only; does not replace the primary instrument','runs':finite_json(counts)})
        r=canonical(root,tag+'_ab',['baseline',a.feature],list(range(1,11)),out,aa=True)
        # Canonical record supplies per-seed uncertainty and A/A floor;
        # apply the TEN-seed unanimity requirement explicitly.
        positive=[v for v in r['per_seed'] if v['lo']>max(0,r['aa']['floor']) and v['d']>0]
        accept=len(positive)==10 and 2**-10<=ALPHA
        write(out/'adoption_evidence.json',{'positive_seeds':len(positive),'family_alpha':ALPHA,'directional_p':2**-10 if accept else None,
             'eligible_for_owner_review':accept,'automatic_promotion':False,'scope':'Doom development proxy only','snapshot':manifest['snapshot']})
    print('RSSM PROGRAM COMPLETED',a.command,flush=True);return 0


if __name__=='__main__':
    try:sys.exit(main())
    except InfrastructureStop as exc:
        print('RSSM PROGRAM INFRASTRUCTURE STOP:',exc,file=sys.stderr);sys.exit(4)
    except (ValueError,OSError,KeyError) as exc:
        print('RSSM PROGRAM STOP:',exc,file=sys.stderr);sys.exit(3)
