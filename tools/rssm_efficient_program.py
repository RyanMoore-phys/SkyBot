#!/usr/bin/env python3
"""ASS-025 Amendment 1: bounded shared controls, futility and tested concurrency.

Import starts nothing. Only campaign stages may start GPU/game work. Old runs
and the original rssmexp program remain immutable historical evidence.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rssm_experiment_program as P
PREFIX='rssmfast_20261031'
SNAPSHOT_DIRECTORY=PREFIX+'_code'
GROUPS=tuple(tuple(P.FEATURES[i:i+4]) for i in range(0,len(P.FEATURES),4))
SEEDS={'screen':(1,2,3),'confirm':tuple(range(201,211))}
STEPS={'screen':3000,'confirm':9000}
DRY_RUN_SEED=999;DRY_RUN_STEPS=60;DRY_RUN_ONLINE_MINUTES=6;DRY_RUN_ARM='elapsed_time'


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stage(root,suffix):return Path(root)/'stages'/(PREFIX+'_'+suffix)
def configure():P.PREFIX=PREFIX


def ordered(arms,seed,wave):
    result=list(arms);random.Random(20261030+seed*97+wave*104729).shuffle(result);return result


def stages(c):
    code=str(Path(c.root)/SNAPSHOT_DIRECTORY);tool=str(Path(code)/'tools/rssm_efficient_program.py');result=[]
    def add(suffix,args,req=(),hours=.05,kind='cmd'):
        sid=PREFIX+'_'+suffix
        result.append(dict(id=sid,title='ASS-025 A1 '+suffix,kind=kind,cwd=code,
                           cmd=[c.py,tool,'--campaign',c.root,'--out',str(Path(c.stages)/sid),*args],
                           env={'PYTHONPATH':code},requires=list(req),on_fail='continue',est_hours=hours,blocked=None))
        return sid
    contracts=add('contracts',['contracts'],hours=.3)
    data=add('data',['collect'],[contracts],1.)
    checked=add('data_check',['qualify'],[data])
    benchmark=add('concurrency',['benchmark'],[contracts],.5)
    # Every test before this stage used fixtures, and the first real step after collection stopped a 477-hour program. This runs the
    # real path once on a throwaway budget before any comparison is allowed to start. It is never evidence.
    dry=add('dryrun',['dryrun'],[checked],1.1)
    for entry in result:entry['early']=True
    ids={}
    for phase in ('screen','confirm'):
        for wave,features in enumerate(GROUPS,1):
            requirements=[checked,benchmark,dry] if phase=='screen' else [ids[('screen',wave)]]
            # Same per-arm estimates, one fresh baseline per seed per wave.
            hours=(1.2 if phase=='screen' else 8.)*(len(features)+1)/2+.25
            ids[(phase,wave)]=add(f'w{wave}_{phase}',['model-wave','--wave',str(wave),'--phase',phase],requirements,hours)
    candidates=add('candidates',['candidates'],[contracts])
    instrument=add('instrument',['evaluate','--mode','instrument'],[candidates],4.)
    instrument_gate=add('instrument_check',['instrument'],[instrument])
    aa=add('aa',['evaluate','--mode','aa'],[instrument_gate],40.)
    aa_gate=add('aa_check',['aa'],[aa])
    for wave,features in enumerate(GROUPS,1):
        active=[f for f in features if f not in P.UTILITY]
        boot=add(f'w{wave}_boot',['boot-wave','--wave',str(wave)],[ids[('confirm',wave)],aa_gate],(len(active)+1)*4/60)
        add(f'w{wave}_behavior',['behavior-wave','--wave',str(wave)],[boot,aa_gate],(len(active)+1)*20+.1)
    add('report',['report'],[contracts])
    return result


def partition(data):
    import numpy as np
    from tools import rssm_size_experiment as X
    starts=X.windows(data['ep'],40,set(np.unique(data['ep'])))
    held=set(np.unique(data['ep'])[::5])
    return starts[np.asarray([data['ep'][s] not in held and data['domain'][s] in (0,1) for s in starts])]


def identity(feature,seed,steps,data,kind):
    return dict(feature=feature,seed=seed,steps=steps,kind=kind,
                dataset_sha256=sha(data),snapshot=read(ROOT/'EXPERIMENT_MANIFEST.json')['snapshot'])


def worker_command(root,out,kind,feature,seed,steps,data=None,extra=()):
    command=[sys.executable,str(ROOT/'tools/rssm_efficient_program.py'),'--campaign',str(root),'--out',str(out),kind,
             '--feature',feature,'--seed',str(seed),'--steps',str(steps)]
    if data is not None:command+=['--data',str(data)]
    return command+list(extra)


def alive(meta):
    try:
        command=Path(f'/proc/{meta["pid"]}/cmdline').read_bytes().decode().replace('\x00',' ')
        return str(ROOT/'tools/rssm_efficient_program.py') in command and str(meta['out']) in command
    except OSError:return False


def launch(command,out,request):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        done=read(out/'complete.json')
        if done['request']!=request or not done['ok']:raise ValueError('invalid or failed completed worker '+str(out))
        return None
    if (out/'process.json').exists():
        meta=read(out/'process.json')
        if meta['request']!=request:raise ValueError('worker identity changed')
        if not alive(meta):raise ValueError('incomplete interrupted worker; no silent outcome-driven retry')
        return meta
    env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with (out/'worker.log').open('ab') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    meta={'pid':child.pid,'out':str(out),'request':request}
    dump(out/'process.json',meta)
    return {**meta,'child':child}


def wait_workers(handles,deadline):
    while True:
        pending=False
        for handle in handles:
            if handle is None:continue
            if alive(handle):pending=True
        if not pending:break
        if time.time()>deadline:
            for handle in handles:
                if handle and alive(handle):os.kill(handle['pid'],signal.SIGTERM)
            raise ValueError('wave resource cap reached; workers stopped, evidence incomplete')
        time.sleep(.2)
    for handle in handles:
        if handle and 'child' in handle:handle['child'].wait()


def load_job(out,request):
    out=Path(out);done=read(out/'complete.json')
    if not done['ok'] or done['request']!=request:raise ValueError('incomplete or mismatched worker')
    if request['kind']=='learn':
        raw=read(out/f'seed_{request["seed"]}.json');arm='baseline' if request['feature']=='baseline' else 'changed'
        if (raw['seed']!=request['seed'] or raw['steps']!=request['steps'] or raw['snapshot']!=request['snapshot']
                or raw['dataset_sha256']!=request['dataset_sha256']):raise ValueError('worker pairing or provenance mismatch')
        path=out/(arm+f'_s{request["seed"]}.pt')
        if sha(path)!=raw['checkpoint_hashes'][arm]:raise ValueError('corrupted worker checkpoint')
        config=raw['arms'][arm]['architecture'].get('experimental')
        if (request['feature']=='baseline' and config) or (request['feature']!='baseline' and (config or {}).get('name')!=request['feature']):
            raise ValueError('wrong model in worker receipt')
        return raw,arm,path
    return read(out/'result.json')


def paired_record(base,changed,feature,wave,seed,phase,steps=None):
    b,ba,bp=base;c,ca,cp=changed
    for key in ('seed','steps','snapshot','dataset_sha256','evaluation_windows','retention_windows','shift_windows','joint_evaluation'):
        if b[key]!=c[key]:raise ValueError('unpaired '+key)
    budget=STEPS[phase] if steps is None else steps
    if b['seed']!=seed or b['steps']!=budget:raise ValueError('wrong paired budget')
    return {'feature':feature,'seed':seed,'steps':budget,'snapshot':b['snapshot'],'dataset_sha256':b['dataset_sha256'],
            'evaluation_windows':b['evaluation_windows'],'arms':{'baseline':b['arms'][ba],'changed':c['arms'][ca]},
            'checkpoint_hashes':{'baseline':sha(bp),'changed':sha(cp)},'baseline_ref':str(bp),'changed_ref':str(cp),
            'wave':wave,'shared_control':True,'baseline_replicates':1,'comparisons_in_family':15}


def seed_ineligible(r,feature,phase):
    """Logical impossibility of the existing unanimous rule; not a harm test."""
    b,c=r['arms']['baseline'],r['arms']['changed']
    values=[v[k] for v in (b,c) for k in ('seconds_per_step','peak_memory','parameters')]
    values += [v[part]['C2'] for v in (b,c) for part in ('primary','retention','shift')]
    values += [v['primary'][k] for v in (b,c) for k in ('reconstruction','raw_information','posterior_entropy')]
    if not all(math.isfinite(float(x)) and x>0 for x in values):return 'invalid numerical evidence'
    for k in ('seconds_per_step','peak_memory','parameters'):
        if c[k]>1.25*b[k]:return k+' exceeds cost/size guard'
    for part in ('retention','shift'):
        if c[part]['C2']>1.10*b[part]['C2']:return part+' quality guard failed'
    if c['primary']['reconstruction']>1.10*b['primary']['reconstruction']:return 'reconstruction guard failed'
    if c['primary']['raw_information']<max(1.,.5*b['primary']['raw_information']):return 'information guard failed'
    ratio=c['primary']['C2']/b['primary']['C2']
    if feature in P.UTILITY and ratio>1.02:return 'engineering predictive quality guard failed'
    if feature=='plasticity' and c['mechanism'].get('units_refreshed',0)<=0:return 'no accepted plasticity refresh'
    if feature=='gradient_balance' and c['mechanism'].get('gradient_conflict_mean',0)<=.1:return 'no sufficient observed gradient conflict'
    if feature=='coupled_sampling' and not c['utility']['same_marginal_mean']:return 'marginal estimator check failed'
    if phase=='confirm':
        target=(c['utility']['variance_ratio'] if feature=='coupled_sampling' else
                c['seconds_per_step']/b['seconds_per_step'] if feature=='skip_prior_sample' else ratio)
        threshold=.8 if feature=='coupled_sampling' else .98 if feature=='skip_prior_sample' else .95
        if not math.isfinite(target) or target>=threshold:return 'one seed cannot meet unanimous confirmation threshold'
    return None


def isolated_cost(checkpoint,data,out,seed):
    """Discarded post-checkpoint optimizer steps, alone on the GPU. No learning result changes."""
    import numpy as np,torch
    from developmental_ai.world_model.growth import build_from_arch
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    m=build_from_arch(payload['architecture']).cuda();m.load_state_dict(payload['model'],strict=True)
    group=payload['optimizer']['param_groups'][0]
    m.optimizer=torch.optim.Adam(m.parameters(),lr=group['lr'],fused=bool(group.get('fused',False)))
    m.optimizer.load_state_dict(payload['optimizer']);m._want_fused=False
    with np.load(data) as archive:d={k:archive[k] for k in archive.files}
    pool=partition(d);rng=np.random.default_rng(seed+98765);ex=m.rssm.experiment;durations=[]
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    for step in range(56):
        o,a,r,c,dt=P.batch(d,pool[rng.integers(len(pool),size=8)],40,torch.device('cuda'))
        if ex is None or ex.name!='burn_in':o,a,r,c,dt=[x[:,8:] for x in (o,a,r,c,dt)]
        torch.manual_seed(seed*100000+50000+step)
        kw={'elapsed':dt} if ex is not None and ex.name=='elapsed_time' else {}
        torch.cuda.synchronize();start=time.perf_counter();metrics=m.train_step(o,a,r,c,**kw);torch.cuda.synchronize()
        if not all(math.isfinite(v) for v in metrics.values()):raise ValueError('nonfinite isolated cost probe')
        if step>=8:durations.append(time.perf_counter()-start)
    return {'seconds_per_step':sum(durations)/len(durations),'peak_memory':torch.cuda.max_memory_allocated(),
            'warmup':8,'measured_updates':48,'checkpoint_sha256':sha(checkpoint),'discarded_probe':True,'training_checkpoint_unchanged':True}


def benchmark_worker(feature,out,ready=None,go=None):
    import torch
    from tools import rssm_size_experiment as X
    torch.manual_seed(7100);device=torch.device('cuda')
    m,B,_=X.build('tiny',128,device,wm={} if feature=='baseline' else {'experimental':{'name':feature}},seed=7100)
    T=40 if feature=='burn_in' else 32
    generator=torch.Generator().manual_seed(7100)
    obs=torch.rand(B,T,49152,generator=generator).cuda()
    actions=torch.nn.functional.one_hot(torch.randint(48,(B,T),generator=generator),48).float().cuda()
    rewards=torch.zeros(B,T,device=device);cont=torch.ones_like(rewards)
    kw={'elapsed':torch.full_like(rewards,.1)} if feature=='elapsed_time' else {}
    torch.cuda.reset_peak_memory_stats()
    if ready:
        dump(ready,{'ready':True});deadline=time.monotonic()+120
        while not Path(go).exists():
            if time.monotonic()>deadline:raise ValueError('benchmark barrier timeout')
            time.sleep(.02)
    start=time.perf_counter()
    for step in range(32):
        # Include fresh CPU input preparation/transfer, rather than timing a
        # permanently device-resident batch alone.
        obs=torch.rand(B,T,49152,generator=generator).cuda()
        torch.manual_seed(7100000+step);metrics=m.train_step(obs,actions,rewards,cont,**kw)
        if not all(math.isfinite(v) for v in metrics.values()):raise ValueError('nonfinite benchmark')
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    h=hashlib.sha256()
    for key,value in sorted(m.state_dict().items()):
        h.update(key.encode());h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return {'feature':feature,'seconds':seconds,'fingerprint':h.hexdigest(),'peak_memory':torch.cuda.max_memory_allocated(),
            'peak_reserved':torch.cuda.max_memory_reserved(),
            'steps':32,'learning_evidence':False,'synthetic_only':True}


def concurrency_admission(base,changed,pair,wall,max_used,total):
    stable=(base['fingerprint']==pair[0]['fingerprint'] and changed['fingerprint']==pair[1]['fingerprint'])
    speed=(base['seconds']+changed['seconds'])/wall if wall>0 else 0.
    bound=sum(v.get('peak_reserved',0) for v in pair)/1024**2+1024
    return {'enabled':bool(stable and speed>=1.15 and total-max_used>=1024 and total-bound>=1024),'speedup':speed,
            'bit_exact':stable,'maximum_device_used_MiB':max_used,'device_total_MiB':total,
            'reserved_plus_context_bound_MiB':bound,
            'minimum_free_MiB':1024,'minimum_speedup':1.15}


def benchmark(root,out):
    # Only baseline+the measured feature pair is licensed, never two arbitrary candidates.
    out=Path(out);manifest=read(ROOT/'EXPERIMENT_MANIFEST.json')['snapshot']
    records=read(out/'admission.json')['pairs'] if (out/'admission.json').exists() else {}
    def one(feature,name,barrier=False):
        directory=out/name;request=dict(kind='bench-worker',feature=feature,seed=7100,steps=32,snapshot=manifest)
        extras=['--ready',str(directory/'ready.json'),'--go',str(out/(name.split('_')[0]+'_go'))] if barrier else []
        handle=launch(worker_command(root,directory,'bench-worker',feature,7100,32,extra=extras),directory,request)
        return directory,request,handle
    bdir,breq,bhandle=one('baseline','isolated_baseline');wait_workers([bhandle],time.time()+300)
    base=load_job(bdir,breq)
    for index,feature in enumerate(P.FEATURES):
        if feature in records:continue
        if feature=='skip_prior_sample':records[feature]={'enabled':False,'reason':'timing treatment always serial'};continue
        try:
            directory,request,handle=one(feature,'isolated_'+feature);wait_workers([handle],time.time()+300);changed=load_job(directory,request)
            tag=f'p{index}';jobs=[one('baseline',tag+'_base',True),one(feature,tag+'_changed',True)];deadline=time.time()+180
            while not all((d/'ready.json').exists() for d,_,_ in jobs):
                if time.time()>deadline or any((d/'complete.json').exists() for d,_,_ in jobs):raise ValueError('benchmark initialization failed')
                time.sleep(.05)
            started=time.perf_counter();(out/(tag+'_go')).touch();max_used=0;total=0
            while not all((d/'complete.json').exists() for d,_,_ in jobs):
                if time.time()>deadline:raise ValueError('concurrency benchmark timed out')
                line=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).splitlines()[0]
                used,total=map(int,line.split(','));max_used=max(max_used,used);time.sleep(.25)
            wall=time.perf_counter()-started;wait_workers([h for _,_,h in jobs],deadline)
            paired=[load_job(d,q) for d,q,_ in jobs]
            records[feature]=concurrency_admission(base,changed,paired,wall,max_used,total)
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as error:
            records[feature]={'enabled':False,'reason':str(error),'fallback':'serial'}
            # Any own benchmark children must finish before another pair starts.
            for process in out.glob('*/process.json'):
                meta=read(process)
                if alive(meta):os.kill(meta['pid'],signal.SIGTERM)
            wait_workers([read(p) for p in out.glob('*/process.json')],time.time()+30)
        dump(out/'admission.json',{'snapshot':manifest,'pairs':records,'maximum_workers':2,'learning_evidence':False})
    dump(out/'admission.json',{'snapshot':manifest,'pairs':records,'maximum_workers':2,'learning_evidence':False})


def batches(order,enabled):
    result=[];i=0
    while i<len(order):
        pair=order[i:i+2]
        feature=next((v for v in pair if v!='baseline'),None)
        if len(pair)==2 and 'baseline' in pair and feature!='skip_prior_sample' and enabled.get(feature,{}).get('enabled'):
            result.append(pair);i+=2
        else:result.append([order[i]]);i+=1
    return result


def decisions(root,wave,phase):
    path=stage(root,f'w{wave}_{phase}')/'decisions.json'
    return read(path) if path.exists() else {}


def model_wave(root,out,wave,phase):
    out=Path(out);features=list(GROUPS[wave-1]);data=stage(root,'data')/'data.npz'
    if sha(data)!=read(data.with_suffix('.json'))['sha256']:raise ValueError('dataset drift')
    if phase=='confirm':features=[f for f in features if decisions(root,wave,'screen').get(f,{}).get('admit')]
    results=read(out/'decisions.json') if (out/'decisions.json').exists() else {}
    active=[f for f in features if f not in results];records={f:[] for f in features}
    budget=out/'budget.json'
    if not budget.exists():dump(budget,{'started':time.time(),'seconds':(14400 if phase=='screen' else 72000)*(len(GROUPS[wave-1])+1)/2})
    limits=read(budget);deadline=limits['started']+limits['seconds']
    admission=read(stage(root,'concurrency')/'admission.json')
    if admission['snapshot']!=read(ROOT/'EXPERIMENT_MANIFEST.json')['snapshot'] or admission['maximum_workers']!=2:
        raise ValueError('concurrency admission belongs to another snapshot or capacity')
    enabled=admission['pairs']
    for seed in SEEDS[phase]:
        # Complete paired receipts are immutable; replaying them only rechecks eligibility.
        current=[]
        for feature in active:
            path=out/'pairs'/feature/f'seed_{seed}.json'
            if path.exists():
                r=read(path)
                for arm in ('baseline','changed'):
                    if sha(r[arm+'_ref'])!=r['checkpoint_hashes'][arm]:raise ValueError('paired checkpoint drift')
                records[feature].append(r)
                why=seed_ineligible(r,feature,phase)
                if why:results[feature]={'admit':False,'status':'not_eligible_early','reason':why,'observed_seeds':[r['seed'] for r in records[feature]],'not_a_regression_test':True}
                else:current.append(feature)
            else:current.append(feature)
        active=[f for f in current if f not in results]
        missing=[f for f in active if not (out/'pairs'/f/f'seed_{seed}.json').exists()]
        if not missing:
            if not active:break
            continue
        jobs={};order=ordered(['baseline',*missing],seed,wave)
        for pack in batches(order,enabled):
            if time.time()>=deadline:raise ValueError('wave resource cap reached before starting another job')
            handles=[]
            for feature in pack:
                if feature in results:continue
                directory=out/'jobs'/f's{seed}'/feature;request=identity(feature,seed,STEPS[phase],data,'learn')
                jobs[feature]=(directory,request)
                try:
                    handles.append(launch(worker_command(root,directory,'learn',feature,seed,STEPS[phase],data,
                                                        ['--maximum-seconds',str(max(1,deadline-time.time()))]),directory,request))
                except (ValueError,OSError,KeyError) as error:
                    if feature=='baseline':
                        for f in missing:results[f]={'admit':False,'status':'incomplete','reason':'baseline worker failed: '+str(error)}
                    else:results[feature]={'admit':False,'status':'incomplete','reason':'feature worker failed: '+str(error)}
            wait_workers(handles,deadline)
        # Cost and VRAM comparisons always run alone, including E15. Learning checkpoint is immutable.
        loaded={}
        for feature in order:
            if feature in results:continue
            directory,request=jobs[feature]
            try:
                raw,arm,checkpoint=load_job(directory,request)
                costdir=directory/'isolated_cost';costreq={**request,'kind':'cost','checkpoint':sha(checkpoint)}
                handle=launch(worker_command(root,costdir,'cost',feature,seed,STEPS[phase],data,['--checkpoint',str(checkpoint)]),costdir,costreq)
                wait_workers([handle],deadline);cost=load_job(costdir,costreq)
                if cost['checkpoint_sha256']!=sha(checkpoint) or not cost['discarded_probe']:raise ValueError('cost probe provenance failed')
                raw['arms'][arm]['training_seconds_per_step']=raw['arms'][arm]['seconds_per_step']
                raw['arms'][arm]['training_peak_memory']=raw['arms'][arm]['peak_memory']
                raw['arms'][arm].update(seconds_per_step=cost['seconds_per_step'],peak_memory=cost['peak_memory'],isolated_cost=cost)
                loaded[feature]=(raw,arm,checkpoint)
            except (ValueError,OSError,KeyError) as error:
                if feature=='baseline':
                    for f in missing:results[f]={'admit':False,'status':'incomplete','reason':'shared baseline invalid: '+str(error)}
                    break
                results[feature]={'admit':False,'status':'incomplete','reason':str(error)}
        if 'baseline' in loaded:
            for feature in missing:
                if feature in results:continue
                r=paired_record(loaded['baseline'],loaded[feature],feature,wave,seed,phase)
                dump(out/'pairs'/feature/f'seed_{seed}.json',r);records[feature].append(r)
                why=seed_ineligible(r,feature,phase)
                if why:results[feature]={'admit':False,'status':'not_eligible_early','reason':why,
                                         'observed_seeds':[v['seed'] for v in records[feature]],'not_a_regression_test':True}
        dump(out/'decisions.json',results);active=[f for f in active if f not in results]
        if not active:break
    for feature in active:
        results[feature]=P.decide(records[feature],feature,phase)
    for f in GROUPS[wave-1]:
        if f not in results:results[f]={'admit':False,'status':'screen_not_admitted','scope':'no confirmation started'}
    dump(out/'decisions.json',results)


def shared_analysis(base,changed,aa_base,aa_changed,out,test_type='T1'):
    import numpy as np
    from developmental_ai.evaluator import analysis,record,stats
    from tools import eval_analyze as E
    b,c,ab,ac=map(lambda p:E._load(str(p)),(base,changed,aa_base,aa_changed))
    if len(ab)!=10 or len(ac)!=10 or set(ab)!=set(range(11,21)) or set(ac)!=set(ab):raise ValueError('ten exact A/A seeds required')
    ckpts=next(iter(ab.values()))['checkpoints'];uninformative=stats.uninformative_checkpoints(ckpts,list(ab.values())+list(ac.values()))
    aa=analysis.paired_from_results(ab,ac,uninformative,np.random.default_rng(0))['pairs']
    r=analysis.analyse(b,c,aa,test_type=test_type,evidence_class='Doom development proxy; shared concurrent controls',
                       dev_baseline_id=PREFIX,arms=[Path(base).name,Path(changed).name],uninformative=uninformative,
                       required_seeds=10,deviations=['ASS-025 A1: shared baseline within a fixed wave; Bonferroni .05/15 retained'])
    mde=r.get('power',{}).get('min_detectable_effect')
    if mde is not None:r['power']['statement']=f'Ten-seed simultaneous design: minimum searched effect at 80% power is {mde:.3f}.'
    out=Path(out);out.mkdir(parents=True,exist_ok=True);dump(out/'record.json',r)
    (out/'record.md').write_text(record.render(r,'ASS-025 A1 '+Path(changed).name,time.strftime('%Y-%m-%d')))
    return r


def positive(row,floor):
    return math.isfinite(float(floor)) and all(math.isfinite(float(row[k])) for k in ('d','lo')) and row['d']>0 and row['lo']>max(0,floor)


def finite_json(v):
    if isinstance(v,dict):return {k:finite_json(x) for k,x in v.items()}
    if isinstance(v,list):return [finite_json(x) for x in v]
    return None if isinstance(v,float) and not math.isfinite(v) else v


def prune_completed(run):
    """Same retained-results policy as the campaign; only finished disposable run copies."""
    import shutil
    for sub in ('devai','snap_source_end/logs'):
        path=Path(run)/sub
        if path.is_dir() and not path.is_symlink():shutil.rmtree(path)


def evaluate_runs(root,out,arms,seeds,wave,allow_incomplete=False,total_minutes=120,budget_minutes=40):
    """Real-time agents remain serial; bounded CPU scoring overlaps later arms."""
    from tools import eval_analyze as E,descriptive_counts as D
    out=Path(out);out.mkdir(parents=True,exist_ok=True);scored=out/'scored';counts={};errors={}
    def score(arm,seed):
        run=out/'runs'/f'{arm}_s{seed}';target=scored/arm/f'{arm}_s{seed}.json';target.parent.mkdir(parents=True,exist_ok=True)
        if E.main(['score','--run-dir',str(run),'--game','doom','--budget-min',str(budget_minutes),'--out',str(target)]):raise ValueError('unscorable target '+str(run))
        counts=D.run_counts(str(run));prune_completed(run)
        return counts
    # Freeze the whole arm set and seed order once, even when resuming after an interruption.
    from developmental_ai.evaluator import protocol,runner
    plan=[]
    for seed in seeds:plan+=protocol.plan_runs(ordered(arms,seed,wave),[seed],total_minutes,2/3)
    files=[str(f) for f in ROOT.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc']
    overlays={a:'-' if a.startswith('baseline') else str(Path(root)/(PREFIX+'_overlays')/(a+'.yaml')) for a in arms}
    frozen=runner.file_hash(files+[o for o in overlays.values() if o!='-'])
    state=runner.EvalState.load_or_create(str(out/'eval_state.json'),plan,frozen)
    with ThreadPoolExecutor(max_workers=2) as cpu:
        futures={}
        while True:
            for rid,run in state.data['runs'].items():
                if run['status']=='done' and rid not in futures:
                    futures[rid]=cpu.submit(score,run['arm'],run['seed'])
            task=state.next_task()
            if task is None:break
            rid,phase,minutes=task;run=state.run(rid);env=dict(os.environ,EVAL_EXP=str(out),EVAL_CODE=str(ROOT),EVAL_VENV='/workspace/devai/venv_mc')
            command=['bash',str(ROOT/'tools/eval_run.sh'),phase,rid,str(run['seed']),overlays[run['arm']],'doom',str(minutes)]
            state.mark_started(rid,phase);rc=subprocess.call(command,cwd=ROOT,env=env)
            if rc==0:state.mark_phase_done(rid,phase,{'rc':0})
            else:state.mark_crash(rid,phase,'exit code '+str(rc))
        for rid,future in futures.items():
            try:counts[rid]=future.result();prune_completed(out/'runs'/rid)
            except (ValueError,OSError,KeyError) as error:errors[rid]=str(error)
    dump(out/'descriptive.json',finite_json(counts))
    missing={a:state.missing_seeds(a) for a in arms if state.missing_seeds(a)}
    dump(out/'evaluation_status.json',{'scoring_errors':errors,'missing_completed_runs':missing,'complete':not errors and not missing})
    if not allow_incomplete and (errors or missing):raise ValueError('missing or unscorable completed online seeds')
    return scored


def dry_run(root,out):
    """One real pass through what the waves will do: every feature's real learning worker, cost probe and paired record on the real
    dataset, then a short real online run through scoring and pruning, then a real boot check. All failures are collected, so one pass
    lists every defect. Nothing here is a result: the budgets are far too small and no later stage reads these numbers."""
    from tools.arm_boot_check import main as boot
    out=Path(out);data=stage(root,'data')/'data.npz';seed=DRY_RUN_SEED;steps=DRY_RUN_STEPS
    report={'learning_evidence':False,'seed':seed,'steps':steps,'checks':{}}
    def check(name,work):
        started=time.time()
        try:
            report['checks'][name]={'ok':True,'detail':work(),'seconds':round(time.time()-started,1)}
        except Exception as error:
            report['checks'][name]={'ok':False,'error':repr(error)[:600],'seconds':round(time.time()-started,1)}
        dump(out/'dryrun.json',report)
        print('DRY RUN',name,'ok' if report['checks'][name]['ok'] else report['checks'][name]['error'],flush=True)
    def learn(feature):
        directory=out/'jobs'/feature;request=identity(feature,seed,steps,data,'learn')
        handle=launch(worker_command(root,directory,'learn',feature,seed,steps,data,['--maximum-seconds','1800']),directory,request)
        wait_workers([handle],time.time()+1800)
        raw,arm,checkpoint=load_job(directory,request)
        costdir=directory/'isolated_cost';costreq={**request,'kind':'cost','checkpoint':sha(checkpoint)}
        handle=launch(worker_command(root,costdir,'cost',feature,seed,steps,data,['--checkpoint',str(checkpoint)]),costdir,costreq)
        wait_workers([handle],time.time()+600);cost=load_job(costdir,costreq)
        raw['arms'][arm].update(seconds_per_step=cost['seconds_per_step'],peak_memory=cost['peak_memory'],isolated_cost=cost)
        return raw,arm,checkpoint
    loaded={}
    def baseline():loaded['baseline']=learn('baseline');return 'worker and cost probe completed'
    check('learn_baseline',baseline)
    for feature in P.FEATURES:
        def one(feature=feature):
            if 'baseline' not in loaded:raise P.InfrastructureStop('no baseline to pair with')
            record=paired_record(loaded['baseline'],learn(feature),feature,0,seed,'screen',steps=steps)
            seed_ineligible(record,feature,'screen')
            return 'worker, cost probe and paired record completed'
        check('learn_'+feature,one)
    def online():
        minutes=DRY_RUN_ONLINE_MINUTES
        scored=evaluate_runs(root,out/'online',['baseline',DRY_RUN_ARM],[seed],0,total_minutes=minutes,budget_minutes=max(1,minutes//3))
        for arm in ('baseline',DRY_RUN_ARM):
            value=read(scored/arm/f'{arm}_s{seed}.json')
            if not {'attained','at_entry'}<=set(value):raise P.InfrastructureStop('scorer output lacks the fields the instrument gate reads')
        counts=read(out/'online'/'descriptive.json')
        if not counts or any(v is None for v in counts.values()):raise P.InfrastructureStop('no descriptive counts from a finished run')
        return {'scored_arms':['baseline',DRY_RUN_ARM],'runs_counted':len(counts)}
    check('online_phase_scoring_pruning',online)
    def booting():
        exp=out/'boot';exp.mkdir(parents=True,exist_ok=True)
        boot(['--exp',str(exp),'--code',str(ROOT),'--venv','/workspace/devai/venv_mc','--overlays',str(Path(root)/(PREFIX+'_overlays')),
              '--names','baseline','--minutes','4','--out',str(out/'boot.json')])
        if not read(out/'boot.json')['baseline']['ok']:raise P.InfrastructureStop('baseline arm did not boot: '+str(read(out/'boot.json')['baseline']))
        return 'baseline booted'
    check('boot_check',booting)
    P.verify()     # the real path must leave the snapshot exactly as it found it
    bad=[name for name,value in report['checks'].items() if not value['ok']]
    if bad:raise P.InfrastructureStop(f'dry run failed {len(bad)} of {len(report["checks"])} checks: '+', '.join(bad))


def boot_wave(root,out,wave):
    from tools.arm_boot_check import main as boot
    candidates=[f for f in GROUPS[wave-1] if f not in P.UTILITY and decisions(root,wave,'confirm').get(f,{}).get('admit')]
    if not candidates:dump(Path(out)/'admission.json',{'features':[],'reason':'no eligible model candidate'});return
    exp=Path(out)/'boots';exp.mkdir(parents=True,exist_ok=True)
    existing=read(Path(out)/'boot.json') if (Path(out)/'boot.json').exists() else {}
    missing=[f for f in ['baseline',*candidates] if f not in existing]
    if missing:
        boot(['--exp',str(exp),'--code',str(ROOT),'--venv','/workspace/devai/venv_mc','--overlays',str(Path(root)/(PREFIX+'_overlays')),
              '--names',','.join(missing),'--minutes','4','--out',str(Path(out)/'boot.json')])
    result=read(Path(out)/'boot.json')
    admitted=[f for f in candidates if result['baseline']['ok'] and result[f]['ok']]
    dump(Path(out)/'admission.json',{'features':admitted,'boot':result})


def behavior_wave(root,out,wave):
    out=Path(out);features=read(stage(root,f'w{wave}_boot')/'admission.json')['features']
    outcomes=read(out/'decisions.json') if (out/'decisions.json').exists() else {}
    active=[f for f in features if f not in outcomes];cal=stage(root,'aa')/'scored'
    for seed in range(1,11):
        checkpoint=out/f'seed_{seed}'
        # Persist exact active arms/order before starting this seed. A resume uses the same plan.
        planned=checkpoint/'arms.json'
        if planned.exists():arms=read(planned)['arms']
        else:
            if not active:break
            arms=['baseline',*active];dump(planned,{'arms':arms,'seed':seed,'wave':wave})
        scored=evaluate_runs(root,checkpoint,arms,[seed],wave,allow_incomplete=True)
        for feature in arms:
            if feature=='baseline':continue
            view=out/'scored'/feature;view.mkdir(parents=True,exist_ok=True)
            for arm,src in (('baseline',scored/'baseline'),(feature,scored/feature)):
                target=view/arm;target.mkdir(exist_ok=True)
                source=src/f'{arm}_s{seed}.json';destination=target/source.name
                if destination.exists() and destination.read_bytes()!=source.read_bytes():raise ValueError('scored evidence drift')
                if not destination.exists():destination.write_bytes(source.read_bytes())
            record=shared_analysis(view/'baseline',view/feature,cal/'baseline_a',cal/'baseline_b',out/'analysis'/feature)
            row=next((r for r in record['per_seed'] if r['seed']==seed),None)
            if row is None or not record['aa']['calibrated'] or not positive(row,record['aa']['floor']):
                outcomes[feature]={'admit':False,'status':'not_eligible_early','failed_seed':seed,'observed_seeds':record['seeds'],
                                   'reason':'unanimous uncertainty/AA-floor criterion cannot be met','not_a_regression_test':True}
            elif seed==10:
                accept=(record['seeds']==list(range(1,11)) and not record['missing_seeds'] and not record['excluded_seeds']
                        and all(positive(r,record['aa']['floor']) for r in record['per_seed']) and 2**-10<=P.ALPHA)
                outcomes[feature]={'admit':accept,'status':'eligible_for_owner_review' if accept else 'inconclusive',
                                   'seeds':record['seeds'],'family_alpha':P.ALPHA,'directional_p':2**-10 if accept else None,'automatic_promotion':False}
            dump(out/'decisions.json',outcomes)
        active=[f for f in active if f not in outcomes]
    dump(out/'decisions.json',outcomes)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('command',choices=['contracts','collect','qualify','benchmark','bench-worker','learn','cost','model-wave','candidates','dryrun',
                                     'evaluate','instrument','aa','boot-wave','behavior-wave','report'])
    ap.add_argument('--wave',type=int,choices=range(1,5));ap.add_argument('--phase',choices=SEEDS)
    ap.add_argument('--mode',choices=['instrument','aa']);ap.add_argument('--feature',choices=['baseline',*P.FEATURES])
    ap.add_argument('--seed',type=int);ap.add_argument('--steps',type=int);ap.add_argument('--data');ap.add_argument('--checkpoint')
    ap.add_argument('--ready');ap.add_argument('--go');ap.add_argument('--maximum-seconds',type=float,default=72000)
    a=ap.parse_args(argv);configure();manifest=P.verify();root=Path(a.campaign);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.command in ('learn','cost','bench-worker'):
        import torch
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        if not torch.cuda.is_available():raise ValueError('host CUDA required')
        request=(dict(kind=a.command,feature=a.feature,seed=7100,steps=32,snapshot=manifest['snapshot']) if a.command=='bench-worker'
                 else identity(a.feature,a.seed,a.steps,a.data,a.command))
        if a.command=='cost':request['checkpoint']=sha(a.checkpoint)
        try:
            if a.command=='learn':
                feature='burn_in' if a.feature=='baseline' else a.feature
                P.train_pair(feature,a.seed,a.steps,Path(a.data),out,max_seconds=a.maximum_seconds,
                             selected_arms=['baseline' if a.feature=='baseline' else 'changed'],joint_evaluation=True)
            elif a.command=='cost':dump(out/'result.json',isolated_cost(a.checkpoint,a.data,out,a.seed))
            else:dump(out/'result.json',benchmark_worker(a.feature,out,a.ready,a.go))
            dump(out/'complete.json',{'request':request,'ok':True})
        except Exception as error:
            dump(out/'complete.json',{'request':request,'ok':False,'reason':str(error)});raise
    elif a.command=='contracts':
        subprocess.run([sys.executable,str(ROOT/'tests/campaign/_rssm_efficient_program_smoke.py')],check=True)
        subprocess.run([sys.executable,str(ROOT/'tests/campaign/_campaign_stop_start_smoke.py')],check=True)
        return P.main(['--campaign',str(root),'--out',str(out),'contracts'])
    elif a.command=='collect':P.collect(out/'data.npz')
    elif a.command=='qualify':dump(out/'qualification.json',P.qualify(stage(root,'data')/'data.npz'))
    elif a.command=='dryrun':dry_run(root,out)
    elif a.command=='benchmark':benchmark(root,out)
    elif a.command=='model-wave':model_wave(root,out,a.wave,a.phase)
    elif a.command=='candidates':
        # A wave that did not finish is not a wave that found nothing.
        unfinished=[w for w in range(1,5) if not (stage(root,f'w{w}_confirm')/'decisions.json').exists()]
        if unfinished:raise P.InfrastructureStop(f'waves {unfinished} have no confirmation record; no conclusion about candidates is possible')
        eligible=[f for w in range(1,5) for f,d in decisions(root,w,'confirm').items() if f not in P.UTILITY and d.get('admit')]
        dump(out/'candidates.json',{'features':eligible})
        if not eligible:raise ValueError('no confirmed learning candidate; skip all behavioral work')
    elif a.command=='evaluate':
        evaluate_runs(root,out,['baseline'] if a.mode=='instrument' else ['baseline_a','baseline_b'],[101,102] if a.mode=='instrument' else range(11,21),0)
    elif a.command=='instrument':
        scores=[read(p) for p in (stage(root,'instrument')/'scored/baseline').glob('*.json')]
        useful=len(scores)==2 and any('first_exit' in v['attained'] and 'first_exit' not in v['at_entry'] for v in scores)
        dump(out/'instrument.json',{'useful':useful})
        if not useful:raise ValueError('empty two-hour instrument')
    elif a.command=='aa':
        scored=stage(root,'aa')/'scored';r=shared_analysis(scored/'baseline_a',scored/'baseline_b',scored/'baseline_a',scored/'baseline_b',out,'A/A')
        mde=r['power']['min_detectable_effect']
        if len(r['seeds'])!=10 or not r['aa']['calibrated'] or mde is None or not math.isfinite(mde) or not 0<=mde<=1:raise ValueError('invalid ten-seed A/A calibration/power')
    elif a.command=='boot-wave':boot_wave(root,out,a.wave)
    elif a.command=='behavior-wave':behavior_wave(root,out,a.wave)
    elif a.command=='report':
        report={'snapshot':manifest['snapshot'],'automatic_promotion':False,'stages':{}}
        for suffix in [*(f'w{w}_{p}' for p in SEEDS for w in range(1,5)),*(f'w{w}_behavior' for w in range(1,5))]:
            path=stage(root,suffix)/'decisions.json';report['stages'][suffix]=read(path) if path.exists() else {'status':'missing_or_blocked'}
        dump(out/'summary.json',report)
    print('RSSM EFFICIENT PROGRAM COMPLETED',a.command,flush=True);return 0


if __name__=='__main__':
    try:sys.exit(main())
    except P.InfrastructureStop as error:
        print('RSSM EFFICIENT PROGRAM INFRASTRUCTURE STOP:',error,file=sys.stderr);sys.exit(4)
    except (ValueError,OSError,KeyError) as error:
        print('RSSM EFFICIENT PROGRAM STOP:',error,file=sys.stderr);sys.exit(3)
