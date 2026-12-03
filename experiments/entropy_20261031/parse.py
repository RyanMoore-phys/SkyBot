import glob,gzip,json,os,re,sys
import numpy as np
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from tools import descriptive_counts as D
S=sys.argv[1]
runs=sorted(glob.glob(S+'/ab_data/ab00/*'))+sorted(glob.glob(S+'/ab_data/campaign/*/runs/*'))
runs=[r for r in runs if os.path.isdir(r)]
P=re.compile(r'Policy: entropy ([\d.]+)/([\d.]+) nats')
T=re.compile(r'PPO trust region: approx_kl=([\d.]+).*?epochs run (\d+)/(\d+).*?rollout=([\d.]+) mb_max=([\d.]+).*?EV=(-?[\d.]+) clip=([\d.]+) \| I\(S;A\)=([\d.]+) nats cond=([\d.]+) probe I=([\d.]+) KL0=([\d.]+)')
F=re.compile(r'raw_adv_std=([\d.e+-]+) \(\|adv\|=([\d.e+-]+)\).*?max_prob=([\d.]+)')
C=re.compile(r'Reward census: base ([+-][\d.]+)/step \((\d+)% of the ([+-][\d.]+) drive\) = learning progress ([+-][\d.]+) \+ episodic novelty ([+-][\d.]+)')
def read(run,phase):
    rows=[];cur={}
    fs=sorted(glob.glob(f'{run}/results/{phase}/minecraft_skybot_run.log*'),key=lambda f:(0 if '.log.1' in f else 1))
    for f in fs:
        op=gzip.open if f.endswith('.gz') else open
        try:
            for ln in op(f,'rt',errors='replace'):
                m=P.search(ln)
                if m: cur={'H':float(m[1]),'Hmax':float(m[2])}; continue
                m=T.search(ln)
                if m and cur:
                    cur.update(kl=float(m[1]),ep=int(m[2]),roll=float(m[4]),mb=float(m[5]),ev=float(m[6]),clip=float(m[7]),I=float(m[8]),cond=float(m[9]),pI=float(m[10]),kl0=float(m[11]),stopped='KL-STOPPED' in ln);continue
                m=F.search(ln)
                if m and cur: cur.update(adv=float(m[1]),maxp=float(m[3]));continue
                m=C.search(ln)
                if m and cur:
                    cur.update(base=float(m[1]),drive=float(m[3]),lp=float(m[4]),epi=float(m[5]));rows.append(cur);cur={}
        except (OSError,EOFError): pass
    return rows
out=[]
for r in runs:
    src,tgt=read(r,'source'),read(r,'target')
    try: c=D.run_counts(r)
    except Exception: c=None
    out.append({'run':os.path.relpath(r,S+'/ab_data'),'src':src,'tgt':tgt,'counts':c})
json.dump(out,open(S+'/entropy/parsed.json','w'))
print(len(out),'runs;',sum(bool(o['src']) for o in out),'with source rows;',sum(bool(o['tgt']) for o in out),'with target rows')
print({k:type(v).__name__ for k,v in (next(o['counts'] for o in out if o['counts'])).items()} )
