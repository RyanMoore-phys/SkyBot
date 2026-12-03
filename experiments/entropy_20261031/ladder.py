"""Which lower criteria can fire, and how noisy are they? A/A runs ONLY (seeds 11-20, two identical arms), so nothing here selects on an A/B result."""
import glob,json,os,re,sys,numpy as np
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from tools import descriptive_counts as D
S=sys.argv[1]; A=S+'/ab_data/ab00'
STAMP=re.compile(r'^(\d\d):(\d\d):(\d\d) ');LINE=D.LINE
import ast
def events(run):
    pt=json.load(open(run+'/phase_target.json'));h,m,s=map(int,pt['start_hms'].split(':'));t0=h*3600+m*60+s;win=float(pt['minutes'])*60
    ev=[]
    for p in D.log_files(run+'/results/target'):
        with D._open(p) as fh:
            for ln in fh:
                mm=LINE.search(ln)
                if not mm:continue
                t=STAMP.match(ln)
                if not t:continue
                dt=(int(t[1])*3600+int(t[2])*60+int(t[3])-t0)%86400
                if dt>win:continue
                try:ev.append((dt,int(mm[1]),ast.literal_eval(mm[2])))
                except Exception:pass
    return sorted(ev,key=lambda x:x[0]),win
def series(ev,key):
    prev={};tot=0;out=[]
    for t,s,d in ev:
        v=float(d.get(key,0) or 0);p=prev.get(s,None)
        if p is None:prev[s]=v;continue      # first line of the phase is the baseline for the stream
        tot+=(v-p) if v>=p else v;prev[s]=v;out.append((t,tot))
    return out
R={}
for arm in 'ab':
    for sd in range(11,21):
        r=f'{A}/baseline_{arm}_s{sd}'
        if os.path.isdir(r):R[(arm,sd)]=events(r)
print('runs',len(R),'status lines per run',int(np.median([len(v[0]) for v in R.values()])))
def tta(srs,th,win):
    for t,v in srs:
        if v>=th:return t
    return None
print('\nCandidate: time to the Nth kill / item / across all 8 streams, counted from target entry')
print('criterion       reached%  median s  | paired A-A sd of (budget - time)')
rows={}
for key,ths in (('kills_total',(1,5,10,25,50,100,200,400)),('items_total',(1,5,10,25,50,75,100,150))):
    for th in ths:
        v={};
        for k,(ev,win) in R.items():
            t=tta(series(ev,key),th,win);v[k]=(win if t is None else t,t is not None)
        reach=np.mean([x[1] for x in v.values()])
        ts=[x[0] for x in v.values() if x[1]]
        diff=[v[('a',s)][0]-v[('b',s)][0] for s in range(11,21) if ('a',s) in v and ('b',s) in v]
        rows[(key,th)]=(reach,np.median(ts) if ts else np.nan,np.std(diff,ddof=1))
        print(f'{key[:5]} >= {th:<4d}   {100*reach:5.0f}%   {np.median(ts) if ts else float("nan"):7.0f}   | {np.std(diff,ddof=1):6.0f} s ({100*np.std(diff,ddof=1)/np.median(ts) if ts else 0:.0f}% of median)')
def auc(srs,ths,win):
    grid=np.arange(0,win+1,30);out=[]
    for t in grid:
        v=max([x[1] for x in srs if x[0]<=t],default=0);out.append(np.mean([v>=th for th in ths]))
    return float(np.mean(out))
L={'items ladder 5,10,25,50':('items_total',(5,10,25,50)),'kills ladder 10,25,50,100':('kills_total',(10,25,50,100)),'kills+items':None}
print('\nCandidate: attainment-curve area (ASS-007 primary form) on a reachable ladder')
for name,cfg in L.items():
    vals={}
    for k,(ev,win) in R.items():
        if cfg: vals[k]=auc(series(ev,cfg[0]),cfg[1],win)
        else: vals[k]=(auc(series(ev,'items_total'),(5,10,25,50),win)+auc(series(ev,'kills_total'),(10,25,50,100),win))/2
    diff=np.array([vals[('a',s)]-vals[('b',s)] for s in range(11,21) if ('a',s) in vals and ('b',s) in vals])
    m=np.mean(list(vals.values()));sdv=diff.std(ddof=1)
    print(f'{name:28s} mean {m:.3f}  A-A sd {sdv:.3f} ({100*sdv/m:.0f}% of mean)  mean A-A {diff.mean():+.3f}  MDE 5 seeds {100*2.8*sdv/np.sqrt(5)/m:.0f}%  10 seeds {100*2.8*sdv/np.sqrt(10)/m:.0f}%')
c={k:D.count_stream_increments(D.status_lines(D.log_files(A+f'/baseline_{k[0]}_s{k[1]}/results/target'),(lambda p:sum(int(x)*y for x,y in zip(p['start_hms'].split(':'),(3600,60,1))))(json.load(open(A+f'/baseline_{k[0]}_s{k[1]}/phase_target.json'))),1200)) for k in R}
print('\nCandidate: plain counts in the phase')
for m in ('kills','items','deaths'):
    diff=np.array([c[('a',s)][m]-c[('b',s)][m] for s in range(11,21) if ('a',s) in c and ('b',s) in c]);lvl=np.mean([v[m] for v in c.values()]);sdv=diff.std(ddof=1)
    print(f'{m:7s} level {lvl:6.0f}  A-A sd {sdv:5.0f} ({100*sdv/lvl:3.0f}%)   MDE 5 seeds {100*2.8*sdv/np.sqrt(5)/lvl:3.0f}%  10 seeds {100*2.8*sdv/np.sqrt(10)/lvl:3.0f}%  | effect for 50% chance all-seeds-positive: 5 seeds {100*1.13*sdv/lvl:3.0f}%, 10 seeds {100*1.49*sdv/lvl:3.0f}%')
