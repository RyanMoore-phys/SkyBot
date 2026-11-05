import glob,gzip,json,sys,numpy as np
S=sys.argv[1]; names=['noop','walk','back','left','right','fire','walk+fire','use','strafeL','strafeR','walk+L','walk+R','run','wpn+','wpn-','walk+use']
runs=sorted(glob.glob(S+'/ab_data/campaign/t2_rw5_executive/runs/*'))
seq=[];per=[]
for r in runs:
    rows=[]
    seen=set()
    for ph in ('source','target'):
        for ln in gzip.open(f'{r}/results/{ph}/learning.jsonl.gz','rt'):
            d=json.loads(ln)
            if d['total_timesteps'] in seen: continue
            seen.add(d['total_timesteps'])
            h=np.zeros(16);st=[];pb=[];nd=[];cph=[]
            for s,b in d['behaviour'].items():
                for k,v in (b.get('action_hist') or {}).items():
                    if int(k)<16:h[int(k)]+=v
                if b.get('still_frac') is not None:st.append(b['still_frac'])
            for s,e in d['exploration'].items():
                if isinstance(e,dict):
                    nd.append(e.get('net_displacement',np.nan));pb.append(e.get('path_blocks',np.nan));cph.append(e.get('new_cells_segment',np.nan))
            rows.append(dict(h=h/h.sum(),still=np.mean(st),nd=np.nanmean(nd),pb=np.nanmean(pb),nc=np.nanmean(cph),ph=ph))
    seq.append(rows)
n=min(len(r) for r in seq); print('runs',len(seq),'segments in common',n)
H=np.array([[x['h'] for x in r[:n]] for r in seq])
first,last=H[:,:2].mean((0,1)),H[:,-3:].mean((0,1))
sd=(H[:,-3:].mean(1)-H[:,:2].mean(1)).std(0)/np.sqrt(len(seq))
print('share of decisions: first 2 segments -> last 3 (uniform 6.25%)')
for i in np.argsort(-(last-first)):
    print(f'  {names[i]:10s} {100*first[i]:5.1f}% -> {100*last[i]:5.1f}%  change {100*(last[i]-first[i]):+5.1f} +- {100*sd[i]:.1f}')
for k in ('still','nd','pb','nc'):
    v=np.array([[x[k] for x in r[:n]] for r in seq]); print(f'{k}: first 3 segs {np.nanmean(v[:,:3]):.3f}, last source 3 {np.nanmean(v[:,8:11]):.3f}, last target 3 {np.nanmean(v[:,-3:]):.3f}')
