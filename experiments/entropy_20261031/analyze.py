import json,sys,numpy as np
S=sys.argv[1]; R=json.load(open(S+'/entropy/parsed.json'))
med=lambda x:float(np.median(x))
full=[r for r in R if r['src'] and r['tgt']]
print('runs with both phases',len(full),[r['run'].split('/')[1] for r in full][:1])
print('\n== rw5 ten runs, SOURCE then TARGET, median by segment')
print('seg  H%    H    I(S;A) probeI  KL0   rolloutKL cumKL  EV   clip  adv   drive  epi   stopped')
n=max(len(r['src']) for r in full)
for ph,N in (('src',n),('tgt',max(len(r['tgt']) for r in full))):
    for i in range(N):
        rows=[r[ph][i] for r in full if len(r[ph])>i and 'kl0' in r[ph][i]]
        if not rows: continue
        cum=[sum(x['roll'] for x in r[ph][:i+1] if 'roll' in x) for r in full if len(r[ph])>i]
        g=lambda k:med([x[k] for x in rows])
        print(f"{ph}{i:02d} {100*g('H')/g('Hmax'):5.1f} {g('H'):.3f} {g('I'):.3f}  {g('pI'):.3f}  {g('kl0'):.3f}  {g('roll'):.3f}    {med(cum):.3f}  {g('ev'):.2f} {g('clip'):.2f} {g('adv'):.3f} {g('drive'):+.4f} {g('epi'):+.4f} {np.mean([x['stopped'] for x in rows]):.2f}")
# Churn: end of target
print('\n== churn: KL from first policy vs what the updates spent (rw5, end of source)')
ratio=[];cum_=[];k0=[];ns=[]
for r in full:
    rows=[x for x in r['src'] if 'kl0' in x]
    c=sum(x['roll'] for x in rows);n_=len(rows);m=c/n_
    ratio.append(rows[-1]['kl0']/c);cum_.append(c);k0.append(rows[-1]['kl0']);ns.append(n_)
print(f" updates n={med(ns):.0f} sum of per-update KL={med(cum_):.3f} KL0 at the end={med(k0):.3f}  straight-line would be n^2*k={med(ns)**2*med(cum_)/med(ns):.2f}, random walk would be n*k={med(cum_):.2f}; observed/randomwalk={med(ratio):.2f}")
# Target: all runs
T=[r for r in R if r['tgt'] and r['counts'] and r['counts'].get('status_lines',0)>0]
Hend=[];Istart=[];rows_=[]
for r in T:
    rows=[x for x in r['tgt'] if 'H' in x]
    if len(rows)<3: continue
    rows_.append((np.mean([x['H']/x['Hmax'] for x in rows]),rows[-1].get('I',np.nan),rows[-1].get('pI',np.nan),r['counts']['kills'],r['counts']['items'],r['counts']['deaths'],r['counts']['unique_cells_total'],r['counts']['action_entropy_bits'],r['counts']['still_frac'],r['counts']['exits'],np.mean([x.get('kl0',np.nan) for x in rows]),r['counts']['minutes'],rows[0]['H']/rows[0]['Hmax']))
A=np.array(rows_,float)
print('\n== target phase across',len(A),'runs')
print(f" policy entropy H(A|S): median {100*np.median(A[:,0]):.1f}% of uniform, range {100*A[:,0].min():.1f}-{100*A[:,0].max():.1f}%")
print(f" histogram entropy H(A): median {np.median(A[:,7]):.3f} bits = {100*np.median(A[:,7])/4:.1f}% of 4 bits")
print(f" I(S;A) end median {np.nanmedian(A[:,1]):.3f} probe I {np.nanmedian(A[:,2]):.3f} nats")
print(f" exits total {A[:,9].sum():.0f} over {len(A)} target phases of {np.median(A[:,11]):.0f} min; streams 8")
names=['kills','items','deaths','cells','still']
print(' across-run Spearman: mean policy entropy% vs outcome')
from scipy.stats import spearmanr
for n,c in zip(names,[3,4,5,6,8]):
    rho,p=spearmanr(A[:,0],A[:,c]);print(f"   {n:6s} rho={rho:+.2f} p={p:.3g}")
for n,c in zip(['I(S;A)'],[1]):
    for nn,cc in zip(names,[3,4,5,6,8]):
        ok=~np.isnan(A[:,c]);rho,p=spearmanr(A[ok,c],A[ok,cc]);print(f"   I(S;A) vs {nn:6s} rho={rho:+.2f} p={p:.3g}")
print(f" mean life: deaths {np.median(A[:,5]):.0f} in 8 streams x {np.median(A[:,11]):.0f} min => {8*np.median(A[:,11])*60/np.median(A[:,5]):.1f} s per life")
