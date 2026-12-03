"""Offline, local, not evidence for a decision: real novelty code, real frames, real trained encoder.
How much of what PPO is paid depends on the action taken?"""
import json,sys,numpy as np,torch
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from developmental_ai.curiosity.episodic_novelty import EpisodicNovelty
from developmental_ai.world_model.growth import build_from_arch
S=sys.argv[1]; torch.set_num_threads(6)
arch=json.load(open(S+'/entropy/ckpt/world_model_arch.json'))
m=build_from_arch(arch); sd=torch.load(S+'/entropy/ckpt/world_model.pt',map_location='cpu',weights_only=False)
sd=sd.get('model',sd.get('state_dict',sd)) if isinstance(sd,dict) and not any(k.startswith('encoder') for k in sd) else sd
print('loaded:',m.load_state_dict(sd,strict=False).missing_keys[:3])
enc=m.encoder.eval()
d=np.load(S+'/rssmfast/data.npz'); ep,act,dom,cont=d['ep'],d['act'],d['domain'],d['continues']; O=d['obs']
N=len(O); keys=[]
with torch.no_grad():
    for i in range(0,N,256):
        x=torch.from_numpy(O[i:i+256].astype(np.float32).reshape(len(O[i:i+256]),-1)/255)
        keys.append(enc(x).reshape(len(x),-1))
keys=torch.cat(keys)
nov=EpisodicNovelty(k=10,capacity=2000)
b=np.zeros(N);age=np.zeros(N,int);a0=0
for i in range(N):
    if i and ep[i]!=ep[i-1]: nov.reset(0);a0=0
    b[i]=nov.bonus(0,keys[i]);age[i]=a0;a0+=1
np.savez(S+'/entropy/bonus.npz',b=b,age=age)
paid=age>=10
print(f'frames {N}; bonus after the first 10 views: mean {b[paid].mean():.3f} sd {b[paid].std():.3f} (pay x0.07: {0.07*b[paid].mean():.4f}/step; live log says about 0.018)')
for lo,hi in ((10,20),(20,40),(40,80),(80,160),(160,256)):
    s=(age>=lo)&(age<hi); print(f'  age {lo:3d}-{hi:3d}: mean bonus {b[s].mean():.3f} n={s.sum()}')
print(f'  first 10 views of each life pay exactly 0: {(b[age<10]==0).all()}')
# next-step and GAE-horizon reward, by the action taken on the interval that produced it
gl=0.995*0.95
def window(b,ep):
    w=np.zeros(N);k=np.zeros(N)
    for i in range(N-1,-1,-1):
        same=i+1<N and ep[i+1]==ep[i]
        w[i]=b[i]+(gl*w[i+1] if same else 0)
    return w
W=window(b*(age>=10),ep)
def eta2(y,g,mask):
    y=y[mask];g=g[mask];m=y.mean();ss=((y-m)**2).sum();bt=sum((g==a).sum()*(y[g==a].mean()-m)**2 for a in np.unique(g));return bt/ss
rng=np.random.default_rng(0)
ok=paid.copy()
names=['noop','walk','back','left','right','fire','walk+fire','use','strafeL','strafeR','walk+L','walk+R','run','wpn+','wpn-','walk+use']
for label,y in (('this interval',b),('GAE horizon',W)):
    e=eta2(y,act,ok); null=[eta2(y,rng.permutation(act),ok) for _ in range(200)]
    print(f'{label}: share of variance explained by action = {100*e:.2f}% (shuffled actions: {100*np.mean(null):.2f}% +- {100*np.std(null):.2f})')
y=W[ok];a=act[ok];z=(y-y.mean())/y.std()
gaps=np.array([z[a==i].mean() for i in range(16)])
print('mean normalised advantage by action (GAE horizon, unconditional):')
print('  '+', '.join(f'{names[i]} {gaps[i]:+.3f}' for i in np.argsort(-gaps)))
sd_gap=gaps.std(); print(f'  spread sd={sd_gap:.3f}; range {gaps.min():+.3f} to {gaps.max():+.3f}')
print(f'  sampling error of one action mean in one PPO rollout (8164 rows/16): {1/np.sqrt(8164/16):.3f}')
for alpha in (0.03,):
    p=np.exp(gaps/alpha);p/=p.sum();H=-(p*np.log(p)).sum();print(f'  equilibrium softmax(A/alpha) with alpha={alpha}: entropy {100*H/np.log(16):.1f}% of uniform, top action p={p.max():.2f}')
# state-conditional: cluster the views
from sklearn.cluster import MiniBatchKMeans
for K in (8,32):
    lab=MiniBatchKMeans(K,random_state=0,n_init=3).fit_predict(keys[ok].numpy()/ (keys[ok].norm(dim=1,keepdim=True).numpy()+1e-6))
    ss_w=0;ss_null=0;tot=((z)**2).sum();Hs=[];wts=[]
    for c in range(K):
        s=lab==c
        if s.sum()<160: continue
        zc=z[s];ac=a[s];mc=zc.mean()
        g=np.array([zc[ac==i].mean()-mc if (ac==i).sum()>=5 else 0. for i in range(16)]);cnt=np.array([(ac==i).sum() for i in range(16)])
        ss_w+=(cnt*g**2).sum()
        pa=rng.permutation(ac);g2=np.array([zc[pa==i].mean()-mc if (pa==i).sum()>=5 else 0. for i in range(16)]);ss_null+=(cnt*g2**2).sum()
    print(f'  within {K} view clusters: action explains {100*ss_w/tot:.2f}% (shuffled {100*ss_null/tot:.2f}%)')
print('terminal rows',int((cont==0).sum()),'of',N)
