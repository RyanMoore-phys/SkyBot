"""Offline diagnostic, not evidence. Corrected alignment: act[i] runs from frame i to frame i+1, so it can only cause the pay of frame i+1."""
import json,sys,copy,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,os
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from developmental_ai.world_model.growth import build_from_arch
S=sys.argv[1];torch.set_num_threads(6);torch.manual_seed(0)
d=np.load(S+'/rssmfast/data.npz');ep,act=d['ep'],d['act'];B=np.load(S+'/entropy/bonus.npz');b,age=B['b'],B['age'];N=len(ep)
names=['noop','walk','back','left','right','fire','walk+fire','use','strafeL','strafeR','walk+L','walk+R','run','wpn+','wpn-','walk+use']
cache=S+'/entropy/latents.pt'
if os.path.exists(cache):X=torch.load(cache)
else:
    arch=json.load(open(S+'/entropy/ckpt/world_model_arch.json'));m=build_from_arch(arch)
    sd=torch.load(S+'/entropy/ckpt/world_model.pt',map_location='cpu',weights_only=False)
    sd=sd.get('model',sd.get('state_dict',sd)) if isinstance(sd,dict) and not any(k.startswith('encoder') for k in sd) else sd
    m.load_state_dict(sd,strict=False);m.eval();out=[None]*N;X=None
    with torch.no_grad():
        for e in np.unique(ep):
            ix=np.where(ep==e)[0];o=torch.from_numpy(d['obs'][ix].astype(np.float32).reshape(1,len(ix),-1)/255)
            a=F.one_hot(torch.from_numpy(act[ix]),m.rssm.action_dim if hasattr(m.rssm,'action_dim') else 48).float()[None]
            st=m.observe_sequence(o,a);p=st[0] if isinstance(st,tuple) else st
            v=torch.cat([p['h'][0],p['z'][0].reshape(len(ix),-1)],-1)
            if X is None:X=torch.zeros(N,v.shape[1])
            X[ix]=v
    X=(X-X.mean(0))/(X.std(0)+1e-6);torch.save(X,cache)
# outcome of act[i] = pay of frame i+1 in the same episode, first 10 views of a life pay 0
same=np.r_[ep[1:]==ep[:-1],False]
pay=np.zeros(N);pay[:-1]=np.where(same[:-1],b[1:],0.)
valid=same&(age>=9)
gl=.995*.95
W=np.zeros(N)
for i in range(N-1,-1,-1):W[i]=pay[i]+(gl*W[i+1] if same[i] else 0)
rng=np.random.default_rng(0)
def eta2(y,g):
    m=y.mean();return sum((g==a).sum()*(y[g==a].mean()-m)**2 for a in np.unique(g))/((y-m)**2).sum()
print('== CORRECTED: does the action taken change the novelty pay that follows it?')
for lab,y in (('next frame',pay),('GAE horizon',W)):
    e=eta2(y[valid],act[valid]);nl=[eta2(y[valid],rng.permutation(act[valid])) for _ in range(200)]
    print(f'  {lab:12s} action explains {100*e:.2f}% (shuffled {100*np.mean(nl):.2f}% +- {100*np.std(nl):.2f})')
# the fair comparison: only where the action just CHANGED, so persistence cannot carry the previous action's effect
chg=np.r_[False,act[1:]!=act[:-1]]&valid
e=eta2(pay[chg],act[chg]);nl=[eta2(pay[chg],rng.permutation(act[chg])) for _ in range(200)]
print(f'  next frame, only rows where the action just changed (n={chg.sum()}): {100*e:.2f}% (shuffled {100*np.mean(nl):.2f}% +- {100*np.std(nl):.2f})')
z=(W[valid]-W[valid].mean())/W[valid].std();a=act[valid];g=np.array([z[a==i].mean() for i in range(16)])
print('  normalised advantage by action: '+', '.join(f'{names[i]} {g[i]:+.2f}' for i in np.argsort(-g)))
zc=(pay[chg]-pay[chg].mean())/pay[chg].std();ac=act[chg];gc=np.array([zc[ac==i].mean() for i in range(16)])
print('  same, changed-action rows, next frame: '+', '.join(f'{names[i]} {gc[i]:+.2f}' for i in np.argsort(-gc)))
print(f'  pay in live units: mean {0.7*0.07*pay[valid].mean():.4f}/step, sd {0.7*0.07*pay[valid].std():.4f}; window sd {0.7*0.07*W[valid].std():.3f} against live raw advantage sd 0.17')
def net(out,seed):
    torch.manual_seed(seed);return nn.Sequential(nn.Linear(X.shape[1],512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,out))
def bound(l,R=5.):
    s=l.max(-1,keepdim=True).values-l.min(-1,keepdim=True).values;return l*torch.clamp(R/(s+1e-8),max=1.)
def returns(r):
    ret=np.zeros(N)
    for i in range(N-1,-1,-1):ret[i]=r[i]+(.995*ret[i+1] if same[i] else 0)
    return ret
def critic(mask,ret,seed,steps=1200):
    c=net(1,seed);o=torch.optim.Adam(c.parameters(),3e-4);ix=np.where(mask)[0];t=torch.tensor(ret,dtype=torch.float32);r_=np.random.default_rng(seed)
    for _ in range(steps):
        j=torch.from_numpy(r_.choice(ix,256));l=F.smooth_l1_loss(c(X[j]).squeeze(-1),t[j]);o.zero_grad();l.backward();o.step()
    with torch.no_grad():return c(X).squeeze(-1).numpy()
def advs(r,v):
    adv=np.zeros(N);g=0
    for i in range(N-1,-1,-1):
        dl=r[i]+(.995*v[i+1] if same[i] else 0)-v[i];g=dl+(gl*g if same[i] else 0);adv[i]=g
    return adv
def ppo(actor0,mask,adv,seed,mb=32,lr=3e-4,clip=.2,ent=.03,tkl=.05,cap=1020):
    actor=copy.deepcopy(actor0);o=torch.optim.Adam(actor.parameters(),lr,eps=1e-5);ix=np.where(mask)[0];Xi=X[ix];rg=np.random.default_rng(seed)
    with torch.no_grad():lp0=F.log_softmax(bound(actor(Xi)),-1)
    at=torch.from_numpy(act[ix]);lpa=lp0.gather(1,at[:,None]).squeeze(1);A_=torch.tensor(adv[ix],dtype=torch.float32);A_=(A_-A_.mean())/(A_.std()+1e-8);steps=0
    for _ in range(4):
        p=rg.permutation(len(ix))
        for k in range(0,len(ix)-mb+1,mb):
            if steps>=cap:break
            j=torch.from_numpy(p[k:k+mb]);lg=F.log_softmax(bound(actor(Xi[j])),-1);lpn=lg.gather(1,at[j][:,None]).squeeze(1);rt=torch.exp(lpn-lpa[j]);ad=A_[j];H=-(lg.exp()*lg).sum(1).mean()
            loss=-torch.min(rt*ad,rt.clamp(1-clip,1+clip)*ad).mean()-ent*H;o.zero_grad();loss.backward();nn.utils.clip_grad_norm_(actor.parameters(),.5);o.step();steps+=1
        with torch.no_grad():kl=(lp0.exp()*(lp0-F.log_softmax(bound(actor(Xi)),-1))).sum(1).mean().item()
        if tkl and kl>tkl:break
    return actor
def lp(a,idx):
    with torch.no_grad():return F.log_softmax(bound(a(X[idx])),-1)
def trial(split,r,label):
    rg=np.random.default_rng(100+split);eps=np.unique(ep);rg.shuffle(eps);n=len(eps)//4
    P_=np.isin(ep,eps[:n]);A=np.isin(ep,eps[n:2*n]);Bm=np.isin(ep,eps[2*n:3*n]);C=np.isin(ep,eps[3*n:])
    ret=returns(r);v=critic(C,ret,split);adv=advs(r,v)     # critic fit on separate episodes: it cannot have memorised these rows
    ev=1-np.var((ret-v)[A|Bm])/np.var(ret[A|Bm])
    a0=net(16,1000+split);nn.init.zeros_(a0[-1].bias);a0[-1].weight.data*=.01
    aA,aB=ppo(a0,A&valid,adv,1),ppo(a0,Bm&valid,adv,2);idx=np.where(P_)[0]
    base=lp(a0,idx);dA,dB=lp(aA,idx)-base,lp(aB,idx)-base;dA=dA-dA.mean(1,keepdim=True);dB=dB-dB.mean(1,keepdim=True)
    mA,mB=dA.mean(0),dB.mean(0);sA,sB=dA-mA,dB-mB
    kl=lambda a,mask:float(((lp(a0,np.where(mask)[0]).exp())*(lp(a0,np.where(mask)[0])-lp(a,np.where(mask)[0]))).sum(1).mean())
    return dict(per=np.corrcoef(dA.flatten(),dB.flatten())[0,1],avg=np.corrcoef(mA,mB)[0,1],st=np.corrcoef(sA.flatten(),sB.flatten())[0,1],ev=ev,kls=kl(aA,A&valid),klh=kl(aA,P_),sa=sA.std().item(),ma=mA.std().item(),advsd=adv[A|Bm].std())
pay_live=0.7*0.07*pay
def run(split,r,mode):
    rg=np.random.default_rng(100+split);eps=np.unique(ep);rg.shuffle(eps);n=len(eps)//4
    P_=np.isin(ep,eps[:n]);A=np.isin(ep,eps[n:2*n]);Bm=np.isin(ep,eps[2*n:3*n]);C=np.isin(ep,eps[3*n:]);ret=returns(r)
    if mode=='no critic (return minus its mean)': v=np.full(N,ret[A|Bm].mean());adv=W_of(r)-W_of(r)[A|Bm].mean()
    elif mode=='critic, separate episodes': v=critic(C,ret,split);adv=advs(r,v)
    else:
        v=critic(A|Bm,ret,split);adv=advs(r,v)
    ev=1-np.var((ret-v)[A|Bm])/np.var(ret[A|Bm])
    a0=net(16,1000+split);nn.init.zeros_(a0[-1].bias);a0[-1].weight.data*=.01
    aA,aB=ppo(a0,A&valid,adv,1),ppo(a0,Bm&valid,adv,2);idx=np.where(P_)[0];base=lp(a0,idx)
    dA,dB=lp(aA,idx)-base,lp(aB,idx)-base;dA=dA-dA.mean(1,keepdim=True);dB=dB-dB.mean(1,keepdim=True);mA,mB=dA.mean(0),dB.mean(0);sA,sB=dA-mA,dB-mB
    z=(adv[A&valid]-adv[A&valid].mean())/adv[A&valid].std();aa=act[A&valid];gap=np.array([z[aa==i].mean() for i in range(16)])
    return dict(ev=ev,advsd=adv[A|Bm].std(),gap11=gap[11],gapsd=gap.std(),d11=float((mA[11]+mB[11])/2),avg=np.corrcoef(mA,mB)[0,1],st=np.corrcoef(sA.flatten(),sB.flatten())[0,1],ma=mA.std().item(),sa=sA.std().item())
def W_of(r):
    w=np.zeros(N)
    for i in range(N-1,-1,-1):w[i]=r[i]+(gl*w[i+1] if same[i] else 0)
    return w
for mode in ('no critic (return minus its mean)','critic, same episodes','critic, separate episodes'):
    for lab,r in (('real pay',pay_live),('planted +0.03 on walk+R',pay_live+0.03*(act==11))):
        T=[run(s,r,mode) for s in range(3)]
        f=lambda k:np.mean([t[k] for t in T])
        print(f"{mode:36s} {lab:24s} EV {f('ev'):+.2f} adv sd {f('advsd'):.3f} | adv gap of walk+R {f('gap11'):+.2f}, gaps sd {f('gapsd'):.3f} | walk+R logit change {f('d11'):+.3f} | two rollouts agree: average r={f('avg'):+.2f}, state-specific r={f('st'):+.3f} | logit sd avg {f('ma'):.3f} state {f('sa'):.3f}",flush=True)
