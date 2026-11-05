"""Local pre-flight, not evidence (PLAN.md P4b, P4c). Shares the replica settings of p4_p5_critic.py. usage: p4b_critic.py SCRATCH THREADS"""
import sys,json,copy,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
S=sys.argv[1];torch.set_num_threads(int(sys.argv[2]));d=np.load(S+'/rssmfast/data.npz');ep,act=d['ep'],d['act'];B=np.load(S+'/entropy/bonus.npz');b,age=B['b'],B['age'];N=len(ep);X=torch.load(S+'/entropy/latents.pt')
same=np.r_[ep[1:]==ep[:-1],False];pay=np.zeros(N);pay[:-1]=np.where(same[:-1],b[1:],0.);valid=same&(age>=9);pay_live=.7*.07*pay
def net(out,seed):
    torch.manual_seed(seed);return nn.Sequential(nn.Linear(X.shape[1],512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,out))
def bound(l,R=5.):
    s=l.max(-1,keepdim=True).values-l.min(-1,keepdim=True).values;return l*torch.clamp(R/(s+1e-8),max=1.)
def discounted(r,g):
    w=np.zeros(N)
    for i in range(N-1,-1,-1):w[i]=r[i]+(g*w[i+1] if same[i] else 0)
    return w
def fit(mask,ret,seed,steps=1200):
    c=net(1,seed);o=torch.optim.Adam(c.parameters(),3e-4);ix=np.where(mask)[0];t=torch.tensor(ret,dtype=torch.float32);r_=np.random.default_rng(seed)
    for k in range(steps):
        j=torch.from_numpy(r_.choice(ix,256));l=F.smooth_l1_loss(c(X[j]).squeeze(-1),t[j]);o.zero_grad();l.backward();o.step()
    with torch.no_grad():return c(X).squeeze(-1).numpy()
def gae(r,v,lam):
    gl=.995*lam;adv=np.zeros(N);g=0
    for i in range(N-1,-1,-1):
        dl=r[i]+(.995*v[i+1] if same[i] else 0)-v[i];g=dl+(gl*g if same[i] else 0);adv[i]=g
    return adv
def ppo(a0,mask,adv,seed,mb=32,lr=3e-4,clip=.2,ent=.03,tkl=.05,cap=1020):
    actor=copy.deepcopy(a0);o=torch.optim.Adam(actor.parameters(),lr,eps=1e-5);ix=np.where(mask)[0];Xi=X[ix];rg=np.random.default_rng(seed)
    with torch.no_grad():lp0=F.log_softmax(bound(actor(Xi)),-1)
    at=torch.from_numpy(act[ix]);lpa=lp0.gather(1,at[:,None]).squeeze(1);A=torch.tensor(adv[ix],dtype=torch.float32);A=(A-A.mean())/(A.std()+1e-8);st=0;spent=0.
    for _ in range(4):
        p=rg.permutation(len(ix))
        for k in range(0,len(ix)-mb+1,mb):
            if st>=cap:break
            j=torch.from_numpy(p[k:k+mb]);lg=F.log_softmax(bound(actor(Xi[j])),-1);lpn=lg.gather(1,at[j][:,None]).squeeze(1);rt=torch.exp(lpn-lpa[j]);ad=A[j];H=-(lg.exp()*lg).sum(1).mean()
            loss=-torch.min(rt*ad,rt.clamp(1-clip,1+clip)*ad).mean()-ent*H;o.zero_grad();loss.backward();nn.utils.clip_grad_norm_(actor.parameters(),.5);o.step();st+=1
        with torch.no_grad():spent=(lp0.exp()*(lp0-F.log_softmax(bound(actor(Xi)),-1))).sum(1).mean().item()
        if tkl and spent>tkl:break
    return actor,spent,st
ARMS={'control':{},'no critic':{'nc':1},'calibrated':{'cal':1},'calibrated, lambda .7':{'cal':1,'lam':.7},'fixed shrink .25':{'shrink':.25},'short critic 100':{'steps':100}}
def run(split,r,arm):
    k=ARMS[arm];rg=np.random.default_rng(100+split);eps=np.unique(ep);rg.shuffle(eps);n=len(eps)//4
    P=np.isin(ep,eps[:n]);Am=np.isin(ep,eps[n:2*n]);Bm=np.isin(ep,eps[2*n:3*n]);rest=eps[3*n:];C=np.isin(ep,rest);C1=np.isin(ep,rest[:len(rest)//2]);C2=np.isin(ep,rest[len(rest)//2:]);lam=k.get('lam',.95);ret=discounted(r,.995);slope=None
    if 'nc' in k:adv=discounted(r,.995*lam);adv=adv-adv[Am|Bm].mean();ev=0.
    else:
        if 'cal' in k:
            v=fit(C1,ret,split);m_=v[C2].mean();vd=v[C2]-m_;slope=max(0.,float((vd*(ret[C2]-ret[C2].mean())).sum()/((vd**2).sum()+1e-12)));v=ret[C2].mean()+slope*(v-m_)
        else:
            v=fit(C,ret,split,steps=k.get('steps',1200))
            if 'shrink' in k:v=v[C].mean()+k['shrink']*(v-v[C].mean())
        adv=gae(r,v,lam);ev=1-np.var((ret-v)[Am|Bm])/np.var(ret[Am|Bm])
    a0=net(16,1000+split);nn.init.zeros_(a0[-1].bias);a0[-1].weight.data*=.01
    aA,kA,_=ppo(a0,Am&valid,adv,1);aB,kB,_=ppo(a0,Bm&valid,adv,2);idx=np.where(P)[0]
    with torch.no_grad():base=F.log_softmax(bound(a0(X[idx])),-1);dA=F.log_softmax(bound(aA(X[idx])),-1)-base;dB=F.log_softmax(bound(aB(X[idx])),-1)-base
    dA=dA-dA.mean(1,keepdim=True);dB=dB-dB.mean(1,keepdim=True);mA,mB=dA.mean(0),dB.mean(0);sA,sB=dA-mA,dB-mB
    return dict(ev=float(ev),advsd=float(adv[Am|Bm].std()),d11=float((mA[11]+mB[11])/2),avg=float(np.corrcoef(mA,mB)[0,1]),st=float(np.corrcoef(sA.flatten(),sB.flatten())[0,1]),kl=(kA+kB)/2,slope=-1. if slope is None else slope)
fmt=lambda T,q:' '.join('%+.2f'%t[q] for t in T);res={}
for lab,r in (('planted',pay_live+.03*(act==11)),('real',pay_live)):
    for arm in ARMS:
        T=[run(s,r,arm) for s in range(5)];res[f'{lab}|{arm}']=T;f=lambda q:np.mean([t[q] for t in T])
        print(f"{lab:8s}{arm:22s} EV {f('ev'):+.2f} adv sd {f('advsd'):.3f} walk+R logit {f('d11'):+.3f} [{fmt(T,'d11')}] agree avg {f('avg'):+.2f} [{fmt(T,'avg')}] state {f('st'):+.3f} KL {f('kl'):.3f} slope {f('slope'):+.2f}",flush=True)
        json.dump(res,open(S+'/energy/p4b.json','w'))
print('== P4c',flush=True);ev=lambda p,t:1-np.var(t-p)/np.var(t);r=pay_live;ret=discounted(r,.995);curves=[]
for seed in range(3):
    g=np.random.default_rng(seed);eps=np.unique(ep);g.shuffle(eps);order=np.concatenate([np.where(ep==e)[0] for e in eps]);c=net(1,seed);o=torch.optim.Adam(c.parameters(),3e-4);cur=[]
    for k in range(0,len(order)-1023,1024):
        rows=order[k:k+1024]
        with torch.no_grad():v=c(X).squeeze(-1).numpy()
        cur.append(float(ev(v[rows],ret[rows])));tgt=gae(r,v,.95)+v;t=torch.tensor(tgt,dtype=torch.float32)
        for e_ in range(4):
            p=g.permutation(rows)
            for q in range(0,1024-31,32):
                j=torch.from_numpy(p[q:q+32]);l=F.mse_loss(c(X[j]).squeeze(-1),t[j]);o.zero_grad();l.backward();o.step()
    curves.append(cur);print('seed',seed,' '.join('%+.2f'%x for x in cur),flush=True)
print('mean',' '.join('%+.2f'%x for x in np.mean(curves,0)),flush=True);json.dump(curves,open(S+'/energy/p4c.json','w'))
