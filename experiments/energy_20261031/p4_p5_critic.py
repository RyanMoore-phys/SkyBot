"""Local pre-flight, not evidence (PLAN.md P4, P5). Alignment and PPO settings are those of experiments/entropy_20261031/replica3.py.
Deviation from the plan: the dataset cannot hold two rollouts at 4x rows, so that comparison runs downward (rows/4 against control), and ensemble+4x is dropped.
usage: p4_p5_critic.py SCRATCH THREADS"""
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
def fit(mask,ret,seed,steps=1200,avg=False):
    c=net(1,seed);o=torch.optim.Adam(c.parameters(),3e-4);ix=np.where(mask)[0];t=torch.tensor(ret,dtype=torch.float32);r_=np.random.default_rng(seed);a=copy.deepcopy(c)
    for k in range(steps):
        j=torch.from_numpy(r_.choice(ix,256));l=F.smooth_l1_loss(c(X[j]).squeeze(-1),t[j]);o.zero_grad();l.backward();o.step()
        if avg and k>=steps//2:
            w=1/(k-steps//2+1)
            with torch.no_grad():
                for p,q in zip(a.parameters(),c.parameters()):p.lerp_(q,w)
    with torch.no_grad():return (a if avg else c)(X).squeeze(-1).numpy()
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
ARMS={'control':{}, 'no critic':{'nocritic':1}, 'ensemble 5':{'ens':5}, 'averaged weights':{'avg':1}, 'lambda .7':{'lam':.7}, 'lambda 1':{'lam':1.}, 'rows/4':{'rows':.25}, 'minibatch 256':{'mb':256}}
def run(split,r,arm):
    k=ARMS[arm];rg=np.random.default_rng(100+split);eps=np.unique(ep);rg.shuffle(eps);n=len(eps)//4
    P=np.isin(ep,eps[:n]);ea,eb=eps[n:2*n],eps[2*n:3*n];C=np.isin(ep,eps[3*n:])
    if 'rows' in k:ea,eb=ea[:int(len(ea)*k['rows'])],eb[:int(len(eb)*k['rows'])]
    Am,Bm=np.isin(ep,ea),np.isin(ep,eb);lam=k.get('lam',.95);ret=discounted(r,.995)
    if 'nocritic' in k:v=np.zeros(N);adv=discounted(r,.995*lam);adv=adv-adv[Am|Bm].mean();ev=0.
    else:
        v=np.mean([fit(C,ret,split+100*i,avg='avg' in k) for i in range(k.get('ens',1))],0);adv=gae(r,v,lam);ev=1-np.var((ret-v)[Am|Bm])/np.var(ret[Am|Bm])
    a0=net(16,1000+split);nn.init.zeros_(a0[-1].bias);a0[-1].weight.data*=.01;mb=k.get('mb',32)
    aA,sA_,stA=ppo(a0,Am&valid,adv,1,mb=mb);aB,sB_,stB=ppo(a0,Bm&valid,adv,2,mb=mb);idx=np.where(P)[0]
    with torch.no_grad():base=F.log_softmax(bound(a0(X[idx])),-1);dA=F.log_softmax(bound(aA(X[idx])),-1)-base;dB=F.log_softmax(bound(aB(X[idx])),-1)-base
    dA=dA-dA.mean(1,keepdim=True);dB=dB-dB.mean(1,keepdim=True);mA,mB=dA.mean(0),dB.mean(0);sA,sB=dA-mA,dB-mB
    return dict(ev=float(ev),advsd=float(adv[Am|Bm].std()),d11=float((mA[11]+mB[11])/2),avg=float(np.corrcoef(mA,mB)[0,1]),st=float(np.corrcoef(sA.flatten(),sB.flatten())[0,1]),kl=(sA_+sB_)/2,steps=(stA+stB)/2,rows=int((Am&valid).sum()))
res={}
fmt=lambda T,q:' '.join('%+.2f'%t[q] for t in T)
for lab,r in (('planted',pay_live+.03*(act==11)),('real',pay_live)):
    for arm in ARMS:
        T=[run(s,r,arm) for s in range(5)];res[f'{lab}|{arm}']=T;f=lambda q:np.mean([t[q] for t in T])
        print(f"{lab:8s}{arm:18s} EV {f('ev'):+.2f} adv sd {f('advsd'):.3f} walk+R logit {f('d11'):+.3f} [{fmt(T,'d11')}] agree avg {f('avg'):+.2f} [{fmt(T,'avg')}] state {f('st'):+.3f} KL {f('kl'):.3f} steps {f('steps'):.0f} rows {f('rows'):.0f}",flush=True)
        json.dump(res,open(S+'/energy/p4.json','w'))
# P5: reported EV (new prediction against advantage + old value), and the out-of-sample one, for old critics of known skill
print('== P5',flush=True)
r=pay_live;ret=discounted(r,.995);rg=np.random.default_rng(100);eps=np.unique(ep);rg.shuffle(eps);n=len(eps)//4;A=np.isin(ep,eps[n:2*n]);C=np.isin(ep,eps[3*n:]);H=np.isin(ep,eps[:n])
ev=lambda p,t:1-np.var(t-p)/np.var(t);out={}
def live_update(v_old_net,rowsmask):
    c=copy.deepcopy(v_old_net);o=torch.optim.Adam(c.parameters(),3e-4);ix=np.where(rowsmask)[0]
    with torch.no_grad():v_old=c(X).squeeze(-1).numpy()
    adv=gae(r,v_old,.95);tgt=adv+v_old;t=torch.tensor(tgt,dtype=torch.float32);rgn=np.random.default_rng(0);preds=None
    for e in range(4):
        p=rgn.permutation(ix);pr=[];tr=[]
        for k in range(0,len(p)-31,32):
            j=torch.from_numpy(p[k:k+32]);q=c(X[j]).squeeze(-1);l=F.mse_loss(q,t[j]);o.zero_grad();l.backward();o.step();pr.append(q.detach().numpy());tr.append(t[j].numpy())
    pr,tr=np.concatenate(pr),np.concatenate(tr)
    with torch.no_grad():v_new=c(X).squeeze(-1).numpy()
    return dict(old_oos_ev=float(ev(v_old[rowsmask],ret[rowsmask])),reported_ev=float(ev(pr,tr)),new_vs_mc_same_rows=float(ev(v_new[rowsmask],ret[rowsmask])),new_vs_mc_other_rows=float(ev(v_new[H],ret[H])),adv_sd=float(adv[rowsmask].std()),old_sd=float(v_old[rowsmask].std()),target_sd=float(tgt[rowsmask].std()))
def trained(steps,seed=0):
    c=net(1,seed);o=torch.optim.Adam(c.parameters(),3e-4);ix=np.where(C)[0];t=torch.tensor(ret,dtype=torch.float32);g=np.random.default_rng(seed)
    for _ in range(steps):
        j=torch.from_numpy(g.choice(ix,256));l=F.smooth_l1_loss(c(X[j]).squeeze(-1),t[j]);o.zero_grad();l.backward();o.step()
    return c
def scaled_random(sd,seed=7):
    c=net(1,seed)
    with torch.no_grad():
        s=c(X[A]).squeeze(-1).std();c[-1].weight.mul_(sd/s);c[-1].bias.zero_()
    return c
for lab,c in (('random critic, sd .05',scaled_random(.05)),('random critic, sd .2',scaled_random(.2)),('random critic, sd 1',scaled_random(1.)),('critic fit on other episodes',trained(1200))):
    out[lab]=live_update(c,A&valid);print(lab,{k:round(v,3) for k,v in out[lab].items()},flush=True)
json.dump(out,open(S+'/energy/p5.json','w'))
