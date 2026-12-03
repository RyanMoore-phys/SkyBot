"""Local pre-flight, not evidence. Trains a fresh tiny RSSM on the fit episodes (PLAN.md), then saves per-frame features.
usage: train_base.py SCRATCH MINUTES"""
import sys,time,json,numpy as np,torch,importlib.util,os
R=str(__import__('pathlib').Path(__file__).resolve().parents[2]);sys.path.insert(0,R)
spec=importlib.util.spec_from_file_location('X',R+'/tools/rssm_size_experiment.py');X=importlib.util.module_from_spec(spec);sys.modules['X']=X;spec.loader.exec_module(X)
S,mins=sys.argv[1],float(sys.argv[2]);O=S+'/energy';os.makedirs(O,exist_ok=True);torch.set_num_threads(6);torch.manual_seed(0)
d=np.load(S+'/rssmfast/data.npz');ep,dom=d['ep'],d['domain'];obs=d['obs'];act=d['act']
eps=np.unique(ep[dom<2]);np.random.default_rng(0).shuffle(eps);fit=eps[:int(.7*len(eps))]
role=np.full(len(ep),2);role[np.isin(ep,eps)]=1;role[np.isin(ep,fit)]=0   # 0 fit, 1 familiar test, 2 unfamiliar
np.save(O+'/role.npy',role);T=32
st=[i for i in range(len(ep)-T) if role[i]==0 and ep[i]==ep[i+T-1]];st=np.array(st);print('fit frames',(role==0).sum(),'familiar test',(role==1).sum(),'unfamiliar',(role==2).sum(),'windows',len(st),flush=True)
m,B,_=X.build('tiny',128,torch.device('cpu'),seed=0);print('params',sum(p.numel() for p in m.parameters()),'batch',B,flush=True)
rng=np.random.default_rng(1);t0=time.time();step=0
while time.time()-t0<mins*60:
    ix=st[rng.integers(len(st),size=B)][:,None]+np.arange(T)[None]
    o=torch.from_numpy(obs[ix].astype(np.float32).reshape(B,T,-1)/255);a=torch.nn.functional.one_hot(torch.as_tensor(act[ix]),48).float()
    k=m.train_step(o,a,torch.zeros(B,T),torch.ones(B,T));step+=1
    if step%25==0 or step==1:print(step,round(time.time()-t0),{q:round(float(k[q]),4) for q in k if q in('recon_loss','kl_loss','z_info','total_loss','reconstruction')},flush=True)
    if not all(np.isfinite(float(v)) for v in k.values()):raise SystemExit('nonfinite')
torch.save(m.state_dict(),O+'/base.pt');json.dump({'steps':step,'seconds':time.time()-t0},open(O+'/base.json','w'));print('trained',step,flush=True)
m.eval();N=len(ep);F=lambda *s:torch.zeros(N,*s)
with torch.no_grad():
    h=None;out={}
    for e in np.unique(ep):
        ix=np.where(ep==e)[0];n=len(ix)
        o=torch.from_numpy(obs[ix].astype(np.float32).reshape(1,n,-1)/255);a=torch.nn.functional.one_hot(torch.as_tensor(act[ix]),48).float()[None]
        s,i=m.observe_sequence(o,a);emb=i['embed'][0];rec=m.decoder(torch.cat([s['h'][0],s['z'][0]],-1)).reshape(n,-1)
        rows=dict(h=s['h'][0],z=s['z'][0],prior=i['prior_logits'][0],post=i['posterior_logits'][0],emb=emb,err=(rec.clamp(0,1)-o[0]).square().mean(1))
        for k,v in rows.items():
            if k not in out:out[k]=torch.zeros(N,*v.shape[1:])
            out[k][ix]=v.float()
torch.save(out,O+'/features.pt');print({k:tuple(v.shape) for k,v in out.items()},flush=True)
