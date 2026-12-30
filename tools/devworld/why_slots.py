"""Where do WM2's slots become copies of one another, and what is lost by it? (GOV-038 3.18.2; a development look, never a result.) Processor only.

    ... python tools/devworld/why_slots.py life LIFE 0,1000,end          the kept brains of a reaching life
    ... python tools/devworld/why_slots.py lamp WM.pt SEED               a lamp-room brain
"""
import sys,json,os,math
import numpy as np,torch
torch.set_num_threads(2)
import reach_seen_probe as P, sight as S
kind,path=sys.argv[1],sys.argv[2]
ap=lambda s:(lambda d,K:float(d[~torch.eye(K,dtype=bool)].mean()/s.norm(dim=-1).mean()))(torch.cdist(s,s),len(s))
def rounds(r,f,init):                       # attend(), opened up: how far apart after each round, how unequal the pull
    kf,vf=r.k(f),r.v(f); sl=init; out=[ap(sl[0])]; pull=[]
    for i in range(2):
        q=r.q(r.norm_s(sl)); lo=torch.einsum("bnd,bkd->bnk",kf,q)/8.; pull.append(float(lo.std(-1).mean()))
        a=torch.softmax(lo,-1)+1e-8; w=a/a.sum(1,keepdim=True); u=torch.einsum("bnk,bnd->bkd",w,vf)
        sl=r.upd(u.reshape(-1,64),sl.reshape(-1,64)).view(u.shape); sl=sl+r.mlp_s(sl); out.append(ap(sl[0]))
    return out,pull
@torch.no_grad()
def life(wm):
    r=wm.rssm; pair=[P.Watch(wm,P.worlds(path,1,900,False),"cpu") for _ in range(2)]; S.without(pair[1].w[0])
    rng=np.random.default_rng(900); t_ap={}; rd=[];pl=[];hold=[];err=[];g1=g2=sh=0.
    for t in range(75):
        k=t%25
        if k==0:[w.reset() for w in pair]
        if t%5==0: act=rng.uniform(-1,1,(1,2)).astype(np.float32)
        prev=pair[0].slots.clone()
        [w.step(act) for w in pair]
        t_ap.setdefault(k,[]).append(ap(pair[0].slots[0]))
        x=[wm._frames(torch.as_tensor(w.x)) for w in pair]; f=r.features(x[0][0])
        a,b=rounds(r,f,r.init[None]); rd.append(a); pl.append(b)
        d=(pair[0].slots-pair[1].slots)[0].norm(dim=-1); 
        if d.sum()>1e-6: hold.append(float(d.max()/d.sum()))
        full=r.decode(pair[0].slots); mean=[w.slots.mean(1,keepdim=True).expand(-1,r.K,-1) for w in pair]
        m=[r.decode(z) for z in mean]; dx=x[0][1]-x[1][1]
        g1+=float(((full-r.decode(pair[1].slots))*dx).sum()); g2+=float(((m[0]-m[1])*dx).sum()); sh+=float((dx**2).sum())
        err.append([float(((full-x[0][1])**2).mean()),float(((m[0]-x[0][1])**2).mean())])
    e=np.mean(err,0)
    return dict(apart_by_moment={k:round(float(np.mean(t_ap[k])),3) for k in (0,1,4,9,24)},from_init_by_round=np.round(np.mean(rd,0),3).tolist(),pull=np.round(np.mean(pl,0),3).tolist(),
        ball_in_one_slot=round(float(np.mean(hold)),3),seen=round(g1/sh,2),seen_mean_slot=round(g2/sh,2),draw_err=round(float(e[0])*1e4,1),draw_err_mean_slot=round(float(e[1])*1e4,1))
@torch.no_grad()
def lamp(wm,seed,diary="/mnt/temp_drive/skybot_diary_dev"):
    import open_questions as Q
    from slot_owner import owners
    r=wm.rssm; d=f"{path_lb}/s{seed}_d100"; b=json.loads(open(d+"/truth_1.json").read().splitlines()[-1])["brain"]
    c=Q.pages(diary,b,2,4000); ix=np.array([np.arange(t-20,t+4) for t in range(100,3900,190)])
    u=wm._unroll(torch.as_tensor(c["observations"][ix]).float()/255.,torch.as_tensor(c["actions"][ix]),torch.as_tensor(c["feel"][ix]))
    f=u["f"].reshape(-1,64,64); s=u["post"].reshape(-1,r.K,64); n=range(0,len(s),7)
    o=np.nanmean([owners(r,f[i:i+1],s[i:i+1]) for i in n],0); rr=[rounds(r,f[i:i+1],r.init[None]) for i in n]
    return dict(owner=round(o[0],3),draw_owner=round(o[1],3),apart=round(o[3],3),apart_by_moment={k:round(float(np.mean([ap(z) for z in u["post"][:,k]])),3) for k in (0,1,4,9,23)},from_init_by_round=np.round(np.mean([x[0] for x in rr],0),3).tolist(),pull=np.round(np.mean([x[1] for x in rr],0),3).tolist())
if kind=="life":
    for n in sys.argv[3].split(","):
        wm,_=P.load(path,"cpu")                                    # afresh each time: "end" after 1000 once asked lesson 1,000 twice
        if n!="end": wm.load_state_dict(torch.load(f"{path}/snaps/snap_{n}.pt",map_location="cpu",weights_only=False)["wm"])
        print("/".join(path.split("/")[-2:]),n,json.dumps(life(wm)),flush=True)
else:
    import look_back as K
    path_lb="/srv/openmc/skybot/reftest_20261123/runs/lb34"
    wm=K.brain(path,"cpu",gap_token=True,record=False)[0].eval(); print(path.split("runs/")[-1],json.dumps(lamp(wm,sys.argv[3])),flush=True)
