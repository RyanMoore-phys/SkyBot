"""Does the drawing change with the picture? For kept states of a study: what the slots get, and the drawing's error from the right, another, and a grey picture (one look from the start slots)."""
import sys, json, re, os, numpy as np, torch
sys.path[:0]=[".","tools","tools/devworld"]; torch.set_num_threads(2)
from developmental_ai.world_model.wm2 import WM2WorldModel
X=torch.as_tensor(np.load(sys.argv[2])); life=sys.argv[1]; perm=torch.randperm(48,generator=torch.Generator().manual_seed(0))
kw={k:v for k,v in json.load(open(life+"/out/brain/logs/checkpoints/world_model_arch.json")).items() if k!="kind"}; wm=WM2WorldModel(**{**kw,"record":False}).eval(); c=wm.rssm
for f in sys.argv[3:]:
    d=torch.load(f,map_location="cpu",weights_only=False); wm.load_state_dict(d["wm"]); c.open_eye=bool(d.get("open_eye",False))
    with torch.no_grad():
        (A,ta),(B,tb)=wm._frames(X[:,0]),wm._frames(X[:,1]); i=c.init[None].expand(48,-1,-1); h,hb=c.features(A),c.features(B); D=lambda q:c.decode(c.attend(q,i)[0]); e=lambda q:round(float((D(q)-ta).pow(2).mean()),5)
        t=(ta-tb); s=float(((D(h)-D(hb))*t).sum()/(t**2).sum()); raw=c.enc(A).flatten(2).transpose(1,2)
        print(json.dumps(dict(study=f.split("/")[-2],lesson=int(re.findall(r"_(\d+)\.pt",f)[0]),open=c.open_eye,description_moves=round(float((h-h.mean(0)).norm(dim=-1).mean()),4),ball_moves=round(float((h-hb).norm(dim=-1).amax(1).mean()),3),size=round(float(h.norm(dim=-1).mean()),2),err_right=e(h),err_other=e(h[perm]),err_grey=e(c.features(torch.full_like(A,float(A.mean())))),ball_drawn=round(s,4),eye_size=round(float(raw.norm(dim=-1).mean()),1))),flush=True)
