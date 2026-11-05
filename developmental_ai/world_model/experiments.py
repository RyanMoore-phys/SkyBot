"""GOV-020/ASS-025 isolated RSSM experiments. No feature is enabled by import.

The registry is also the coverage list for the host campaign. External state
widths stay fixed. Parameters, controllers and generators are owned here;
there are no game identifiers, evaluator labels or pretrained targets.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

NAMES = ('burn_in', 'gradient_balance', 'blocked_core', 'dependent_prior', 'slow_context',
         'adaptive_capacity', 'plasticity', 'elapsed_time', 'residual_posterior',
         'action_residual', 'masked_observations', 'randomized_starts',
         'coupled_sampling', 'hindsight_teacher', 'skip_prior_sample')
IDS = dict(zip(NAMES, (f'E{i:02}' for i in range(1,16))))
DEFAULTS = dict(name='off', burn_in=8, blocks=4, slow_rate=.05, mask_probability=.1,
                capacity_target=8., controller_rate=.01, refresh_every=1000,
                dormant_threshold=.01, teacher_weight=.1, diagnostic_every=100)


def parse(value):
    if not value or value in ('off', False):
        return None
    if isinstance(value,str):value={'name':value}
    if not isinstance(value,dict):raise ValueError('experimental must be a name or mapping')
    unknown=set(value)-set(DEFAULTS)
    if unknown:raise ValueError('unknown experimental options: '+str(sorted(unknown)))
    cfg=dict(DEFAULTS,**value)
    if cfg['name']=='off':return None
    if cfg['name'] not in NAMES:raise ValueError('unknown experimental name')
    for key in ('burn_in','blocks','refresh_every','diagnostic_every'):
        if type(cfg[key]) is not int or cfg[key]<1:raise ValueError(key+' must be a positive integer')
    for key in ('slow_rate','mask_probability'):
        if not math.isfinite(float(cfg[key])) or not 0<float(cfg[key])<1:raise ValueError(key+' must be in (0,1)')
    for key in ('capacity_target','controller_rate','dormant_threshold','teacher_weight'):
        if not math.isfinite(float(cfg[key])) or float(cfg[key])<=0:raise ValueError(key+' must be finite and positive')
    return cfg


class BlockedGRU(nn.Module):
    """Independent recurrent blocks, shared projected input; external width fixed."""
    def __init__(self,input_dim,hidden_dim,blocks):
        super().__init__()
        if hidden_dim%blocks:raise ValueError('blocked_core hidden width must divide blocks')
        self.blocks=blocks
        self.cells=nn.ModuleList([nn.GRUCell(input_dim,hidden_dim//blocks) for _ in range(blocks)])
    def forward(self,x,h):
        return torch.cat([cell(x,part) for cell,part in zip(self.cells,h.chunk(self.blocks,-1))],-1)


class GroupedPrior(nn.Module):
    """Autoregressive groups with factorized categoricals inside each group.

    conditional_logits uses a DETACHED posterior prefix during KL learning.
    sample uses its own previously sampled groups (ancestral joint sampling).
    forward(h) is the zero-prefix diagnostic, not the joint marginal.
    """
    def __init__(self,base,hidden,stoch,classes,groups):
        super().__init__()
        if stoch%groups:raise ValueError('dependent_prior categoricals must divide blocks')
        self.base=base; self.S=stoch; self.C=classes; self.G=groups; self.width=stoch*classes//groups
        self.prefix=nn.ModuleList([nn.Linear(i*self.width,self.width,bias=False) for i in range(1,groups)])
    def forward(self,h):return self.base(h)
    def conditional_logits(self,h,prefix):
        base=self.base(h); out=[]
        for i,part in enumerate(base.split(self.width,-1)):
            out.append(part if i==0 else part+self.prefix[i-1](prefix[...,:i*self.width].detach()))
        return torch.cat(out,-1)
    def sample(self,h,sampler):
        base=self.base(h); z=[]; logits=[]
        for i,part in enumerate(base.split(self.width,-1)):
            if i:part=part+self.prefix[i-1](torch.cat(z,-1))
            # Use the same estimator/probability mixing as the parent sampler.
            shape=part.reshape(-1,self.width//self.C,self.C)
            probs=sampler.mixed_probs(shape)
            if sampler.training:
                if sampler.mode=='st_probs':
                    index=torch.multinomial(probs.reshape(-1,self.C),1).reshape(probs.shape[:-1])
                    hard=F.one_hot(index,self.C).to(probs.dtype)
                    sample=hard+probs-probs.detach()
                else:sample=F.gumbel_softmax(torch.log(probs),hard=True,dim=-1)
            else:sample=F.one_hot(probs.argmax(-1),self.C).to(probs.dtype)+probs-probs.detach()
            z.append(sample.to(part.dtype).reshape(*part.shape));logits.append(part)
        return torch.cat(z,-1),torch.cat(logits,-1)

    def mode_logits(self,h):
        """Greedy ancestral mode (not a claimed joint MAP or marginal)."""
        base=self.base(h);prefix=[];logits=[]
        for i,part in enumerate(base.split(self.width,-1)):
            if i:part=part+self.prefix[i-1](torch.cat(prefix,-1))
            z=F.one_hot(part.reshape(-1,self.width//self.C,self.C).argmax(-1),self.C).to(part.dtype).reshape_as(part)
            prefix.append(z);logits.append(part)
        return torch.cat(logits,-1)


class Experiment(nn.Module):
    def __init__(self,cfg,rssm,embed_dim):
        super().__init__();self.cfg=dict(cfg);self.name=cfg['name']
        H,S,C,A=rssm.deterministic_size,rssm.stochastic_size,rssm.stochastic_classes,rssm.action_dim
        self.H,self.S,self.C,self.A=H,S,C,A
        self.last={};self.calls=0;self._generators={};self.elapsed=None;self._coupled=False
        self.register_buffer('updates',torch.zeros((),dtype=torch.long))
        self.register_buffer('kl_coefficient',torch.ones(()))
        self.register_buffer('_rng_state',torch.Generator().manual_seed(104729).get_state())
        if self.name=='slow_context':
            self.slow=nn.Sequential(nn.Linear(H+S*C,H),nn.Tanh())
            self.gate=nn.Sequential(nn.Linear(H+S*C,H),nn.Sigmoid())
        if self.name=='elapsed_time':
            self.time=nn.Sequential(nn.Linear(1,H),nn.Tanh(),nn.Linear(H,H))
            self.register_buffer('forecast_duration',torch.tensor(float('nan')))
        if self.name=='action_residual':
            self.passive=nn.Sequential(nn.Linear(H+S*C,H),nn.ELU(),nn.Linear(H,H))
            self.effect=nn.Sequential(nn.Linear(H+S*C+A,H),nn.ELU(),nn.Linear(H,H))
        if self.name=='residual_posterior':
            # Existing posterior_net is the correction; keep it unconstrained.
            self.correction_scale=nn.Parameter(torch.tensor(.1))
        if self.name=='hindsight_teacher':
            self.teacher=nn.GRU(embed_dim,H,batch_first=True)
            self.teacher_head=nn.Linear(H,S*C)
        if self.name=='plasticity':
            self.register_buffer('utilization',torch.zeros(rssm.prior_net[0].out_features))
            self.register_buffer('refreshes',torch.zeros((),dtype=torch.long))

    def _apply(self,fn,recurse=True):
        # Generator state is CPU metadata even when neural parameters move.
        rng=self._buffers.pop('_rng_state')
        try:return super()._apply(fn,recurse)
        finally:self._buffers['_rng_state']=rng

    def random(self,shape,device,normal=False,high=None):
        g=torch.Generator().set_state(self._rng_state)
        if high is not None:out=torch.randint(high,shape,generator=g)
        elif normal:out=torch.randn(shape,generator=g)
        else:out=torch.rand(shape,generator=g)
        self._rng_state.copy_(g.get_state())
        return out.to(device)

    def transition(self,rssm,prev,action,standard):
        if self.name=='slow_context':
            x=torch.cat([prev['h'],prev['z']],-1)
            # Reserve the last quarter for a genuinely slower update, not a clock label.
            n=max(1,self.H//4); rate=self.cfg['slow_rate']*(.1+.9*self.gate(x)[...,-n:])
            slow=prev['h'][...,-n:]+rate*(self.slow(x)[...,-n:]-prev['h'][...,-n:])
            return torch.cat([standard[...,:-n],slow],-1)
        if self.name=='elapsed_time':
            dt=self.elapsed if self.elapsed is not None else prev.get('elapsed')
            if dt is None and torch.isfinite(self.forecast_duration):
                dt=self.forecast_duration.expand(len(standard))  # learned timing forecast, never replay metadata
            if dt is None:raise ValueError('elapsed_time requires measured transition durations')
            dt=torch.as_tensor(dt,device=standard.device,dtype=standard.dtype).reshape(-1,1)
            if dt.shape[0]!=standard.shape[0] or not torch.isfinite(dt).all() or (dt<0).any():
                raise ValueError('invalid elapsed_time metadata')
            return standard+self.time(torch.log1p(dt))
        if self.name=='action_residual':
            x=torch.cat([prev['h'],prev['z']],-1)
            effect=self.effect(torch.cat([x,action],-1))-self.effect(torch.cat([x,torch.zeros_like(action)],-1))
            return self.passive(x)+effect
        return standard

    def posterior(self,rssm,h,obs,prior):
        correction=rssm.posterior_net(torch.cat([h,obs],-1))
        if self.name=='residual_posterior':return prior.detach()+self.correction_scale*correction
        if self.name=='masked_observations' and rssm.training and torch.is_grad_enabled():
            mask=self.random((len(h),1),h.device)<self.cfg['mask_probability']
            run=getattr(self,'_mask_run',None)
            if run is None or run.shape!=mask.shape:run=torch.zeros_like(mask,dtype=torch.long)
            mask=mask & (run<2)
            self._mask_run=torch.where(mask,run+1,0)
            self.last['masked_fraction']=mask.float().mean().detach()
            return torch.where(mask,prior,correction)
        return correction

    def horizon_starts(self,k,T,device):
        offset=int(self.random((),torch.device('cpu'),high=k))
        # Circular offsets keep exactly the baseline's number of queries.
        return (torch.arange(0,T-k,k,device=device)+offset)%(T-k)

    def teacher_loss(self,states,infos):
        # Teacher sees only replayed frames and is trained to describe detached
        # real causal states. Its future-aware states never enter acting.
        e=infos['embed'].detach()
        with torch.autocast('cuda',enabled=False):
            reverse,_=self.teacher(e.float().flip(1));logits=self.teacher_head(reverse.flip(1))
        q=F.softmax(infos['posterior_logits'].detach().reshape(*logits.shape[:2],self.S,self.C),-1)
        teacher_logits=logits.reshape_as(q)
        teach=-(q*F.log_softmax(teacher_logits,-1)).sum(-1).mean()
        target=F.softmax(teacher_logits.detach(),-1)
        student=infos['posterior_logits'].reshape_as(q)
        distill=-(target*F.log_softmax(student,-1)).sum(-1).mean()
        self.last.update(teacher_fit=teach.detach(),teacher_distillation=distill.detach())
        return self.cfg['teacher_weight']*(teach+distill)

    @torch.no_grad()
    def update_capacity(self,raw_kl):
        # Too much information -> stronger regularization; too little -> weaker.
        if not math.isfinite(float(raw_kl)):raise ValueError('nonfinite information cannot control capacity')
        delta=self.cfg['controller_rate']*(float(raw_kl)/self.cfg['capacity_target']-1.)
        self.kl_coefficient.mul_(math.exp(max(-.1,min(.1,delta)))).clamp_(.01,100.)
        self.last['capacity_coefficient']=self.kl_coefficient.detach().clone()

    @torch.no_grad()
    def update_plasticity(self,rssm,optimizer):
        self.updates.add_(1)
        if int(self.updates)%self.cfg['refresh_every']:return
        first,last=rssm.prior_net[0],rssm.prior_net[-1]
        # Recycle only units whose ACTIVATION contributed little; outgoing
        # columns are zeroed so new units cannot inject arbitrary predictions.
        dormant=self.utilization<self.cfg['dormant_threshold']*self.utilization.mean().clamp(min=1e-8)
        if not dormant.any():return
        rows=dormant.nonzero().flatten()
        reference=getattr(self,'probe_h',None)
        if reference is None:return
        expected=rssm.prior_net(reference).clone()
        old_w,old_b,old_out=first.weight[rows].clone(),first.bias[rows].clone(),last.weight[:,rows].clone()
        first.weight[rows]=old_w+.01*self.random(first.weight[rows].shape,first.weight.device,normal=True)/math.sqrt(first.in_features)
        first.bias[rows]=0;last.weight[:,rows]=0
        error=(rssm.prior_net(reference)-expected).abs().max()
        self.last['refresh_prediction_change']=error
        if not torch.isfinite(error) or error>1e-3:
            first.weight[rows]=old_w;first.bias[rows]=old_b;last.weight[:,rows]=old_out
            self.last['refresh_refused']=1.
            return
        # Reset exactly the associated Adam entries, not the whole optimizer.
        for param,axis in ((first.weight,0),(first.bias,0),(last.weight,1)):
            for value in optimizer.state.get(param,{}).values():
                if torch.is_tensor(value) and value.shape==param.shape:
                    if axis==0:value[rows]=0
                    else:value[:,rows]=0
        self.refreshes.add_(len(rows));self.utilization[rows]=self.utilization.mean()
        self.last['units_refreshed']=self.refreshes.detach().clone()


def pcgrad(losses,parameters,diagnostics=None):
    """Symmetric projection of conflicting objective gradients. Head gradients
    are owned by the ordinary backward pass; this returns shared gradients.
    Each objective must already include its actual coefficient in total loss.
    """
    params=list(parameters);rows=[]
    for loss in losses:
        grad=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(params,grad)]))
    original=torch.stack(rows);projected=original.clone()
    products=original@original.T
    pairs=torch.triu(torch.ones_like(products,dtype=torch.bool),diagonal=1)
    fraction=float((products[pairs]<0).float().mean()) if pairs.any() else 0.
    if diagnostics is not None:
        for i,norm in enumerate(original.norm(dim=1)):diagnostics[f'objective_{i}_gradient_norm']=float(norm)
    for i in range(len(rows)):
        for j in range(len(rows)):
            if i==j:continue
            dot=(projected[i]*original[j]).sum()
            if dot<0:
                projected[i]-=dot/original[j].square().sum().clamp(min=1e-12)*original[j]
    merged=projected.sum(0);out=[];offset=0
    for p in params:
        out.append(merged[offset:offset+p.numel()].reshape_as(p));offset+=p.numel()
    return out,fraction
