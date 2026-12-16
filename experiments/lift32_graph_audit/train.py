"""Torch port of the deployed lift32 critic. No paths, value labels or action labels in updates."""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.qrl_power_paths.neural import (case,UV,uv_rate,shared,Sampler,QRL,
    SEEDS,CASES,ROOT,save,read,digest)
from experiments.qrl_exact_hinge.six_train import BudgetObjective

OUT=ROOT/'results/lift32_graph_audit_20261214'
ARCHIVE=ROOT/'results/qrl_power_paths_20261213/graphs'
# Exploratory controls. Rounded R2 of the respective power critics, no target ranks.
MATCH={'lift_sq32':0.015,'lift_sq256':0.00018,'lift_sq192':0.000318146}
METHODS=('lift32','cap32','lift_qrl','qrl','guard32','lift256','lift192','lift_ramp',*MATCH)
LONG=SEEDS['long']
SIX=list(range(5))


class Lift(nn.Module):
    """Keep the raw optimizer variables, fold the coordinate change into the affine map."""
    def __init__(self,base,d):
        super().__init__()
        self.base=base
        x=np.asarray(d.observations[d.src],np.float64)
        center=np.average(x,axis=0,weights=d.p_log)
        scale=np.sqrt(np.average(((x-center)**2).mean(1),weights=d.p_log))
        dtype=base.weight.dtype
        draw=read(OUT/'shifts.json')[str(base.out_features)]
        self.register_buffer('center',torch.as_tensor(center,dtype=dtype))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=dtype))
        self.register_buffer('shift',torch.tensor(draw,dtype=dtype)*
                             (2*base.weight.detach().square().mean()).sqrt())

    def forward(self,x):
        w=self.base.weight/self.scale
        b=self.base.bias+self.shift-w@self.center
        return F.linear(x,w,b)


def power(e,c,v,prices=None,w=None,limit=256.,p=32):
    z=e/c
    threshold=limit**(1./(p-1.))
    inside=torch.where(z>threshold,threshold,z)
    terms=c*(inside.pow(p)/p+limit*(z-threshold).relu())
    query=100*F.softplus(5-v/100)
    return ((terms.mean() if prices is None else prices@terms)
            +(query.mean() if w is None else w@query))


def stability(module,opt):
    assert all(torch.isfinite(p).all() for p in module.parameters())
    assert all(torch.isfinite(a).all() for s in opt.state.values() for a in s.values()
               if torch.is_tensor(a))


def six(name,mode,d,folder,seed,budget):
    torch.manual_seed(seed)
    net=shared.make_model()
    if seed==0:
        net.load_state_dict(torch.load(UV/'initial.pt',map_location='cpu',weights_only=True))
    raw=shared.state_hash(net.state_dict())
    if mode.startswith('lift') or mode=='guard32':
        net[0]=Lift(net[0],d)
    initial=shared.state_hash(net.state_dict())
    obs=torch.tensor(d.observations,dtype=torch.float32)
    src,dst=torch.tensor(d.src),torch.tensor(d.dst)
    c=torch.tensor(d.costs,dtype=torch.float32)
    w=torch.tensor(d.mu[0,:5],dtype=torch.float32)
    p=torch.tensor(d.p_risk,dtype=torch.float32)
    nu=None if name.endswith('heavy') else p
    limit=torch.maximum(torch.full_like(p,256),2/p) if mode=='guard32' else 256.
    opt=torch.optim.Adam(net.parameters(),lr=.001,foreach=False)
    dual=BudgetObjective() if mode.endswith('qrl') else None
    n=10000
    fields=[]
    def field():
        return shared.distance_matrix(net(obs))
    with torch.no_grad():
        first=field().numpy().copy()
    for i in range(n):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=uv_rate(i)
        m=field()
        e=m[src,dst]
        v=m[:5,5]
        if dual is not None:
            dual.optimizer.zero_grad(set_to_none=True)
            residual=(e-c).relu().square()
            risk=residual.mean() if nu is None else nu@residual
            loss=QRL.saddle_loss(w@v,risk,dual.lam(),budget)
        else:
            loss=power(e,c,v,nu,w,limit)
        loss.backward()
        opt.step()
        if dual is not None:
            dual.step()
        if (i+1)%100==0:
            with torch.no_grad():
                fields.append(field().numpy().copy())
    stability(net,opt)
    np.savez_compressed(folder/'trace.npz',first=first,fields=fields)
    torch.save(dict(network=net.state_dict(),optimizer=opt.state_dict(),steps=n,
               dual=None if dual is None else dual.lam.state_dict()),folder/'model.pt')
    f=fields[-1]
    return f[d.src,d.dst],f[:,5],dict(steps=n,raw=raw,initial=initial,trained=shared.state_hash(net.state_dict()))


class CappedPower(QRL):
    def update(self,batch):
        c=self.cfg
        t=min(1.,max(0.,(self.steps-c.lr_decay_start)/(c.lr_decay_end-c.lr_decay_start-1)))
        r=c.lr_final_ratio
        self.optimizers['distance'].param_groups[0]['lr']=c.lr*(r+(1-r)*(1+math.cos(math.pi*t))/2)
        b=self.batch(batch)
        model=self.networks['distance']
        if self.variant in MATCH:
            # QRL's squared risk, with the same softplus utility and input map as lift32.
            dr=c.dual_lr_final_ratio
            self.optimizers['lam'].param_groups[0]['lr']=c.dual_lr*(dr+(1-dr)*(1+math.cos(math.pi*t))/2)
            e=model(b['s'],b['next_s'])
            risk=(b['risk_weight']*F.relu(e-b['cost']).square()).mean()
            v=model(b['query_s'],b['query_goal'])
            push=-(100*F.softplus(5-v/100)).mean()
            self._step(self.saddle_loss(push,risk,self.networks['lam'](),c.risk_budget))
            with torch.no_grad():
                self.networks['lam'].log_value.clamp_(-20,20)
            return
        p=32
        if self.variant in ('lift192','lift256'):
            p=int(self.variant[4:])
        elif self.variant=='lift_ramp':
            # Fixed continuation, independent of graph distances or action ranks.
            p=32*2**(3*max(0,min(1,(self.steps-5000)/5000)))
        self._step(power(model(b['s'],b['next_s']),b['cost'],model(b['query_s'],b['query_goal']),p=p))


def long(d,mode,folder,seed):
    assert np.array_equal(d.p_log,d.p_risk) and np.ptp(d.p_log)==0
    frozen=read(ROOT/'configs/mechanism_suite/local_comparison.json')
    cfg=dict(frozen['methods'][0]['config'],feasible_output=False)
    if mode in MATCH:
        cfg['risk_budget']=MATCH[mode]
    cls=QRL if mode.endswith('qrl') else CappedPower
    method=cls(dict(observation_dim=2),cfg,seed)
    method.variant=mode
    raw=shared.state_hash(method.networks.state_dict())
    model=method.networks['distance']
    if mode.startswith('lift'):
        model.encoder[0]=Lift(model.encoder[0],d)
    assert {id(a) for a in method.optimizers['distance'].param_groups[0]['params']}=={id(a) for a in model.parameters()}
    init=shared.state_hash(method.networks.state_dict())
    sampler=Sampler(d,3001,'stratified')
    n=frozen['training']['steps']
    series=[]
    for i in range(n):
        method.update(sampler.sample(512))
        if (i+1)%100==0:
            e=method.distance(d.observations[d.src],d.observations[d.dst])
            v=method.distance(d.observations,d.observations[d.goals[0]])
            series.append(np.r_[e,v])
        if (i+1)%5000==0:
            print('long',mode,seed,i+1,'mean d',round(float(v.mean()),4),flush=True)
    assert n==15000 and method.output_scale==1
    stability(model,method.optimizers['distance'])
    np.savez_compressed(folder/'trace.npz',series=series)
    torch.save(method.state_dict(),folder/'model.pt')
    return e,v,dict(steps=n,raw=raw,initial=init,trained=shared.state_hash(method.networks.state_dict()),
                    samples=sampler.samples,edge_hash=sampler.edge_hash,query_hash=sampler.query_hash)


def train(name,mode,seed):
    folder=OUT/'graphs'/name/mode/str(seed)
    if (folder/'end.json').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    d,st,b=case(name)
    start=time.monotonic()
    if name=='long':
        assert mode!='guard32'
        e,v,info=long(d,mode,folder,seed)
    else:
        assert mode not in ('lift192','lift256','lift_ramp',*MATCH)
        e,v,info=six(name,mode,d,folder,seed,b)
    a,z=st['probe_edges']
    delta=(v[d.dst[z]]+d.costs[z])-(v[d.dst[a]]+d.costs[a])
    info.update(name=name,method=mode,seed=seed,seconds=time.monotonic()-start,
                margin=delta,edges=e,values=v,sha256=digest(folder/'model.pt'))
    print(name,mode,seed,'gap',round(float(delta),7),'seconds',round(info['seconds'],1),flush=True)
    save(folder/'end.json',info)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('cases',nargs='+',choices=CASES)
    cli.add_argument('--modes',nargs='+',choices=METHODS,required=True)
    cli.add_argument('--seeds',nargs='+',type=int,required=True)
    opt=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for n in opt.cases:
        for m in opt.modes:
            for k in opt.seeds:
                train(n,m,k)
