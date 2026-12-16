"""Regression check. Is a fixed price safe on the previous rare-edge counterexample?"""
import torch
import numpy as np
from experiments.qrl_power_paths.neural import (SEEDS,ROOT,case,rare_model,edges,iqe,EDGE_WEIGHTS,read,save)
OUT=ROOT/'results/qrl_power_repair_20261213'
OLD=ROOT/'results/qrl_power_paths_20261213/graphs/rare'


def train(seed,kind,guard):
    d,st,_=case('rare')
    model=rare_model(seed)
    opt=torch.optim.Adam(model.parameters(),lr=.01,foreach=False)
    c,nu=map(torch.from_numpy,edges.graph(1,EDGE_WEIGHTS['rare']))
    limit=torch.full_like(nu,256.)
    if guard:
        limit=torch.maximum(limit,2./nu)
    radius=limit.pow(1./31.)
    for i in range(iqe.STEPS):
        opt.param_groups[0]['lr']=iqe.rate(i)
        opt.zero_grad(set_to_none=True)
        field=model.full()
        z=field[iqe.SRC_T,iqe.DST_T]/c
        v=field[:5,5]
        energy=c*(torch.where(z>radius,radius,z).pow(32)/32+limit*(z-radius).relu())
        push=-torch.log1p(v).mean() if kind=='log' else (100*torch.nn.functional.softplus(5-v/100)).mean()
        (push+nu@energy).backward()
        opt.step()
    with torch.no_grad():
        field=model.full().numpy()
    assert np.isfinite(field).all()
    a,b=st['probe_edges']
    return dict(seed=seed,steps=iqe.STEPS,query=kind,guard=guard,rare_limit=limit[2].item(),
                rare_edge=field[2,5],margin=field[d.dst[b],5]-field[d.dst[a],5],
                old_log32=read(OLD/'log32'/str(seed)/'end.json')['margin'])


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    for seed in SEEDS['rare']:
        for k in ('log','softplus'):
            for guard in (False,True):
                r=train(seed,k,guard)
                rows.append(r)
                print(seed,k,guard,round(r['margin'],5),flush=True)
    save(OUT/'rare.json',rows)
