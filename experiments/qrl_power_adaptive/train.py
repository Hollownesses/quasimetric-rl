"""Apply the same streaming controller to the two original graph protocols."""
import argparse
import time
from dataclasses import asdict
import numpy as np
import torch
from .controller import Controller
from .damped import Damped
from experiments.lift32_graph_audit.train import (
    Lift, power, stability, shared, uv_rate, UV, Sampler, QRL, case, ROOT, read, save, digest)

OUT=ROOT/'results/qrl_power_adaptive_20261214'
NAMES=('u_heavy','v_heavy','rare','uniform','long')


def update(ctl,field,opt,c,nu=None,q=None):
    opt.zero_grad(set_to_none=True)
    e,v=field()
    power(e,c,v,nu,q,ctl.k,ctl.p).backward()
    opt.step()
    with torch.no_grad():
        h,w=field()
        ctl.observe(e.detach().numpy(),h.numpy(),v.detach().numpy(),w.numpy(),
                    c.numpy(),nu,q)


def train(name,seed,run='main'):
    path=OUT/run/name/str(seed)
    if (path/'end.json').exists():
        return
    path.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    d,_,_=case(name)
    cls=Damped if run=='damped' else Controller
    ctl=cls(local=run!='main',coupled=run in ('coupled','damped'))
    series=[]
    if name=='long':
        cfg=read(ROOT/'configs/mechanism_suite/local_comparison.json')
        conf=dict(cfg['methods'][0]['config'],feasible_output=False)
        method=QRL({'observation_dim':2},conf,seed)
        model=method.networks['distance']
        opt=method.optimizers['distance']
        raw=shared.state_hash(method.networks.state_dict())
        model.encoder[0]=Lift(model.encoder[0],d)
        init=shared.state_hash(method.networks.state_dict())
        sampler=Sampler(d,3001,'stratified')
        num=cfg['training']['steps']
        for step in range(num):
            config=method.cfg
            f=min(1,max(0,(step-config.lr_decay_start)/(config.lr_decay_end-config.lr_decay_start-1)))
            a=config.lr_final_ratio
            opt.param_groups[0]['lr']=config.lr*(a+(1-a)*(1+np.cos(np.pi*f))/2)
            b=method.batch(sampler.sample(512))
            def field():
                return model(b['s'],b['next_s']),model(b['query_s'],b['query_goal'])
            update(ctl,field,opt,b['cost'])
            if (step+1)%100==0:
                e=method.distance(d.observations[d.src],d.observations[d.dst])
                v=method.distance(d.observations,d.observations[d.goals[0]])
                series.append(np.r_[e,v])
            if (step+1)%2500==0:
                print(name,seed,step+1,'p',round(ctl.p,2),'K',ctl.k,'mean',round(float(v.mean()),3))
        info=dict(samples=sampler.samples,edge_hash=sampler.edge_hash,query_hash=sampler.query_hash)
    else:
        torch.manual_seed(seed)
        model=shared.make_model()
        if seed==0:
            model.load_state_dict(torch.load(UV/'initial.pt',map_location='cpu',weights_only=True))
        raw=shared.state_hash(model.state_dict())
        model[0]=Lift(model[0],d)
        init=shared.state_hash(model.state_dict())
        opt=torch.optim.Adam(model.parameters(),lr=.001,foreach=False)
        obs=torch.tensor(d.observations,dtype=torch.float32)
        src,dst=torch.tensor(d.src),torch.tensor(d.dst)
        c,nu,q=[torch.tensor(a,dtype=torch.float32) for a in (d.costs,d.p_risk,d.mu[0,:5])]
        def field():
            m=shared.distance_matrix(model(obs))
            return m[src,dst],m[:5,5]
        num=10000
        for step in range(num):
            opt.param_groups[0]['lr']=uv_rate(step)
            update(ctl,field,opt,c,None if np.ptp(d.p_risk)==0 else nu,q)
            if (step+1)%100==0:
                with torch.no_grad():
                    y=shared.distance_matrix(model(obs)).numpy()
                    series.append(np.r_[y[d.src,d.dst],y[:,5]])
        info={}
    stability(model,opt)
    assert ctl.steps==num and len(series)==len(ctl.history)
    np.savez_compressed(path/'trace.npz',series=series)
    torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),ctl=asdict(ctl)),path/'model.pt')
    save(path/'controller.json',ctl.history)
    info.update(raw=raw,initial=init,sha256=digest(path/'model.pt'),steps=num,seed=seed,
                name=name,p=ctl.history[-1]['p'],K=ctl.history[-1]['K'],
                seconds=time.monotonic()-start)
    save(path/'end.json',info)
    print('done',name,seed,round(info['p'],1),info['K'],round(info['seconds'],1))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('names',nargs='+',choices=NAMES)
    cli.add_argument('--seeds',nargs='+',type=int,required=True)
    cli.add_argument('--run',choices=('fast','main','coupled','damped'),default='coupled')
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in args.names:
        for k in args.seeds:
            train(name,k,args.run)
