"""New wrappers around the archived torch protocols. No solution or flow in the update."""
import argparse
import math
import time
import numpy as np
import torch
from .common import ROOT,OUT,METHODS,read,save,digest,kappa
from .theory import case,summarize,UV,CASES
from experiments.qrl_b_six_node_paired.run import uv_rate,shared,rare_model,iqe,edges,EDGE_WEIGHTS
from experiments.qrl_exact_hinge.six_train import BudgetObjective
from mechanism_suite.methods import QRL
from mechanism_suite.data import Sampler


def risk(x,b,m,p=None):
    z=x.square()
    if m=="l4":
        return torch.linalg.vector_norm(z)/math.sqrt(z.numel()) if p is None else torch.linalg.vector_norm(p.sqrt()*z)
    if m!="qrl":
        z=z+(kappa(m)-1)*(z-b).relu()
    return z.mean() if p is None else p@z


def six(name,m,d,b,folder):
    obs=torch.tensor(d.observations,dtype=torch.float32)
    src,dst=torch.tensor(d.src),torch.tensor(d.dst)
    uv=name.endswith("heavy")
    model=shared.make_model() if uv else rare_model(606)
    if uv:
        model.load_state_dict(torch.load(UV/"initial.pt",map_location="cpu",weights_only=True))
        dual=BudgetObjective()
        n=10000
        p=None
        field=lambda:shared.distance_matrix(model(obs))
        w=torch.tensor(d.mu[0,:5],dtype=torch.float32)
    else:
        # Preserve even the original (1-q)/6 rounding for q=1/7.
        original_cost,original_p=edges.graph(1,EDGE_WEIGHTS[name])
        np.testing.assert_array_equal(original_cost,d.costs)
        np.testing.assert_allclose(original_p,d.p_risk,atol=3e-17,rtol=0)
        p=torch.from_numpy(original_p)
        dual=torch.zeros(1,dtype=torch.float64)
        n=iqe.STEPS
        field=model.full
    costs=torch.tensor(d.costs,dtype=torch.float32 if uv else torch.float64)
    opt=torch.optim.Adam(model.parameters(),lr=.001 if uv else .01,foreach=False)
    init=shared.state_hash(model.state_dict())
    def residual(local):
        x=(local-costs).relu()
        if m=="qrl":
            norm=torch.linalg.vector_norm(p.sqrt()*x)
        elif m=="l4":
            norm=torch.linalg.vector_norm(p.sqrt().sqrt()*x,ord=4)
        else:
            # sqrt(sum p[x²+(k-1)(x²-b)+]), zero subgradient at the origin
            sq=risk(x,b,m,p)
            norm=torch.where(sq>0,torch.sqrt(torch.where(sq>0,sq,torch.ones_like(sq))),0.)
        return (norm/math.sqrt(b)-1).reshape(1)
    trace=[]
    for i in range(n):
        opt.param_groups[0]['lr']=uv_rate(i) if uv else iqe.rate(i)
        opt.zero_grad(set_to_none=True)
        v=field()
        local=v[src,dst]
        if uv:
            dual.optimizer.zero_grad(set_to_none=True)
            h=risk((local-costs).relu(),b,m)
            loss=QRL.saddle_loss(w@v[:5,5],h,dual.lam(),b)
        else:
            loss=-v[:5,5].mean()+(((dual+residual(local)).relu().square()-dual.square())/2).sum()
        loss.backward()
        opt.step()
        if uv:
            dual.step()
        if (i+1)%100==0:
            with torch.no_grad():
                view=field()
                if not uv:
                    dual=(dual+residual(view[src,dst])).relu()
                trace.append(view.numpy().copy())
    assert np.isfinite(trace).all()
    np.savez_compressed(folder/"trace.npz",fields=trace)
    torch.save(dict(network=model.state_dict(),optimizer=opt.state_dict(),
                    dual=dual.lam.state_dict() if uv else dual,steps=n),folder/"model.pt")
    v=trace[-1]
    if m=="qrl":
        base=ROOT/"results/qrl_b_six_node_paired_20261206"
        ref=base/("uv/qrl_"+name if uv else "rare_edge/606/"+name)/"trace.npz"
        with np.load(ref) as archive:
            np.testing.assert_allclose(v,archive["distances"][-1],atol=1e-6)
    return v[d.src,d.dst],v[:,5],dict(steps=n,seed=0 if uv else 606,initial=init,
                trained=shared.state_hash(model.state_dict()),dual=float(dual.lam().detach() if uv else dual))


class Relaxation(QRL):
    # Same decay, distance module, optimizers, detach convention and draws as QRL.update.
    def update(self,batch):
        c=self.cfg
        f=min(1.,max(0.,(self.steps-c.lr_decay_start)/(c.lr_decay_end-c.lr_decay_start-1)))
        for label,lr,r in [('distance',c.lr,c.lr_final_ratio),('lam',c.dual_lr,c.dual_lr_final_ratio)]:
            self.optimizers[label].param_groups[0]["lr"]=lr*(r+(1-r)*(1+math.cos(math.pi*f))/2)
        b=self.batch(batch)
        dist=self.networks["distance"]
        x=(dist(b['s'],b['next_s'])-b['cost']).relu()
        # The current suite draws uniformly with p_risk == p_log.
        local=risk(x,c.risk_budget,self.mode)
        push=dist(b['query_s'],b['query_goal']).mean()
        loss=self.saddle_loss(push,local,self.networks['lam'](),c.risk_budget)
        self._step(loss)
        with torch.no_grad():
            self.networks['lam'].log_value.clamp_(-20,20)


def long(m,d,b,folder):
    assert np.array_equal(d.p_risk,d.p_log)
    frozen=read(ROOT/"configs/mechanism_suite/local_comparison.json")
    cfg=frozen["methods"][0]["config"].copy()
    cfg["feasible_output"]=False
    assert cfg["risk_budget"]==b
    method=(QRL if m=="qrl" else Relaxation)({"observation_dim":2},cfg,2001)
    method.mode=m
    init=shared.state_hash(method.networks.state_dict())
    sampler=Sampler(d,3001,"stratified")
    n=frozen["training"]["steps"]
    trace=[]
    for i in range(n):
        method.update(sampler.sample(512))
        if (i+1)%1000==0:
            edge=method.distance(d.observations[d.src],d.observations[d.dst])
            values=method.distance(d.observations,d.observations[d.goals[0]])
            trace.append(np.r_[edge,values])
            print(m,"long",i+1,round(float(values.mean()),4),flush=True)
    np.savez_compressed(folder/"trace.npz",edge_values=trace)
    torch.save(method.state_dict(),folder/"model.pt")
    return edge,values,dict(seed=2001,steps=n,initial=init,trained=shared.state_hash(method.networks.state_dict()),
       samples=sampler.samples,edge_hash=sampler.edge_hash,query_hash=sampler.query_hash,
       dual=float(method.networks["lam"]().detach()))


def train(name,m):
    folder=OUT/"graphs"/name/m
    if (folder/"end.json").exists():
        return
    folder.mkdir(parents=True,exist_ok=True)
    d,st,b=case(name)
    t=time.monotonic()
    edge,v,info=long(m,d,b,folder) if name=="long" else six(name,m,d,b,folder)
    info.update(seconds=time.monotonic()-t,method=m,name=name,file_sha=digest(folder/"model.pt"))
    info.update(summarize(d,st,b,m,edge,v))
    ref=read(OUT/"graphs/theory.json")[name][m]
    info.update(target=ref["margin"],raw_gap=ref["score"]-info["score"],
        error_vs_theory=float(d.mu[0]@np.abs(v-ref["distances"])),values=v,edges=edge)
    print(name,m,"margin",info["margin"],"target",info["target"],"risk",info["risk"]["own"],flush=True)
    save(folder/"end.json",info)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=METHODS+("bt16",))
    p.add_argument("--case",choices=CASES)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for scenario in [a.case] if a.case else CASES:
        train(scenario,a.mode)
