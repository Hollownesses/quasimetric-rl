"""Same architectures, initialization and query batches as ar_qrl/graphs.py.
Old AR is rerun to record flow errors; the oracle is never supplied to the network.
"""
import argparse
import math
import time
import torch
from . import OUT
from .risk import calibrated
from .oracle import proxy_tv
from experiments.ar_qrl.common import np, profile, reweight, gap, ROOT, PREV, read, save, digest
from experiments.qrl_budget_transfer.theory import case, shortest_to_goal, CASES, UV
from experiments.qrl_b_six_node_paired.run import shared, rare_model, iqe, uv_rate
from mechanism_suite.methods import QRL
from mechanism_suite.data import Sampler


def fit(name, mode, block=100, seed=2001):
    if seed!=2001 and name!="long":
        raise ValueError("Additional initializations are for the long graph only")
    folder = (OUT/"graphs"/name/mode if seed==2001 else
              OUT/"graphs"/"replicas"/str(seed)/mode)
    if (folder/"end.json").exists():
        return
    folder.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    d,st,b = case(name)
    base = d.p_risk*d.costs**2
    q0 = base/base.sum()
    q = q0.copy()
    budget = b/base.sum()
    rho = np.sqrt(budget)
    archive = read(PREV/"graphs"/name/"qrl"/"end.json")
    if name=="long":
        conf = read(ROOT/"configs/mechanism_suite/local_comparison.json")
        cfg = dict(conf["methods"][0]["config"],feasible_output=False)
        runner = QRL({"observation_dim":2},cfg,seed)
        sampler = Sampler(d,3001,"stratified")
        model = runner.networks["distance"]
        initial = shared.state_hash(runner.networks.state_dict())
        opt = runner.optimizers["distance"]
        n = conf["training"]["steps"]
        c = runner.cfg
        def rate(i):
            t = np.clip((i-c.lr_decay_start)/(c.lr_decay_end-c.lr_decay_start-1),0,1)
            return c.lr*(c.lr_final_ratio+(1-c.lr_final_ratio)*(1+math.cos(t*math.pi))/2)
        left,right = runner.tensor(d.observations[d.src]),runner.tensor(d.observations[d.dst])
        def forward():
            rows = sampler.sample(512)
            return model(left,right), model(runner.tensor(rows["query_s"]),runner.tensor(rows["query_goal"])).mean()
        def check():
            return runner.distance(d.observations[d.src],d.observations[d.dst]),runner.distance(d.observations,d.observations[d.goals[0]])
    else:
        if name.endswith("heavy"):
            model = shared.make_model()
            model.load_state_dict(torch.load(UV/"initial.pt",map_location="cpu",weights_only=True))
            obs = torch.tensor(d.observations,dtype=torch.float32)
            def matrix():
                return shared.distance_matrix(model(obs))
            n,rate = 10000,uv_rate
        else:
            model = rare_model(606)
            n,rate = iqe.STEPS,iqe.rate
            matrix = model.full
        initial = shared.state_hash(model.state_dict())
        opt = torch.optim.Adam(model.parameters(),lr=rate(0),foreach=False)
        src,dst = torch.tensor(d.src),torch.tensor(d.dst)
        mu = torch.tensor(d.mu[0],dtype=next(model.parameters()).dtype)
        def forward():
            v = matrix()
            return v[src,dst],mu@v[:,5]
        def check():
            v = matrix().detach().numpy().astype(float)
            return v[d.src,d.dst],v[:,5]
    assert (initial==archive["initial"] or seed!=2001) and n==archive["steps"]
    costs = torch.as_tensor(d.costs)
    trace = []
    for i in range(n):
        opt.param_groups[0]["lr"] = rate(i)
        opt.zero_grad(set_to_none=True)
        h,raw_push = forward()
        y = h.double()/costs
        if mode=="cvar":
            a,u,q,_ = calibrated(y.detach().numpy(),q0,budget)
        else:
            a,u = profile(y.detach().numpy(),q,budget)
        if mode=="ar" and i>0 and i%block==0:
            q,eta = reweight(q,u)
            # A tiny support floor prevents permanently losing a previously inactive edge.
            q = np.maximum(q,1e-6*q0)
            q /= q.sum()
            a,u = profile(y.detach().numpy(),q,budget)
        risk = torch.as_tensor(q)@((a*y-1).relu().square())
        push = a*raw_push.double()
        lam = push.detach()/(2*(budget+q@u))
        loss = -push + lam*(risk-budget)
        loss.backward()
        opt.step()
        if (i+1)%block==0 or i+1==n:
            with torch.no_grad():
                edge,v = check()
                if mode=="cvar":
                    a,u,q,_ = calibrated(edge/d.costs,q0,budget)
                else:
                    a,u = profile(edge/d.costs,q,budget)
                v,edge = a*v,a*edge
            trace.append(dict(step=i+1,margin=gap(d,st,v),calibrated=gap(d,st,v/(1+rho)),
                r2=base@(u*u),own=q@(u*u)*base.sum(),scale=a,ess=1/(q@q),
                max_weight=q.max(),q=q.copy(),push=d.mu[0]@v,
                tv=proxy_tv(d,st,q,budget,u) if mode=="ar" else None))
            if (i+1)%2500==0 or i+1==n:
                print(name,mode,i+1,round(trace[-1]["margin"],5),round(a,4),flush=True)
    if name=="long":
        assert sampler.query_hash==archive["query_hash"]
    truth = shortest_to_goal(d,d.goals[0])
    assert np.isfinite(v).all() and abs(trace[-1]["own"]-b)<1.e-8
    old=ROOT/"results/ar_qrl_20261213"/folder.relative_to(OUT)
    if mode=="ar":
        before=read(old/"end.json")
        np.testing.assert_allclose(trace[-1]["margin"],before["margin"],atol=2e-6)
        print(name,"flow TV at 100,1000,end",*[trace[k]["tv"] for k in (0,9,-1)],flush=True)
    torch.save(dict(network=model.state_dict(),optimizer=opt.state_dict(),scale=a,
                    q=torch.tensor(q),steps=n),folder/"state.pt")
    save(folder/"end.json",dict(**trace[-1],trace=trace,initial=initial,
        query_hash=archive.get("query_hash"),seconds=time.monotonic()-start,
        archive_sha=digest(PREV/"graphs"/name/"qrl"/"end.json"),
        block=block,budget=b,mae=d.mu[0]@abs(v/(1+rho)-truth),
        true_gap=gap(d,st,truth),values=v,edge=edge,sha=digest(folder/"state.pt")))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("ar","cvar"))
    p.add_argument("cases",nargs="*")
    p.add_argument("--seed",type=int,default=2001)
    args = p.parse_args()
    for scenario in args.cases or CASES:
        fit(scenario,args.mode,seed=args.seed)
