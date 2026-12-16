"""Evaluation-only flow support and shortest paths for the repository's two-branch tests."""
import numpy as np
from scipy.optimize import brentq
from mechanism_suite.references import _route_flows,shortest_to_goal,reference
from mechanism_suite.tasks import generate
from mechanism_suite.data import LoggedGraph
from .common import ROOT,OUT,save,read,kappa,statistics

UV=ROOT/"results/qrl_exact_hinge_20261129/six_node_neural"
CASES=("u_heavy","v_heavy","uniform","rare","long")
SCAN=("qrl","l4","bt2","bt4","bt8","bt16","bt64","bt256","bt1024","bt4096","bt65536")


def case(name):
    if name=="long":
        data,branch=generate(nodes=256,arm="cheap",family="two_route",seed=0)
        return data,branch,.05
    cfg=read(UV/"config.json")
    src,dst=map(np.array,(cfg["src"],cfg["dst"]))
    obs=np.array(cfg["observations"])
    costs=np.array(cfg["costs"])
    p=np.full(7,1/7)
    b=.05
    if name in cfg["queries"]:
        mu=cfg["queries"][name]
    else:
        assert name in ("rare","uniform")
        costs[5]=2.
        mu=[.2]*5
        b=.0001
        if name=="rare":
            p[:]=(1.-3e-5)/6
            p[2]=3e-5
    d=LoggedGraph(obs,src,dst,obs[dst]-obs[src],costs,p,p,np.array([5]),
                  np.array([mu+[0.]]),np.ones(1)).validate()
    return d,dict(source=0,branch_edges=[[0,1,2],[3,4,5]],probe_edges=[0,3],
                  trunk_edges=[],family="two_route"),b


def support(f,p,b,m):
    """Maximize f.x subject to the chosen risk bound, using the multiplier KKT equations."""
    r=f/p
    eps=np.sqrt(b)
    if m=="l4":
        y=np.cbrt(r)
        return eps*y/np.dot(p,y**4)**.25
    if m=="qrl":
        return eps*r/np.sqrt(p@(r*r))
    k=kappa(m)
    def x(t):
        # Below the kink use slope 2x, above it use 2kx. In between stay at the kink.
        return np.maximum(t*r/k,np.minimum(t*r,eps))
    def residual(t):
        z=x(t)**2
        return p@(z+(k-1)*np.maximum(z-b,0.))-b
    hi=k*eps/np.sqrt(p@(r*r))
    t=brentq(residual,0,hi*1.05,xtol=1e-15)
    v=x(t)
    # Independent robust-distribution certificate of the supporting value.
    weights=np.clip(t*r/eps,1,k)
    q=p*weights/(p@weights)
    np.testing.assert_allclose(q@(v*v),b,rtol=1e-7)
    np.testing.assert_allclose(f@v,eps*np.sqrt((f*f/q).sum()),rtol=1e-7)
    return v


def summarize(d,st,b,m,edge,values):
    a,z=st['probe_edges']
    gap=d.costs[z]+values[d.dst[z]]-d.costs[a]-values[d.dst[a]]
    risk=statistics(np.maximum(edge-d.costs,0.),b,m,d.p_risk)
    return dict(margin=gap,score=d.mu[0]@values,risk=risk,
                decision="short" if gap>1e-6 else "long" if gap< -1e-6 else "tie",
                A=values[d.dst[a]],B=values[d.dst[z]])


def solve(d,st,b,m):
    f0,f1=_route_flows(d,st,d.mu[0])
    slope=f1-f0
    def derivative(t):
        return slope@(d.costs+support(f0+slope*t,d.p_risk,b,m))
    t=0. if derivative(0)>=0 else 1. if derivative(1)<=0 else brentq(derivative,0,1,xtol=1e-14)
    f=f0+t*slope
    v=support(f,d.p_risk,b,m)
    goal=d.goals[0]
    values=shortest_to_goal(d,goal,d.costs+v)
    true=shortest_to_goal(d,goal)
    stats=summarize(d,st,b,m,d.costs+v,values)
    cap=(d.costs+v)@f
    err=abs(cap-stats["score"])
    assert err<1e-7 and abs(stats["risk"]["ratio"]-1)<1e-7
    if m=="qrl":
        ref=reference(d,st,b)
        np.testing.assert_allclose(stats["margin"],ref["margin"],atol=1e-8)
    return dict(**stats,theta=t,dual=cap,duality_gap=err,truth=true,distances=values,inflation=v,
                excess_over_uniform=f@v-np.sqrt(b)*f.sum())


def main():
    dest=OUT/"graphs/theory.json"
    if dest.exists():
        raise FileExistsError(dest)
    rows={}
    for name in CASES:
        data,st,b=case(name)
        rows[name]={m:solve(data,st,b,m) for m in SCAN}
        print(name," ".join("%s=%+.5f"%(m,row["margin"]) for m,row in rows[name].items()))
        # Nested support sets guarantee nonincreasing optimal push, not monotone action accuracy.
        assert np.all(np.diff([r["score"] for m,r in rows[name].items() if m!="l4"])<=1e-7)
    save(dest,rows)
    toy={}
    for m in ("qrl","l4","bt4"):
        v=support(np.r_[np.full(8,3.),np.ones(12)],np.full(20,.05),.05,m)
        toy[m]=dict(margin=1.+v[8:17].sum()-v[:8].sum(),R2=(v*v).mean())
    assert toy["qrl"]["margin"]<0 and toy["bt4"]["margin"]>1.
    np.testing.assert_allclose(toy["bt4"]["R2"],.05)
    save(OUT/"graphs/example.json",toy)
    print(toy)


if __name__=="__main__":
    main()
