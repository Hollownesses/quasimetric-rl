"""Evaluation ONLY. Certified two-route optima and diagnostics for AR's estimated prices."""
from . import OUT
from .risk import CAP, tail_weights
from experiments.ar_qrl.common import np, gap, save, read
from experiments.qrl_budget_transfer.theory import case, CASES, _route_flows, shortest_to_goal, brentq


def route(d,st,p,rho,cap):
    f0,f1=_route_flows(d,st,d.mu[0])
    c=d.costs
    slope=(f1-f0)*c
    def point(t):
        z=c*((1-t)*f0+t*f1)
        bound=z/(cap*p)
        if cap*p[z>0].sum()<=1.+1e-13:
            floor=0.
        else:
            floor=brentq(lambda w: np.minimum(cap*p,z/max(w,1e-100)).sum()-1.,
                         0.,2.*z.sum(),xtol=1e-14)
        w=np.maximum(bound,floor)
        u=rho*w/np.sqrt(z@w)
        return z,u
    def deriv(t):
        return slope@(1+point(t)[1])
    t=0. if deriv(0)>=0 else 1. if deriv(1)<=0 else brentq(deriv,0.,1.,xtol=1e-14)
    z,u=point(t)
    return z,u,t


def audit(d,st,p,rho,cap):
    z,u,t=route(d,st,p,rho,cap)
    D=shortest_to_goal(d,d.goals[0],d.costs*(1+u))
    truth=shortest_to_goal(d,d.goals[0])
    risk=tail_weights(u,p,cap)@(u*u)
    primal=d.mu[0]@D
    dual=z@(1+u)
    assert abs(risk-rho**2)<1.e-9 and abs(primal-dual)<1.e-8
    f0,f1=_route_flows(d,st,d.mu[0])
    z0,z1=f0*d.costs,f1*d.costs
    best=z0 if z0.sum()<z1.sum() else z1
    threshold=(best/best.sum()/p).max()
    if cap>=threshold-1.e-12:
        assert abs(primal-(1+rho)*best.sum())<1.e-8
        np.testing.assert_allclose(D,(1+rho)*truth,atol=1.e-7)
    return dict(margin=gap(d,st,D),rho=rho,cap=cap,required=threshold,
                exact=bool(cap>=threshold-1.e-12),objective=primal,theta=t,
                risk=risk,r2=p@(u*u),dual_gap=abs(dual-primal),
                max_error=np.max(np.abs(D/(1+rho)-truth)))


def proxy_tv(d,st,q,budget,u):
    # Same current q, exact optimal inner flow. The logger cannot affect training.
    z,_,_=route(d,st,q,np.sqrt(budget),1.)
    return np.abs(q*u/(q@u)-z/z.sum()).sum()/2


def main():
    rows={}
    for name in CASES:
        d,st,b=case(name)
        base=d.p_risk*d.costs**2
        p=base/base.sum()
        rho=np.sqrt(b/base.sum())
        current=audit(d,st,p,rho,CAP)
        fixed=audit(d,st,p,rho,1.)
        matched=audit(d,st,p,np.sqrt(current["r2"]),1.)
        rows[name]=dict(fixed=fixed,current=current,matched=matched,
                        scan=[audit(d,st,p,rho,k) for k in (2.,8.,max(CAP,current["required"]*1.0001))])
        print(name,"fixed %.5f matched %.5f new %.5f exact %s"%(
            fixed["margin"],matched["margin"],current["margin"],current["exact"]))
    save(OUT/"oracle.json",rows)
    # Independent sensitivity probe. Keep graph, budget, demand and all costs unchanged.
    d,st,b=case("rare")
    extra=[]
    for mass in (3.e-5,1.e-5,1.e-6,1.e-7):
        p=np.full(len(d.src),(1-mass)/(len(d.src)-1))
        p[2]=mass
        base=p*d.costs**2
        extra.append(dict(p=mass,**audit(d,st,base/base.sum(),np.sqrt(b/base.sum()),CAP)))
    assert extra[0]["margin"]>0>extra[1]["margin"]
    save(OUT/"rare_stress.json",extra)

if __name__=="__main__":
    main()
