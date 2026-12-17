"""Exact two-route reference, for evaluation only. No fitted parameters."""
from .common import OUT, save, gap, reweight, np
from experiments.qrl_budget_transfer.theory import case,CASES,shortest_to_goal,_route_flows,brentq


def inner(data, st, q, rho):
    costs = data.costs
    f0,f1 = _route_flows(data,st,data.mu[0])
    h = f1-f0
    def candidate(t):
        f = f0+t*h
        w = f*costs/q
        return f,rho*w/np.sqrt(q@(w*w))
    def deriv(t):
        return h@(costs*(1+candidate(t)[1]))
    t = 0 if deriv(0)>=0 else 1 if deriv(1)<=0 else brentq(deriv,0,1,xtol=1e-14)
    f,u = candidate(t)
    D = shortest_to_goal(data,data.goals[0],costs*(1+u))
    assert abs(data.mu[0]@D - f@(costs*(1+u))) < 1.e-8
    assert abs(q@(u*u)-rho*rho) < 1.e-10
    np.testing.assert_allclose(q*u/(q@u),f*costs/(f@costs),atol=1e-9)
    return u,D


def run(name):
    d,st,b = case(name)
    base = d.p_risk*d.costs**2
    q0 = base/base.sum()
    rho = np.sqrt(b/base.sum())
    q = q0.copy()
    last = np.inf
    true = shortest_to_goal(d,d.goals[0])
    trace = []
    for k in range(61):
        u,v = inner(d,st,q,rho)
        r2 = float(base@(u*u))
        _,match = inner(d,st,q0,np.sqrt(r2/base.sum()))
        score = d.mu[0]@v
        assert score <= last+1.e-8
        last = score
        trace.append(dict(k=k,margin=gap(d,st,v),scaled=gap(d,st,v/(1+rho)),obj=score,
                          r2=r2,matched=gap(d,st,match),mae=d.mu[0]@abs(v/(1+rho)-true)))
        q,_ = reweight(q,u)
    assert trace[-1]["mae"]<.001 and trace[-1]["scaled"]>0
    print(name,trace[0]["margin"],trace[-1])
    return dict(rho=rho,b=b,truth=gap(d,st,true),trace=trace)


if __name__=="__main__":
    save(OUT/"graphs/reference.json",{name:run(name) for name in CASES})

