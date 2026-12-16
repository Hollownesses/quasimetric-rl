"""Evaluation only. Concave utility and a finite price ceiling on two disjoint routes."""
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq

from experiments.qrl_budget_transfer.theory import case, CASES
from experiments.qrl_budget_transfer.common import ROOT, save
from mechanism_suite.references import shortest_to_goal

OUT = ROOT/'results/lift32_graph_audit_20261214'


def utility(v):
    return 100*(np.logaddexp(0.,5.)-np.logaddexp(0.,5.-v/100))


def slope(v):
    return expit(5.-v/100)


def ceiling(d, guarded):
    return np.maximum(256.,2/d.p_risk) if guarded else np.full(d.e,256.)


def objective(d,v,e,p,guarded=False):
    x=e/d.costs
    k=ceiling(d,guarded)
    r=k**(1/(p-1))
    penalty=np.minimum(x,r)**p/p+k*np.maximum(x-r,0.)
    return d.mu[0]@utility(v)-(d.p_risk*d.costs)@penalty


def certificate(name,p=32,guarded=False):
    d,st,_=case(name)
    mu,c,nu,g=d.mu[0],d.costs,d.p_risk,d.goals[0]
    routes=[np.asarray(r) for r in st['branch_edges']]
    k=ceiling(d,guarded)
    assert not st['trunk_edges'] and len(routes)==2 and len(d.goals)==1
    assert all(d.src[r[0]]==st['source'] and d.dst[r[-1]]==g and
               np.array_equal(d.dst[r[:-1]],d.src[r[1:]]) for r in routes)

    def branch(r,logit):
        mass=mu[d.src[r]].copy()
        mass[0]*=expit(logit)
        length=c[r].copy()
        for _ in range(150):
            derivative=slope(length[::-1].cumsum()[::-1])
            flow=(mass*derivative).cumsum()
            updated=c[r]*(flow/nu[r])**(1/(p-1))
            # Recover tiny first-edge allocations without exponentiating logit.
            h=r[0]
            a=np.log(mu[d.src[h]]*derivative[0]/nu[h])-np.logaddexp(0.,-logit)
            updated[0]=c[h]*np.exp(a/(p-1))
            if max(abs(updated-length))<5e-14:
                return updated,flow
            length=updated
        raise ArithmeticError('branch residual')

    def both(z):
        (a,fa),(b,fb)=branch(routes[0],z),branch(routes[1],-z)
        return a.sum()-b.sum(), ((a,fa),(b,fb))

    if name=='rare' and not guarded:
        # Only edge u->g is saturated. Route A gets no source mass. Verify below.
        a,b=routes
        _,i,j=a
        def interior(y):
            tail=brentq(lambda t: mu[d.src[i]]*slope(t+y)+mu[d.src[j]]*slope(t)-k[j]*nu[j],0.,2000.)
            f=mu[d.src[i]]*slope(y+tail)
            return y-c[i]*(f/nu[i])**(1/(p-1)),tail,f
        mid=brentq(lambda y:interior(y)[0],0.,2.,xtol=1.e-14)
        _,tail,f=interior(mid)
        assert tail/c[j]>k[j]**(1/(p-1))
        z=-np.inf
        arms=(([0.,mid,tail],[0.,f,k[j]*nu[j]]),branch(b,np.inf))
    else:
        if both(np.inf)[0]<=0:
            z=np.inf
        elif both(-np.inf)[0]>=0:
            z=-np.inf
        else:
            z=brentq(lambda t:both(t)[0],-40.*p,40.*p,xtol=1.e-13)
        _,arms=both(z)
    e,flow=np.zeros_like(c),np.zeros_like(c)
    for r,(length,f) in zip(routes,arms):
        e[r]=length
        flow[r]=f
    # The path quasimetric realizes the candidate. The dual bounds all quasimetrics.
    v=shortest_to_goal(d,int(g),e)
    assert np.min(e)>=0 and np.min(flow)>=0 and np.all(flow<=nu*k+1e-13)
    demand=mu*slope(v)
    div=np.bincount(d.src,flow,minlength=d.n)-np.bincount(d.dst,flow,minlength=d.n)
    div[g]+=demand.sum()
    np.testing.assert_allclose(div,demand,atol=1e-11,rtol=1e-11)
    q=p/(p-1.)
    upper=mu@utility(v)-demand@v+(nu*c)@((flow/nu)**q)/q
    primal=objective(d,v,e,p,guarded)
    assert abs(primal-upper)<2e-10, (name,p,upper-primal)
    a,b=st['probe_edges']
    return dict(p=p,guarded=guarded,margin=c[b]+v[d.dst[b]]-c[a]-v[d.dst[a]],
                values=v,edges=e,flow=flow,source_share_A=expit(z),max_price=max(flow/nu),
                learned_route_sums=[e[r].sum() for r in routes],
                primal=primal,upper=upper,duality_gap=upper-primal)


def square_reference(name,budget):
    """Same softplus push under an explicit one-sided R2 budget. Evaluation only."""
    d,st,_=case(name)
    a,b=st['probe_edges']
    g=d.goals[0]
    mu,c,nu=d.mu[0],d.costs,d.p_risk
    routes=[np.asarray(r) for r in st['branch_edges']]

    def split(share):
        edge=c.copy()
        for _ in range(200):
            flow=np.zeros_like(c)
            for r,w in zip(routes,(share,1.-share)):
                m=mu[d.src[r]].copy()
                m[0]*=w
                v=edge[r][::-1].cumsum()[::-1]
                flow[r]=(m*slope(v)).cumsum()
            norm=np.sqrt((flow*flow/nu).sum())
            nxt=c+np.sqrt(budget)*flow/(nu*norm)
            if max(abs(nxt-edge))<1.e-13:
                return nxt[routes[0]].sum()-nxt[routes[1]].sum(),nxt,flow,norm
            edge=nxt
        raise ArithmeticError('square residual')

    share=(1. if split(1.)[0]<=0 else 0. if split(0.)[0]>=0 else
           brentq(lambda x: split(x)[0],0.,1.,xtol=2e-14))
    _,e,f,norm=split(share)
    v=shortest_to_goal(d,int(g),e)
    pressure=mu*slope(v)
    div=np.bincount(d.src,f,minlength=d.n)-np.bincount(d.dst,f,minlength=d.n)
    div[g]+=pressure.sum()
    np.testing.assert_allclose(div,pressure,atol=1e-11,rtol=1e-11)
    primal=mu@utility(v)
    upper=primal-pressure@v+f@c+np.sqrt(budget)*norm
    assert abs(primal-upper)<2e-10
    return dict(margin=c[b]+v[d.dst[b]]-c[a]-v[d.dst[a]],budget=budget,
                duality_gap=upper-primal,share=share)


def main():
    data={}
    for name in CASES:
        row=dict(lift32=certificate(name))
        if name=='rare':
            row['guard32']=certificate(name,guarded=True)
        if name=='long':
            row['lift192']=certificate(name,192)
            row['lift256']=certificate(name,256)
            grid=(8,16,32,48,64,96,128,144,160,176,192,208,224,240,256)
            row['sweep']={str(p):certificate(name,p)['margin'] for p in grid}
            row['root_between_64_and_128']=brentq(lambda p:certificate(name,p)['margin'],64.,128.)
            row['matched']={}
            d,_,_=case(name)
            for p in grid:
                b=d.p_risk@np.maximum(certificate(name,p)['edges']-d.costs,0.)**2
                row['matched'][str(p)]=square_reference(name,b)
            row['controls']={m:square_reference(name,b) for m,b in
                             [('lift_sq32',.015),('lift_sq256',.00018),('lift_sq192',.000318146)]}
            print(row['root_between_64_and_128'],row['controls'])
        data[name]=row
        r=row['lift32']
        print(name,r['margin'],r['source_share_A'],r['max_price'],r['duality_gap'])
    save(OUT/'theory.json',data)


if __name__=='__main__':
    main()
