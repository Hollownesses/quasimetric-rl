"""Finite-model sanity checks, completely separate from optimization on logged data."""
import numpy as np
from scipy.optimize import brentq, minimize
from .shared import OUT,write

def cases():
    # Two disjoint forced suffixes. 5 unit edges. Same unit entry costs cancel.
    mu=np.array([.9999,.0001])
    lengths=np.array([2.,3.])
    out={}
    for p in (4,8,16,32,64,128):
        edge=np.array([brentq(lambda r:r**(p-1)*(1+n*r)-m*5,0,2) for n,m in zip(lengths,mu)])
        d=lengths*edge
        assert np.all(d>=lengths*(lengths*mu/(1+lengths))**(1/(p-1))-1.e-8)
        assert np.all(d<=lengths*5**(1/(p-1))+1.e-8)
        np.testing.assert_allclose(np.sum(mu*d/(1+d)),np.sum(lengths*.2*edge**p),rtol=1.e-8)
        out[str(p)]=dict(cost=d,gap=d[1]-d[0])
    assert out['8']['gap']<0 and out['128']['gap']>0
    return out

def solve(rng,p,kind):
    # Directed cycle with shortcuts, all 20 ordered nonterminal queries.
    edges=[(i,(i+1)%5) for i in range(5)]+[(0,2),(1,3),(3,0),(4,2)]
    queries=[(i,j) for i in range(5) for j in range(5) if i!=j]
    ne,nq=len(edges),len(queries)
    prob=rng.dirichlet(np.ones(ne)*2)
    mu=rng.dirichlet(np.ones(nq)*2)
    def paths(s,g,seen=()):
        if s==g:
            yield []
        else:
            for k,(a,b) in enumerate(edges):
                if s!=a or b in seen:continue
                for rest in paths(b,g,seen+(a,)):yield [k]+rest
    A=[]
    D=[]
    for k,(s,g) in enumerate(queries):
        local=list(paths(s,g))
        D.append(min(map(len,local)))
        for path in local:
            row=np.zeros(ne+nq)
            row[path]=1.
            row[ne+k]=-1.
            A.append(row)
    D=np.asarray(D,dtype=float)
    A=np.array(A)
    def f(z):
        e,d=z[:ne],z[ne:]
        util=np.log1p(d) if kind=='log' else .01*d
        grad=1/(1+d) if kind=='log' else np.ones_like(d)*.01
        return prob@(e**p)/p-mu@util,np.r_[prob*e**(p-1),-mu*grad]
    start=np.r_[np.ones(ne),D]
    opt=minimize(f,start,jac=True,method='SLSQP',bounds=[(0.,None)]*len(start),
       constraints=[dict(type='ineq',fun=lambda z:A@z,jac=lambda z:A)],
       options=dict(maxiter=600,ftol=1.e-13))
    assert opt.success and np.min(A@opt.x)>-2.e-7
    e,d=opt.x[:ne],opt.x[ne:]
    grad=1/(1+d) if kind=='log' else np.full(nq,.01)
    cap=1. if kind=='log' else .01
    lo=D*(D*mu*grad)**(1/(p-1))
    hi=D*(cap/prob.min())**(1/(p-1))
    margin=min((d-lo).min(),(hi-d).min())
    assert margin>=-2.e-4
    diff=abs(prob@(e**p)-mu@(grad*d))
    assert diff<1.e-4
    if kind=='log':
        for k in [.1,.7,1.,1.7]:
            v=start*k
            z=(1+v[ne:])/(1+d)
            assert f(v)[0]-opt.fun>=np.sum(mu*(z-1-np.log(z)))-1.e-6
    return diff,margin

def main():
    rng=np.random.default_rng(229)
    checks=[solve(rng,p,kind) for _ in range(8) for p in (2,4,8,16) for kind in ('log','linear')]
    r=dict(n=len(checks),largest_radial_error=max(x[0] for x in checks),smallest_bound_margin=min(x[1] for x in checks),counterexample=cases())
    print(r)
    write(OUT/'theory_tests.json',r)
if __name__=='__main__':main()
