"""Numerical falsification attempts for the bounds; CPU-only and deterministic."""
import math
import numpy as np
import torch
from .controller import Controller,probe,price_energy,utility
from .train import OUT,save,power
from .sampling import mixture


def test():
    rng=np.random.default_rng(25531)
    worst=0.
    for i in range(500):
        m=float(np.exp(rng.uniform(0,math.log(2900))))
        k=float(2**rng.integers(1,24))
        c=rng.uniform(.3,3.,24)
        z=rng.uniform(0,2.,24)
        z[:4]=[0.,1.,k**(1/m),900.]
        y=np.maximum(0,z+rng.normal(0,.04,len(z)))
        v=rng.uniform(0,1000,48)
        w=np.maximum(0,v+rng.normal(0,.08,len(v)))
        e=torch.tensor(c*z,requires_grad=True)
        u=torch.tensor(v,requires_grad=True)
        loss=power(e,torch.tensor(c),u,p=m+1,limit=k)
        g,h=torch.autograd.grad(loss,(e,u))
        price,terms=price_energy(z,m,k)
        np.testing.assert_allclose(g.numpy()*len(c),price,atol=1.e-8,rtol=1.e-9)
        np.testing.assert_allclose(h.numpy()*len(v),-1/(1+np.exp(v/100-5)),atol=1.e-12)
        x=probe(c*z,c*y,v,w,c,m,k,local=True)
        assert x['cap_residual']<=x['coarse_residual']+1e-8
        assert x['value_b']<=np.mean((w-v)**2)/800+1.e-10
        worst=max(worst,abs(x['linear']-x['realised']-x['edge_b']-x['value_b'])/(1+x['ceiling']))
        prob,corr=mixture(z,m,k)
        np.testing.assert_allclose(prob@corr,1,atol=1e-12)
        np.testing.assert_allclose(prob@(corr*price),price.mean(),rtol=1.e-12,atol=1.e-12)
        assert corr.max()<=2 and (corr*price).max()<=2*price.mean()+1e-7
    # No shortest-path solver: random lines, path sums by construction only.
    for _ in range(500):
        n=15
        mu,nu=[rng.dirichlet(np.ones(n)) for _ in range(2)]
        c=rng.uniform(.1,4,n)
        d=c.cumsum()
        z=rng.uniform(0,3,n)
        v=(z*c).cumsum()
        m=rng.uniform(1,350)
        k=2.**rng.integers(1,18)
        r=k**(1/m)
        s=max(r,z.max())
        penalty=(c*nu)@price_energy(z,m,k)[1]
        regret=mu@(utility(d)-utility(v))+penalty-(nu@c)/(m+1)
        bound=nu@c/(m+1)+2*mu@(utility(v)-utility(v/r))
        residual=max(0.,2*mu@(utility(v/r)-utility(v/s))-k*(nu*c)@np.maximum(z-r,0))
        assert mu@abs(utility(v)-utility(d))<=regret+bound+residual+1.e-8
    # Replay the same measured steps for every candidate in its trust interval.
    ctrl=Controller(local=True,coupled=True)
    records=[]
    for _ in range(100):
        z=rng.uniform(.9,1.1,64)
        y=z+rng.normal(0,.001,64)
        v=np.full(64,10.)
        ctrl.observe(z,y,v,v)
        records.append((z,y))
    t=ctrl.history[-1]
    for m in np.linspace(max(1,t['p']-1,math.log2(t['K'])),(t['p']-1)*np.sqrt(2.),17):
        b=sum(probe(z,y,v,v,1.,m,t['K'])['edge_b'] for z,y in records)
        assert b<=t['B']*m+1e-9
    save(OUT/'checks.json',dict(gradient_and_secant_trials=500,aggregate_bound_trials=500,
         frozen_motion_replays=17,worst_scaled_identity_error=worst))
    print('checks passed, maximum scaled secant error',worst)


if __name__=='__main__':
    test()
