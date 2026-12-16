"""Mathematical and numerical checks for a stopped Adam update and bounded prices."""
import argparse

from .assess import OUT, read, save, np, jax, jnp, restore
from .probe import matrix
from .repair import energy, P, MAX_PRICE


def frozen(name, first, last):
    a=restore(name,first)[0]
    b=restore(name,last)[0]
    nu=matrix(a.network.opt_state[0].nu['modules_value'])
    end_nu=matrix(b.network.opt_state[0].nu['modules_value'])
    delta=np.abs(matrix(a.network.params['modules_value'])-matrix(b.network.params['modules_value']))
    inf=np.isinf(nu)
    rec=dict(total=len(nu),first=first,last=last,inf=int(inf.sum()),inf_end=int(np.isinf(end_nu).sum()),
             bitwise_static=int((delta==0).sum()),frozen_inf=int(((delta==0)&inf).sum()),
             below_1e6=int((delta<1.e-6).sum()),percentiles=np.percentile(delta,[0,50,95,100]))
    assert rec['inf']==rec['frozen_inf'] and np.isfinite(delta).all()
    return rec


def price():
    radius=MAX_PRICE**(1/(P-1))
    x=jnp.array([0.,.7,1.,1.1,radius-1e-4,radius+1e-4,2.,4.,7.,50.],dtype='f')
    grad=jax.grad(lambda z: energy(z).sum())(x)
    x64=np.array(x,dtype=float)
    w=np.minimum(MAX_PRICE,x64**(P-1))
    q=P/(P-1)
    np.testing.assert_allclose(grad,w,atol=1.e-6,rtol=3.e-5)
    np.testing.assert_allclose(energy(x),w*x64-w**q/q,atol=1.e-6,rtol=3.e-5)
    from experiments.qrl_power_paths.optimum import case,CASES,certificate
    stats={}
    for name in CASES:
        d,st,_=case(name)
        r=certificate(d,st,'log8',32)
        max_flow_ratio=float((r['flow']/d.p_risk).max())
        stats[name]=dict(required=max_flow_ratio,cap_sufficient=max_flow_ratio<=MAX_PRICE,
            sufficient_upper=1/d.p_risk.min(),unmodified_gap=r['margin'])
        if name=='rare':
            j=2
            nu=d.p_risk[j]
            mu=d.mu[0,d.src[j]]
            assert d.dst[j]==d.goals[0] and d.costs[j]==1
            stats[name]['lower_bound_logcap']=mu/(nu*MAX_PRICE)-1
            stats[name]['lower_bound_cap']=100*(5-np.log(nu*MAX_PRICE/(mu-nu*MAX_PRICE)))
    rec=dict(tangent=radius,samples=x64,prices=w,derivatives=np.asarray(grad),theory=stats)
    save(OUT/'price.json',rec)
    print('price tests OK',stats,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--last',type=int,default=3000)
    p.add_argument('--names',nargs='+',default=['log32','qrl','logcap32','cap32'])
    a=p.parse_args()
    price()
    rec={}
    for name in a.names:
        rec[name]=frozen(name,1000,a.last)
        print(name,rec[name],flush=True)
    save(OUT/f'frozen_1000_{a.last}.json',rec)


if __name__=='__main__':
    main()
