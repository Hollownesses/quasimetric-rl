"""Risk and implicit-gradient checks, independent from the simulator."""
from .risk import calibrated, tail_weights, np
from . import OUT
from experiments.ar_qrl.common import save

def test():
    rng=np.random.default_rng(1977)
    max_err = 0.
    for n in [7,257,1024]:
        for cap in [1.,2.,4.,8.]:
            for k in range(10):
                y=rng.lognormal(size=n)
                p=rng.dirichlet(np.ones(n))
                a,u,q,r=calibrated(y,p,cap=cap)
                assert np.all(q>=0) and np.all(q<=cap*p+1.e-11)
                # Threshold test of the dual of the weight LP.
                z=u*u
                t=z[q>1.e-12].min()
                np.testing.assert_allclose(t+cap*p@np.maximum(z-t,0.),.05,atol=1e-10)
                v=rng.normal(size=n)
                fd=(calibrated(y+1e-6*v,p,cap=cap)[0]-calibrated(y-1e-6*v,p,cap=cap)[0])/2.e-6
                dy=-a*(r@v)/(r@y)
                max_err=max(max_err,abs(fd-dy))
                np.testing.assert_allclose(fd,dy,atol=1.e-7,rtol=1.e-5)
                np.testing.assert_allclose(7*calibrated(7*y,p,cap=cap)[0],a)
    np.testing.assert_allclose(tail_weights([3,2,2,0,0,0,0,0]),[.5,.25,.25,0,0,0,0,0])
    np.testing.assert_allclose(tail_weights(np.ones(1024)),np.ones(1024)/1024)
    x=rng.random(1024)
    assert np.count_nonzero(tail_weights(x))==256
    save(OUT/"test.json",dict(n=120,fd_max=max_err,passed=True))
    print("120 numerical cases passed",max_err)

if __name__=='__main__':
    test()
