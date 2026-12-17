"""Numerical and replay invariants, independent of final policy outcomes."""
from .common import OUT, save, profile, reweight, np
from .agent import scale_root, regularize, Replay
from .train import Log, create, identical
import hashlib
import jax
import jax.numpy as jnp


def test():
    y = np.array([.3,2.,1.2,1.78,1.,1.9])
    q = np.full(len(y),1/len(y))
    root,u = profile(y,q,.05)
    a,r,s,valid = scale_root(jnp.array(y),.05)
    assert valid
    np.testing.assert_allclose([a,r],[root,.05],atol=1e-6)
    v = np.array([-.3,.4,.65,-.1,.3,.25])
    fn = lambda z:scale_root(z,.05)[0]
    _,derivative = jax.jvp(fn,(jnp.array(y),),(jnp.array(v),))
    diff = (profile(y+1e-5*v,q,.05)[0]-profile(y-1e-5*v,q,.05)[0])/2e-5
    np.testing.assert_allclose(derivative,diff,atol=1e-6)
    np.testing.assert_allclose(jax.grad(fn)(jnp.array(y))@jnp.array(y),-a,atol=1.e-6)
    assert np.isfinite(jax.grad(fn)(jnp.zeros(3))).all()
    sparse = np.ones(400)/400
    new,_ = reweight(sparse,np.r_[1000.,np.zeros(399)])
    assert np.sum((new-sparse)**2/sparse)<=1+1e-10
    mixed = regularize(np.r_[1.,np.zeros(399)])
    assert abs(mixed.sum()-1)<1e-8 and 1/(mixed@mixed)>=79.999999
    results = {}
    for env in ("pointmaze","powderworld"):
        log = Log(env)
        np.random.seed(0)
        agent = create(log,0,"ar")
        identical(agent.network.params,log.initial("qrl",0).network.params)
        replay = Replay(log,0,True)
        stream = hashlib.sha256()
        for step in range(1,52):
            raw = log.draw(stream)
            batch = log.gather(raw)
            replay.attach(agent,raw,batch,step)
        assert replay.diag["ess"]>=.2-1e-9
        replay.write(OUT/(env+"_test.npz"))
        other = Replay(log,0,True)
        other.load(OUT/(env+"_test.npz"))
        raw = log.draw(stream)
        b1,b2 = log.gather(raw),log.gather(raw)
        replay.attach(agent,raw,b1,52)
        other.attach(agent,raw,b2,52)
        for k in b1:
            np.testing.assert_array_equal(b1[k],b2[k])
        for k in log.gather(raw):
            np.testing.assert_array_equal(log.gather(raw)[k],b1[k])
        new,info = agent.update(b1)
        assert all(np.isfinite(np.asarray(x)).all() for x in info.values())
        np.testing.assert_allclose(float(info["value/d_pos_loss"]),.05,atol=2.e-6)
        identical(new.network.params["modules_lam"],agent.network.params["modules_lam"])
        results[env] = dict(replay=True,init=True,finite_grad=True,risk=float(info["value/d_pos_loss"]))
        print(env,results[env])
    save(OUT/"tests.json",dict(actual=float(derivative),finite_diff=diff,
                               cap=True,zero_safe=True,results=results))


if __name__=="__main__":
    test()
