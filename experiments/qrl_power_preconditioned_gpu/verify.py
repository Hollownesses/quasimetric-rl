"""Deterministic dense oracle for the matrix-free preconditioner, and a real batch parity check."""
from pathlib import Path
from hashlib import sha256
import sys, json
import numpy as np
from preconditioner import direction, price_shape, FLOOR, DIAGS, VALUE
import jax
import jax.numpy as jnp

def check_direction():
    rng = np.random.default_rng(20261216)
    worst = 0.
    active = 0
    for i in range(80):
        g,h,m = rng.normal(size=(3,8))
        if i==0: g *= 0
        if i==1: h *= 0
        if i==2: m = -g
        if i==3: m = g
        v = np.exp(rng.uniform(-4.,4.,len(g)))
        r = 1. if i==4 else rng.uniform(1/16,1)
        d = np.diag(v)
        if h@d@h > 0:
            d -= (1-r)*np.outer(v*h,v*h)/(h@(v*h))
        assert np.linalg.eigvalsh(d).min()>0
        pred = d@m
        if np.linalg.norm(g)==0:
            pred=np.zeros_like(g)
        else:
            shift=max(0., FLOOR-g@pred/(g@d@g))
            active += shift>0
            pred += shift*(d@g)
        cv=lambda x: dict(a=jnp.asarray(x[:3],dtype='f'),b=(jnp.asarray(x[3:],dtype='f'),))
        out,info=direction(cv(g),cv(h),cv(v),cv(v*m),jnp.float32(r))
        vec=np.r_[np.array(out['a']),np.array(out['b'][0])]
        worst=max(worst,np.linalg.norm(vec-pred)/max(1.,np.linalg.norm(pred)))
        assert g@vec+1.e-5*max(1.,g@d@g)>=FLOOR*g@d@g
        assert np.isfinite(np.asarray(info)).all()
    assert worst < 1.e-5 and 0<active<79
    for arr in ([0.]*256,[1.]*256,[0.]*255+[10.],[.4,.8,1.4,3.]):
        x=jnp.asarray(arr,dtype='f')
        w,r=price_shape(x,jnp.float32(16),jnp.float32(16384))
        def penalty(z):
            radius=jnp.exp(jnp.log(16384.)/16)
            return jnp.sum(jnp.where(z>radius,radius,z)**17/17+16384*jax.nn.relu(z-radius))
        weights=np.asarray(jax.grad(penalty)(x))
        q=weights/weights.max() if weights.max()>0 else weights
        np.testing.assert_allclose(w,q-q.mean(),atol=1.e-6)
        np.testing.assert_allclose(r,q.mean()/np.sqrt(np.mean(q*q)) if q.any() else 1.,atol=1.e-6)
    return dict(dense_cases=80,guard_active=int(active),worst_relative_error=float(worst))

def parity():
    import train as t
    import kernel as k
    from flax import serialization as fs
    log=t.Log('pointmaze')
    template,c,scale,shift=t.initialize(log,13)
    base=t.BASELINE/'damped'/'seed13'/'checkpoints'/'step_0010000'
    a=jax.device_put(fs.from_bytes(template,(base/'raw.msgpack').read_bytes()))
    ctl=k.Damped(**t.read(base/'controller.json'))
    t.restore(t.read(base/'numpy.json'))
    b=log.gather(log.draw(sha256()))
    b['controller']=np.array([ctl.p-1,ctl.k],np.float32)
    import preconditioner as pc
    _,new=pc.functions(c,scale,shift)
    _,old=k.functions(c,scale,shift)
    original,pair0,_=old(a,b)
    updated,pair1,metrics=new(a,b)
    stats=dict(zip(DIAGS,map(float,metrics)))
    assert np.isfinite(list(stats.values())).all()
    def compare(x,y):
        assert jax.tree_util.tree_structure(x)==jax.tree_util.tree_structure(y)
        worst=0.
        for i,j in zip(jax.tree_util.tree_leaves(x),jax.tree_util.tree_leaves(y)):
            i,j=np.asarray(i),np.asarray(j)
            np.testing.assert_allclose(i,j,rtol=1e-4,atol=1.e-6)
            worst=max(worst,float(np.max(np.abs(i.astype(float)-j))))
        return worst
    parity_err=compare(original.network.opt_state,updated.network.opt_state)
    other_err=max(compare(original.network.params[key],updated.network.params[key])
                  for key in original.network.params if key!=VALUE)
    compare(original.rng,updated.rng)
    compare(pair0[::2],pair1[::2])
    assert k.tree_hash(original.network.params[VALUE])!=k.tree_hash(updated.network.params[VALUE])
    assert stats['actual_slope']>0 and stats['slope_final']>=.0999*stats['quadratic']>0
    return dict(optimizer_max_abs=parity_err,noncritic_max_abs=other_err,stats=stats)

if __name__=='__main__':
    print(json.dumps(check_direction()),flush=True)
    if '--dense-only' not in sys.argv:
        print(json.dumps(parity()),flush=True)
