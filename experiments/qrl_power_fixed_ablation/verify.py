"""Deterministic dense oracle for the matrix-free preconditioner, and a real batch parity check."""
from pathlib import Path
from hashlib import sha256
import sys, json
import numpy as np
from variants import direction, price_shape, FLOOR, DIAGS, VALUE
import jax
import jax.numpy as jnp

def check_direction(use_pc, protect):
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
        r = 1. if i==4 or not use_pc else rng.uniform(1/16,1)
        d = np.diag(v)
        if h@d@h > 0:
            d -= (1-r)*np.outer(v*h,v*h)/(h@(v*h))
        assert np.linalg.eigvalsh(d).min()>0
        pred = d@m
        if not protect:
            pass
        elif np.linalg.norm(g)==0:
            pred=np.zeros_like(g)
        else:
            shift=max(0., FLOOR-g@pred/(g@d@g))
            active += shift>0
            pred += shift*(d@g)
        cv=lambda x: dict(a=jnp.asarray(x[:3],dtype='f'),b=(jnp.asarray(x[3:],dtype='f'),))
        out,info=direction(cv(g),cv(h),cv(v),cv(v*m),jnp.float32(r),protect)
        vec=np.r_[np.array(out['a']),np.array(out['b'][0])]
        worst=max(worst,np.linalg.norm(vec-pred)/max(1.,np.linalg.norm(pred)))
        if protect: assert g@vec+1.e-5*max(1.,g@d@g)>=FLOOR*g@d@g
        assert np.isfinite(np.asarray(info)).all()
    assert worst < 1.e-5 and ((0<active<79) if protect else active==0)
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
    import freeze as f, kernel as k
    import variants as pc
    from state import restore
    log,proto,params=f.start(cpu=True)
    root=f.model(10000).parent
    a=jax.device_put(k.fs.from_bytes(proto,(root/'raw.msgpack').read_bytes()))
    ctl=k.Damped(**k.read(root/'controller.json'))
    restore(k.read(root/'numpy.json'))
    b=log.gather(log.draw(sha256()))
    b['controller']=np.array([ctl.p-1,ctl.k],np.float32)
    _,new=pc.functions(*params)
    _,old=k.functions(*params)
    original,_,_=old(a,b)
    def compare(x,y):
        assert jax.tree_util.tree_structure(x)==jax.tree_util.tree_structure(y)
        worst=0.
        for i,j in zip(jax.tree_util.tree_leaves(x),jax.tree_util.tree_leaves(y)):
            i,j=np.asarray(i),np.asarray(j)
            np.testing.assert_allclose(i,j,rtol=1e-4,atol=1.e-6)
            worst=max(worst,float(np.max(np.abs(i.astype(float)-j))))
        return worst
    x={}
    for name,pair in pc.ARMS.items():
        updated,z=new(a,b,jnp.asarray(pair))
        stats=dict(zip(pc.METRICS,map(float,z)))
        assert np.isfinite(list(stats.values())).all()
        assert pair[1] or stats['guard']==0.
        assert pair[0] or stats['attenuation']==1.
        assert not pair[1] or stats['slope_final']>=.0999*stats['quadratic']>0
        parity_err=compare(original.network.opt_state,updated.network.opt_state)
        other_err=max(compare(original.network.params[key],updated.network.params[key])
                      for key in original.network.params if key!=VALUE)
        compare(original.rng,updated.rng)
        x[name]=dict(moment_error=parity_err,other_error=other_err,
                     delta=stats['step_change_ratio'])
        if name=='adam':
            x[name]['critic_error']=compare(original.network.params[VALUE],updated.network.params[VALUE])
            # The diagnostic re-expresses the candidate in direction units.
            # Compare the actual updated parameters with the native step above.
            assert stats['step_change_ratio']<1.e-6,stats
        if name=='both':
            assert stats['step_change_ratio']>0
    return x


if __name__=='__main__':
    from variants import ARMS
    print(json.dumps({m:check_direction(*flags) for m,flags in ARMS.items()}),flush=True)
    print(json.dumps(parity()),flush=True)
