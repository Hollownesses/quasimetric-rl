"""A one-dimensional, fixed-sample test for stationarity, no parameter updates."""
from hashlib import sha256
import sys
from trajectory import (base,ref,jax,np,fetch,SOURCE,HERE,T3,distances,calibrated,put)
from scipy.special import expit


def test(independent=False):
    assert jax.default_backend()=='cpu'
    log=base.Log('pointmaze')
    log.h['batch_size']=1024
    template=ref.initial(log,'cvar1024',1)
    before,b=fetch(template,SOURCE,100000)
    after,e=fetch(template,SOURCE,200000)
    keep=('modules_value','modules_dynamics')
    x={k:after.network.params[k] for k in keep}
    z={k:before.network.params[k] for k in keep}
    direction=jax.tree_util.tree_map(lambda a,c:c-a,x,z)
    def norm(p):
        return float(np.sqrt(sum(float((np.asarray(v,dtype=float)**2).sum()) for v in jax.tree_util.tree_leaves(p))))
    rel=norm(direction)/norm(x)
    def terms(params,query,src,dst):
        value=after.network.select('value')
        y=value(src,dst,params=params)
        f=value(query['observations'],query['value_goals'],params=params)
        d=after.dynamics_loss(query,params)[0]
        return y,f,d
    primal=jax.jit(terms)
    @jax.jit
    def tangent(p,dp,query,src,dst):
        return jax.jvp(lambda w:terms(w,query,src,dst),(p,),(dp,))
    # Reproduce actual samplers, including the 50-step refresh and panel/negative overlap.
    # Use separate fresh sampling streams, independent of the fitting streams.
    np.random.seed(20261216)
    panel=ref.panel_for(log,dict(seed=20261216,algorithm='cvar1024'))
    stream=sha256()
    sets=[]
    for i in range(1, 51*32+1 if independent else 50*32+2):
        step=(i-1)%51+1 if independent else i
        if independent and step==1:
            seed=20261217+(i-1)//51
            np.random.seed(seed)
            panel=ref.panel_for(log,dict(seed=seed,algorithm='cvar1024'))
        raw=log.draw(stream)
        panel.insert(None,raw,step)
        if step>50 and step%50==1:
            ids,_=panel.contents(step)
            sets.append((log.gather(raw),log.obs[ids],log.obs[ids+1]))
    assert len(sets)==32
    s=np.asarray([r['observation'] for r in T3],'f')
    g=np.asarray([r['goal'] for r in T3],'f')
    dx=np.array([.2,0],dtype='f')
    rows=[]
    for t in [0.,-.001,.001,-.01,.01,.05,.25,.5,.75,1.]:
        p=x if t==0 else z if t==1 else jax.tree_util.tree_map(lambda w,d:w+t*d,x,direction)
        vals=[];slopes=[]
        for query,src,dst in sets:
            if t==0.:
                outputs,deriv=tangent(p,direction,query,src,dst)
            else:
                outputs=primal(p,query,src,dst)
            y,f,d=[np.asarray(v,dtype=float) for v in outputs]
            a,u,q,r=calibrated(y)
            vals.append(float(100*np.logaddexp(0.,5.-a*f/100).mean()+a*d))
            if t==0.:
                dy,df,dd=[np.asarray(v,dtype=float) for v in deriv]
                da=-a*(r@dy)/(r@y)
                slopes.append(float(-(expit(5.-a*f/100)*(da*f+a*df)).mean()+da*d+a*dd))
        all_params=dict(after.network.params,**p)
        model=after.replace(network=after.network.replace(params=all_params))
        m=np.asarray(distances(model,s-dx,g))-np.asarray(distances(model,s+dx,g))
        diff=np.array(vals)-np.array(rows[0]['losses'] if rows else vals)
        stats=dict(t=t,rel_l2=abs(t)*rel,loss=float(np.mean(vals)),delta=float(diff.mean()),
                   better=int((diff<0).sum()),pref_right=int((m>0).sum()))
        if slopes:
            stats.update(slope=float(np.mean(slopes)),negative=int((np.array(slopes)<0).sum()))
        print(stats,flush=True)
        rows.append(dict(stats,losses=vals,slopes=slopes))
    name='independent.json' if independent else 'landscape.json'
    put(HERE/name,dict(start=e['tree'],towards=b['tree'],data=stream.hexdigest(),
                       panels=32,seed=20261217 if independent else 20261216,
                       independent=independent,rows=rows))


if __name__=='__main__':
    test('--independent' in sys.argv)
