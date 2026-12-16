"""Post-hoc stress test. Replay the very same logged control lists on both actual successors."""
import numpy as np
from scipy.spatial import cKDTree
from .shared import *
from .decompose import inputs
from .teacher import diff,lower
from experiments.qrl_projected.models import Residual,LAM
from experiments.path_regret.train import Logs,VAL

def common_actions():
    from experiments.tail_diagnosis.roll import env_create
    from experiments.tail_diagnosis.common import BANK
    env,_=env_create()
    from experiments.ogbench_diagnostics import core
    a=np.load(DIAG/'separate.npz')
    log=Independent()
    tree=cKDTree(log.obs[log.ids])
    cases=read(BANK)['cases']
    output=[]
    ranges=[]
    try:
        for row,i in enumerate(a['ids']):
            if i//50!=3:continue
            core.load_case(env,cases[i])
            state=core.capture(env)
            z=a['y'][row,[a['b'][row],a['good'][row]]]
            r,j=tree.query(z,k=128)
            acts=log.action[log.ids[j]].reshape(-1,2)
            ys=[]
            for k in ('b','good'):
                core.restore(env,state)
                obs=env.step(core.ACTIONS[a[k][row]])[0]
                np.testing.assert_array_equal(obs,a['y'][row,a[k][row]])
                ys.append(core.candidates(env,acts)[0])
            ys=np.stack(ys).reshape(2,2,128,2)
            np.testing.assert_allclose(ys[[0,1],[0,1]],a['all_y'][row,1:,121:],atol=1.e-9,rtol=0.)
            ranges.append(r)
            output.append(ys)
    finally:env.close()
    np.savez_compressed(OUT/'shared_actions.npz',ys=output,radii=ranges)
def analyze(seed):
    a=np.load(OUT/'shared_actions.npz')
    par,m=load(base(seed))
    p=par['distance']
    student=load(directory(seed)/'wide3_checked/critic.npz')[0]['distance']
    h=load(directory(seed)/'residual.npz')[0]
    x,g,ids=inputs(m)
    x,g=x[ids//50==3],g[ids//50==3]
    y=(a['ys'].astype('f')-m['mu'])/m['sd']
    d=critic(p,x,g)
    yy_g=np.broadcast_to(g[:,:,None,None],y.shape)
    yval=critic(p,y,yy_g)
    r=correction(h,y,yy_g)[...,3]
    q,v=Residual().apply({'params':h},x,g)
    z=np.asarray(1.+yval-d[:,:,None,None]+LAM[3]*r,dtype=float)
    b=np.asarray(1.+yval-d[:,:,None,None],dtype=float)
    result=dict(origin=diff(d),radius_b=a['radii'][:,0,-1],radius_good=a['radii'][:,1,-1],
                nearest_b=a['radii'][:,0,0],nearest_good=a['radii'][:,1,0])
    for n in [8,16,32,64,128]:
        for suffix,u in [('boot',z),('simple',b)]:
            t=u[...,:n]
            local=t[:,[0,1],[0,1]]
            pooled=t.reshape(len(x),2,-1)
            result[f'{suffix}_own{n}']=diff(lower(local)[0])
            result[f'{suffix}_pooled{n}']=diff(lower(pooled)[0])
    u=z[:,[0,1],[0,1]]
    qv=np.asarray(q[...,3])
    result['cdf_b']=(u[:,0]<qv[:,0,None]).mean(1)
    result['cdf_good']=(u[:,1]<qv[:,1,None]).mean(1)
    penalty=lower(u)[0]-(qv-10*np.maximum(qv[...,None]-u,0.).mean(2))
    result['regret_b']=penalty[:,0]
    result['regret_good']=penalty[:,1]
    dx=(x[:,0,0]-x[:,1,0])*m['sd'][0]
    for key,variable in [('d0',d),('residual',v[...,3]),('q',q[...,3]),('student',critic(student,x,g))]:
        result[key+'_slope']=diff(variable)/dx
    # Global scale-only counterfactual from an independent held-out log.
    data=Logs(VAL)
    rng=np.random.default_rng(7187)
    normalize=lambda x:(x-m['mu'])/m['sd']
    src,goal=[normalize(data.obs[rng.choice(data.ids,16384)]) for _ in range(2)]
    d0=np.asarray(critic(p,src,goal))
    d1=np.asarray(critic(student,src,goal))
    scale=(d0@d1)/(d0@d0)
    result['scale']=np.full(len(x),scale)
    result['rescale_only']=(scale-1)*diff(d)
    result['after_rescale']=diff(critic(student,x,g))/scale-diff(d)
    return result
def main():
    if not (OUT/'shared_actions.npz').exists():common_actions()
    a=[analyze(i) for i in range(3)]
    v={k:np.concatenate([s[k] for s in a]) for k in a[0]}
    sel=v['origin']<-.01
    assert sel.sum()==51
    np.savez_compressed(OUT/'support.npz',**v)
    z={k:dict(mean=w[sel].mean(),median=np.median(w[sel]),lo=w[sel].min(),hi=w[sel].max(),
              positive=(w[sel]>.01).sum(),negative=(w[sel]<-.01).sum()) for k,w in v.items()}
    write(OUT/'support.json',z)
    for k,q in z.items():print(k,round(q['mean'],4),round(q['median'],4),q['positive'],q['negative'])
if __name__=='__main__':main()
