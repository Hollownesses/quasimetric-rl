"""Replay the teacher's query stream to count local coverage at the actual probes."""
from .shared import *
from .decompose import inputs
from experiments.qrl_projected.models import Residual

def check(seed,log):
    params,m=load(base(seed))
    p=params['distance']
    teacher=load(directory(seed)/'residual.npz')[0]
    x,g,ids=inputs(m)
    v=critic(p,x,g)
    sel=(ids//50==3)&(v[:,0]-v[:,1]<-.01)
    pair=(x[sel]*m['sd']+m['mu'])
    goal=g[sel]*m['sd']+m['mu']
    rng=np.random.default_rng(5117+seed)
    sx,gg,sy=[],[],[]
    counts=np.zeros((sel.sum(),2,4),int)
    for k in range(3000):
        s,_,target,_=log.sample(rng)
        in_region=(np.max(np.abs(s[:,0]-[16.,20.]),axis=1)<=2.)&(np.max(np.abs(target-[0.,20.]),axis=1)<=2.)
        sx.extend(s[in_region,0])
        sy.extend(s[in_region,1])
        gg.extend(target[in_region])
        # Loose prefilter for all queried radii up to 1 unit.
        near=(np.max(np.abs(s[:,0]-[16.,20.]),axis=1)<=3.)&(np.max(np.abs(target-[0.,20.]),axis=1)<=3.)
        if near.any():
            ds=np.linalg.norm(s[near,0][None,None]-pair[:,:,None],axis=-1)
            dg=np.linalg.norm(target[near][None,None]-goal[:,:,None],axis=-1)
            counts+=(np.maximum(ds,dg)[...,None]<=np.array([.1,.2,.5,1.])).sum(2)
    def assess(s,y,t):
        z=lambda x:(np.asarray(x,dtype='f')-m['mu'])/m['sd']
        xx,yy,tt=map(z,(s,y,t))
        q=Residual().apply({'params':teacher},xx,tt)[0][:,3]
        target=1.+critic(p,yy,tt)-critic(p,xx,tt)+.96875*correction(teacher,yy,tt)[:,3]
        return np.mean(np.asarray(target<q))
    rng=np.random.default_rng(91203)
    s,_,targets,_=log.sample(rng)
    result=dict(seed=seed,n=int(sel.sum()),box=len(sx),box_freq=assess(sx,sy,gg),global_freq=assess(s[:,0],s[:,1],targets))
    print(result,flush=True)
    return counts,result
def main():
    log=Independent()
    pairs=[check(i,log) for i in range(3)]
    n=np.concatenate([v for v,_ in pairs])
    info=dict(seeds=[a for _,a in pairs],radii=[.1,.2,.5,1.],zeros=(n==0).sum(0),
              median=np.median(n,axis=0),maximum=np.max(n,axis=0),both_empty=(n.sum(1)==0).sum(0))
    write(OUT/'exposure.json',info)
    np.savez_compressed(OUT/'exposure.npz',counts=n)
    print(info['both_empty'],info['median'])
if __name__=='__main__':main()
