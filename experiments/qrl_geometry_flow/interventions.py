"""Diagnostic treatments only. No intervention checkpoints enter the algorithm comparison."""
import sys,time
from .shared import *
from .decompose import inputs
from experiments.qrl_projected.optimizer import targets,raw_losses
from experiments.qrl_projected.commit import Commit
from experiments.qrl_projected.optimizer import make_optimizer

def in_box(x,g,m):
    # Fixed after inspecting the Task 4 region, used only for a causal diagnostic.
    x=x*m['sd']+m['mu']
    g=g*m['sd']+m['mu']
    return (jnp.max(abs(x-jnp.array([16.,20.])),axis=-1)<=2.)&(
            jnp.max(abs(g-jnp.array([0.,20.])),axis=-1)<=2.)

def run(seed,wide=False):
    data=Independent()
    par,m=load(base(seed))
    h,_=load(directory(seed)/'residual.npz')
    d0=par['distance']
    opt=optax.adam(.0002)
    rng=np.random.default_rng(9400+seed)
    px,pg,ids=inputs(m)
    @jax.jit
    def construct(x,y,g):
        t,pairs=targets(d0,h,3,x,y,g,jnp.asarray(m['sd']))
        b,c,goal,valid,radius,tar=pairs
        local=in_box(x,g,m)
        pair_local=in_box(b,goal,m)|in_box(c,goal,m)
        control=(b,c,goal,valid&~pair_local,radius,tar)
        return t,pairs,local,control
    @jax.jit
    def score(p):
        s=critic(p,px,pg)
        return s[:,0]-s[:,1]
    @jax.jit
    def step(p,st,x,y,g,t,pairs,local,control,weights):
        def loss(q):
            _,(a,e,f,_)=raw_losses(q,x,y,g,t,pairs)
            cur=critic(q,x,g)
            old=critic(d0,x,g)
            dr=t-old
            w=weights
            # Separate interventions with a common learning rate and batch stream.
            mask=jnp.where(w[4]>0,~local,jnp.ones_like(local))
            absolute=.5*jnp.mean(mask*(cur-(old+w[3]*dr))**2)
            return w[0]*e+w[1]*absolute/256.+w[2]*f
        grad=jax.grad(loss)(p)
        up,st=opt.update(grad,st,p)
        return optax.apply_updates(p,up),st
    # The last treatment uses the original wide projection, masking supervision in the box.
    if wide:
        learner=make_optimizer(d0,opt,'wide',None,True)
        commit=Commit(d0,None,'wide')
        configs={'wide_erase':None}
    else:
        configs={'edge':[1,0,0,1,0],'absolute_only':[0,1,0,1,0],'pair_only':[0,0,1,1,0],
            'both_no_edge':[0,1,1,1,0],'edge_copy':[1,1,0,0,0],
            'abs_remote':[0,1,0,1,1],'abs_reverse':[0,1,0,-1,0]}
    params={name:d0 for name in configs}
    states={name:opt.init(d0) for name in configs}
    n=0
    hist={name:[] for name in configs}
    counts=np.zeros(4)
    tic=time.monotonic()
    for k in range(500):
        x,y,g=batch(data,rng)
        t,pairs,local,control=construct(x,y,g)
        counts+=np.array([len(x),local.sum(),pairs[3].sum(),pairs[3].sum()-control[3].sum()])
        for name,w in configs.items():
            if wide:
                # Keep the scale anchor, erase all teacher corrections inside the box.
                alt=jnp.where(local,critic(d0,x,g),t)
                before=params[name]
                new,states[name],stats=learner(before,states[name],x,y,g,alt,control,jnp.float32(1.))
                params[name],stats=commit(before,new,stats,x,g,alt,control)
                n+=int(stats['step']>0)
            else:
                params[name],states[name]=step(params[name],states[name],x,y,g,t,pairs,local,control,jnp.array(w,dtype='f'))
            if k==0 or (k+1)%25==0:hist[name].append(np.asarray(score(params[name])))
        if (k+1)%200==0:print(seed,k+1,round(time.monotonic()-tic,2),flush=True)
    start=np.asarray(score(d0))
    use=(start<-.01)&(ids//50==3)
    for name in configs:
        e=(hist[name][-1]-start)[use]
        print(seed,name,e.mean(),(e>.01).sum(),(e<-.01).sum(),flush=True)
    folder(seed).mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder(seed)/('erase.npz' if wide else 'interventions.npz'),
        **{k:np.stack(v) for k,v in hist.items()},start=start,counts=counts,ids=ids,accepted=n)
if __name__=='__main__':run(int(sys.argv[1]),'wide' in sys.argv)
