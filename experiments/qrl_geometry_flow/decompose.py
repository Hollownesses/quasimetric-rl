"""Exact replay. Probes are read only, never supplied to a fit or commit decision."""
import sys,math,hashlib,time
from .shared import *
from experiments.qrl_projected.optimizer import targets,make_optimizer,raw_losses
from experiments.qrl_projected.commit import Commit
from jax.flatten_util import ravel_pytree

def inputs(m):
    with np.load(DIAG/'separate.npz') as a:
        row=np.arange(len(a['b']))
        x=np.stack([a['y'][row,a[k]] for k in ('b','good')],1)
        g=np.broadcast_to(a['g'][:,None],x.shape)
        z=lambda a:(a.astype('f')-m['mu'])/m['sd']
        return z(x),z(g),a['ids']
def shap():
    # Changes in the margin averaged over all 120 component orders.
    bit=((np.arange(32)[:,None]>>np.arange(5)[None,:])&1)
    table=np.zeros((5,32))
    for row,mask in enumerate(bit):
        n=mask.sum()
        for k in range(5):
            if mask[k]:continue
            prob=1/(5*math.comb(4,int(n)))
            table[k,row]-=prob
            table[k,row+(1<<k)]+=prob
    return bit.astype('f'),table

def run(seed):
    root=folder(seed)
    root.mkdir(exist_ok=True,parents=True)
    path=directory(seed)/'wide3_checked'
    data=Independent()
    par,m=load(base(seed))
    h,_=load(directory(seed)/'residual.npz')
    d0=par['distance']
    opt=optax.adam(.0002)
    state=opt.init(d0)
    rng=np.random.default_rng(9400+seed)
    def construct(x,y,g):
        return targets(d0,h,3,x,y,g,jnp.asarray(m['sd']))
    get=jax.jit(construct)
    step=make_optimizer(d0,opt,'wide',None,True)
    check=Commit(d0,None,'wide')
    px,pg,ids=inputs(m)
    bit,weights=shap()
    flat=lambda p:ravel_pytree(p)[0]
    q0,unpack=ravel_pytree(d0)
    def parts(q,x,y,g,t,pairs):
        _,(absolute,edge,pair,_)=raw_losses(unpack(q),x,y,g,t,pairs)
        return jnp.stack([edge,absolute/256.,pair])
    def value(q):
        v=critic(unpack(q),px,pg)
        return v[:,0]-v[:,1]
    @jax.jit
    def audit(q,q1,raw_params,mem,st,scale,x,y,g,t,pairs):
        grad=jax.jacrev(parts)(q,x,y,g,t,pairs)
        mem=.9*mem+.1*grad
        mom=flat(st[0].mu)
        v=flat(st[0].nu)
        it=st[0].count
        factor=-.0002/(1.-.9**it)/(jnp.sqrt(v/(1.-.999**it))+1.e-8)
        additive=scale*factor[None]*mem
        raw=scale*(raw_params-q)
        err=jnp.linalg.norm(raw-additive.sum(0))
        # Keep the mismatch from re-differentiation, ordering and rounding separate.
        blocks=jnp.concatenate((additive,(raw-additive.sum(0))[None],(q1-q-raw)[None]))
        states=(q[None]+jnp.asarray(bit)@blocks).at[-1].set(q1)
        return mem,jax.vmap(value)(states),err,jnp.linalg.norm(raw)
    mem=jnp.zeros((3,len(q0)))
    p=d0
    log=[]
    checksum=hashlib.sha256()
    tic=time.monotonic()
    orig=np.load(path/'trace.npz')
    for k in range(500):
        x,y,g=batch(data,rng)
        for z in [x,y,g]:checksum.update(z.tobytes())
        t,pairs=get(x,y,g)
        old=p
        p,state,stats=step(p,state,x,y,g,t,pairs,jnp.float32(1.))
        raw_params=flat(stats['unconstrained'])
        p,stats=check(old,p,stats,x,g,t,pairs)
        assert float(stats['step'])==orig['step'][k],(k,stats['step'],orig['step'][k])
        mem,v,err,norm=audit(flat(old),flat(p),raw_params,mem,state,jnp.float32(stats['step']),x,y,g,t,pairs)
        log.append((np.asarray(v,dtype=float),float(err),float(norm)))
        if (k+1)%100==0:print(seed,k+1,round(time.monotonic()-tic,2),flush=True)
    vs,err,norm=map(np.stack,zip(*log))
    baseline=load(path/'critic.npz')[0]['distance']
    np.testing.assert_array_equal(np.array(flat(p)),np.array(flat(baseline)))
    assert checksum.hexdigest()==read(path/'summary.json')['samples']
    delta=np.einsum('ri,tij->trj',weights,vs)
    np.testing.assert_allclose(delta.sum(1),vs[:,-1]-vs[:,0],rtol=0,atol=1.e-11)
    np.testing.assert_allclose(vs[1:,0],vs[:-1,-1],rtol=0,atol=2.e-5)
    v0=vs[0,0]
    use=(ids//50==3)&(v0<-.01)
    values=delta.sum(0)[:,use]
    np.savez_compressed(root/'effects.npz',ids=ids,observed=vs,delta=delta,steps=orig['step'],err=err,norm=norm)
    result=dict(n=use.sum(),replicated=True,samples=checksum.hexdigest(),model=sha(path/'critic.npz'),
        max_step_error=err.max(),sum_error_over_sum_norm=err.sum()/norm.sum(),
        continuity_error=np.max(abs(vs[1:,0]-vs[:-1,-1])),closing_error=abs(delta.sum((0,1))-vs[-1,-1]+v0).max(),
        blocks=['edge','absolute','pair','recompute','projection'],means=values.mean(1),positive=(values>.01).sum(1))
    write(root/'effects.json',result)
    print(result)
if __name__=='__main__':run(int(sys.argv[1]))
