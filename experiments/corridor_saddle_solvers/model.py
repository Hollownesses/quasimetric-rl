"""Solvers for the unchanged full-batch corridor saddle problem."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.neural_corridor_transport.model import CONFIG as PROBLEM_CONFIG, Transport, problem

CONFIG=dict(gradient_budget=40000, log_every=200, seeds=[2001,2002,2003],
            learning_rates=[0.0003,0.0001,0.00003], beta1s=[0.9,0.0],
            beta2=0.999, eps=1e-8, tail_fraction=0.1, tail_P_range_max=0.32,
            wall_seconds=1800, table_step_factor=0.9)


def incidence():
    p=problem(); B=np.zeros((32,32),dtype='float64')
    for i,(s,t) in enumerate(zip(p['src'],p['dst'])):
        B[s,i]+=1
        if t<32: B[t,i]-=1
    return B


def cases():
    found=[dict(id='table_'+algo,kind='table',algorithm=algo,seed=2001) for algo in ('pgda','eg','pdhg')]
    for algorithm in ('adam','extraadam'):
        for beta1 in CONFIG['beta1s']:
            for lr in CONFIG['learning_rates']:
                for seed in CONFIG['seeds']:
                    found.append(dict(id=f'{algorithm}_b{beta1:g}_lr{lr:g}_seed{seed}',kind='neural',
                                      algorithm=algorithm,beta1=beta1,lr=lr,seed=seed))
    return found


def signed_gradient(loss, params):
    g=jax.grad(loss)(params)
    return dict(w=g['w'],u=jax.tree_util.tree_map(lambda x:-x,g['u']))


def adam_game_step(p,opt,operator,tx,extra):
    first=operator(p)
    delta,intermediate_opt=tx.update(first,opt,p)
    predicted=optax.apply_updates(p,delta)
    if not extra: return predicted,intermediate_opt
    second=operator(predicted)
    correction,next_opt=tx.update(second,intermediate_opt,predicted)
    return optax.apply_updates(p,correction),next_opt


class NeuralSolver:
    def __init__(self,spec):
        self.spec=spec; self.base=Transport('neural_neural')
        self.extra=spec['algorithm']=='extraadam'; self.calls=2 if self.extra else 1
        self.tx=optax.adam(spec['lr'],b1=spec['beta1'],b2=CONFIG['beta2'],eps=CONFIG['eps'])
        self.block=jax.jit(self._block,static_argnames=('length',))
        self.outputs=jax.jit(self._outputs)

    def initial(self,seed):
        old=self.base.initial(seed); p=dict(w=old['w'],u=old['u'])
        return dict(p=p,opt=self.tx.init(p),step=jnp.array(0,dtype=jnp.int32))

    def loss(self,p): return self.base.loss(p['w'],p['u'])
    def operator(self,p): return signed_gradient(self.loss,p)

    def update(self,s):
        p,opt=adam_game_step(s['p'],s['opt'],self.operator,self.tx,self.extra)
        return dict(p=p,opt=opt,step=s['step']+1)

    def _outputs(self,s): return self.base.values(s['p']['w'],s['p']['u'])

    def _block(self,s,length):
        def body(state,_):
            state=self.update(state)
            return state,self._outputs(state)
        return jax.lax.scan(body,s,None,length=length)


class TableSolver:
    def __init__(self,spec):
        self.spec=spec; self.algorithm=spec['algorithm']; self.calls=2 if self.algorithm=='eg' else 1
        self.B=jnp.asarray(incidence(),dtype=jnp.float32); self.mu=jnp.asarray(problem()['mu'],dtype=jnp.float32)
        self.L=float(np.linalg.norm(incidence(),2)); self.eta=CONFIG['table_step_factor']/self.L
        self.block=jax.jit(self._block,static_argnames=('length',))
        self.outputs=jax.jit(self._outputs)

    def initial(self,seed):
        f=jnp.full(32,1/32); u=jnp.ones(32)
        return dict(f=f,u=u,fbar=f,step=jnp.array(0,dtype=jnp.int32))

    def operator(self,f,u): return 1-self.B.T@u,self.B@f-self.mu

    def update(self,s):
        f,u=s['f'],s['u']; t=self.eta
        if self.algorithm=='pdhg':
            un=jnp.clip(u+t*(self.mu-self.B@s['fbar']),0,64)
            fn=jnp.maximum(f-t*(1-self.B.T@un),0)
            fb=2*fn-f
        else:
            gf,gu=self.operator(f,u)
            fp=jnp.maximum(f-t*gf,0); up=jnp.clip(u-t*gu,0,64)
            if self.algorithm=='eg':
                gf,gu=self.operator(fp,up)
                fn=jnp.maximum(f-t*gf,0); un=jnp.clip(u-t*gu,0,64)
            else: fn,un=fp,up
            fb=fn
        return dict(f=fn,u=un,fbar=fb,step=s['step']+1)

    def _outputs(self,s): return 32*s['f'],jnp.r_[s['u'],0.]

    def _block(self,s,length):
        def body(state,_):
            state=self.update(state)
            return state,self._outputs(state)
        return jax.lax.scan(body,s,None,length=length)


def build(spec): return TableSolver(spec) if spec['kind']=='table' else NeuralSolver(spec)


def bulk_metrics(w,u):
    """Independent FP64 diagnostics for every saved actual iterate, not parameter averages."""
    w=np.asarray(w,dtype='float64'); u=np.asarray(u,dtype='float64')
    if w.ndim==1: w=w[None]; u=u[None]
    f=w/32; net=f-np.c_[np.zeros(len(f)),f[:,:-1]]
    r=-net; r[:,0]+=1
    D=np.maximum(r,0).sum(axis=1); C=f.sum(axis=1); P=C+64*D
    H=C+(r*u[:,:-1]).sum(axis=1)
    violation=np.maximum(u[:,:-1]-u[:,1:]-1,0).max(axis=1)
    bound=(u+np.arange(33)[None]).min(axis=1)
    transport=(D<=.01)&(f[:,-1]>=.99)&(f.min(axis=1)>=.99)&(C<=33.6)
    dual=(violation<=.05)&((P-H)/32<=.05)&(bound>=30.4)
    return dict(C=C,D=D,P=P,H=H,inner_gap=P-H,absorption=f[:,-1],min_flow=f.min(axis=1),
                dual_violation=violation,repaired_dual_bound=bound,
                transport_pass=transport,dual_pass=dual,joint_pass=transport&dual)


def tail_summary(w,u):
    m=bulk_metrics(w,u); prange=float(np.ptp(m['P']))
    return dict(iterates=len(w),joint_pass_count=int(m['joint_pass'].sum()),
                joint_pass_fraction=float(m['joint_pass'].mean()),
                all_joint_pass=bool(m['joint_pass'].all()),P_range=prange,
                D_max=float(m['D'].max()),P_min=float(m['P'].min()),P_max=float(m['P'].max()),
                absorption_min=float(m['absorption'].min()),absorption_max=float(m['absorption'].max()),
                min_flow_min=float(m['min_flow'].min()),dual_violation_max=float(m['dual_violation'].max()),
                stable_pass=bool(m['joint_pass'].all() and prange<=CONFIG['tail_P_range_max']))
