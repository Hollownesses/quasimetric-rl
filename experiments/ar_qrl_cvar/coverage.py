"""Post-hoc questions about actor-goal coverage and the sign of its trained objective.
No parameters are updated. The earlier draws are reused only at their final checkpoints.
"""
from . import OUT
from .evaluate import np, Log, load_model, read, save, BANK, jax, hashlib
import jax.numpy as jnp


def recorded(log):
    cases=read(BANK)["cases"]
    centers=[]
    for key in ("observation","goal"):
        x=np.array([c[key] for c in cases]).reshape(5,50,2)
        center=4*np.rint(x.mean(axis=1)/4)
        assert np.max(np.abs(x-center[:,None]))<=1.0001
        centers.append(center)
    starts,goals=centers
    columns=("state","actor","value")
    counts=np.zeros((5,3),int)
    end=np.zeros_like(counts)
    np.random.seed(0)
    stream=hashlib.sha256()
    last=[]
    for i in range(10000):
        raw=log.draw(stream)
        ob,ag,vg=[log.obs[raw[key]][None] for key in ("observations","actor_goals","value_goals")]
        source=(np.abs(ob-starts[:,None])<=1).all(-1)
        actor=source & (np.abs(ag-goals[:,None])<=1).all(-1)
        value=source & (np.abs(vg-goals[:,None])<=1).all(-1)
        delta=np.stack([a.sum(1) for a in (source,actor,value)],axis=1)
        counts+=delta
        if i>=10000-128:
            end+=delta
            last.append(log.gather(raw))
    audit=read(OUT/"audit_10000.json")
    assert stream.hexdigest()==audit["groups"]["qrl"]["signature"]["batches"]
    rec=dict(hash=stream.hexdigest(),n=10000*256,centers=centers,half_width=1.,columns=columns,counts=counts,last128=end)
    print("actor coverage",rec,flush=True)
    save(OUT/"task4/coverage.json",rec)
    return last


def probe(agent,batches,mode):
    # v is the derivative of the mean clipped horizontal action at Task 4 starts,
    # preconditioned with the frozen Adam diagonal, without the momentum term.
    cases=[c for c in read(BANK)["cases"] if c["task"]==4]
    s,g=[jnp.array([c[k] for c in cases],dtype=jnp.float32) for k in ("observation","goal")]
    parameters=agent.network.params
    def replace(a):
        return dict(parameters,modules_actor=a)
    def horizontal(a):
        raw=agent.network.select("actor")(s,g,params=replace(a)).mode()
        return jnp.clip(raw[:,0],-1,1).mean()
    actor=parameters["modules_actor"]
    opt=agent.network.opt_state[0]
    v=jax.tree_util.tree_map(lambda x,y:x/(jnp.sqrt(y/(1-.999**int(opt.count)))+1.e-8),
                             jax.grad(horizontal)(actor),opt.nu["modules_actor"])
    def losses(a,b):
        _,aux=agent.actor_loss(b,replace(a),jax.random.PRNGKey(0))
        return jnp.stack([aux["q_loss"],aux["bc_loss"]])
    @jax.jit
    def change(b):
        return -jax.jvp(lambda a:losses(a,b),(actor,),(v,))[1]
    scores=np.stack([np.asarray(change(b)) for b in batches])
    # Reverse-mode cross-check of the first JVP against the full actor objective.
    grad=jax.grad(lambda a:agent.actor_loss(batches[0],replace(a),jax.random.PRNGKey(0))[0])(actor)
    dot=sum(float(jnp.vdot(x,y)) for x,y in zip(jax.tree_util.tree_leaves(v),jax.tree_util.tree_leaves(grad)))
    np.testing.assert_allclose(-dot,scores[0].sum(),atol=.001,rtol=.002)
    assert np.isfinite(scores).all()
    def summary(x):
        return dict(mean=x.mean(),median=np.median(x),positive=int((x>0).sum()),sd=x.std(ddof=1))
    data=dict(mode=mode,horizontal=float(horizontal(actor)),ddpg=summary(scores[:,0]),
              bc=summary(scores[:,1]),total=summary(scores.sum(1)),batches=scores)
    print(mode,data["horizontal"],data["ddpg"],data["bc"],data["total"],flush=True)
    return data


if __name__=="__main__":
    log=Log("pointmaze")
    batches=recorded(log)
    result={}
    for mode in ("fixed","ar","cvar","qrl"):
        agent,meta,_=load_model(log,mode,10000,0)
        result[mode]=dict(probe(agent,batches,mode),model=meta["final"])
    save(OUT/"task4/influence.json",result)
