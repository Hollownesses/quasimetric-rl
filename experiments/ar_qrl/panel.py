"""Separate calibration intervention. No updates to the 3k runs or their actor evaluations.

Scale fitted on a larger local panel with current parameters. Only a compact
gradient-support sample needs a backward pass. Panel weight updates, actor goals
and dynamics use the same data conventions as in the primary experiment.
"""
from .common import OUT, read, save, digest, np, profile
from .agent import local_values, jax, jnp, stop
from .train import Log, directory, restore, tree_hash
import hashlib


def support(raw,q,budget,B,rng):
    a,u = profile(raw,q,budget)
    r = q*u/(q@u)
    active = np.flatnonzero(r>0)
    # If the entire support fits, integrate it exactly and pad with zero weights.
    if len(active)<=B:
        ix = np.pad(active,(0,B-len(active)),mode="edge")
        weights = np.pad(r[active],(0,B-len(active)))
    else:
        points = (np.arange(B)+rng.random(B))/B
        cdf = np.cumsum(r[active])
        cdf[-1] = 1.
        ix = active[np.searchsorted(cdf,points,side="right")]
        weights = np.full(B,1/B)
    return a,ix,weights,float(r@raw),len(active)


def attach_panel(agent,log,batch,ids,q,rng):
    """Forward only on the full current panel. Accept any normalized positive q."""
    raw = local_values(log,agent,ids)
    B = log.h["batch_size"]
    a,ix,weights,den,n_active = support(raw,q,log.h["eps"],B,rng)
    batch.update(local_s=log.obs[ids[ix]],local_next=log.obs[ids[ix]+1],
                 panel_a=np.float32(a),panel_denom=np.float32(den),panel_weight=weights.astype("f"))
    return raw,a,n_active


@jax.jit
def panel_update(agent,batch):
    new_rng,key = jax.random.split(agent.rng)
    def objective(params):
        value = agent.network.select("value")
        h = value(batch["local_s"],batch["local_next"],params=params)
        pull = jnp.sum(batch["panel_weight"]*h)
        a = batch["panel_a"]*(1-(pull-stop(pull))/batch["panel_denom"])
        far = a*value(batch["observations"],batch["value_goals"],params=params)
        push = (100*jax.nn.softplus(5-far/100)).mean()
        if agent.config["actor_loss"]=="ddpgbc":
            dyn = a*agent.dynamics_loss(batch,params)[0]
            actor = agent.actor_loss(batch,params,jax.random.split(key)[1])[0]
        else:
            adv = stop(a*(value(batch["observations"],batch["actor_goals"])-
                          value(batch["next_observations"],batch["actor_goals"])))
            dist = agent.network.select("actor")(batch["observations"],batch["actor_goals"],params=params)
            weights = jnp.exp(jnp.minimum(adv*agent.config["alpha"],jnp.log(100.)))
            actor = -(weights*dist.log_prob(batch["actions"])).mean()
            dyn = 0.
        return push+dyn+actor,{"value/scale":a,"value/d_neg_mean":far.mean(),"actor/actor_loss":actor}
    network,stats = agent.network.apply_loss_fn(loss_fn=objective)
    return agent.replace(rng=new_rng,network=network),stats


def panel_step(agent, replay, raw, step, rng):
    """Drop-in panel step after the first 50 ordinary updates. Independent local RNG."""
    log = replay.log
    batch = log.gather(raw)
    replay.attach(agent,raw,batch,step)
    if not replay.pool.size:
        return agent.update(batch)
    latest = (step-1-np.arange(replay.panels)) % replay.block
    fresh = replay.last[latest].ravel()
    ids = np.r_[fresh,replay.pool]
    q = np.r_[np.full(len(fresh),.5/len(fresh)),.5*replay.q]
    attach_panel(agent,log,batch,ids,q,rng)
    return panel_update(agent,batch)


def stress():
    # Controlled local optimizer test. Reuse only the last 16 training batches.
    # Never read a validation observation, a graph, a return, or the route ranking.
    log = Log("powderworld")
    original,meta = restore(log,0,"ar",3000)
    folder = directory(log.env,0,"ar",3000)
    before = digest(folder/"state.msgpack")
    with np.load(folder/"replay.npz") as pool:
        fresh = pool["last"][-16:].ravel()
        ids = np.r_[fresh,pool["pool"]]
        q = np.r_[np.full(len(fresh),.5/len(fresh)),.5*pool["q"]]
        cdf = np.cumsum(pool["q"])
        cdf[-1] = 1.
    np.random.seed(0)
    stream = hashlib.sha256()
    retained = []
    for i in range(3000):
        raw = log.draw(stream)
        if i>=2984:
            retained.append(raw)
    assert stream.hexdigest()==meta["batches"]
    np.testing.assert_array_equal(fresh,np.concatenate([r["observations"] for r in retained]))
    checks = {}
    B = log.h["batch_size"]
    for label in ("batch","panel"):
        rng = np.random.default_rng(1797)
        agent = original
        history = []
        for i,raw in enumerate(retained):
            batch = log.gather(raw)
            y,a,n = attach_panel(agent,log,batch,ids,q,rng)
            if i==0:
                np.testing.assert_allclose(a,meta["scale"],rtol=1.e-6)
                assert n<=B
                u = np.maximum(a*y-1,0)
                dr = np.random.default_rng(444).normal(size=len(y))
                r = q*u/(q@u)
                analytic = -a*(r@dr)/(r@y)
                fd = (profile(y+1e-7*dr,q,.05)[0]-profile(y-1e-7*dr,q,.05)[0])/(2e-7)
                np.testing.assert_allclose(fd,analytic,rtol=1e-5,atol=1e-6)
            if label=="panel":
                agent,stats = panel_update(agent,batch)
            else:
                h = B//2
                positions = np.searchsorted(cdf,(np.arange(h)+rng.random(h))/h)
                picked = np.r_[raw["observations"][:h],ids[len(fresh)+positions]]
                batch = log.gather(raw)
                batch.update(local_s=log.obs[picked],local_next=log.obs[picked+1])
                agent,stats = agent.update(batch)
            alpha = float(stats["value/scale"])
            risk = float(q@(np.maximum(alpha*y-1,0)**2))
            history.append(dict(step=i+1,active=n,alpha=alpha,panel_root=a,ratio=alpha/a,
                                risk=risk,gradient_norm=float(stats["grad/norm"]),
                                far=float(stats["value/d_neg_mean"])))
            assert np.isfinite(list(history[-1].values())).all()
        assert tree_hash(agent.network.params)!=meta["final"]
        errors = [abs(s["risk"]-.05) for s in history]
        checks[label] = dict(history=history,median_abs_risk_error=np.median(errors),
                             max_abs_risk_error=max(errors),peak_grad=max(s["gradient_norm"] for s in history))
        print(label,checks[label]["median_abs_risk_error"],checks[label]["peak_grad"],flush=True)
    assert checks["panel"]["max_abs_risk_error"]<1.e-5
    assert before==digest(folder/"state.msgpack") and tree_hash(original.network.params)==meta["final"]
    save(OUT/"powderworld/panel_stress.json",dict(base=before,derivative=analytic,fd=fd,
         steps=len(retained),size=len(ids),backward=B,**checks))


if __name__=="__main__":
    stress()

