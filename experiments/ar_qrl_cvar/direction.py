"""Frozen, post-hoc actor-direction check on Task 4. Only the DDPG action term."""
from . import OUT
from .evaluate import np, Log, load_model, read, save, BANK, ogbench, jax
from .readout import ACTIONS
from experiments.ogbench_diagnostics.core import geometry
import jax.numpy as jnp


@jax.jit
def action_derivative(agent,s,g,raw):
    v=agent.network.select("value")
    _,x,z=v(s,g,info=True)
    def score(a):
        predicted=x+agent.network.select("dynamics")(jnp.concatenate((x,jnp.clip(a,-1.,1.)),axis=-1))
        return -v(predicted,z,is_phi=True).sum()
    return jax.grad(score)(raw)


def main():
    log=Log("pointmaze")
    cases=[c for c in read(BANK)["cases"] if c["task"]==4]
    s,g=[np.asarray([c[k] for c in cases],"f") for k in ("observation","goal")]
    results={}
    for mode in ("qrl","fixed","ar","cvar"):
        model,meta,_=load_model(log,mode,10000,0)
        p=OUT/"evaluation/seed0/s10000"/mode
        assert read(p/"diagnostics.json")["signature"]["model"]==meta["final"]
        with np.load(p/"actions.npz") as data:
            raw=data["raw"][150:200]
            d=data["latent"][150:200]
        clipped=np.clip(raw,-1.,1.)
        direct=ACTIONS[d.argmin(1)]
        grad=np.asarray(action_derivative(model,s,g,raw))
        assert np.isfinite(grad).all()
        results[mode]=dict(model=meta["final"],actor_mean=clipped.mean(0),direct_mean=direct.mean(0),
            actor_positive=int(np.sum(clipped[:,0]>0)),direct_positive=int(np.sum(direct[:,0]>0)),
            positive_ddpg_x=int(np.sum(grad[:,0]>0)),zero_ddpg_x=int(np.sum(grad[:,0]==0)),
            wrong_sign=int(np.sum((clipped[:,0]<0)&(grad[:,0]>0))),
            improving_direction=int(np.sum((grad*(direct-clipped)).sum(1)>0)))
        print(mode,results[mode],flush=True)
    save(OUT/"task4/direction.json",results)
    world=ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0",env_only=True)
    try:
        world.reset(seed=0,options=dict(task_id=4))
        walls,radius=geometry(world)
        assert len(walls)>0
        save(OUT/"task4/map.json",dict(walls=walls,radius=radius))
    finally:
        world.close()


if __name__=="__main__":
    main()
