"""Post-hoc Task 4 intervention. No fitting or simulated next-state queries in action selection."""
from . import OUT
from .evaluate import load_model,Log,read,save,np,jax,BANK,rollout,ogbench,digest,hashlib,summarize
from experiments.ogbench_diagnostics.core import ACTIONS
import jax.numpy as jnp
import argparse


@jax.jit
def encode(agent,s):
    return agent.network.select("value")(s,s,info=True)[1]


@jax.jit
def scores(agent,s,z):
    x=encode(agent,s)
    x=jnp.broadcast_to(x,(len(ACTIONS),x.shape[-1]))
    inputs=jnp.concatenate([x,jnp.asarray(ACTIONS,dtype=x.dtype)],axis=1)
    pred=x+agent.network.select("dynamics")(inputs)
    return agent.network.select("value")(pred,jnp.broadcast_to(z,pred.shape),is_phi=True)


def run(mode):
    log=Log("pointmaze")
    agent,meta,_=load_model(log,mode,10000,0)
    record=OUT/"evaluation/seed0/s10000"/mode
    base=read(record/"evaluation.json")
    assert base["signature"]["model"]==meta["final"] and base["signature"]["bank"]==digest(BANK)
    orig=[r for r in base["rows"] if r["task"]==4]
    cases=[c for c in read(BANK)["cases"] if c["task"]==4]
    assert len(orig)==len(cases)==50
    dest=OUT/"task4"/mode
    dest.mkdir(parents=True,exist_ok=True)
    reference=np.load(record/"actions.npz")["latent"][150:200]
    keys=jax.random.split(jax.random.PRNGKey(0),1000)
    def actor(s,g,t):
        return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[t],temperature=0.)
    world=ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0",env_only=True)
    rows=[]
    try:
        for i,(case,stored) in enumerate(zip(cases,orig)):
            assert stored["case"]==case["name"]
            path=dest/(case["name"]+".json")
            if path.exists():
                row=read(path)
                assert row["model"]==meta["final"]
            else:
                z=encode(agent,np.asarray(case["goal"],"f"))
                cache={}
                def direct(s,g,t):
                    key=np.asarray(s,dtype="f").tobytes()
                    if key not in cache:
                        v=np.asarray(scores(agent,np.asarray(s,"f"),z))
                        assert v.shape==(121,) and np.isfinite(v).all()
                        if t==0:
                            np.testing.assert_allclose(v*meta["scale"],reference[i],atol=.001,rtol=.00005)
                            assert np.argmin(v)==np.argmin(reference[i])
                        cache[key]=ACTIONS[v.argmin()]
                    return cache[key]
                rec,trace=rollout(world,case,actor=direct)
                rec.update(task=4,case=case["name"])
                replay,normal=rollout(world,case,actor=actor)
                assert (replay["steps"],replay["success"])==(stored["steps"],stored["success"])
                if "actions_sha256" in stored:
                    assert stored["actions_sha256"]==hashlib.sha256(normal["actions"].tobytes()).hexdigest()
                np.savez_compressed(path.with_suffix(".npz"),actor=normal["observations"],direct=trace["observations"],
                                    actor_a=normal["actions"],direct_a=trace["actions"],goal=case["goal"])
                row=dict(model=meta["final"],direct=rec,actor=stored)
                save(path,row)
            rows.append(row)
            if (i+1)%5==0 or i==0:
                print(mode,i+1,summarize([r["direct"] for r in rows]),flush=True)
    finally:
        world.close()
    save(dest/"result.json",dict(model=meta["final"],actor=summarize(orig),
               direct=summarize([r["direct"] for r in rows]),rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("cvar","fixed","ar","qrl"))
    run(p.parse_args().mode)
