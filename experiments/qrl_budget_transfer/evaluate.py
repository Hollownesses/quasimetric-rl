"""Read the trained agent, measure the critic separately from the actual policy."""
from .bench import restore,distances
from .common import METHODS,save,read,digest
from experiments.neural_feasible_readout.evaluate import BANK,powder_episode,summary
from experiments.ogbench_diagnostics.core import rollout
from experiments.feasible_readout_audit.decisions import STARTS,references
import jax
import ogbench
import numpy as np
import argparse
import time


def point_ranking(agent,folder):
    # Evaluation only. Never used for selecting a checkpoint or actions.
    next_states,g,ref,i,j,sign,masks=references()
    g=g.astype(np.float32)
    parts=[]
    for ss,goal in zip(next_states,g):
        target=np.broadcast_to(goal,ss.shape)
        parts.append(np.asarray(distances(agent,ss.astype(np.float32),target)))
    values=np.array(parts)
    assert values.shape==(250,121) and np.isfinite(values).all()
    np.savez_compressed(folder/"candidate_values.npz",values=values)
    delta=(values[:,i]-values[:,j])*sign
    def frac(mask):
        x=delta[mask]
        return dict(n=len(x),reverse=(x< -1e-4).mean(),tie=(np.abs(x)<=1e-4).mean())
    regret=ref[np.arange(len(ref)),values.argmin(1)]-ref.min(1)
    return dict(source=digest(STARTS),best=(regret==0).mean(),mean_excess=regret.mean(),
                all=frac(masks['all']),wall=frac(masks["wall"]),other=frac(masks["other"]))


def run(name,mode,seed):
    folder,agent=restore(name,seed,mode)
    endpoint=folder/"evaluation.json"
    if endpoint.exists():
        print("Existing eval",endpoint)
        return
    pm=name=="pointmaze"
    common=dict(model=read(folder/"result.json")["final"],mode=mode,seed=seed,env=name,
                temperature=0. if pm else .3,horizon=1000 if pm else 500)
    if pm:
        common.update(bank=digest(BANK),ranking=point_ranking(agent,folder))
        cases=read(BANK)["cases"]
        assert len(cases)==250
        env=ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0",env_only=True)
        keys=jax.random.split(jax.random.PRNGKey(0),1000)
        def act(s,g,step):
            return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[step],temperature=0.)
    rows=[]
    t=time.monotonic()
    try:
        for task in range(1,6):
            for ep in range(10):
                cached=folder/"episodes"/("%d_%02d.json"%(task,ep))
                if cached.exists():
                    record=read(cached)
                    assert record["model"]==common["model"]
                else:
                    if pm:
                        c=cases[(task-1)*50+ep]
                        assert c["task"]==task
                        record,trace=rollout(env,c,actor=act)
                        record.update(task=task,episode=ep,case=c["name"])
                    else:
                        record=powder_episode(agent,task,ep)
                    record.update(model=common["model"])
                    save(cached,record)
                rows.append(record)
            print(name,mode,task,"successes",sum(v["success"] for v in rows),
                  "of",len(rows),"time",round(time.monotonic()-t,1),flush=True)
    finally:
        if pm:
            env.close()
    stats=summary(rows)
    save(endpoint,dict(**common,**stats,successes=int(sum(v["success"] for v in rows))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("env",choices=("pointmaze","powderworld"))
    p.add_argument("mode",choices=METHODS)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    run(a.env,a.mode,a.seed)
