"""Fixed endpoints only. Run independently from fitting, on native OGBench simulators."""
import argparse
import hashlib
import time
from .common import OUT, save, read, digest, np, profile
from .train import Log, ENVS, MODES, directory, restore, jax, distances
from experiments.qrl_budget_transfer.evaluate import BANK, rollout, powder_episode, summary
from experiments.feasible_readout_audit.decisions import STARTS, references
from experiments.qrl_budget_transfer.bench import PW
import ogbench


def ranking(agent,scale,dest):
    next_s,g,ref,i,j,sign,masks = references()
    values = []
    for ss,goal in zip(next_s,g):
        v = distances(agent,ss.astype("f"),np.broadcast_to(goal.astype("f"),ss.shape))
        values.append(np.asarray(v,dtype=np.float64)*scale)
    values = np.array(values)
    assert values.shape==(250,121) and np.isfinite(values).all()
    np.savez_compressed(dest/"candidates.npz",values=values)
    delta = (values[:,i]-values[:,j])*sign
    def frac(mask):
        x = delta[mask]
        return dict(n=len(x),reverse=(x< -1.e-4).mean(),tie=(np.abs(x)<=1.e-4).mean())
    regret = ref[np.arange(len(ref)),values.argmin(1)]-ref.min(1)
    return dict(source=digest(STARTS),best=(regret==0).mean(),mean_excess=regret.mean(),
                **{name:frac(mask) for name,mask in masks.items()})


def heldout(log,agent,meta,dest):
    pm = log.env=="pointmaze"
    np.random.seed(meta["seed"])
    eligible = np.zeros(len(log.obs),bool)
    eligible[log.ids] = True
    stream = hashlib.sha256()
    for _ in range(meta["steps"]):
        eligible[log.draw(stream)["observations"]] = False
    assert stream.hexdigest()==meta["batches"]
    n = 16384 if pm else 4096
    bs = log.h["batch_size"]
    rng = np.random.default_rng(192087)
    idx = rng.choice(np.flatnonzero(eligible),n,replace=False)
    ids_far = rng.choice(log.ids,n)
    def dist(x,y):
        result = []
        for a,b in zip(np.split(x,n//bs),np.split(y,n//bs)):
            result.append(np.asarray(distances(agent,log.obs[a],log.obs[b]),np.float64))
        val = meta["scale"]*np.concatenate(result)
        assert np.isfinite(val).all()
        return val
    local,far = dist(idx,idx+1),dist(idx,ids_far)
    z = np.maximum(local-1,0.)**2
    # Post-hoc equal-R2 geometry diagnostic only. Never use this scale for policy rollout.
    adjust,_ = profile(local,np.ones(n)/n,log.h["eps"])
    stats = dict(n=n,eligible=int(eligible.sum()),scale=meta["scale"],R2=z.mean(),
        R4=np.sqrt((z*z).mean()),se=z.std(ddof=1)/np.sqrt(n),
        tail_share=np.sort(z)[-int(np.ceil(n*.01)):].sum()/max(z.sum(),1.e-12),
        p99=np.quantile(local,.99),mean_local=local.mean(),mean_far=far.mean(),
        equal_r2_far=far.mean()*adjust,batch_cv=z.std()/max(z.mean()*np.sqrt(bs),1.e-12),
        ids_sha=hashlib.sha256(idx.tobytes()+ids_far.tobytes()).hexdigest())
    arrays = dict(indices=idx,far_ids=ids_far,local=local,far=far)
    if not pm:
        last = np.flatnonzero(np.load(PW/"terminals.npy"))
        starts = np.r_[0,last[:-1]+1]
        stage = (idx-starts[np.searchsorted(last,idx)])%3
        np.random.seed(73901)
        goals = log.gc.sample(n,idxs=idx,evaluation=True)["actor_goals"]
        adv = dist(idx,goals)-dist(idx+1,goals)
        stats["phase"] = []
        for k in range(3):
            a = adv[stage==k]
            w = np.exp(np.minimum(3*a,np.log(100.)))
            stats["phase"].append(dict(n=len(a),near_zero=(np.abs(a)<1.e-4).mean(),
                                       capped=(w>=99.999).mean(),ess=w.mean()**2/max(1e-15,(w*w).mean())))
        arrays.update(phase=stage,actor_goals=goals,advantage=adv)
    np.savez_compressed(dest/"heldout.npz",**arrays)
    return stats


def evaluate(log,seed,mode,steps):
    env = log.env
    dest = directory(env,seed,mode,steps)
    key = dest/"evaluation.json"
    if key.exists():
        return
    agent,meta = restore(log,seed,mode,steps)
    pm = env=="pointmaze"
    base = dict(model=meta["final"],mode=mode,env=env,seed=seed,updates=steps,
                temperature=0. if pm else .3,horizon=1000 if pm else 500)
    diagpath = dest/"diagnostics.json"
    if not diagpath.exists():
        base["holdout"] = heldout(log,agent,meta,dest)
        if pm:
            base.update(bank=digest(BANK),ranking=ranking(agent,meta["scale"],dest))
        save(diagpath,base)
    base = read(diagpath)
    assert base["model"]==meta["final"]
    if pm:
        cases = read(BANK)["cases"]
        keys = jax.random.split(jax.random.PRNGKey(0),1000)
        world = ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0",env_only=True)
        def act(s,g,t):
            return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[t],temperature=0.)
    records = []
    try:
        for task in range(1,6):
            for ep in range(10):
                path = dest/"episodes"/("%d_%02d.json"%(task,ep))
                if path.exists():
                    record = read(path)
                    assert record["model"]==meta["final"]
                else:
                    if pm:
                        case = cases[(task-1)*50+ep]
                        assert case["task"]==task
                        record,trace = rollout(world,case,actor=act)
                        record.update(task=task,episode=ep,case=case["name"],
                                      actions_sha256=hashlib.sha256(trace["actions"].tobytes()).hexdigest())
                    else:
                        record = powder_episode(agent,task,ep)
                    record.update(model=meta["final"])
                    save(path,record)
                records.append(record)
            print(env,mode,steps,sum(r["success"] for r in records),"/",len(records),flush=True)
    finally:
        if pm:
            world.close()
    save(key,dict(**base,**summary(records),successes=int(sum(r["success"] for r in records))))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=3000)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--env",choices=ENVS)
    ap.add_argument("--methods",nargs="+",choices=MODES,default=MODES)
    ap.add_argument("--wait",action="store_true")
    args = ap.parse_args()
    logs = {}
    while True:
        pending = [(env,mode,directory(env,args.seed,mode,args.steps))
                   for mode in args.methods for env in ENVS if args.env in (None,env)
                   and not (directory(env,args.seed,mode,args.steps)/"evaluation.json").exists()]
        ready = [(env,mode) for env,mode,path in pending if (path/"result.json").exists()]
        if not ready:
            if not (pending and args.wait):
                break
            time.sleep(10)
            continue
        env,mode = ready[0]
        print("evaluate",env,mode,args.steps,flush=True)
        if env not in logs:
            logs[env] = Log(env)
        evaluate(logs[env],args.seed,mode,args.steps)

