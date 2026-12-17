"""Independent fixed evaluation. Archived checkpoints and episodes are read only."""
from . import OUT, PANEL, QRL
from .risk import tail_weights, np
from experiments.ar_qrl.train import Log, tree_hash, fs, read, save, digest, jax, UPSTREAM, PIN
from experiments.ar_qrl.evaluate import heldout, BANK, rollout, ogbench
from experiments.qrl_power_repair.probe import candidate_scores, raw_actions, opt_audit
from experiments.feasible_readout_audit.decisions import STARTS, references
import argparse
import json
import hashlib


def load_model(log,mode,steps,seed):
    root=PANEL if mode in ("fixed","ar") and seed==0 else OUT
    folder=root/"pointmaze"/f"seed{seed}"/mode/f"step_{steps:05d}"
    if mode=="qrl":
        assert seed==0
        folder=QRL/f"s{steps:05d}"
        meta=dict(read(folder/"model.json"),scale=1.)
    else:
        meta=read(folder/"result.json")
    assert meta["steps"]==steps and meta["config"]==json.loads(json.dumps(log.h))
    assert meta["data_sha"]==log.data_sha and meta["upstream"]==digest(UPSTREAM/"impls/agents/qrl.py")
    assert meta["seed"]==seed and meta["pin"]==PIN and meta["sha256"]==digest(folder/"state.msgpack")
    template=log.initial("qrl",seed)
    assert tree_hash(template.network.params)==meta["initial"]
    agent=fs.from_bytes(template,(folder/"state.msgpack").read_bytes())
    assert tree_hash(agent.network.params)==meta["final"] and int(agent.network.step)==steps+1
    return jax.device_put(agent),meta,folder


def probe(agent,meta,dest):
    with np.load(STARTS) as bank:
        s,g,a,y=[bank[k].astype("f") for k in ("source","goals","actions","successors")]
        a,y=a[:,:121],y[:,:121]
        cases=read(BANK)["cases"]
        np.testing.assert_array_equal(bank["case"],[row["name"] for row in cases])
        for mat,k in ((s,"observation"),(g,"goal")):
            np.testing.assert_allclose(mat,[row[k] for row in cases],atol=2.e-6)
    _,_,ref,i,j,sign,masks=references()
    raw=np.asarray(raw_actions(agent,s,g))
    chosen=np.square(np.clip(raw,-1,1)[:,None]-a).sum(-1).argmin(1)
    data=[np.repeat(x,121,axis=0) for x in (s,g)]+[x.reshape(-1,2) for x in (a,y)]
    scores=[candidate_scores(agent,*(x[k:k+500] for x in data)) for k in range(0,len(data[0]),500)]
    real,pred=[np.concatenate(v).reshape(250,121).astype(float)*meta["scale"] for v in zip(*scores)]
    assert all(np.isfinite(v).all() for v in [raw,real,pred])
    def picked(choice):
        diff=ref[np.arange(len(ref)),choice]-ref.min(1)
        return dict(hit=(diff==0).mean(),extra=diff.mean(),by_task=(diff==0).reshape(5,50).sum(1))
    def ranking(v):
        out=picked(v.argmin(1))
        for key,mask in masks.items():
            rev=((v[:,i]-v[:,j])*sign < -1.e-4)
            out[key]=rev[mask].mean()
        return out
    x,z=[v-v.mean(1,keepdims=True) for v in (real,pred)]
    cos=(x*z).sum(1)/np.maximum(1.e-12,np.linalg.norm(x,axis=1)*np.linalg.norm(z,axis=1))
    actor=picked(chosen)
    actor.update(worse_than_stay=(pred[np.arange(len(pred)),chosen]>pred[:,60]+1.e-4).mean())
    np.savez_compressed(dest/"actions.npz",raw=raw,chosen=chosen,real=real,latent=pred,cos=cos)
    return dict(actor=actor,real=ranking(real),latent=ranking(pred),alignment=cos.mean(),
                adam=opt_audit(agent),source=digest(STARTS))


def summarize(rows):
    return dict(total=len(rows),successes=sum(int(x["success"]) for x in rows),
        by_task=[sum(int(x["success"]) for x in rows if x["task"]==t) for t in range(1,6)],
        avg_steps=np.mean([x["steps"] for x in rows]),
        stuck=sum(int(not x["success"] and x["max_last100_displacement"]<.01) for x in rows))


def run(log,mode,steps,seed):
    dest=OUT/"evaluation"/f"seed{seed}"/f"s{steps:05d}"/mode
    dest.mkdir(exist_ok=True,parents=True)
    agent,meta,folder=load_model(log,mode,steps,seed)
    bank=digest(BANK)
    signature=dict(steps=steps,seed=seed,model=meta["final"],bank=bank,mode=mode,initial=meta["initial"],
        batches=meta["batches"],data_sha=meta["data_sha"],panel=meta.get("hashes",{}).get("chain"),
        warm=meta.get("warmup_hash"),scale=meta["scale"])
    if (dest/"evaluation.json").exists():
        assert read(dest/"evaluation.json")["signature"]==signature
        return
    diag=dest/"diagnostics.json"
    if not diag.exists():
        hs=heldout(log,agent,meta,dest)
        with np.load(dest/"heldout.npz") as z:
            u=np.maximum(z["local"]-1.,0.)
        hs.update(tail_risk=tail_weights(u)@(u*u),positive=np.mean(u>0))
        metrics=probe(agent,meta,dest)
        assert metrics["adam"]["inf"]==metrics["adam"]["nan"]==0
        save(diag,dict(signature=signature,holdout=hs,**metrics))
    score=read(diag)
    assert score["signature"]==signature
    cache=dest/"partial.json"
    old={}
    if (folder/"evaluation.json").exists():
        prior=read(folder/"evaluation.json")
        assert prior["bank"]==bank and prior["model"]==meta["final"]
        old={r["case"]:r for r in prior.get("records",prior.get("rows",[]))}
        assert len(old)==50
        if mode=="qrl" and steps==10000:
            full=read(folder/"all250.json")
            assert full["model"]==meta["final"] and full["bank"]==bank
            old={r["case"]:r for r in full["rows"]}
    if cache.exists():
        known=read(cache)
        assert known["signature"]==signature
        old.update({r["case"]:r for r in known["rows"]})
    keys=jax.random.split(jax.random.PRNGKey(0),1000)
    def act(s,g,t):
        return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[t],temperature=0.)
    cases=read(BANK)["cases"]
    count=50 if steps==10000 else 10
    world=ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0",env_only=True)
    rows=[]
    try:
        for task in range(1,6):
            for ix in range(count):
                c=cases[(task-1)*50+ix]
                name=c["name"]
                rec=old.get(name)
                if rec is None:
                    rec,trace=rollout(world,c,actor=act)
                    rec.update(task=task,case=name,actions_sha256=hashlib.sha256(trace["actions"].tobytes()).hexdigest())
                assert rec["task"]==task and rec["case"]==name and 1<=rec["steps"]<=1000
                rows.append(rec)
                if len(rows)%10==0:
                    save(cache,dict(signature=signature,rows=rows))
            print(steps,mode,task,summarize(rows),flush=True)
    finally:
        world.close()
    assert len(rows)==len({r["case"] for r in rows})==5*count
    first=[r for i,r in enumerate(rows) if i%count<10]
    save(dest/"evaluation.json",dict(**score,overall=summarize(rows),first50=summarize(first),rows=rows))
    print("complete",steps,mode,score["real"],score["actor"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("modes",nargs="+",choices=("fixed","ar","qrl","cvar"))
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--steps",type=int,choices=(3000,10000),default=10000)
    args=ap.parse_args()
    log=Log("pointmaze")
    for name in args.modes:
        run(log,name,args.steps,args.seed)
