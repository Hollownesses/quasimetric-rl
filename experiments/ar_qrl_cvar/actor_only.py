"""Exploratory lag tests at 9500+500 (replayed batches) and 10000+1000."""
from . import OUT
from .evaluate import (np,jax,Log,load_model,tree_hash,digest,read,save,hashlib,fs,
                        BANK,ogbench,rollout,summarize,raw_actions)
from .summarize import pairs,NAMES
import time
import argparse

EXTRA=1000
KEY="modules_actor"


@jax.jit
def step(agent,batch):
    rng,key=jax.random.split(agent.rng)
    def loss(params):
        return agent.actor_loss(batch,params,key)
    grad,info=jax.grad(loss,has_aux=True)(agent.network.params)
    new=agent.network.apply_gradients(grads=grad)
    # Even zero gradients can have nonzero momentum. Discard all non-actor updates.
    p=agent.network.params.copy()
    p[KEY]=new.params[KEY]
    return agent.replace(network=new.replace(params=p),rng=rng),info["actor_loss"]


def frozen_digest(agent):
    return tree_hash({k:v for k,v in agent.network.params.items() if k!=KEY})


def run(log,mode,last500=False):
    path=OUT/("fork9500" if last500 else "actor_only")/mode
    path.mkdir(parents=True,exist_ok=True)
    source=read(OUT/"evaluation/seed0/s10000"/mode/"evaluation.json")
    cases=read(BANK)["cases"]
    bank=digest(BANK)
    agent,meta,folder=load_model(log,mode,10000,0)
    assert source["signature"]["bank"]==bank and source["signature"]["model"]==meta["final"]
    assert agent.config["actor_loss"]=="ddpgbc" and agent.config["const_std"]
    start,updates=10000,EXTRA
    if last500:
        start,updates=9500,500
        snapshot=folder/"save0_state.msgpack"
        trace=read(OUT/"task4/trace.json")[mode][-3]
        assert trace["step"]==start and trace["sha"]==digest(snapshot)
        agent=jax.device_put(fs.from_bytes(agent,snapshot.read_bytes()))
        assert int(agent.network.step)==start+1 and int(agent.network.opt_state[0].count)==start
        meta=dict(meta,final=tree_hash(agent.network.params))
    key=path/"fit.json"
    frozen=frozen_digest(agent)
    if not key.exists():
        np.random.seed(0)
        stream=hashlib.sha256()
        for _ in range(start):
            log.draw(stream)
        if not last500:
            assert stream.hexdigest()==meta["batches"]
        obs,goals=[np.asarray([r[k] for r in cases[150:200]],"f") for k in ("observation","goal")]
        def direction(agent):
            a=np.asarray(raw_actions(agent,obs,goals))
            return float(np.clip(a[:,0],-1.,1.).mean())
        history=[direction(agent)]
        t=time.monotonic()
        for i in range(1,updates+1):
            b=log.gather(log.draw(stream))
            agent,loss=step(agent,b)
            if i%100==0:
                assert np.isfinite(float(loss))
                history.append(direction(agent))
                print(mode,i,"mean task4 x",round(history[-1],4),"time",round(time.monotonic()-t,2),flush=True)
        assert frozen_digest(agent)==frozen and int(agent.network.opt_state[0].count)==start+updates
        if last500:
            assert stream.hexdigest()==meta["batches"]
        actor=agent.network.params[KEY]
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(actor))
        (path/"actor.msgpack").write_bytes(fs.to_bytes(actor))
        save(key,dict(original=meta["final"],after=tree_hash(agent.network.params),frozen=frozen,
                      actor_sha=digest(path/"actor.msgpack"),extra=updates,batches=stream.hexdigest(),
                      bank=bank,task4_mean_x=history))
    rec=read(key)
    assert rec["original"]==meta["final"] and rec["extra"]==updates and frozen==rec["frozen"]
    assert rec["actor_sha"]==digest(path/"actor.msgpack")
    p=agent.network.params.copy()
    p[KEY]=fs.from_bytes(p[KEY],(path/"actor.msgpack").read_bytes())
    agent=jax.device_put(agent.replace(network=agent.network.replace(params=p)))
    assert tree_hash(agent.network.params)==rec["after"]
    if (path/"episodes.json").exists():
        assert read(path/"episodes.json")["fit"]==rec
        return
    keys=jax.random.split(jax.random.PRNGKey(0),1000)
    def act(s,g,t):
        return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[t],temperature=0.)
    world=ogbench.make_env_and_datasets("pointmaze-medium-navigate-v0",env_only=True)
    rows=[]
    try:
        for case in cases:
            item,_=rollout(world,case,actor=act)
            item.update(case=case["name"],task=case["task"])
            rows.append(item)
            if len(rows)%50==0:
                print(mode,"policy probe",summarize(rows),flush=True)
    finally:
        world.close()
    save(path/"episodes.json",dict(fit=rec,score=summarize(rows),paired=pairs(rows,source["rows"]),rows=rows))


def aggregate(last500=False):
    root=OUT/("fork9500" if last500 else "actor_only")
    data={m:read(root/m/"episodes.json") for m in NAMES if not (m=="qrl" and last500)}
    assert len({z["fit"]["batches"] for z in data.values()})==1
    assert len({z["fit"]["bank"] for z in data.values()})==1
    save(root/"summary.json",{m:{k:v for k,v in d.items() if k!="rows"} for m,d in data.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--last500",action="store_true")
    args=p.parse_args()
    log=Log("pointmaze")
    for mode in ("cvar","fixed","ar","qrl"):
        if mode!="qrl" or not args.last500:
            run(log,mode,args.last500)
    aggregate(args.last500)
