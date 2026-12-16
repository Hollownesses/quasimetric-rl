"""Run one paired sealable experiment. Only use raw log transitions for fitting."""
from .common import ROOT,HERE,OUT,METHODS,save,read,digest,statistics
import os
os.environ.setdefault("MPLCONFIGDIR",str(OUT/"mplcache"))
from experiments.neural_feasible_readout.runtime import prepare,UPSTREAM,RAW
PIN=prepare()
from .agent import make,config,local_loss
from utils.datasets import Dataset,GCDataset
from flax import serialization as fs
import numpy as np
import jax
import jax.numpy as jnp
import argparse
import hashlib
import time

PM=RAW/"experiments/ogbench_official_qrl/data/pointmaze-medium-navigate-v0.npz"
PW=ROOT/"results/powderworld_round3_20261205/public/data"
FIELDS=("observations","next_observations","value_goals","actor_goals")
STEPS=1000


class Log:
    def __init__(self,env):
        self.env=env
        self.h=config(env)
        if env=="pointmaze":
            with np.load(PM) as a:
                self.obs=a["observations"].astype(np.float32)
                acts=a["actions"].astype(np.float32)
                raw=a["terminals"].astype(np.float32)
            self.data_sha=digest(PM)
        else:
            self.obs=np.load(PW/"observations.npy",mmap_mode="r")
            acts=np.load(PW/"actions.npy").astype(np.int32)
            raw=np.load(PW/"terminals.npy").astype(np.float32)
            self.data_sha=read(PW.parent/"manifest.json")["archive_sha256"]
        self.actions=acts
        self.ids=np.flatnonzero(raw==0)
        assert len(self.ids)==1_000_000 and raw[-1] and len(acts)==len(self.obs)==len(raw)
        # Official compact data fields. Gather images after the same GCDataset
        # sampling operation; observation indices are never passed to a network.
        records=Dataset.create(observations=np.arange(len(raw),dtype=np.int32),actions=acts,
            valids=1.-raw,terminals=np.minimum(raw+np.r_[raw[1:],np.float32(1)],1.))
        self.gc=GCDataset(records,self.h)
        np.testing.assert_array_equal(self.gc.dataset.valid_idxs,self.ids)

    def draw(self,h):
        batch=self.gc.sample(self.h["batch_size"])
        idx=batch["observations"]
        assert np.array_equal(idx+1,batch["next_observations"])
        for k in (*FIELDS,"actions"):
            h.update(batch[k].tobytes())
        return batch

    def gather(self,batch):
        return dict(actions=batch["actions"],**{key:self.obs[batch[key]] for key in FIELDS})

    def initial(self,mode,seed):
        a=self.actions[:1].copy()
        if self.env=="powderworld":
            a[0]=self.actions.max()
        return make(self.env,mode,seed,self.obs[:1],a)


def tree_hash(tree):
    h=hashlib.sha256()
    for a in jax.tree_util.tree_leaves(tree):
        v=np.asarray(a)
        h.update(str((v.dtype,v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def identical(a,b):
    assert jax.tree_util.tree_structure(a)==jax.tree_util.tree_structure(b)
    for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(x,y)


def unit_test(env):
    log=Log(env)
    np.random.seed(0)
    batch=log.gather(log.draw(hashlib.sha256()))
    # A smaller slice is enough to test the total gradients, including actor and dynamics.
    batch={k:a[:4] for k,a in batch.items()}
    d=jnp.array([.1,1.,1.1,1.41,2.5],dtype=jnp.float32)
    for mode in METHODS:
        risk=local_loss(d,.05,mode)
        expected=statistics(np.maximum(np.asarray(d)-1,0),.05,mode)["own"]
        np.testing.assert_allclose(risk,expected,rtol=2e-6)
        fn=jax.grad(lambda u:local_loss(u,.05,mode))
        np.testing.assert_array_equal(fn(jnp.zeros_like(d)),jnp.zeros_like(d))
        grad=np.array(fn(d))
        x=np.maximum(np.array(d)-1,0)
        target=2*x/len(d)
        if mode=="l4":
            target*=x*x/expected
        if mode=="bt4":
            target*=np.where(x*x>.05,4.,1.)
        np.testing.assert_allclose(grad,target,rtol=2e-6)
    base=log.initial("qrl",0)
    copy=log.initial("bt1",0)
    identical(base.network.params,copy.network.params)
    grad=jax.jit(jax.value_and_grad(lambda p:base.total_loss(batch,p,rng=base.rng)[0]))
    alt=jax.jit(jax.value_and_grad(lambda p:copy.total_loss(batch,p,rng=copy.rng)[0]))
    a=grad(base.network.params)
    b=alt(copy.network.params)
    identical(a,b)
    info=dict(initial=tree_hash(base.network.params),full_gradient=tree_hash(a[1]),
        total=float(a[0]),kappa1_exact=True,local_gradients=True,source=digest(HERE/"agent.py"),pin=PIN)
    print(info,flush=True)
    save(OUT/env/"unit.json",info)


@jax.jit
def distances(agent,x,y):
    return agent.network.select("value")(x,y)


def probe(log,agent,mode,folder):
    rng=np.random.default_rng(58177)
    n=16384 if log.env=="pointmaze" else 4096
    idx=rng.choice(log.ids,n)
    q=rng.choice(log.ids,n)
    size=log.h["batch_size"]
    scores=[]
    for i in range(0,n,size):
        r=idx[i:i+size]
        destinations=q[i:i+size]
        scores.append(np.stack([np.asarray(distances(agent,log.obs[r],log.obs[other])) for other in (r+1,destinations)]))
    edge,far=np.concatenate(scores,axis=1)
    assert np.isfinite(edge).all() and np.isfinite(far).all()
    np.savez_compressed(folder/"probe.npz",indices=idx,goals=q,local=edge,push=far)
    item=statistics(np.maximum(edge-1.,0),log.h["eps"],mode)
    item.update(edge_mean=edge.mean(),random_goal_mean=far.mean(),n=n,
        quantiles=np.quantile(edge,[.5,.95,.99,1.]),index_hash=tree_hash((idx,q)))
    return item


def folder_for(env,seed,mode):
    return OUT/env/f"seed{seed}"/mode


def train(env,seed,mode):
    log=Log(env)
    start=time.monotonic()
    folder=folder_for(env,seed,mode)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"result.json").exists():
        raise FileExistsError(folder)
    np.random.seed(seed)
    agent=log.initial(mode,seed)
    init=tree_hash(agent.network.params)
    test=read(OUT/env/"unit.json")
    assert test["source"]==digest(HERE/"agent.py") and test["kappa1_exact"] and test["pin"]==PIN
    if seed==0:
        assert init==test["initial"]
    stream=hashlib.sha256()
    begin=0
    history=[]
    path=folder/"state.msgpack"
    meta=dict(env=env,method=mode,seed=seed,initial=init,config=log.h,steps=STEPS,observations=len(log.obs),
        records=len(log.ids),data_sha=log.data_sha,pin=PIN,upstream=digest(UPSTREAM/"impls/agents/qrl.py"),
        trainer=digest(HERE/"bench.py"),loss=digest(HERE/"agent.py"),backend=jax.default_backend())
    if (folder/"checkpoint.json").exists():
        state=read(folder/"checkpoint.json")
        assert state["sha256"]==digest(path) and state["trainer"]==meta["trainer"] and state["initial"]==init
        agent=fs.from_bytes(agent,path.read_bytes())
        begin=state["step"]
        history=state["history"]
        for _ in range(begin):
            log.draw(stream)
        assert stream.hexdigest()==state["batches"]
    save(folder/"run.json",meta)
    print("Training",env,mode,init[:10],"from",begin,flush=True)
    interval=[]
    for step in range(begin+1,STEPS+1):
        batch=log.gather(log.draw(stream))
        agent,stats=agent.update(batch)
        interval.append(stats)
        if step in (1,10) or step%50==0:
            metrics={k:float(np.mean(np.asarray([v[k] for v in interval]))) for k in stats}
            assert np.isfinite(list(metrics.values())).all()
            interval.clear()
            t=time.monotonic()-start
            history.append(dict(step=step,seconds=t,metrics=metrics))
            save(folder/"progress.json",history)
            print(env,mode,step,"risk=%.5g lam=%.4g mean_d=%.3f %.1fs"%(
                metrics["value/d_pos_loss"],metrics["value/lam"],metrics["value/d_neg_mean"],t),flush=True)
        if step%250==0:
            tmp=path.with_suffix(".tmp")
            tmp.write_bytes(fs.to_bytes(agent))
            tmp.replace(path)
            save(folder/"checkpoint.json",dict(sha256=digest(path),step=step,batches=stream.hexdigest(),
                history=history,initial=init,trainer=meta["trainer"]))
    assert int(agent.network.step)==STEPS+1
    restored=fs.from_bytes(log.initial(mode,seed),path.read_bytes())
    identical(restored.network.params,agent.network.params)
    final=tree_hash(restored.network.params)
    assert final!=init
    result=dict(**meta,final=final,batches=stream.hexdigest(),history=history,sha256=digest(path),
        probe=probe(log,restored,mode,folder),multiplier=float(restored.network.select("lam")()),
        reloaded=True,elapsed=time.monotonic()-start)
    save(folder/"result.json",result)
    print("Saved",env,mode,result["probe"],flush=True)


def restore(env,seed,mode):
    folder=folder_for(env,seed,mode)
    meta=read(folder/"result.json")
    log=Log(env)
    assert meta["sha256"]==digest(folder/"state.msgpack") and meta["loss"]==digest(HERE/"agent.py")
    agent=fs.from_bytes(log.initial(mode,seed),(folder/"state.msgpack").read_bytes())
    assert tree_hash(agent.network.params)==meta["final"]
    return folder,agent


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("env",choices=("pointmaze","powderworld"))
    parser.add_argument("mode",choices=(*METHODS,"test"))
    parser.add_argument("--seed",type=int,default=0)
    a=parser.parse_args()
    if a.mode=="test":
        unit_test(a.env)
    else:
        train(a.env,a.seed,a.mode)
