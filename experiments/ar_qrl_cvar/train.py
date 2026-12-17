"""Paired OGBench runs. One job per destination, no changes to the panel implementation."""
from . import OUT, PANEL, HERE
from .risk import calibrated, np, CAP
from experiments.ar_qrl_panel.model import PanelReplay, Log, create, WARM
from experiments.ar_qrl_panel.train import record_snapshot
from experiments.ar_qrl.train import directory, tree_hash, fs, digest, identical, read, save, jax, UPSTREAM, PIN
import argparse
import time
import hashlib
import json


class CurrentTail(PanelReplay):
    def __init__(self,log,seed):
        super().__init__(log,seed,False)

    def prepare(self,agent,raw,step):
        if step<=WARM:
            return super().prepare(agent,raw,step)
        self.insert(agent,raw,step)
        batch=self.log.gather(raw)
        ids,_=self.contents(step)
        y=self.forward(agent,ids)
        a,u,q,r=calibrated(y,budget=self.log.h["eps"])
        ix=np.flatnonzero(r>0)
        n=len(ix)
        if n<=self.n:
            w=np.pad(r[ix],(0,self.n-n))
            ix=np.pad(ix,(0,self.n-n),mode="edge")
        else:
            # Only needed for fractional ties at the cutoff or a smaller batch.
            rnd=np.random.default_rng(np.random.SeedSequence([self.seed,45319,step]))
            c=np.cumsum(r[ix])
            c[-1]=1.
            ix=ix[np.searchsorted(c,(np.arange(self.n)+rnd.random(self.n))/self.n,side="right")]
            w=np.full(self.n,1./self.n)
        sel=ids[ix]
        for key,x,dt in [("chain",ids,"<i4"),("weight_chain",q,"<f8"),("back_chain",sel,"<i4")]:
            setattr(self,key,hashlib.sha256(getattr(self,key)+x.astype(dt).tobytes()).digest())
        batch.update(local_s=self.log.obs[sel],local_next=self.log.obs[sel+1],panel_a=np.float32(a),
                     panel_denom=np.float32(r@y),panel_weight=w.astype("f"))
        z=np.maximum(y*float(batch["panel_a"])-1.,0.)**2
        return batch,dict(risk=float(q@z),r2=float(z.mean()),active=n,unique=len(np.unique(sel[w>0])),
                          exact=int(n<=self.n),qess=1/(len(q)*(q@q)),pull_ess=1/(r@r),degenerate=0,
                          fresh_mass=float(q[:512].sum()),pull_max=float(r.max()))

    def scale(self,agent,step):
        ids,_=self.contents(step)
        a,u,q,r=calibrated(self.forward(agent,ids),budget=self.log.h["eps"])
        return a,float(q@(u*u))


def train(log,mode,seed,end):
    env=log.env
    dest=directory(env,seed,mode,end)
    assert OUT in dest.parents and read(OUT/"test.json")["passed"]
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"result.json").exists():
        assert digest(dest/"state.msgpack")==read(dest/"result.json")["sha256"]
        return
    np.random.seed(seed)
    agent=create(log,seed,"ar")
    replay=CurrentTail(log,seed) if mode=="cvar" else PanelReplay(log,seed,mode=="ar")
    paths=[HERE/"train.py",HERE/"risk.py",HERE.parent/"ar_qrl_panel/model.py",HERE.parent/"ar_qrl/agent.py",
           HERE.parent/"ar_qrl/panel.py",HERE.parent/"ar_qrl/common.py",HERE.parent/"qrl_budget_transfer/bench.py"]
    meta=dict(env=env,seed=seed,method=mode,steps=end,config=log.h,initial=tree_hash(agent.network.params),
              data_sha=log.data_sha,upstream=digest(UPSTREAM/"impls/agents/qrl.py"),pin=PIN,rows=1024,
              sources={str(x.relative_to(HERE.parent)):digest(x) for x in paths},cap=CAP if mode=="cvar" else None)
    meta=json.loads(json.dumps(meta))
    ref=None
    if seed==0:
        src=PANEL/env/"seed0"/"fixed"/f"step_{end:05d}"
        if (src/"result.json").exists():
            ref=read(src/"result.json")
            for k in ("config","data_sha","pin","initial","upstream"):
                assert meta[k]==ref[k],k
            ref_chain={x["step"]:x["chain"] for x in read(src/"progress.json")}
    history=[]
    warm=""
    stream=hashlib.sha256()
    start=0
    src=dest if (dest/"checkpoint.json").exists() else (directory(env,seed,mode,3000) if end==10000 else None)
    if src:
        rec=read(src/"checkpoint.json")
        start=rec["step"]
        assert rec["meta"]==dict(meta,steps=end if src==dest else 3000)
        assert src==dest or start==3000
        state=src/(rec["slot"]+"state.msgpack")
        pool=src/(rec["slot"]+"replay.npz")
        assert digest(state)==rec["sha256"] and digest(pool)==rec["replay_sha"]
        agent=fs.from_bytes(agent,state.read_bytes())
        replay.recover(pool,rec["hashes"])
        history,warm=rec["history"],rec["warmup"]
        for _ in range(start):
            log.draw(stream)
        assert rec["batches"]==stream.hexdigest() and int(agent.network.step)==start+1
    print(env,seed,mode,start,"->",end,flush=True)
    save(dest/"run.json",meta)
    buf=[]
    t0=time.monotonic()-(history[-1]["seconds"] if history else 0.)
    for i in range(start+1,end+1):
        raw=log.draw(stream)
        agent,info,aux=replay.step(agent,raw,i)
        item={key:float(info[key]) for key in ("value/scale","value/d_neg_mean","actor/actor_loss","grad/norm")}
        item.update(aux)
        if not np.isfinite(list(item.values())).all() or abs(item.get("risk",.05)-.05)>1.e-5:
            raise FloatingPointError((i,item))
        buf.append(item)
        if i==WARM:
            warm=tree_hash((agent.network.params,agent.network.opt_state,agent.rng))
            if ref:
                assert warm==ref["warmup_hash"]
        if i in (1,10,51) or i%50==0:
            avg={k:float(np.mean([r[k] for r in buf])) for k in item}
            record=dict(step=i,n=len(buf),seconds=time.monotonic()-t0,metrics=avg,
                        max_grad=max(r["grad/norm"] for r in buf),
                        max_risk_error=max(abs(r.get("risk",.05)-.05) for r in buf),**replay.hashes())
            if ref:
                assert record["chain"]==ref_chain[i],i
            history.append(record)
            buf.clear()
            save(dest/"progress.json",history)
            print(i,"R2 %.5f D %.3f time %.1f"%(avg.get("r2",0.),avg["value/d_neg_mean"],record["seconds"]),flush=True)
        if i%250==0:
            rec=record_snapshot(dest,agent,replay,dict(meta=meta,step=i,batches=stream.hexdigest(),warmup=warm,history=history))
    if ref:
        assert stream.hexdigest()==ref["batches"] and rec["hashes"]["chain"]==ref["hashes"]["chain"]
    reloaded=fs.from_bytes(agent,(dest/"state.msgpack").read_bytes())
    identical(reloaded.network.params,agent.network.params)
    identical(reloaded.network.opt_state,agent.network.opt_state)
    a,risk=replay.scale(reloaded,end)
    assert abs(risk-.05)<1.e-7 and int(reloaded.network.step)==end+1
    save(dest/"result.json",dict(**meta,final=tree_hash(agent.network.params),scale=a,endpoint_risk=risk,
         batches=stream.hexdigest(),warmup_hash=warm,sha256=rec["sha256"],hashes=replay.hashes(),elapsed=history[-1]["seconds"]))
    print("saved",dest,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--method",choices=("cvar","ar","fixed"),default="cvar")
    ap.add_argument("--steps",type=int,choices=(3000,10000),default=10000)
    args=ap.parse_args()
    log=Log("pointmaze")
    train(log,args.method,args.seed,3000)
    if args.steps==10000:
        train(log,args.method,args.seed,10000)
