"""One seed paired comparison. Atomic rolling checkpoints include both replay RNGs."""
from . import HERE,OLD,OUT
from .model import PanelReplay,Log,create,np,WARM
from experiments.ar_qrl.common import read,save,digest
from experiments.ar_qrl.train import (directory,restore,fs,tree_hash,identical,jax,UPSTREAM,PIN)
from pathlib import Path
import argparse
import hashlib
import time
import json


# The first run saved a complete optimizer state before the result exporter
# reused "warmup" for both a step count and a hash. Only that export changed.
PRE_EXPORT_FIX = "d8ad8734a37f2058eaeae29d9b648f0461ce6b56d0c74c676cd1be0728aceac6"


def record_snapshot(dest,agent,replay,record):
    # Alternate slots leave the previous complete checkpoint usable on interruption.
    step = record["step"]
    tag = "" if step==record["meta"]["steps"] else f"save{(step//250)%2}_"
    state = dest/(tag+"state.msgpack")
    weights = dest/(tag+"replay.npz")
    temp = state.with_suffix(".tmp")
    temp.write_bytes(fs.to_bytes(agent))
    temp.replace(state)
    replay.write(weights)
    record.update(sha256=digest(state),replay_sha=digest(weights),slot=tag,hashes=replay.hashes())
    save(dest/"checkpoint.json",record)
    return record


def train(env,mode,steps=3000):
    seed = 0
    dest = directory(env,seed,mode,steps)
    dest.mkdir(exist_ok=True,parents=True)
    log = Log(env)
    if (dest/"result.json").exists():
        restore(log,seed,mode,steps)
        return
    test = read(OUT/env/"test.json")
    upstream = HERE.parent/"ar_qrl"
    archive = read(OLD/env/"seed0/qrl/step_03000/result.json")
    np.random.seed(seed)
    agent = create(log,seed,mode)
    replay = PanelReplay(log,seed,mode=="ar")
    init = tree_hash(agent.network.params)
    assert test["paired"] and test["reload"] and init==test["init"]==archive["initial"]
    sources = {f.name:digest(f) for f in [HERE/"train.py",HERE/"model.py",upstream/"agent.py",
               upstream/"common.py",upstream/"panel.py",HERE.parent/"qrl_budget_transfer/bench.py"]}
    meta = dict(env=env,seed=seed,method=mode,steps=steps,config=log.h,initial=init,data_sha=log.data_sha,
                upstream=digest(UPSTREAM/"impls/agents/qrl.py"),pin=PIN,sources=sources,backend=jax.default_backend(),
                warmup=WARM,rows=1024,block=replay.block,panels=replay.panels)
    meta = json.loads(json.dumps(meta))
    assert all(meta[k]==archive[k] for k in ("initial","config","upstream","data_sha","pin"))
    src = dest if (dest/"checkpoint.json").exists() else (directory(env,seed,mode,3000) if steps==10000 else None)
    stream = hashlib.sha256()
    warmup = ""
    begin = 0
    history = []
    if src:
        rec = read(src/"checkpoint.json")
        expected = dict(meta,steps=steps if src==dest else 3000)
        if rec["meta"]["sources"]["train.py"]==PRE_EXPORT_FIX:
            assert rec["step"]==expected["steps"]==3000
            expected = dict(expected,sources={**expected["sources"],"train.py":PRE_EXPORT_FIX})
        assert rec["meta"]==expected
        state = src/(rec["slot"]+"state.msgpack")
        weights = src/(rec["slot"]+"replay.npz")
        assert rec["sha256"]==digest(state) and rec["replay_sha"]==digest(weights)
        agent = fs.from_bytes(agent,state.read_bytes())
        replay.recover(weights,rec["hashes"])
        history,begin,warmup = rec["history"],rec["step"],rec["warmup"]
        assert int(agent.network.step)==begin+1
        if src!=dest:
            assert begin==3000 and rec["sha256"]==read(src/"result.json")["sha256"]
        for _ in range(begin):
            log.draw(stream)
        assert rec["batches"]==stream.hexdigest()
    if begin!=steps:
        save(dest/"run.json",dict(**meta,start=begin))
    print("start",env,mode,begin,steps,flush=True)
    start = time.monotonic()
    elapsed = history[-1]["seconds"] if history else 0.
    buffer = []
    for step in range(begin+1,steps+1):
        raw = log.draw(stream)
        agent,info,diagnostics = replay.step(agent,raw,step)
        item = {key:float(info[key]) for key in ("value/scale","value/d_neg_mean","actor/actor_loss","grad/norm")}
        item.update(diagnostics)
        if not np.isfinite(list(item.values())).all():
            raise FloatingPointError((step,item))
        buffer.append(item)
        if step==WARM:
            warmup = tree_hash((agent.network.params,agent.network.opt_state,agent.rng))
        if step==3000:
            assert stream.hexdigest()==archive["batches"]
        if step in (1,10,51) or step%50==0:
            agg = {k:float(np.mean([x[k] for x in buffer])) for k in item}
            err = max(abs(x.get("risk",.05)-.05) for x in buffer)
            row = dict(step=step,n=len(buffer),seconds=time.monotonic()-start+elapsed,metrics=agg,
                max_risk_error=err,max_grad=max(x["grad/norm"] for x in buffer),
                scale_range=[min(x["value/scale"] for x in buffer),max(x["value/scale"] for x in buffer)],
                panel=replay.diag,**replay.hashes())
            history.append(row)
            buffer.clear()
            save(dest/"progress.json",history)
            print(env,mode,step,"scale %.5g D %.4g active %.2f Rerr %.1e %.1fs"%
                 (agg["value/scale"],agg["value/d_neg_mean"],agg.get("active",0),err,row["seconds"]),flush=True)
        if step%250==0:
            rec = record_snapshot(dest,agent,replay,dict(meta=meta,step=step,batches=stream.hexdigest(),
                                  warmup=warmup,history=history))
    path = dest/"state.msgpack"
    again = fs.from_bytes(create(log,seed,mode),path.read_bytes())
    identical(agent.network.params,again.network.params)
    identical(agent.network.opt_state,again.network.opt_state)
    assert int(again.network.step)==steps+1
    final = tree_hash(again.network.params)
    assert init!=final
    fresh = PanelReplay(log,seed,mode=="ar")
    fresh.recover(dest/"replay.npz",rec["hashes"])
    scale,risk = fresh.scale(again,steps)
    assert abs(risk-.05)<1.e-7
    result = dict(**meta,final=final,reloaded=True,scale=scale,endpoint_risk=risk,
                  batches=rec["batches"],sha256=digest(path),warmup_hash=warmup,hashes=replay.hashes(),
                  fit_sha=rec["meta"]["sources"]["train.py"],elapsed=history[-1]["seconds"],
                  start=read(dest/"run.json")["start"],exported_from_checkpoint=begin==steps)
    save(dest/"result.json",result)
    print("saved",env,mode,steps,"scale",scale,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env",choices=("pointmaze","powderworld"))
    p.add_argument("mode",choices=("ar","fixed"))
    p.add_argument("--steps",type=int,choices=(3000,10000),default=3000)
    args = p.parse_args()
    train(args.env,args.mode,args.steps)

