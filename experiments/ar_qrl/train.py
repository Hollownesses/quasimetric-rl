"""Pinned official training with resumable paired RNG and Adam states."""
from .common import OUT, PREV, HERE, save, read, digest, np
from experiments.qrl_budget_transfer.bench import (
    Log, UPSTREAM, PIN, tree_hash, identical, fs, distances, jax)
import argparse
import hashlib
import json
import time

ENVS = ("pointmaze","powderworld")
MODES = ("qrl","l4","fixed","ar")
PROFILED = ("fixed","ar")


def directory(env,seed,mode,steps):
    return OUT/env/f"seed{seed}"/mode/f"step_{steps:05d}"


def create(log,seed,mode):
    if mode in PROFILED:
        from .agent import create_agent
        return create_agent(log,seed)
    return log.initial(mode,seed)


def restore(log,seed,mode,steps):
    loc = directory(log.env,seed,mode,steps)
    info = read(loc/"result.json")
    assert info["sha256"]==digest(loc/"state.msgpack")
    agent = fs.from_bytes(create(log,seed,mode),(loc/"state.msgpack").read_bytes())
    assert tree_hash(agent.network.params)==info["final"] and int(agent.network.step)==steps+1
    return agent,info


def train(log,seed,mode,steps):
    env = log.env
    dest = directory(env,seed,mode,steps)
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/"state.msgpack"
    if (dest/"result.json").exists():
        restore(log,seed,mode,steps)
        return
    np.random.seed(seed)
    agent = create(log,seed,mode)
    init = tree_hash(agent.network.params)
    reference = PREV/env/f"seed{seed}"/"qrl"
    if seed==0:
        assert init == read(reference/"result.json")["initial"]
    prof = mode in PROFILED
    replay = None
    if prof:
        from .agent import Replay
        replay = Replay(log,seed,mode=="ar")
    meta = dict(env=env,seed=seed,method=mode,steps=steps,initial=init,pin=PIN,
        data_sha=log.data_sha,config=log.h,backend=jax.default_backend(),
        upstream=digest(UPSTREAM/"impls/agents/qrl.py"),trainer=digest(HERE/"train.py"),
        agent=digest(HERE/"agent.py") if prof else None,common=digest(HERE/"common.py"))
    meta = json.loads(json.dumps(meta))
    stream = hashlib.sha256()
    history = []
    begin = 0
    src = None
    if (dest/"checkpoint.json").exists():
        src,record = dest,read(dest/"checkpoint.json")
        assert record["meta"]==meta
    elif steps==10000:
        src = directory(env,seed,mode,3000)
        record = read(src/"checkpoint.json")
        assert record["meta"]==dict(meta,steps=3000) and record["step"]==3000
    elif not prof and seed==0 and steps>=1000:
        src = PREV/env/f"seed{seed}"/mode
        record = read(src/"checkpoint.json")
        m = read(src/"result.json")
        assert all(m[key]==meta[key] for key in ("initial","env","seed","method","data_sha","pin","config","upstream"))
        assert record["step"]==1000 and m["sha256"]==record["sha256"]
        assert m["loss"]==digest(HERE.parent/"qrl_budget_transfer/agent.py")
    if src:
        assert record["sha256"]==digest(src/"state.msgpack")
        agent = fs.from_bytes(agent,(src/"state.msgpack").read_bytes())
        begin = record["step"]
        history = record["history"]
        assert int(agent.network.step)==begin+1
        if prof:
            assert digest(src/"replay.npz")==record["replay_sha"]
            replay.load(src/"replay.npz")
        for _ in range(begin):
            log.draw(stream)
        assert stream.hexdigest()==record["batches"]
    save(dest/"run.json",dict(**meta,start=begin,source=str(src)))
    chunk = []
    print("start",env,mode,begin,"->",steps,flush=True)
    t0 = time.monotonic()
    for i in range(begin+1,steps+1):
        raw = log.draw(stream)
        batch = log.gather(raw)
        if prof:
            replay.attach(agent,raw,batch,i)
        agent,stats = agent.update(batch)
        chunk.append(stats)
        if i in (1,10) or i%50==0 or i==steps:
            metrics = {k:float(np.mean(np.asarray([v[k] for v in chunk]))) for k in stats}
            if not np.isfinite(list(metrics.values())).all():
                raise FloatingPointError((i,metrics))
            chunk.clear()
            elapsed = time.monotonic()-t0
            history.append(dict(step=i,metrics=metrics,seconds=elapsed,
                                  panel=replay.diag if prof else {}))
            save(dest/"progress.json",history)
            print(env,mode,i,"R %.5f a %.4f D %.3f %.1fs" % (
                metrics["value/d_pos_loss"],metrics.get("value/scale",1),metrics["value/d_neg_mean"],elapsed),flush=True)
        if i==1000 and seed==0:
            assert stream.hexdigest()==read(reference/"result.json")["batches"]
        if i%250==0 or i==steps:
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(fs.to_bytes(agent))
            tmp.replace(path)
            if prof:
                replay.write(dest/"replay.npz")
            record = dict(meta=meta,step=i,history=history,batches=stream.hexdigest(),
                          sha256=digest(path),replay_sha=digest(dest/"replay.npz") if prof else None)
            save(dest/"checkpoint.json",record)
    terminal = fs.from_bytes(create(log,seed,mode),path.read_bytes())
    identical(agent.network.params,terminal.network.params)
    identical(agent.network.opt_state,terminal.network.opt_state)
    assert int(terminal.network.step)==steps+1
    final = tree_hash(terminal.network.params)
    assert final!=init
    scale = replay.endpoint_scale(terminal) if prof else 1.
    result = dict(**meta,final=final,sha256=digest(path),reloaded=True,batches=stream.hexdigest(),
                  start=begin,scale=scale,elapsed=time.monotonic()-t0)
    save(dest/"result.json",result)
    print("saved",env,mode,steps,scale,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("env",choices=ENVS)
    ap.add_argument("methods",nargs="+",choices=MODES)
    ap.add_argument("--steps",type=int,default=3000)
    ap.add_argument("--seed",type=int,default=0)
    args = ap.parse_args()
    data = Log(args.env)
    for method in args.methods:
        train(data,args.seed,method,args.steps)

