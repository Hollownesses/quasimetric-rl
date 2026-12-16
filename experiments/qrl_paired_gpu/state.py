"""One atomically published directory per checkpoint. The raw agent is authoritative."""
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
import json
import os
import tempfile
from kernel import Damped, fs, tree_hash, digest, read, np, jax

MILESTONES=(10000,30000,50000,100000,200000,300000,500000,800000,900000,1000000)


def encode(obj):
    return json.dumps(obj,allow_nan=False,default=lambda x:x.tolist(),sort_keys=True,separators=(',',':')).encode()


def write(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.part')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def put(path,obj):
    write(path,encode(obj)+b'\n')


def sampler():
    alg,x,pos,c,v=np.random.get_state()
    return [alg,x.tolist(),pos,c,v]


def restore(v):
    alg,x,pos,c,v=v
    np.random.set_state((alg,np.asarray(x,np.uint32),pos,c,v))


def controller_state(ctl,n):
    if ctl is None:
        return dict(mode='qrl',steps=n)
    assert ctl.steps==n and not ctl.window and not ctl.pairs and len(ctl.history)==n//100
    return asdict(ctl)


def finite(agent,n):
    assert n==int(agent.network.opt_state[0].count)==int(agent.network.step)-1
    if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(
            (agent.network.params,agent.network.opt_state))):
        raise FloatingPointError(f'Nonfinite model or optimizer at {n}')


def latest(run):
    return max((run/'checkpoints').glob('step_[0-9]*'),default=None)


def commit(run,identity,n,agent,ctl,effective,stream):
    assert n%100==0
    finite(agent,n)
    dest=run/'checkpoints'/f'step_{n:07d}'
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    folder=Path(tempfile.mkdtemp(prefix='.saving-',dir=dest.parent))
    write(folder/'raw.msgpack',fs.to_bytes(agent))
    put(folder/'controller.json',controller_state(ctl,n))
    put(folder/'numpy.json',sampler())
    eff=effective(agent)
    if n in MILESTONES or n==3000:
        write(folder/'state.msgpack',fs.to_bytes(eff))
    record=dict(name=identity['name'],identity=identity,steps=n,final=tree_hash(eff.network.params),
                batches=stream.hexdigest(),raw_tree=tree_hash((agent.network.params,agent.network.opt_state,agent.rng)),
                files={f.name:digest(f) for f in sorted(folder.iterdir())})
    put(folder/'model.json',record)
    folder.rename(dest)
    put(run/'latest.json',dict(step=n,path=str(dest.relative_to(run)),final=record['final']))
    return dest,record


def load(folder,identity,template,effective):
    r=read(folder/'model.json')
    n=r['steps']
    if r['identity']!=identity or folder.name!=f'step_{n:07d}':
        raise ValueError('Unexpected checkpoint or modified experiment')
    for name,h in r['files'].items():
        if digest(folder/name)!=h:
            raise ValueError(f'Corrupt checkpoint file {folder/name}')
    agent=jax.device_put(fs.from_bytes(template,(folder/'raw.msgpack').read_bytes()),jax.devices()[0])
    finite(agent,n)
    assert tree_hash((agent.network.params,agent.network.opt_state,agent.rng))==r['raw_tree']
    assert tree_hash(effective(agent).network.params)==r['final']
    c=read(folder/'controller.json')
    assert c['steps']==n
    if identity['name']=='damped':
        ctl=Damped(**c)
        assert ctl.local and ctl.coupled and ctl.horizon==100 and ctl.stride==1
        assert not ctl.window and not ctl.pairs and len(ctl.history)==n//100
    else:
        assert c['mode']=='qrl'
        ctl=None
    restore(read(folder/'numpy.json'))
    return agent,ctl,r


def stream_at(log,n,r):
    # Preserve the archive's continuous digest to 10k. Chain each 100-step block later.
    if n>=10000:
        return sha256(bytes.fromhex(r['batches']))
    stream=sha256()
    if n:
        saved=sampler()
        np.random.seed(r['identity']['seed'])
        for _ in range(n):
            log.draw(stream)
        assert sampler()==saved and stream.hexdigest()==r['batches']
        restore(saved)
    return stream
