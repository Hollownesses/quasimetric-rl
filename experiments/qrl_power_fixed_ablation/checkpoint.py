"""One atomic checkpoint for all four arms, including a single data RNG."""
from pathlib import Path
from hashlib import sha256
import tempfile
import freeze as f
from kernel import fs, tree_hash, digest, read, jax
from state import finite, restore, sampler, put, write, MILESTONES, stream_at
from variants import ARMS

HERE=f.HERE
ROOT=HERE/'run'
POINTS=(3000,*range(5000,100001,5000))


def identity(info):
    return dict(seed=f.SEED,steps=f.TARGET,schedule=info['digest'],batch=256,
                data=f.SOURCE['identity']['data'],raw=f.SOURCE['identity']['raw'],
                initial=f.SOURCE['identity']['initial'],bank=f.SOURCE['bank'],
                arms={k:list(v) for k,v in ARMS.items()},
                scripts={x:digest(HERE/x) for x in
                         ('variants.py','train.py','freeze.py','checkpoint.py','state.py','evaluate.py')})


def checkpoint(n):
    return ROOT/'checkpoints'/f'step_{n:07d}'


def latest():
    return max((n for n in POINTS if checkpoint(n).is_dir()),default=0)


def save(agents,eff,n,h,identity,trace):
    dest=checkpoint(n)
    assert n in POINTS and not dest.exists()
    dest.parent.mkdir(exist_ok=True,parents=True)
    folder=Path(tempfile.mkdtemp(prefix='.writing_',dir=dest.parent))
    assert read(f.model(n))['batches']==h.hexdigest()
    put(folder/'numpy.json',sampler())
    put(folder/'trace.json',trace)
    items={}
    for name,a in agents.items():
        finite(a,n)
        v=eff(a)
        items[name]=dict(name=name,steps=n,batches=h.hexdigest(),final=tree_hash(v.network.params),
                         raw_tree=tree_hash((a.network.params,a.network.opt_state,a.rng)))
        write(folder/(name+'.raw'),fs.to_bytes(a))
        if n in MILESTONES or n==3000:
            write(folder/(name+'.msgpack'),fs.to_bytes(v))
    record=dict(identity=identity,batches=h.hexdigest(),steps=n,models=items,
                files={p.name:digest(p) for p in sorted(folder.iterdir())})
    put(folder/'model.json',record)
    folder.rename(dest)
    return record


def load(log,proto,eff,n,ident):
    folder=checkpoint(n)
    meta=read(folder/'model.json')
    assert meta['steps']==n and meta['identity']==ident
    assert meta['batches']==read(f.model(n))['batches']
    for fn,v in meta['files'].items():
        assert digest(folder/fn)==v,fn
    a={}
    for name in ARMS:
        ag=jax.device_put(fs.from_bytes(proto,(folder/(name+'.raw')).read_bytes()))
        finite(ag,n)
        tag=meta['models'][name]
        assert tree_hash((ag.network.params,ag.network.opt_state,ag.rng))==tag['raw_tree']
        assert tree_hash(eff(ag).network.params)==tag['final']
        a[name]=ag
    restore(read(folder/'numpy.json'))
    h=stream_at(log,n,meta)
    return a,h,read(folder/'trace.json')


def evaluation_agent(proto,n,name):
    folder=checkpoint(n)
    meta=read(folder/'model.json')
    fn=name+'.msgpack'
    assert meta['steps']==n and digest(folder/fn)==meta['files'][fn]
    a=jax.device_put(fs.from_bytes(proto,(folder/fn).read_bytes()))
    item=meta['models'][name]
    assert tree_hash(a.network.params)==item['final']
    return a,item
