"""Only reparameterize the first layer of the critic. The actor sees raw data."""
import argparse
import fcntl
import hashlib
import json
import time
import os
from pathlib import Path

from .train import (P8, PILOT, OUT, read, save, Log, tree_hash, fs, savepoint, digest, np, jax, jnp,
                    checkpoint_files)
from .repair import Capped
from .assess import evaluate


def physical(params,center,scale,shift):
    value=params['modules_value']
    phi=value['phi']
    first=phi['Dense_0']
    w=first['kernel']/scale
    b=first['bias']+shift-center@w
    layer=dict(kernel=w,bias=b)
    return dict(params,modules_value=dict(value,phi=dict(phi,Dense_0=layer)))


def run(target,name='lift32',require_resume=False,external_eval=False):
    root=OUT/name
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _run(target,name,require_resume,external_eval)


def _run(target,name,require_resume,external_eval):
    from .train import Raw32
    cls = Capped if name=='lift32' else Raw32
    root=OUT/name
    log=Log('pointmaze')
    assert log.h['batch_size']==256
    np.random.seed(0)
    base=cls.create(0,log.obs[:1],log.actions[:1].copy(),log.h)
    raw=base.network.params
    x=log.obs[log.ids].astype(np.float64)
    mu=x.mean(0)
    center=jnp.asarray(mu,dtype='f')
    scale=float(np.sqrt(np.mean((x-mu)**2)))
    phi=raw['modules_value']['phi']['Dense_0']
    shift=jax.random.normal(jax.random.PRNGKey(4267),phi['bias'].shape)*jnp.sqrt(jnp.mean(phi['kernel']**2)*2)

    def transform(params):
        return physical(params,center,scale,shift)

    def effective(agent):
        return agent.replace(network=agent.network.replace(params=transform(agent.network.params)))

    @jax.jit
    def advance(agent,batch):
        new_rng,rng=jax.random.split(agent.rng)
        model=effective(agent)
        def loss_fn(gp):
            return model.total_loss(batch,transform(gp),rng=rng)
        network,info=agent.network.apply_loss_fn(loss_fn=loss_fn)
        return agent.replace(network=network,rng=new_rng),info

    ref=read(P8/'model.json')
    assert tree_hash(raw)==ref['initial'] and log.data_sha==ref['data_sha']
    manifest=dict(name=name,initial=tree_hash(transform(raw)),raw_initial=ref['initial'],
                  data_sha=log.data_sha,config=log.h,seed=0,source=digest(Path(__file__)),
                  shift_seed=4267,center=mu,scale=scale,
                  state_note='state.msgpack has physical weights for evaluation. Resume using raw.msgpack only.')
    stream=hashlib.sha256()
    agent=base
    start=0
    folders=checkpoint_files(root)
    if require_resume and not folders:
        raise FileNotFoundError(f'No checkpoint to resume in {root}')
    if folders:
        path=folders[-1].parent
        old=read(path/'model.json')
        compatible={manifest['source'],'f05cbac7cad8842d2bcccbfad3e790761a6ba254cba67a935a23fe04021d9b0c'}
        if name=='lift32':
            compatible.add('214ec888a8974212ff81bc4c3d7da84ae19870d1fa2fdafba6af8a24966d6643')  # before adding the raw-power control
        assert old['steps']==int(path.name[1:]) and old['source'] in compatible
        current=json.loads(json.dumps(manifest,default=lambda v:v.tolist()))
        assert all(old[k]==current[k] for k in ('name','initial','data_sha','config','seed','shift_seed','center','scale'))
        assert old['raw_sha']==digest(path/'raw.msgpack')
        start=old['steps']
        agent=fs.from_bytes(base,(path/'raw.msgpack').read_bytes())
        assert int(agent.network.opt_state[0].count)==start
        assert tree_hash(effective(agent).network.params)==old['final']
        for _ in range(start):
            log.draw(stream)
        assert stream.hexdigest()==old['batches']
        print(name,'resume',start,'target',target,'batch',log.h['batch_size'],'pid',os.getpid(),
              'Adam, weights and batches verified',stream.hexdigest(),flush=True)
    if start>=target:
        return
    t=time.monotonic()
    for step in range(start+1,target+1):
        agent,stats=advance(agent,log.gather(log.draw(stream)))
        if step==start+1 or step%50==0 or step==target:
            m={k:float(v) for k,v in stats.items()}
            assert np.isfinite(list(m.values())).all()
            info=dict(name=name,pid=os.getpid(),step=step,target=target,metrics=m,phase='training',
                      seconds=time.monotonic()-t)
            save(root/'progress.json',info)
            with (root/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(info)+'\n')
            print(step,round(info['seconds'],2),'D',m['value/d_neg_mean'],'maxedge',m['value/d_pos_max'],
                  'actor',m['actor/mse'],flush=True)
        if step in (1000,3000,7500,target) or step%5000==0:
            dest=root/f's{step:05d}'
            dest.mkdir(exist_ok=True)
            assert int(agent.network.opt_state[0].count)==step
            part=dest/'raw.part'
            part.write_bytes(fs.to_bytes(agent))
            part.replace(dest/'raw.msgpack')
            ref_path=OUT/'cap32'/f's{step:05d}'/'model.json'
            if ref_path.exists():
                assert stream.hexdigest()==read(ref_path)['batches']
            savepoint(dest,effective(agent),dict(**manifest,batches=stream.hexdigest(),steps=step,
                                              raw_sha=digest(dest/'raw.msgpack')))
    if not external_eval:
        evaluate(name,target)
    save(root/'progress.json',dict(info,phase='completed'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--name',choices=('lift32','loglift32'),default='lift32')
    p.add_argument('--require-resume',action='store_true')
    p.add_argument('--external-eval',action='store_true',help='Use a separate fixed-bank evaluation worker.')
    args=p.parse_args()
    run(args.steps,args.name,args.require_resume,args.external_eval)
