"""PointMaze feedback ablation. All four new arms share one JAX update."""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from .compare10k import RUN, PRIOR, PILOT, NEW, TARGET, MILESTONES, read, save, digest, refresh
from .controller import Controller
from .damped import Damped


def control(name, step, ctl):
    """step is 1-based. Neither open-loop arm consults net outputs or history."""
    if name=='fixed13':
        return 13.,4096.
    if name=='schedule':
        p=2.+11.*min(1.,(step-1)/999.)
        return p,2.**(p-1)
    if name=='adaptive' or name=='damped':
        return ctl.p,ctl.k
    raise ValueError(name)


def status(name,phase,step,**kwargs):
    save(RUN/name/'progress.json',dict(name=name,pid=os.getpid(),phase=phase,step=step,
         target=TARGET,updated=time.time(),**kwargs))


def train(name):
    from .pointmaze import Adaptive,Log,physical,tree_hash,fs,savepoint,np,jax,jnp
    folder=RUN/name
    ref=read(PRIOR/'lift32/s10000/model.json')
    log=Log('pointmaze')
    np.random.seed(0)
    agent=Adaptive.create(0,log.obs[:1],log.actions[:1].copy(),log.h)
    raw=agent.network.params
    x=log.obs[log.ids].astype(np.float64)
    center=jnp.asarray(x.mean(0),dtype='f')
    scale=float(np.sqrt(((x-x.mean(0))**2).mean()))
    layer=raw['modules_value']['phi']['Dense_0']
    shift=jax.random.normal(jax.random.PRNGKey(4267),layer['bias'].shape)*jnp.sqrt((layer['kernel']**2).mean()*2)

    def transform(params):
        return physical(params,center,scale,shift)

    def effective(a):
        return a.replace(network=a.network.replace(params=transform(a.network.params)))

    @jax.jit
    def step(a,b):
        new_rng,rng=jax.random.split(a.rng)
        before=effective(a)
        def loss(g):
            return before.total_loss(b,transform(g),rng=rng)
        network,metrics=a.network.apply_loss_fn(loss_fn=loss)
        after=a.replace(network=network,rng=new_rng)
        value=effective(after).network.select('value')
        obs=b['observations']
        paired=jnp.stack((metrics['value/before'], value(obs,b['next_observations']),
                          metrics['value/query'],value(obs,b['value_goals'])))
        return after,paired,metrics['grad/norm']

    meta=dict(seed=0,name=name,initial=tree_hash(transform(raw)),raw_initial=tree_hash(raw),
              data_sha=log.data_sha,config=json.loads(json.dumps(log.h)),source=digest(Path(__file__)),
              controller_sha=digest(Path(__file__).with_name('controller.py')),
              damped_sha=digest(Path(__file__).with_name('damped.py')),
              pilot_sha=digest(Path(__file__).with_name('pointmaze.py')))
    for key in ('seed','initial','raw_initial','data_sha','config'):
        assert meta[key]==ref[key],key
    assert meta['config']['batch_size']==256
    stream=hashlib.sha256()
    cls=Damped if name=='damped' else Controller
    feedback=name in ('adaptive','damped')
    ctl=cls(local=True,coupled=True) if feedback else None
    start=0
    paths=sorted(folder.glob('s*/model.json'),key=lambda f:int(f.parent.name[1:]))
    prev=paths[-1].parent if paths else (PILOT/'s01000' if name=='adaptive' else None)
    if prev is not None:
        info=read(prev/'model.json')
        for key in ('initial','raw_initial','data_sha','config','seed','name','controller_sha'):
            assert info[key]==meta[key],key
        if paths:
            for key in ('source','pilot_sha','damped_sha'):
                assert info[key]==meta[key],key
        else:
            assert info['steps']==1000 and info['source']==meta['pilot_sha']
        assert digest(prev/'raw.msgpack')==info['raw_sha']
        agent=fs.from_bytes(agent,(prev/'raw.msgpack').read_bytes())
        state=read(prev/'controller.json')
        if feedback:
            ctl=cls(**state)
            assert ctl.local and ctl.coupled and not ctl.window and not ctl.pairs
        else:
            assert state['mode']==name
        start=info['steps']
        assert start==state['steps']==int(agent.network.opt_state[0].count)
        for _ in range(start):
            log.draw(stream)
        assert stream.hexdigest()==info['batches']
        assert tree_hash(transform(agent.network.params))==info['final']
    if start==TARGET:
        return
    print(name,'resume',start,'target',TARGET,'from',prev,'seed 0 batch 256',flush=True)
    status(name,'compiling',start,resume=start)
    launched=time.monotonic()
    for t in range(start+1,TARGET+1):
        p,k=control(name,t,ctl)
        b=log.gather(log.draw(stream))
        b['controller']=np.asarray([p-1.,k],np.float32)
        agent,paired,norm=step(agent,b)
        paired=np.asarray(paired)
        if not np.isfinite(paired).all() or not np.isfinite(float(norm)):
            raise FloatingPointError((name,t))
        if feedback:
            ctl.observe(*paired)
        if t==start+1 or t%25==0:
            summary=dict(resume=start,p=p,K=k,grad=float(norm),mean_D=float(paired[3].mean()),
                         risk=float((np.maximum(paired[1]-1.,0.)**2).mean()),
                         elapsed=time.monotonic()-launched,batches=stream.hexdigest())
            status(name,'training',t,**summary)
            print(t,round(p,4),k,'D',summary['mean_D'],'risk',summary['risk'],
                  'grad',summary['grad'],'elapsed',round(summary['elapsed'],1),flush=True)
            with (folder/'trace.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=t,**summary),allow_nan=False)+'\n')
            if t==start+1 or t%100==0:
                refresh()
        if t in MILESTONES:
            dest=folder/f's{t:05d}'
            dest.mkdir(exist_ok=True)
            assert t==int(agent.network.opt_state[0].count)
            prior=PRIOR/'lift32'/dest.name/'model.json'
            if prior.exists():
                assert read(prior)['batches']==stream.hexdigest()
            state=asdict(ctl) if feedback else dict(mode=name,steps=t)
            assert t==state['steps']
            save(dest/'controller.json',state)
            part=dest/'raw.part'
            part.write_bytes(fs.to_bytes(agent))
            part.replace(dest/'raw.msgpack')
            savepoint(dest,effective(agent),dict(meta,batches=stream.hexdigest(),steps=t,
                      p=p,K=k,raw_sha=digest(dest/'raw.msgpack')))
            assert read(dest/'adam.json')['total']==0


def evaluate(name):
    from .pointmaze import Log,fs,jax,tree_hash
    from experiments.qrl_power_repair.assess import episodes,actor,BANK
    from experiments.qrl_power_repair.probe import audit_agent
    folder=RUN/name/'s10000'
    meta=read(folder/'model.json')
    baseline=read(PRIOR/'qrl/s10000/model.json')
    assert meta['steps']==TARGET and baseline['batches']==meta['batches']
    assert digest(folder/'state.msgpack')==meta['sha256']
    assert read(folder/'adam.json')['total']==0
    log=Log('pointmaze')
    agent=fs.from_bytes(log.initial('qrl',0),(folder/'state.msgpack').read_bytes())
    assert tree_hash(agent.network.params)==meta['final']
    agent=jax.device_put(agent)
    status(name,'evaluating',TARGET)
    refresh()
    if not (folder/'all250.json').exists():
        result=episodes(actor(agent),read(BANK)['cases'])
        save(folder/'all250.json',dict(result,model=meta['final']))
    audit_agent(agent,meta,log,folder,name,TARGET)
    print('evaluated',name,read(folder/'all250.json')['tasks'],flush=True)


def worker(name):
    folder=RUN/name
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            status(name,'loading',0)
            train(name)
            evaluate(name)
            status(name,'completed',TARGET)
            refresh()
        except BaseException:
            old=read(folder/'progress.json')
            status(name,'failed',old['step'],error=traceback.format_exc())
            raise


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('method',choices=NEW)
    worker(cli.parse_args().method)
