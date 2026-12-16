"""Ordinary OGBench batches, official actor/dynamics and optimizer; seed 0 pilot."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import time
from .controller import Controller
from experiments.qrl_power_repair.train import (
    Log, tree_hash, OUT as PRIOR, save, read, digest, fs, QRLAgent, savepoint, np, jax, jnp)
from experiments.qrl_power_repair.lift import physical
from experiments.qrl_budget_transfer.common import ROOT

OUT=ROOT/'results/qrl_power_adaptive_20261214/pointmaze'


class Adaptive(QRLAgent):
    def value_loss(self,batch,grad_params):
        critic=self.network.select('value')
        x=batch['observations']
        v=critic(x,batch['value_goals'],params=grad_params)
        e=critic(x,batch['next_observations'],params=grad_params)
        m,k=batch['controller']
        radius=jnp.exp(jnp.log(k)/m)
        base=jnp.where(e>radius,radius,e)
        penalty=base**(m+1)/(m+1)+k*jax.nn.relu(e-radius)
        loss=penalty.mean()+(100*jax.nn.softplus(5-v/100)).mean()
        return loss,dict(loss=loss,before=e,query=v)


def run(n):
    if n<=0 or n%100:
        raise ValueError('Save at a complete control window')
    OUT.mkdir(parents=True,exist_ok=True)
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

    prev=read(PRIOR/'lift32/s01000/model.json')
    meta=dict(seed=0,name='adaptive',initial=tree_hash(transform(raw)),raw_initial=tree_hash(raw),
              data_sha=log.data_sha,config=log.h,source=digest(Path(__file__)),
              controller_sha=digest(Path(__file__).with_name('controller.py')))
    for key in ('initial','raw_initial','data_sha'):
        assert prev[key]==meta[key]
    assert log.h['batch_size']==256
    t0=time.monotonic()
    stream=hashlib.sha256()
    ctl=Controller(local=True,coupled=True)
    paths=sorted(OUT.glob('s*/model.json'),key=lambda p:int(p.parent.name[1:]))
    start=0
    if paths:
        f=paths[-1].parent
        info=read(f/'model.json')
        for key in ('initial','raw_initial','data_sha','controller_sha','source'):
            assert info[key]==meta[key]
        assert digest(f/'raw.msgpack')==info['raw_sha']
        agent=fs.from_bytes(agent,(f/'raw.msgpack').read_bytes())
        ctl=Controller(**read(f/'controller.json'))
        start=info['steps']
        assert start==ctl.steps==int(agent.network.opt_state[0].count)
        for _ in range(start):
            log.draw(stream)
        assert stream.hexdigest()==info['batches'] and tree_hash(transform(agent.network.params))==info['final']
    if start>=n:
        return
    for t in range(start+1,n+1):
        b=log.gather(log.draw(stream))
        b['controller']=np.asarray([ctl.m,ctl.k],np.float32)
        agent,paired,norm=step(agent,b)
        paired=np.asarray(paired)
        if not np.isfinite(paired).all() or not np.isfinite(float(norm)):
            raise FloatingPointError(t)
        ctl.observe(*paired)
        if t%100==0:
            row=ctl.history[-1]
            print(t,'p',round(row['p'],2),'K',int(row['K']),'D',round(row['v'],3),
                  'risk',round(row['risk'],4),'seconds',round(time.monotonic()-t0,1))
            save(OUT/'progress.json',dict(step=t,target=n,history=ctl.history))
        if t==n or t in (1000,3000) or t%5000==0:
            dest=OUT/f's{t:05d}'
            dest.mkdir(parents=True,exist_ok=True)
            assert t==int(agent.network.opt_state[0].count)
            ref=PRIOR/'lift32'/dest.name/'model.json'
            if ref.is_file():
                assert read(ref)['batches']==stream.hexdigest()
            save(dest/'controller.json',asdict(ctl))
            (dest/'raw.msgpack').write_bytes(fs.to_bytes(agent))
            savepoint(dest,effective(agent),dict(meta,batches=stream.hexdigest(),steps=t,
                      raw_sha=digest(dest/'raw.msgpack')))
            assert read(dest/'adam.json')['total']==0


def evaluate(n):
    from experiments.qrl_power_repair.assess import episodes,actor,cases
    from experiments.qrl_power_repair.probe import audit_agent
    folder=OUT/f's{n:05d}'
    log=Log('pointmaze')
    meta=read(folder/'model.json')
    assert digest(folder/'state.msgpack')==meta['sha256']
    agent=fs.from_bytes(log.initial('qrl',0),(folder/'state.msgpack').read_bytes())
    assert tree_hash(agent.network.params)==meta['final']
    agent=jax.device_put(agent)
    trial=episodes(actor(agent),cases())
    ref=PRIOR/'lift32'/folder.name/'evaluation.json'
    if ref.is_file():
        base=read(ref)
        assert trial['bank']==base['bank']
        assert [x['case'] for x in trial['rows']]==[x['case'] for x in base['rows']]
    save(folder/'evaluation.json',dict(trial,model=meta['final']))
    audit_agent(agent,meta,log,folder,'adaptive',n)
    print('PointMaze',n,trial['successes'],trial['tasks'],trial['stuck'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--eval-only',action='store_true')
    args=parser.parse_args()
    if not args.eval_only:
        run(args.steps)
    evaluate(args.steps)
