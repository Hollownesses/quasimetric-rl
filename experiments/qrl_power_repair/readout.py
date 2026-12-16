"""Train a fresh actor on fixed logged transitions. No interaction, grid or planner in training."""
import argparse
import hashlib

from .assess import OUT, restore, save, read, np, jax, jnp, actor, episodes, Log, fs, tree_hash
import optax


def progress(value,s,y,g):
    d,ph,_=value(s,g,info=True)
    dy,py,_=value(y,g,info=True)
    fwd=value(ph,py,is_phi=True)
    rev=value(py,ph,is_phi=True)
    return (d-dy)/jnp.maximum(1.,jnp.maximum(fwd,rev))


def run(name, step, updates, beta):
    tag = 'bc' if name=='bc' else f'{name}_{step}_b{beta:g}'
    folder=OUT/'readout'/tag/f't{updates}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'evaluation.json').exists():
        return
    if name=='bc':
        log=Log('pointmaze')
        frozen=None
        source=None
    else:
        frozen,meta,log=restore(name,step)
        source=meta['final']
    np.random.seed(0)
    init=log.initial('qrl',0)
    p = init.network.params['modules_actor']
    initial=tree_hash(p)
    tx=optax.adam(log.h['lr'])
    state=tx.init(p)
    dist=init.network.select('actor')

    @jax.jit
    def update(p,state,s,a,y,g):
        gain = jnp.zeros(len(a)) if name=='bc' else progress(frozen.network.select('value'),s,y,g)
        w=jax.lax.stop_gradient(jnp.exp(beta*gain))
        w=w/w.mean()
        def loss(params):
            policy=dist(s,g,params={'modules_actor':params})
            return -jnp.mean(w*policy.log_prob(a))
        value,grad=jax.value_and_grad(loss)(p)
        delta,state=tx.update(grad,state,p)
        return optax.apply_updates(p,delta),state,(value,gain.mean(),jnp.max(abs(gain)),w.std(),1/(w**2).mean())

    stream=hashlib.sha256()
    trace=[]
    if (folder/'actor.msgpack').is_file() and (folder/'model.json').is_file():
        p=fs.from_bytes(p,(folder/'actor.msgpack').read_bytes())
        record=read(folder/'model.json')
        assert tree_hash(p)==record['final'] and record['source']==source
    else:
        for i in range(1,updates+1):
            b=log.gather(log.draw(stream))
            p,state,stats=update(p,state,b['observations'],b['actions'],b['next_observations'],b['actor_goals'])
            if i==1 or i%100==0:
                r=[float(x) for x in stats]
                assert np.isfinite(r).all() and r[2]<1.001
                trace.append(dict(step=i,loss=r[0],mean_gain=r[1],max_gain=r[2],weight_std=r[3],ess_ratio=r[4]))
                if i==1 or i%500==0:print(tag,i,r,flush=True)
        record=dict(name=name,step=step,source=source,updates=updates,beta=0 if name=='bc' else beta,
                    batches=stream.hexdigest(),initial=initial,final=tree_hash(p),trace=trace)
        (folder/'actor.msgpack').write_bytes(fs.to_bytes(p))
        save(folder/'model.json',record)
    model=init.replace(network=init.network.replace(params=dict(init.network.params,modules_actor=p)))
    ev=episodes(actor(model))
    print(tag,ev['successes'],ev['tasks'],ev['stuck'],flush=True)
    save(folder/'evaluation.json',dict(**ev,model=record['final']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--step',type=int,default=10000)
    p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--beta',type=float,default=1.)
    a=p.parse_args()
    run(a.name,a.step,a.updates,a.beta)
