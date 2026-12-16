"""Paired official PointMaze IQE + latent dynamics + DDPG/BC pilot. Only value_loss changes."""
import argparse,hashlib,time
from experiments.qrl_budget_transfer.bench import Log,tree_hash,PIN,UPSTREAM,fs,distances
from agents.qrl import QRLAgent
from .shared import *

BASE=ROOT/'results/qrl_budget_transfer_20261213/pointmaze/seed0/qrl'
HERE=OUT/'official'
class PowerAgent(QRLAgent):
    def value_loss(self,batch,grad_params):
        value=self.network.select('value')
        d=value(batch['observations'],batch['value_goals'],params=grad_params)
        e=value(batch['observations'],batch['next_observations'],params=grad_params)
        push=-jnp.log1p(d).mean()
        local=jnp.mean(e**8)/8
        loss=push+local
        return loss,dict(total_loss=loss,d_neg_mean=d.mean(),edge=e.mean(),
             risk=jnp.mean(jax.nn.relu(e-1.)**2),push=push,energy=local)

def train():
    log=Log('pointmaze')
    ref=read(BASE/'result.json')
    assert PIN==ref['pin'] and sha(UPSTREAM/'impls/agents/qrl.py')==ref['upstream']
    assert ref['data_sha']==log.data_sha and ref['config']==json.loads(json.dumps(log.h))
    np.random.seed(0)
    agent=PowerAgent.create(0,log.obs[:1],log.actions[:1].copy(),log.h)
    initial=tree_hash(agent.network.params)
    assert initial==ref['initial']
    root=HERE/'log8'
    root.mkdir(exist_ok=True,parents=True)
    if (root/'model.json').exists():raise FileExistsError(root)
    stream=hashlib.sha256()
    tic=time.monotonic()
    history=[]
    for step in range(1,1001):
        agent,stats=agent.update(log.gather(log.draw(stream)))
        if step==1 or step%50==0:
            row={k:float(v) for k,v in stats.items()}
            assert np.isfinite(list(row.values())).all()
            history.append(dict(step=step,seconds=time.monotonic()-tic,metrics=row))
            write(root/'progress.json',history)
            print(step,round(history[-1]['seconds'],1),row['value/d_neg_mean'],row['value/risk'],flush=True)
    assert ref['batches']==stream.hexdigest() and ref['steps']==1000
    (root/'state.msgpack').write_bytes(fs.to_bytes(agent))
    write(root/'model.json',dict(initial=initial,batches=stream.hexdigest(),steps=1000,pin=PIN,config=log.h,
          data_sha=log.data_sha,upstream=ref['upstream'],final=tree_hash(agent.network.params),
          sha256=sha(root/'state.msgpack'),baseline=sha(BASE/'result.json'),source=sha(Path(__file__))))

def evaluate(name):
    from experiments.qrl_budget_transfer.evaluate import point_ranking,BANK,rollout,ogbench
    log=Log('pointmaze')
    root=HERE/name
    root.mkdir(exist_ok=True,parents=True)
    if name=='log8':
        template=PowerAgent.create(0,log.obs[:1],log.actions[:1].copy(),log.h)
        meta=read(root/'model.json')
        model=root/'state.msgpack'
    else:
        template=log.initial('qrl',0)
        meta=read(BASE/'result.json')
        model=BASE/'state.msgpack'
    assert sha(model)==meta['sha256']
    agent=fs.from_bytes(template,model.read_bytes())
    assert tree_hash(agent.network.params)==meta['final']
    score=point_ranking(agent,root)
    cases=read(BANK)['cases']
    keys=jax.random.split(jax.random.PRNGKey(0),1000)
    def act(s,g,t):
        return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[t],temperature=0.)
    rows=[]
    env=ogbench.make_env_and_datasets('pointmaze-medium-navigate-v0',env_only=True)
    try:
        for task in range(5):
            for c in cases[task*50:task*50+10]:
                r,_=rollout(env,c,actor=act)
                rows.append(dict(**r,case=c['name'],task=task+1))
            print(name,task+1,sum(r['success'] for r in rows),flush=True)
    finally:env.close()
    ok=np.array([r['success'] for r in rows])
    write(root/'evaluation.json',dict(ranking=score,successes=ok.sum(),tasks=ok.reshape(5,10).sum(1),
              rows=rows,bank=sha(BANK),model=meta['final'],initial=meta['initial'],batches=meta['batches']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','log8','qrl'])
    cmd=p.parse_args().mode
    if cmd=='train':train()
    else:evaluate(cmd)
