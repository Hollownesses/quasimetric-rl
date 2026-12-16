"""Independent scoring of a frozen agent using official, deterministic episodes."""
import argparse
from pathlib import Path

from .train import (OUT, P8, PILOT, Log, tree_hash, fs, QRLAgent, digest, save, read, create,
                    np,jax,jnp)
from experiments.qrl_budget_transfer.evaluate import BANK, rollout, ogbench, point_ranking
from experiments.feasible_readout_audit.decisions import references
from experiments.ogbench_diagnostics.core import ACTIONS


def restore(name,step=10000):
    log = Log('pointmaze')
    template = log.initial('qrl',0)
    if name == 'log8':
        folder = P8 if step==10000 else PILOT.parent if step==1000 else P8/('rolling0' if step==9000 else 'rolling1')
    else:
        folder = OUT/name/f's{step:05d}'
    meta = read(folder/'model.json')
    assert meta['steps']==step and meta['data_sha']==log.data_sha
    assert digest(folder/'state.msgpack') == meta['sha256']
    agent = fs.from_bytes(template,(folder/'state.msgpack').read_bytes())
    # Objective-only subclasses share this network and its inference functions.
    assert tree_hash(agent.network.params)==meta['final']
    agent = jax.device_put(agent)
    return agent, meta, log


def cases():
    bank = read(BANK)['cases']
    return [bank[task*50+i] for task in range(5) for i in range(10)]


def actor(agent):
    keys = jax.random.split(jax.random.PRNGKey(0),1000)
    def act(s,g,t):
        return agent.sample_actions(np.asarray(s),np.asarray(g),seed=keys[t],temperature=0.)
    return act


def episodes(act,selected=None):
    env = ogbench.make_env_and_datasets('pointmaze-medium-navigate-v0',env_only=True)
    rows=[]
    try:
        for c in cases() if selected is None else selected:
            r,trace=rollout(env,c,actor=act)
            a = trace['actions']
            r.update(task=c['task'],case=c['name'],action_abs=float(abs(a).mean()),
                     fraction_saturated=float((abs(a)>.999).mean()),tail_mean=a[-100:].mean(0))
            rows.append(r)
    finally:
        env.close()
    tasks = [sum(r['success'] for r in rows if r['task']==t) for t in range(1,6)]
    stuck = sum(not r['success'] and r['max_last100_displacement'] < .01 for r in rows)
    return dict(rows=rows,successes=sum(tasks),tasks=tasks,stuck=stuck,
                steps=float(np.mean([r['steps'] for r in rows])),bank=digest(BANK))


def evaluate(name,step):
    out = OUT/name/f's{step:05d}'
    out.mkdir(parents=True,exist_ok=True)
    path=out/'evaluation.json'
    if path.exists():
        return read(path)
    agent,meta,_=restore(name,step)
    score = point_ranking(agent,out)
    results = episodes(actor(agent))
    result=dict(**results,ranking=score,model=meta['final'],initial=meta['initial'],batches=meta['batches'])
    ref=read(P8/'evaluation.json')
    assert [c['case'] for c in ref['rows']]==[c['case'] for c in result['rows']] and ref['bank']==result['bank']
    if name=='log8' and step in (1000,10000):
        old=read((P8 if step==10000 else PILOT.parent)/'evaluation.json')
        assert old['tasks']==results['tasks']
        np.testing.assert_allclose([r['final_xy'] for r in results['rows']],[r['final_xy'] for r in old['rows']],atol=1e-6)
    save(path,result)
    print(name,step,'episodes',result['successes'],'tasks',result['tasks'],'stuck',result['stuck'],
          'critic',score['best'],score['all']['reverse'],flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('steps',nargs='+',type=int)
    a=p.parse_args()
    for step in a.steps:
        evaluate(a.name,step)
