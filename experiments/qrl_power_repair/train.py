"""PointMaze trials with fixed draws. Train only on log transitions and relabelled goals."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from experiments.qrl_power_paths.pointmaze import snapshot, Log, PILOT, ROOT, PIN, UPSTREAM, read, save, digest, tree_hash, fs
from agents.qrl import QRLAgent
import jax
import jax.numpy as jnp

OUT = ROOT / 'results/qrl_power_repair_20261213'
P8 = ROOT / 'results/qrl_power_paths_20261213/pointmaze/log8'


def checkpoint_files(root):
    """Only published manifests, in update order even beyond five digits."""
    files = [p for p in root.glob('s*/model.json') if p.parent.name[1:].isdigit()]
    return sorted(files, key=lambda p: int(p.parent.name[1:]))


class Raw32(QRLAgent):
    def value_loss(self, batch, grad_params):
        value = self.network.select("value")
        d = value(batch['observations'],batch['value_goals'],params=grad_params)
        e = value(batch['observations'],batch['next_observations'],params=grad_params)
        push = -jnp.log1p(d).mean()
        pull = jnp.mean(e**32)/32
        return push+pull, dict(total_loss=push+pull,d_neg_mean=d.mean(),edge=e.mean(),
           d_pos_max=e.max(),risk=jnp.mean(jax.nn.relu(e-1)**2),push=push,energy=pull)


def create(log, name):
    if name in ('qrl','log32'):
        cls = QRLAgent if name=='qrl' else Raw32
    else:
        from .repair import variants
        cls = variants[name]
    return cls.create(0, log.obs[:1], log.actions[:1].copy(), log.h)


def savepoint(folder,agent,info):
    record = snapshot(agent,folder,info)
    bad = {}
    for path, x in jax.tree_util.tree_flatten_with_path(agent.network.opt_state)[0]:
        n = int(np.count_nonzero(~np.isfinite(np.asarray(x))))
        if n:
            bad[jax.tree_util.keystr(path)] = n
    save(folder/'adam.json',dict(nonfinite=bad,total=sum(bad.values())))
    print('checkpoint',info['steps'],'nonfinite Adam entries',sum(bad.values()),flush=True)
    return record


def run(name, target, resume):
    root = OUT/name
    root.mkdir(exist_ok=True,parents=True)
    status = root/'progress.json'
    if status.exists() and not resume:
        raise FileExistsError(status)
    ref, early = read(P8/'model.json'), read(PILOT)
    pid = os.getpid()
    log = Log('pointmaze')
    assert PIN==ref['pin'] and digest(UPSTREAM/'impls/agents/qrl.py')==ref['upstream']
    assert log.data_sha==ref['data_sha'] and json.loads(json.dumps(log.h))==ref['config']
    np.random.seed(0)
    agent = create(log,name)
    initial = tree_hash(agent.network.params)
    assert initial==ref['initial']
    stream = hashlib.sha256()
    manifest = dict(config=log.h,seed=0,initial=initial,pin=PIN,upstream=ref['upstream'],data_sha=log.data_sha,
                    name=name,source=digest(Path(__file__)))
    if name not in ('qrl','log32'):
        manifest['objective']=digest(Path(__file__).with_name('repair.py'))
    start = 0
    if resume:
        files = checkpoint_files(root)
        if files:
            f = files[-1]
            meta = read(f)
            assert meta['steps']==int(f.parent.name[1:])
            # The preceding trainer differs only in checkpoint discovery.
            assert meta['source'] in (manifest['source'],'9546a7e4dc29c96e0f4c6e041e166d01dbde8fbcb1ee918f0817077434f04f04')
            assert all(meta[k]==v for k,v in json.loads(json.dumps(manifest)).items() if k!='source')
            assert digest(f.parent/'state.msgpack')==meta['sha256']
            agent = fs.from_bytes(agent,(f.parent/'state.msgpack').read_bytes())
            start = meta['steps']
            assert tree_hash(agent.network.params)==meta['final']
            for _ in range(start):
                log.draw(stream)
            assert stream.hexdigest()==meta['batches']
    tic = time.monotonic()
    print(name,'pid',pid,'start',start,'target',target,flush=True)
    for i in range(start+1,target+1):
        agent,stats = agent.update(log.gather(log.draw(stream)))
        if i<=5 or i%50==0 or i==target:
            row = {k:float(v) for k,v in stats.items()}
            nonfinite = [k for k,v in row.items() if not np.isfinite(v)]
            row = {k:v if k not in nonfinite else str(v) for k,v in row.items()}
            phase = 'training' if i!=target else 'trained'
            info = dict(name=name,phase=phase,pid=pid,step=i,target=target,seconds=time.monotonic()-tic,
                        metrics=row,nonfinite=nonfinite)
            save(status,info)
            with (root/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(info)+'\n')
            print(i,round(info['seconds'],2),'D',row['value/d_neg_mean'],'max_edge',row.get('value/d_pos_max'),
                'dynamics',row['dynamics/dynamics_loss'],'actor_MSE',row['actor/mse'],'nonfinite',nonfinite,flush=True)
            if any(k!='grad/norm' for k in nonfinite):
                save(status,dict(info,phase='failed'))
                raise FloatingPointError(info)
        if i in (1,1000,3000,5000,7500,target):
            if i in (1000,10000):
                assert stream.hexdigest()==(early if i==1000 else ref)['batches']
            savepoint(root/f's{i:05d}',agent,dict(**manifest,steps=i,batches=stream.hexdigest()))
    if start < target:
        from .assess import evaluate
        evaluate(name,target)
        save(status,dict(info,phase='completed'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    run(a.name,a.steps,a.resume)
