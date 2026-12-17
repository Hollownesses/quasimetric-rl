"""PointMaze seed crossing and continuation from the original 100k joint model."""
import os
import sys
import fcntl
import time
import json
import traceback
from pathlib import Path
from hashlib import sha256

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / 'qrl_batch_gpu_20261215'
OLD = HERE.parent / 'cvar_qrl_gpu_20261215'
sys.path.insert(0, str(PREV))
import run as ref
from run import base, model_hash, tree_hash, read, digest, np, jax, status, put, latest
from checkpoint import state_of_sampler, restore_sampler, fs, ensure_finite
from assessment import BANK

SOURCE = PREV/'runs/cvar1024/seed1'
START = 100000
JOBS = ('I0S0','I0S1','I1S0','I1S1','A','B','C','D')


def snap(root, i):
    return root/'snapshots'/f'step_{i:07d}'


def historical(s):
    return PREV/'runs/cvar256/seed1' if s else OLD/'runs/seed0'


def setup(job):
    assert job in JOBS and __debug__
    if job.startswith('I'):
        init, sample = int(job[1]), int(job[3])
        log, agent, ident = base.stack(init, False)
        assert len(jax.devices()) == 1 and agent.config['batch_size'] == 256
        original = read(snap(historical(init),50000)/'state.json')['identity']
        assert all(ident[k] == original[k] for k in ('initial','data_sha','manifest','numpy','jax','ogbench'))
        # Agent.create uses the first split for subsequent steps, the second for initialization.
        key = jax.random.split(jax.random.PRNGKey(sample),2)[0]
        if init == sample:
            np.testing.assert_array_equal(key,agent.rng)
        agent = agent.replace(rng=key)
        panel = base.CurrentTail(log, sample)
        np.random.seed(sample)
        refdir = historical(sample)
        ident.update(init_seed=init, sample_seed=sample, agent_key=np.asarray(key).tolist())
        start, end, record = 0, 50000, None
    else:
        from forks import setup_fork
        log, agent, panel, record, ident = setup_fork(job)
        start, end, refdir = START, 200000, SOURCE
    ident = dict(**ident, job=job, runner=digest(Path(__file__)), bank=digest(BANK))
    return log, agent, panel, record, ident, start, end, refdir


def recover(path, template, panel, ident):
    rec = read(path/'state.json')
    assert rec['identity'] == ident and path.name == f"step_{rec['step']:07d}"
    for name, h in rec['files'].items():
        assert digest(path/name) == h
    agent = jax.device_put(fs.from_bytes(template, (path/'agent.msgpack').read_bytes()))
    ensure_finite(agent, rec['step'])
    assert model_hash(agent) == rec['tree']
    panel.recover(path/'panel.npz', rec['panel_hashes'])
    restore_sampler(read(path/'numpy.json'))
    return agent, rec


def audit(dest, job, agent, panel, rec, refdir):
    step = rec['step']
    path = snap(refdir, step)
    other = read(path/'state.json')
    # Same sampled observations, successors, goals, actions, ordering, and replay RNG.
    assert rec['batches'] == other['batches']
    assert rec['panel_hashes']['chain'] == other['panel_hashes']['chain']
    assert state_of_sampler() == read(path/'numpy.json')
    with np.load(path/'panel.npz', allow_pickle=False) as p:
        for field in ('last','pool'):
            np.testing.assert_array_equal(getattr(panel,field),p[field])
        assert panel.rng.bit_generator.state == json.loads(str(p['rng']))
    result = dict(step=step, batches_match=True, panel_match=True, sampler_match=True,
                  jax_key=np.asarray(agent.rng).tolist(), tree=rec['tree'],
                  tree_matches_history=rec['tree']==other['tree'],
                  weights_match_history=rec['panel_hashes']['weight_chain']==other['panel_hashes']['weight_chain'],
                  scale=rec['scale'], risk=rec['risk'])
    if not job.startswith('I'):
        from forks import fork_audit
        result.update(fork_audit(job, agent, panel, step))
    put(dest/'audit'/f'{step:07d}.json',result)
    print('audit',json.dumps(result),flush=True)


def train(job,dest):
    status(dest,'initializing',0,gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    log, agent, panel, record, identity, start, end, refdir = setup(job)
    cfg = dict(identity=identity, start=start, end=end, checkpoint=5000,
               config=json.loads(json.dumps(log.h)), env='pointmaze-medium-navigate-v0',
               panel_size=1024, init_tree=model_hash(agent), source=str(refdir))
    if (dest/'config.json').exists():
        assert read(dest/'config.json') == cfg
    else:
        put(dest/'config.json',cfg)
    seconds = 0.
    path = latest(dest)
    if path:
        agent,record = recover(path,agent,panel,identity)
        start,seconds = record['step'],record['seconds']
        audit(dest,job,agent,panel,record,refdir)
    stream = base.prefix_stream(log,start,identity['sample_seed'],record)
    status(dest,'running',start,target=end)
    window = []
    began = time.monotonic()
    for i in range(start+1,end+1):
        raw = log.draw(stream)
        if job.startswith('I'):
            agent, info, extra = panel.step(agent,raw,i)
            metrics = {k:float(info[k]) for k in ('value/scale','value/d_neg_mean','actor/actor_loss','grad/norm')}
            metrics.update(extra)
        else:
            from forks import advance
            agent,metrics = advance(job,log,agent,panel,raw,i)
        if not np.isfinite(list(metrics.values())).all() or abs(metrics.get('risk',.05)-.05)>1.e-5:
            raise FloatingPointError((i,metrics))
        window.append(metrics)
        if i==start+1:
            put(dest/'audit'/f'first_{i:07d}.json',dict(step=i,tree=model_hash(agent),
                actor=tree_hash(agent.network.params['modules_actor']), batches=stream.hexdigest(),
                jax_key=np.asarray(agent.rng).tolist(),metrics=metrics,**panel.hashes()))
        if i%1000 and i!=start+100 and i!=50:
            continue
        dt = time.monotonic()-began
        seconds += dt
        means = {k:float(np.mean([row[k] for row in window])) for k in metrics}
        out = dict(step=i,updates=len(window),seconds=seconds,window_seconds=dt,metrics=means,
                   max_risk_err=max(abs(z.get('risk',.05)-.05) for z in window),
                   batches=stream.hexdigest(),**panel.hashes())
        put(dest/'metrics'/f'{i:07d}.json',out)
        status(dest,'running',i,target=end,steps_s=round(len(window)/dt,2),
               seconds=round(seconds,2),risk=means.get('risk'))
        window.clear()
        if i%5000==0:
            path, record = ref.save(dest,identity,agent,panel,i,seconds,stream)
            audit(dest,job,agent,panel,record,refdir)
            if i>=10000:
                stream = sha256(bytes.fromhex(record['batches']))
        began = time.monotonic()
    status(dest,'trained',end,seconds=seconds)


if __name__=='__main__':
    name = sys.argv[1]
    assert name in JOBS
    folder = HERE/'runs'/name
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            train(name,folder)
        except Exception:
            put(folder/'failure.json',dict(utc=base.timestamp(),trace=traceback.format_exc()))
            raise
