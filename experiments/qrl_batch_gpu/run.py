"""Paired PointMaze controls, with independent 1M runs and immutable snapshots."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE / 'base'
if not BASE.exists():
    BASE = HERE.parent / 'cvar_qrl_gpu'
sys.path.insert(0, str(BASE))
import train as base
from train import (BUNDLE, REF, Log, POINTS, PIN, CAP, digest, read, np, jax, status,
                   evaluate, evaluate_point, tree_hash, timestamp)
from checkpoint import (put, atomic, latest, ensure_finite, state_of_sampler,
                        restore_sampler, fs)
from methods import POOLS, BATCH, initial, update


def model_hash(agent):
    return tree_hash((agent.network.params, agent.network.opt_state, agent.rng))


def panel_for(log, identity):
    cls = POOLS.get(identity['algorithm'])
    return cls(log, identity['seed']) if cls else None


def setup(method, seed):
    if not __debug__ or len(jax.devices()) != 1 or jax.devices()[0].platform != 'gpu':
        raise RuntimeError('One visible CUDA device and active assertions required')
    for name, expected in read(BUNDLE/'manifest.json').items():
        assert digest(BUNDLE/name) == expected, name
    log = Log('pointmaze')
    assert log.data_sha == REF['data_sha'] and REF['pin'] == PIN and CAP == 4
    assert json.loads(json.dumps(log.h)) == REF['config']
    log.h['batch_size'] = BATCH[method]
    np.random.seed(seed)
    with jax.default_device(jax.devices('cpu')[0]):
        template = initial(log, method, seed)
    start_hash = tree_hash(template.network.params)
    if seed == 0:
        assert start_hash == REF['initial']
    identity = dict(algorithm=method, seed=seed, initial=start_hash, ogbench=PIN,
                    data_sha=log.data_sha, manifest=digest(BUNDLE/'manifest.json'),
                    backend='gpu', device=jax.devices()[0].device_kind,
                    jax=jax.__version__, numpy=np.__version__,
                    files={p.name:digest(p) for p in (HERE/'methods.py', HERE/'run.py',
                        BASE/'train.py', BASE/'assessment.py', BASE/'checkpoint.py')})
    return log, jax.device_put(template, jax.devices()[0]), identity


def save(run, identity, agent, panel, step, seconds, stream):
    if panel is not None:
        return base.commit(run, identity, agent, panel, step, seconds, stream)
    ensure_finite(agent, step)
    path = run/'snapshots'/f'step_{step:07d}'
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.saving-', dir=path.parent))
    atomic(tmp/'agent.msgpack', fs.to_bytes(agent))
    put(tmp/'numpy.json', state_of_sampler())
    record = dict(identity=identity, step=step, seconds=seconds, panel_hashes={},
                  scale=1., risk=None, batches=stream.hexdigest(), tree=model_hash(agent),
                  files={p.name:digest(p) for p in tmp.iterdir()})
    put(tmp/'state.json', record)
    tmp.rename(path)
    put(run/'latest.json', dict(step=step, path=str(path.relative_to(run)), tree=record['tree']))
    return path, record


def load(path, template, log, identity):
    record = read(path/'state.json')
    assert record['identity'] == identity and path.name == f"step_{record['step']:07d}"
    for name, checksum in record['files'].items():
        assert digest(path/name) == checksum, name
    agent = jax.device_put(fs.from_bytes(template, (path/'agent.msgpack').read_bytes()))
    ensure_finite(agent, record['step'])
    assert model_hash(agent) == record['tree']
    panel = panel_for(log, identity)
    if panel is not None:
        panel.recover(path/'panel.npz', record['panel_hashes'])
    restore_sampler(read(path/'numpy.json'))
    return agent, panel, record


def validate(run, log, template, identity, path, agent, panel, record):
    # Discard both one-step continuations. Step 3001 also tests a panel refresh.
    def following(a, p):
        h = sha256()
        a, _ = update(log, a, p, log.draw(h), 3001)
        ensure_finite(a, 3001)
        return (model_hash(a), h.hexdigest(), p.hashes() if p else {}, state_of_sampler())
    actual = following(agent, panel)
    restored, replay, _ = load(path, template, log, identity)
    assert actual == following(restored, replay), 'Next update differs after restoration'
    agent, panel, _ = load(path, template, log, identity)
    smoke = evaluate(log, agent, record, run/'smoke', smoke=True)
    warm = next(json.loads(t) for t in (run/'progress.jsonl').read_text().splitlines()
                if json.loads(t)['step'] == 500)
    put(run/'benchmark.json', dict(identity=identity, step=3000, tree=record['tree'],
        resume=dict(step=3001, exact=True, tree=actual[0], batch=actual[1]), smoke=smoke,
        steady_steps_s=2500/(record['seconds'] - warm['seconds'])))
    return agent, panel


def train(run, method, seed):
    status(run, 'initializing', 0, gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    log, template, identity = setup(method, seed)
    pooled = method in POOLS
    cfg = dict(identity=identity, config=json.loads(json.dumps(log.h)), seed=seed,
               env='pointmaze-medium-navigate-v0', points=list(POINTS), target=POINTS[-1],
               checkpoint_interval=5000, per_task=50, actor_extra=1000,
               panel=1024 if pooled else None, backward_limit=1024 if pooled else None,
               cap=CAP if method=='cvar1024' else (1 if pooled else None),
               warmup=50 if pooled else 0, recent=[256,256] if pooled else None)
    if (run/'config.json').exists():
        assert read(run/'config.json') == cfg
    else:
        put(run/'config.json', cfg)
    print(json.dumps(cfg), flush=True)
    if method == 'cvar1024' and not (run/'test.json').exists():
        base.risk_test.OUT = run
        base.risk_test.test()
    start, seconds, record = 0, 0., None
    path = latest(run)
    if path:
        agent, panel, record = load(path, template, log, identity)
        start, seconds = record['step'], record['seconds']
        print('resuming', start, record['tree'], flush=True)
        if start in POINTS:
            evaluate_point(run, log, agent, record)
        if start == 3000:
            agent, panel = validate(run, log, template, identity, path, agent, panel, record)
        if start >= 3000:
            check = read(run/'benchmark.json')
            assert check['resume']['exact'] and check['identity'] == identity
    else:
        agent, panel = template, panel_for(log, identity)
    stream = base.prefix_stream(log, start, seed, record)
    status(run, 'running', start, target=POINTS[-1])
    buf = []
    segment = time.monotonic()
    for i in range(start+1, POINTS[-1]+1):
        agent, metrics = update(log, agent, panel, log.draw(stream), i)
        buf.append(metrics)
        if i == 50:
            put(run/'first50.json', dict(step=i, tree=model_hash(agent), batches=stream.hexdigest()))
        saving = i == 3000 or i % 5000 == 0 or (base.stop and i > 50)
        if i not in (1,50,51,100) and i % (250 if i<=3000 else 1000) and not saving:
            continue
        span = time.monotonic() - segment
        seconds += span
        avg = {k:float(np.mean([v[k] for v in buf])) for k in metrics}
        hashes = panel.hashes() if panel else {}
        line = dict(utc=timestamp(), step=i, updates=len(buf), seconds=seconds,
                    window_seconds=span, metrics=avg, batches=stream.hexdigest(), **hashes)
        if 'risk' in metrics:
            line['max_risk_error'] = max(abs(v['risk'] - .05) for v in buf)
        with (run/'progress.jsonl').open('a') as f:
            f.write(json.dumps(line, allow_nan=False)+'\n')
        status(run, 'running', i, target=POINTS[-1], steps_s=round(len(buf)/span, 2),
               seconds=round(seconds, 3), risk=avg.get('risk', avg.get('value/d_pos_loss')),
               value=round(avg['value/d_neg_mean'], 4))
        buf.clear()
        if i in (3000,10000) and method == 'qrl256' and seed == 0:
            assert stream.hexdigest() == REF['check'][str(i)]['batches']
        if saving:
            path, record = save(run, identity, agent, panel, i, seconds, stream)
            print('committed', path, record['tree'], flush=True)
            if i >= 10000:
                stream = sha256(bytes.fromhex(record['batches']))
            if i == 3000:
                status(run, 'verifying', i, target=POINTS[-1])
                agent, panel = validate(run, log, template, identity, path, agent, panel, record)
                print('step 3001 replay verified, continuing to 1M', flush=True)
            if base.stop and i < POINTS[-1]:
                status(run, 'paused', i)
                return
            if i in POINTS:
                evaluate_point(run, log, agent, record)
        segment = time.monotonic()
    status(run, 'complete', POINTS[-1], seconds=seconds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=BATCH)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    dest = HERE/'runs'/args.method/f'seed{args.seed}'
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGINT, base.interrupt)
        signal.signal(signal.SIGTERM, base.interrupt)
        try:
            train(dest, args.method, args.seed)
        except Exception as exc:
            put(dest/'failure.json', dict(utc=timestamp(), reason=str(exc), trace=traceback.format_exc()))
            status(dest, 'failed', (read(dest/'status.json').get('step') if (dest/'status.json').exists() else 0))
            raise
