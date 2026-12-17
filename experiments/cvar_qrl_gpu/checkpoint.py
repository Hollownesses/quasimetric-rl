"""Commit each checkpoint as a new directory, with a recoverable pointer."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import shutil
import numpy as np
import jax
from flax import serialization as fs
from experiments.ar_qrl_cvar.train import CurrentTail, tree_hash, digest, read


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def put(path, value):
    atomic(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode())


def state_of_sampler():
    algo, raw, pos, has_gauss, val = np.random.get_state()
    return [algo, raw.tolist(), pos, has_gauss, val]


def restore_sampler(state):
    algo, raw, pos, has_gauss, val = state
    np.random.set_state((algo, np.asarray(raw, np.uint32), pos, has_gauss, val))


def ensure_finite(agent, step):
    if int(agent.network.step) != step+1 or int(agent.network.opt_state[0].count) != step:
        raise ValueError('Optimizer step mismatch')
    if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(
            (agent.network.params, agent.network.opt_state))):
        raise FloatingPointError('Non-finite model or optimizer state')


def latest(run):
    # A crash between directory rename and updating latest.json is harmless.
    paths = sorted((run/'snapshots').glob('step_[0-9]*'))
    return paths[-1] if paths else None


def load_ckpt(path, template, log, identity):
    record = read(path/'state.json')
    if record['identity'] != identity or path.name != f"step_{record['step']:07d}":
        raise ValueError('Cannot resume a different configuration')
    for name, value in record['files'].items():
        if digest(path/name) != value:
            raise ValueError(f'Corrupt {path/name}')
    agent = jax.device_put(fs.from_bytes(template, (path/'agent.msgpack').read_bytes()))
    ensure_finite(agent, record['step'])
    if tree_hash((agent.network.params, agent.network.opt_state, agent.rng)) != record['tree']:
        raise ValueError('Parameter, optimizer or PRNG mismatch')
    panel = CurrentTail(log, identity['seed'])
    panel.recover(path/'panel.npz', record['panel_hashes'])
    restore_sampler(read(path/'numpy.json'))
    return agent, panel, record


def commit(run, identity, agent, panel, step, seconds, stream):
    ensure_finite(agent, step)
    path = run/'snapshots'/f'step_{step:07d}'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    scratch = Path(tempfile.mkdtemp(prefix='.saving-', dir=path.parent))
    try:
        atomic(scratch/'agent.msgpack', fs.to_bytes(agent))
        panel.write(scratch/'panel.npz')
        put(scratch/'numpy.json', state_of_sampler())
        scale, risk = panel.scale(agent, step)
        if not np.isfinite([scale, risk]).all() or abs(risk - .05)>1e-7 or scale<=0:
            raise FloatingPointError('Endpoint calibration failed')
        record = dict(identity=identity, step=step, seconds=seconds, panel_hashes=panel.hashes(),
                      scale=float(scale), risk=float(risk), batches=stream.hexdigest(),
                      tree=tree_hash((agent.network.params,agent.network.opt_state,agent.rng)),
                      files={x.name:digest(x) for x in scratch.iterdir()})
        put(scratch/'state.json', record)
        scratch.rename(path)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)
    put(run/'latest.json', dict(step=step, path=str(path.relative_to(run)), tree=record['tree']))
    return path, record


def check_resume(path, log, template, agent, panel, identity):
    # Compare two independent executions of the *next* update, not only the bytes on disk.
    # Both continuations are discarded. The official state remains at step 3000.
    backup = state_of_sampler()
    try:
        import copy
        original = copy.copy(panel)
        for key in ('last','pool','q','memory','rng','diag'):
            setattr(original,key,copy.deepcopy(getattr(panel,key)))
        counter = int(agent.network.opt_state[0].count)
        def test(a,p):
            raw = sha256()
            b,_,_ = p.step(a, log.draw(raw), counter+1)
            ensure_finite(b, counter+1)
            return (tree_hash((b.network.params,b.network.opt_state,b.rng)),
                    raw.hexdigest(), p.hashes(), state_of_sampler())
        x = test(agent,original)
        restored,loaded,_ = load_ckpt(path,template,log,identity)
        y = test(restored,loaded)
        if x != y:
            raise ValueError('The resumed next update differs from uninterrupted training')
        return dict(step=counter+1, tree=x[0], batch=x[1], exact=True)
    finally:
        restore_sampler(backup)
