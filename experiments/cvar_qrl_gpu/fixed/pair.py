"""Uniform-risk self-test and read-only checks against the independent CVaR run."""
from pathlib import Path
import json
import numpy as np
from experiments.ar_qrl.panel import support
from experiments.ar_qrl.common import profile


def check_fixed():
    rng=np.random.default_rng(13191)
    q=np.full(1024,1/1024.)
    max_err=0.
    for _ in range(120):
        y=rng.lognormal(size=len(q))
        a,u=profile(y,q,.05)
        b,ix,w,den,k=support(y,q,.05,256,rng)
        assert a==b and k==np.count_nonzero(u>0)
        err=abs(float(np.mean(np.maximum(a*y-1.,0.)**2))-.05)
        max_err=max(max_err,err)
        assert err<1e-9 and abs(w.sum()-1)<1e-10 and np.isfinite(den) and den>0
        assert abs(den-float((q*u)@y/(q@u)))<1e-9
        if k<=256:
            np.testing.assert_allclose(w@y[ix],den,rtol=1.e-9)
    return dict(n=120,passed=True,risk='uniform_squared_hinge',max_error=max_err)


def check_pair(run, record):
    # Never use another run's geometry, actions, returns or parameters for learning.
    primary=Path(__file__).resolve().parents[1]/'runs'/run.name
    step=record['step']
    other=primary/'snapshots'/f'step_{step:07d}'/'state.json'
    if not other.is_file():
        return
    src=json.loads(other.read_text())
    for key in ('initial','manifest','seed','backend','device','data_sha','ogbench','jax','numpy'):
        if src['identity'][key]!=record['identity'][key]:
            raise ValueError(f'Pair mismatch for {key}')
    paired = dict(step=step, same_panel=src['panel_hashes']['chain']==record['panel_hashes']['chain'],
                  same_rng=src['files']['numpy.json']==record['files']['numpy.json'],
                  same_batches=src['batches']==record['batches'],
                  distinct_weights=src['panel_hashes']['weight_chain']!=record['panel_hashes']['weight_chain'])
    if not (paired['same_panel'] and paired['same_rng'] and paired['distinct_weights']):
        raise ValueError(f'Unexpected sampling: {paired}')
    # Extra pauses can change SHA block boundaries beyond 10k, not the input stream.
    if step<=10000 and not paired['same_batches']:
        raise ValueError('Mismatched batch stream')
    with (run/'pairing.jsonl').open('a') as f:
        f.write(json.dumps(paired)+'\n')
    print('pairing',paired,flush=True)
