"""CPU-only, one-step comparisons. Frozen states, no writes or optimizer carry-over."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
import argparse
import hashlib
import json
import train as t
import kernel as k
from kernel import np, jax, jnp
from experiments.qrl_power_adaptive.controller import probe
from compare import RUNS, POINTS, check_inputs


def load(path, proto, effective, n):
    root = path / 'checkpoints' / f'step_{n:07d}'
    meta = t.read(root/'model.json')
    for name, digest in meta['files'].items():
        assert k.digest(root/name) == digest, name
    agent = jax.device_put(k.fs.from_bytes(proto,(root/'raw.msgpack').read_bytes()))
    assert k.tree_hash((agent.network.params,agent.network.opt_state,agent.rng)) == meta['raw_tree']
    assert int(agent.network.step) == n+1
    saved = k.fs.from_bytes(proto,(root/'state.msgpack').read_bytes())
    assert k.tree_hash(saved.network.params) == meta['final']
    for a,b in zip(jax.tree_util.tree_leaves(effective(agent).network.params),
                   jax.tree_util.tree_leaves(saved.network.params)):
        np.testing.assert_allclose(a,b,atol=1.e-5,rtol=1.e-5)
    ctl = k.Damped(**t.read(root/'controller.json'))
    assert ctl.steps == n and ctl.coupled and ctl.local
    return agent, ctl.p, ctl.k


@jax.jit
def matches(agent, batch):
    v = agent.network.select('value')
    x = batch['observations']
    return jnp.stack([v(x,batch['next_observations']),v(x,batch['value_goals'])])


@jax.jit
def dynamics_term(base, candidate, batch):
    # Evaluate only the critic displacement. Keep the dynamics module fixed.
    params = dict(base.network.params, modules_value=candidate.network.params['modules_value'])
    return base.dynamics_loss(batch,params)[0]


def evaluate(pairs, p, cap):
    # Match the float32 exponent supplied to the actual objective.
    e,h,v,w = np.asarray(pairs)
    return float(probe(e,h,v,w,1.,float(np.float32(p-1.)),cap)['realised'])


def summarize(pairs):
    a,b = np.asarray(pairs).T
    return dict(adam_improved=int((a>0).sum()),pc_improved=int((b>0).sum()),
                pc_larger_gain=int((b>a).sum()),adam_mean=float(a.mean()),pc_mean=float(b.mean()),
                adam_median=float(np.median(a)),pc_median=float(np.median(b)),
                mean_paired_difference=float((b-a).mean()))


def main(n, draws=32):
    assert __debug__ and jax.default_backend() == 'cpu' and n in POINTS
    check_inputs()
    log = k.Log('pointmaze')
    proto, center, scale, shift = t.initialize(log,13)
    effective, new = t.functions(center,scale,shift)
    _, old = k.functions(center,scale,shift)
    out = {}
    for name in ('damped','power_pc'):
        a,p,cap = load(RUNS[name],proto,effective,n)
        independent, current = [], []
        joint_current, joint_independent = [], []
        fired = 0
        np.random.seed(20261216)
        stream = hashlib.sha256()
        for i in range(draws):
            b,q = [log.gather(log.draw(stream)) for _ in range(2)]
            b['controller'] = np.array([p-1.,cap],np.float32)
            x, xp, _ = old(a,b)
            y, yp, stats = new(a,b)
            fired += int(stats[t.DIAGS.index('guard')])
            np.testing.assert_allclose(np.asarray(xp)[::2],np.asarray(yp)[::2],atol=2.e-5,rtol=2.e-5)
            base = effective(a)
            candidates = (effective(x),effective(y))
            current.append([evaluate(z,p,cap) for z in (xp,yp)])
            e,v = matches(base,q)
            def gain(other):
                h,w = matches(other,q)
                return evaluate((e,h,v,w),p,cap)
            independent.append([gain(c) for c in candidates])
            def joint(batch, value_gains):
                before = float(dynamics_term(base,base,batch))
                return [z+before-float(dynamics_term(base,c,batch))
                        for c,z in zip(candidates,value_gains)]
            joint_current.append(joint(b,current[-1]))
            joint_independent.append(joint(q,independent[-1]))
        out[name] = dict(p=p,K=cap,guard_count=fired,current=summarize(current),
                         independent=summarize(independent),batch_stream=stream.hexdigest(),
                         joint_current=summarize(joint_current),
                         joint_independent=summarize(joint_independent))
    assert out['damped']['batch_stream'] == out['power_pc']['batch_stream']
    return dict(step=n,draws=draws,seed=20261216,from_checkpoint=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step',type=int,choices=POINTS)
    args = parser.parse_args()
    print(json.dumps(main(args.step),allow_nan=False))
