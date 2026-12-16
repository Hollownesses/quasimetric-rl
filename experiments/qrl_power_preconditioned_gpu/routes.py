"""Frozen CPU probe. Replay Task 3 and 4. Intervene on just the first 20 Task 3 actions."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
import argparse
import json
import train as t
import kernel as k
from kernel import np, jax, jnp
import mujoco
from experiments.ogbench_diagnostics import core
from compare import RUNS, POINTS, check_inputs


def load(path, proto, n):
    key = f'step_{n:07d}'
    root = path/'checkpoints'/key
    meta = t.read(root/'model.json')
    a = k.fs.from_bytes(proto,(root/'state.msgpack').read_bytes())
    assert k.tree_hash(a.network.params) == meta['final']
    evaluation = path/'evaluations'/key
    rows = t.read(evaluation/'all250.json')
    assert rows['model'] == meta['final']
    return jax.device_put(a), rows['rows'], evaluation


def simulate(a, env, cases):
    # First 100 replay the unmodified policy. In the next two groups, replace
    # the first 20 actions, retaining the *same* total 1,000-step budget.
    cases = cases[100:200]+cases[100:150]*2
    assert all(c['horizon']==1000 for c in cases)
    assert env._success_timing == 'post' and env._teleport_info is None
    assert env._goal_tol == 1. and env.frame_skip == 5
    s = np.asarray([c['observation'] for c in cases])
    g = np.asarray([c['goal'] for c in cases])
    model = env.model
    ds = [mujoco.MjData(model) for _ in cases]
    for d, c in zip(ds,cases):
        mujoco.mj_setState(model,d,c['integration'],core.STATE_SPEC)
        mujoco.mj_forward(model,d)
    x = s.copy()
    hit = np.zeros(len(x),bool)
    gd = jnp.asarray(g,dtype='f')
    for step in range(1000):
        act = np.clip(np.asarray(k.raw_actions(a,x.astype('f'),gd)),-1.,1.)
        if step < 20:
            act[100:150] = (1.,0.)
            act[150:] = (0.,1.)
        for i in np.flatnonzero(~hit):
            d = ds[i]
            d.qpos[:] += .2*act[i]
            d.qvel[:] = 0.
            mujoco.mj_step(model,d,nstep=env.frame_skip)
            x[i] = d.qpos
        hit |= np.linalg.norm(x-g,axis=1) <= env._goal_tol
        if step == 19:
            assert not hit[100:].any()
            np.testing.assert_allclose(x[100:150]-s[100:150],np.tile([4.,0.],(50,1)),atol=1.e-5)
            np.testing.assert_allclose(x[150:]-s[150:],np.tile([0.,4.],(50,1)),atol=1.e-5)
            v = np.asarray(a.network.select('value')(x[100:].astype('f'),gd[100:]))
        if hit.all():
            break
    return hit.reshape(4,50), v.reshape(2,50)


def main(n):
    assert __debug__ and jax.default_backend() == 'cpu'
    check_inputs()
    log = k.Log('pointmaze')
    proto = k.QRLAgent.create(13,log.obs[:1],log.actions[:1].copy(),log.h)
    env = k.ogbench.make_env_and_datasets('pointmaze-medium-navigate-v0',env_only=True)
    cases = t.read(k.BANK)['cases']
    core.load_case(env,cases[100])
    out = {}
    try:
        for name,path in RUNS.items():
            a,rows,folder = load(path,proto,n)
            assert [x['case'] for x in rows]==[c['name'] for c in cases]
            hits, dist = simulate(a,env.unwrapped,cases)
            ref = np.array([r['success'] for r in rows[100:200]])
            mismatch = int((hits[:2].ravel()!=ref).sum())
            x,y = hits[2:]
            vx,vy = dist
            with np.load(folder/'actions.npz') as actions:
                # +x and +y among the 121 real and latent one-step candidates.
                ix,iy = [int(np.argmin(np.linalg.norm(core.ACTIONS-w,axis=1)))
                         for w in ([1.,0.],[0.,1.])]
                def prefer_x(tag):
                    d = actions[tag][100:150]
                    return int((d[:,ix] < d[:,iy]-1.e-4).sum())
                one = {k:prefer_x(k) for k in ('real','latent')}
                u = np.clip(actions['raw'][100:150],-1.,1.)
                one['actor_x_gt_y'] = int((u[:,0]>u[:,1]+1.e-4).sum())
                one['actor_x_eq_y'] = int((np.abs(u[:,0]-u[:,1])<=1.e-4).sum())
            out[name] = dict(native_3=int(hits[0].sum()),native_4=int(hits[1].sum()),
                             mismatch=mismatch,forced_x=int(x.sum()),forced_y=int(y.sum()),
                             only_x=int((x&~y).sum()),only_y=int((y&~x).sum()),
                             d20_x_smaller=int((vx<vy-1.e-4).sum()),
                             d20_y_smaller=int((vy<vx-1.e-4).sum()),one_step=one)
    finally:
        env.close()
    return dict(step=n, prefix=20, horizon=1000, per_task=50, models=out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('step',type=int,choices=POINTS)
    print(json.dumps(main(cli.parse_args().step),allow_nan=False))
