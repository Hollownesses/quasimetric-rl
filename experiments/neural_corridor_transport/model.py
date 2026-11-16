"""Full-batch transport saddle; no distance model, actor, or oracle labels."""
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.ogbench_superflow.superflow import ScalarMLP


CONFIG = dict(length=32, rho=64.0, lr=0.0003, hidden_dims=[128, 128],
              seeds=[2001, 2002, 2003], steps=20000, log_every=100,
              wall_seconds=1800, initial_w=1.0, initial_u=1.0,
              deficit_limit=0.01, absorption_min=0.99, min_flow=0.99,
              cost_max=33.6, dual_violation_max=0.05,
              inner_gap_relative_max=0.05, dual_bound_min=30.4)
ARMS = {'neural_neural': ('neural', 'neural'),
        'neural_table': ('neural', 'table'),
        'table_neural': ('table', 'neural'),
        'table_table': ('table', 'table')}


def problem():
    n = CONFIG['length']
    states = np.stack([np.arange(n + 1) / n, np.zeros(n + 1)], axis=1).astype('float32')
    goal = np.broadcast_to(states[-1], states.shape).copy()
    actions = np.tile(np.array([[1., 0.]], dtype='float32'), (n, 1))
    mu = np.zeros(n, dtype='float64'); mu[0] = 1.
    return dict(states=states, actions=actions, goals=goal,
                src=np.arange(n), dst=np.arange(1, n + 1),
                costs=np.ones(n), p=np.full(n, 1 / n), mu=mu)


class Transport:
    def __init__(self, arm):
        self.arm = arm
        self.w_kind, self.u_kind = ARMS[arm]
        self.n, self.rho = CONFIG['length'], CONFIG['rho']
        data = problem()
        self.wx = jnp.asarray(np.concatenate([data['states'][:-1], data['actions'],
                                              data['goals'][:-1]], axis=1))
        self.ux = jnp.asarray(np.concatenate([data['states'], data['goals']], axis=1))
        self.wnet = ScalarMLP(tuple(CONFIG['hidden_dims']), math.log(math.expm1(CONFIG['initial_w'])))
        self.unet = ScalarMLP(tuple(CONFIG['hidden_dims']),
                             math.log(CONFIG['initial_u'] / (self.rho - CONFIG['initial_u'])))
        self.tx = optax.adam(CONFIG['lr'])
        self.block = jax.jit(self._block, static_argnames=('length',))
        self.outputs = jax.jit(self._outputs)

    def initial(self, seed):
        wk, uk = jax.random.split(jax.random.PRNGKey(seed))
        w = (self.wnet.init(wk, self.wx[:1])['params'] if self.w_kind == 'neural'
             else jnp.full(self.n, CONFIG['initial_w'] / self.n))
        u = (self.unet.init(uk, self.ux[:1])['params'] if self.u_kind == 'neural'
             else jnp.full(self.n, CONFIG['initial_u'] / self.rho))
        return dict(w=w, u=u, w_opt=self.tx.init(w), u_opt=self.tx.init(u),
                    step=jnp.array(0, dtype=jnp.int32))

    def values(self, w, u):
        density = (jax.nn.softplus(self.wnet.apply({'params': w}, self.wx))
                   if self.w_kind == 'neural' else self.n * w)
        potential = (self.rho * jax.nn.sigmoid(self.unet.apply({'params': u}, self.ux))
                     if self.u_kind == 'neural' else jnp.concatenate([self.rho * u, jnp.zeros(1)]))
        return density, potential.at[-1].set(0.)

    def loss(self, w, u):
        density, potential = self.values(w, u)
        return jnp.mean(density * (1 + potential[1:] - potential[:-1])) + potential[0]

    def update(self, state):
        gw, gu = jax.grad(self.loss, argnums=(0, 1))(state['w'], state['u'])
        dw, wo = self.tx.update(gw, state['w_opt'], state['w'])
        du, uo = self.tx.update(jax.tree_util.tree_map(lambda x: -x, gu), state['u_opt'], state['u'])
        w = optax.apply_updates(state['w'], dw)
        u = optax.apply_updates(state['u'], du)
        if self.w_kind == 'table': w = jnp.maximum(w, 0.)
        if self.u_kind == 'table': u = jnp.clip(u, 0., 1.)
        return dict(w=w, u=u, w_opt=wo, u_opt=uo, step=state['step'] + 1)

    def _block(self, state, length):
        def body(s, _):
            return self.update(s), None
        return jax.lax.scan(body, state, None, length=length)[0]

    def _outputs(self, state):
        return self.values(state['w'], state['u'])


def metrics(w, u):
    """FP64 audit of all edges; neither this function nor its labels trains models."""
    w, u = np.asarray(w, dtype='float64'), np.asarray(u, dtype='float64')
    n, rho = CONFIG['length'], CONFIG['rho']
    f = w / n
    mu = np.zeros(n); mu[0] = 1.
    net = f - np.r_[0., f[:-1]]
    residual = mu - net
    deficit = np.maximum(residual, 0.)
    q = 1 + np.diff(u)
    C, D = float(f.sum()), float(deficit.sum())
    H = C + float(residual @ u[:-1]); P = C + rho * D
    repaired = np.zeros(n + 1)
    for i in range(n - 1, -1, -1): repaired[i] = min(u[i], 1 + repaired[i + 1])
    transport = bool(D <= CONFIG['deficit_limit'] and f[-1] >= CONFIG['absorption_min']
                     and f.min() >= CONFIG['min_flow'] and C <= CONFIG['cost_max'])
    violation = float(np.maximum(-q, 0.).max())
    dual = bool(violation <= CONFIG['dual_violation_max']
                and (P - H) / n <= CONFIG['inner_gap_relative_max']
                and repaired[0] >= CONFIG['dual_bound_min'])
    return dict(C=C, D=D, source_deficit=float(deficit[0]),
                internal_deficit=float(deficit[1:].sum()), absorption=float(f[-1]),
                min_flow=float(f.min()), max_flow=float(f.max()), H=H, P=P,
                penalty_excess=P-n, inner_gap=P-H, dual_violation=violation,
                repaired_dual_bound=float(repaired[0]), u_source=float(u[0]),
                u_mean=float(u[:-1].mean()), u_std=float(u[:-1].std()),
                u_saturated_fraction=float(np.mean(u[:-1] >= .99*rho)),
                internal_drop_mean=float(np.mean(-np.diff(u)[:-1])),
                internal_drop_max=float(np.max(-np.diff(u)[:-1])),
                internal_shrink_fraction=float(np.mean(q[:-1] > 0)),
                w_mean=float(w.mean()), w_max=float(w.max()),
                proper=bool(np.all(f > 0)), transport_pass=transport,
                dual_pass=dual, joint_pass=transport and dual)
