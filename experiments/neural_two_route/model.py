"""Full neural local-complementarity game and paired fixed-d=0 controls."""
import math
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path('/Users/z./.codex/worktrees/5670/quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl/vendor/ogbench')
sys.path.insert(0, str(UPSTREAM / 'impls'))
from utils.networks import GCIQEValue
from experiments.ogbench_superflow.superflow import ScalarMLP
from experiments.corridor_extraadam_tuning.optimizer import adam_normalizer, extraadam_step, rate_factor
from experiments.neural_two_route.data import CASE_NAMES, problem


CONFIG = dict(seeds=[2001, 2002, 2003], gradient_budget=120000, log_every=400,
              lr_d=3e-4, lr_w=3e-4, lr_u=3e-4,
              schedule='cosine_40k_100k_floor01', beta1=0., beta2=.999, eps=1e-8,
              rho=64., risk_weight=1., hidden_dims=[128, 128], latent_dim=128,
              dim_per_component=8, initial_w=1., initial_u=1., tail_fraction=.1,
              deficit_max=.01, absorption_min=.99,
              cheap_probability_min=.9, full_P_fraction_max=.01,
              weighted_distance_relative_error_max=.05, tail_P_range_fraction_max=.01,
              geometry_tolerance=1e-4, wall_seconds=3600)


def cases():
    return [dict(id=f'{name}__{arm}__seed{seed}', problem=name, arm=arm, seed=seed)
            for name in CASE_NAMES for arm in ('fixed_zero', 'full') for seed in CONFIG['seeds']]


class NeuralGame:
    def __init__(self, spec):
        self.spec = spec; self.data = problem(spec['problem'])
        self.s = jnp.asarray(self.data['states']); self.goal = int(self.data['goal'])
        self.src = jnp.asarray(self.data['src']); self.dst = jnp.asarray(self.data['dst'])
        self.p = jnp.asarray(self.data['p'], dtype=jnp.float32)
        self.costs = jnp.asarray(self.data['costs'], dtype=jnp.float32)
        self.mu = jnp.asarray(self.data['mu'], dtype=jnp.float32)
        self.active = jnp.asarray(self.data['active'], dtype=jnp.float32)
        goals = jnp.broadcast_to(self.s[self.goal], self.s.shape)
        self.wx = jnp.concatenate([self.s[self.src], jnp.asarray(self.data['actions']), goals[self.src]], axis=1)
        self.ux = jnp.concatenate([self.s, goals], axis=1)
        self.wnet = ScalarMLP(tuple(CONFIG['hidden_dims']), math.log(math.expm1(CONFIG['initial_w'])))
        self.unet = ScalarMLP(tuple(CONFIG['hidden_dims']), math.log(CONFIG['initial_u'] / (CONFIG['rho'] - CONFIG['initial_u'])))
        self.dnet = GCIQEValue(tuple(CONFIG['hidden_dims']), CONFIG['latent_dim'], CONFIG['dim_per_component'], True)
        self.tx = adam_normalizer()
        self.block = jax.jit(self._block, static_argnames=('length',))
        self.outputs = jax.jit(self._outputs)
        self.distance_matrix = jax.jit(self._distance_matrix)

    def initial(self, seed):
        key = jax.random.PRNGKey(seed); wk, uk = jax.random.split(key)
        p = dict(w=self.wnet.init(wk, self.wx[:1])['params'],
                 u=self.unet.init(uk, self.ux[:1])['params'])
        if self.spec['arm'] == 'full':
            p['d'] = self.dnet.init(jax.random.fold_in(key, 42), self.s[:1], self.s[-1:])['params']
        return dict(p=p, opt=self.tx.init(p), step=jnp.asarray(0, dtype=jnp.int32))

    def encode(self, params):
        return self.dnet.apply({'params': params}, self.s, method=lambda module, x: module.phi(x))

    def distances(self, params):
        if self.spec['arm'] == 'fixed_zero':
            return jnp.zeros(len(self.s)), jnp.zeros(len(self.src))
        z = self.encode(params['d'])
        dg = self.dnet.apply({'params': params['d']}, z, z[self.goal], is_phi=True)
        de = self.dnet.apply({'params': params['d']}, z[self.src], z[self.dst], is_phi=True)
        return dg, de

    def values(self, params):
        w = self.active * jax.nn.softplus(self.wnet.apply({'params': params['w']}, self.wx))
        u = (CONFIG['rho'] * jax.nn.sigmoid(self.unet.apply({'params': params['u']}, self.ux))).at[self.goal].set(0.)
        dg, de = self.distances(params)
        return w, u, dg, de

    def loss(self, params):
        w, u, dg, de = self.values(params)
        A = self.costs + dg[self.dst] - dg[self.src]
        S = jnp.sum(self.p * w * jax.nn.relu(A))
        R = jnp.sum(self.p * jax.nn.relu(de - self.costs) ** 2)
        return S + CONFIG['risk_weight'] * R + self.mu @ u + jnp.sum(self.p * w * (u[self.dst] - u[self.src]))

    def operator(self, params):
        gradients = jax.grad(self.loss)(params)
        return {k: jax.tree_util.tree_map(lambda v: -v, g) if k == 'u' else g
                for k, g in gradients.items()}

    def update(self, state):
        factor = rate_factor(2 * state['step'], CONFIG['schedule'])
        rates = {k: CONFIG['lr_' + k] * factor for k in state['p']}
        p, opt = extraadam_step(state['p'], state['opt'], self.operator, self.tx, rates)
        return dict(p=p, opt=opt, step=state['step'] + 1)

    def _outputs(self, state):
        return self.values(state['p'])

    def _distance_matrix(self, state):
        if self.spec['arm'] == 'fixed_zero':
            return jnp.zeros((len(self.s), len(self.s)))
        z = self.encode(state['p']['d'])
        return self.dnet.apply({'params': state['p']['d']}, z[:, None, :], z[None, :, :], is_phi=True)

    def _block(self, state, length):
        def body(s, _):
            s = self.update(s)
            return s, self._outputs(s)
        return jax.lax.scan(body, state, None, length=length)
