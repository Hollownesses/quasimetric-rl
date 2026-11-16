"""Unchanged corridor neural game; only optimizer rates and schedule vary."""
import jax
import jax.numpy as jnp
import numpy as np

from experiments.neural_corridor_transport.model import Transport
from experiments.corridor_saddle_solvers.model import signed_gradient, bulk_metrics, tail_summary
from experiments.corridor_extraadam_tuning.optimizer import adam_normalizer, extraadam_step, rate_factor

CONFIG = dict(
    lr_w=3e-4, lr_us=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3],
    train_seeds=[2001, 2002, 2003], validation_seeds=[2101, 2102, 2103, 2104, 2105],
    screen_budget=40000, refine_budget=120000, log_every=200, tail_fraction=0.1,
    schedules=['constant', 'cosine_40k_100k_floor01'],
    beta1=0.0, beta2=0.999, eps=1e-8, wall_seconds=3000)


class NeuralSolver:
    calls = 2

    def __init__(self, spec):
        self.spec = spec
        self.base = Transport('neural_neural')
        self.tx = adam_normalizer()
        self.block = jax.jit(self._block, static_argnames=('length',))
        self.outputs = jax.jit(self._outputs)

    def initial(self, seed):
        old = self.base.initial(seed)
        params = dict(w=old['w'], u=old['u'])
        return dict(p=params, opt=self.tx.init(params), step=jnp.asarray(0, dtype=jnp.int32))

    def operator(self, params):
        return signed_gradient(lambda p: self.base.loss(p['w'], p['u']), params)

    def update(self, state):
        factor = rate_factor(2 * state['step'], self.spec['schedule'])
        rates = {k: self.spec['lr_' + k] * factor for k in ('w', 'u')}
        params, opt = extraadam_step(state['p'], state['opt'], self.operator, self.tx, rates)
        return dict(p=params, opt=opt, step=state['step'] + 1)

    def _outputs(self, state):
        return self.base.values(state['p']['w'], state['p']['u'])

    def _block(self, state, length):
        def body(s, _):
            s = self.update(s)
            return s, self._outputs(s)
        return jax.lax.scan(body, state, None, length=length)


def tail_metrics(w, u):
    m = bulk_metrics(w, u)
    tail = tail_summary(w, u)
    tail.update(
        C_max=float(m['C'].max()), inner_gap_max=float(m['inner_gap'].max()),
        dual_bound_min=float(m['repaired_dual_bound'].min()),
        transport_pass_fraction=float(m['transport_pass'].mean()),
        dual_pass_fraction=float(m['dual_pass'].mean()))
    # <= 1 is equivalent to satisfying all joint gates and the P-range gate.
    tail['normalized_worst_violation'] = max(
        tail['D_max'] / .01, max(0, 1 - tail['absorption_min']) / .01,
        max(0, 1 - tail['min_flow_min']) / .01, max(0, tail['C_max'] - 32) / 1.6,
        tail['dual_violation_max'] / .05, tail['inner_gap_max'] / 1.6,
        max(0, 32 - tail['dual_bound_min']) / 1.6, tail['P_range'] / .32)
    return tail


def spec(lr_u, schedule, seed, budget):
    return dict(id=f'u{lr_u:g}_{schedule}_seed{seed}', lr_w=CONFIG['lr_w'],
                lr_u=lr_u, schedule=schedule, seed=seed, gradient_budget=budget)


def rank_groups(runs):
    groups = {}
    for run in runs:
        s = run['spec']
        key = (s['lr_u'], s['schedule'])
        groups.setdefault(key, []).append(run)
    ranking = []
    for (lr_u, schedule), members in groups.items():
        assert sorted(r['spec']['seed'] for r in members) == CONFIG['train_seeds']
        ranking.append(dict(
            lr_u=lr_u, schedule=schedule,
            stable_seeds=sum(r['tail']['stable_pass'] for r in members),
            mean_joint_fraction=float(np.mean([r['tail']['joint_pass_fraction'] for r in members])),
            worst_violation=max(r['tail']['normalized_worst_violation'] for r in members),
            worst_P=max(r['tail']['P_max'] for r in members)))
    return sorted(ranking, key=lambda g: (-g['stable_seeds'], -g['mean_joint_fraction'],
                                         g['worst_violation'], g['worst_P'], g['lr_u'], g['schedule']))
