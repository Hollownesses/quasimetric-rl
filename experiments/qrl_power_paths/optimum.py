"""Evaluation only. Solve the unrestricted power objective and certify a dual bound."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from experiments.qrl_budget_transfer.theory import CASES, case, solve
from experiments.qrl_budget_transfer.common import ROOT, save
from mechanism_suite.references import shortest_to_goal

OUT = ROOT / 'results/qrl_power_paths_20261213/graphs'


def utility(v, mode):
    return np.log1p(v) if mode == 'log8' else v / 100.


def slope(v, mode):
    return 1. / (1. + v) if mode == 'log8' else np.full_like(v, .01)


def certificate(d, st, mode, power, per_time=True):
    """For fixed allocation of the source, each arm is a path of nested suffixes."""
    assert not st['trunk_edges'] and len(st['branch_edges']) == 2 and len(d.goals) == 1
    routes = [np.asarray(r) for r in st['branch_edges']]
    mu, c = d.mu[0], d.costs
    prices = d.p_risk * c if per_time else d.p_risk
    assert all(d.src[r[0]] == st['source'] and d.dst[r[-1]] == d.goals[0]
               and np.array_equal(d.dst[r[:-1]], d.src[r[1:]]) for r in routes)

    def branch(r, logit):
        mass = mu[d.src[r]].copy()
        mass[0] *= expit(logit)
        log_share = -np.logaddexp(0., -logit)
        length = c[r].copy()
        for _ in range(150):
            value = np.cumsum(length[::-1])[::-1]
            derivative = slope(value, mode)
            flow = np.cumsum(mass * derivative)
            new = c[r] * np.power(c[r] * flow / prices[r], 1/(power-1))
            # A vanishing source-flow fraction can still carry a nonzero length at large p.
            e = r[0]
            new[0] = c[e] * np.exp((np.log(c[e]*mu[d.src[e]]*derivative[0]/prices[e])+log_share)/(power-1))
            if np.max(abs(new-length)) < 2e-14:
                return new, flow
            length = new
        raise ArithmeticError('branch residual')

    def split(z):
        la, fa = branch(routes[0], z)
        lb, fb = branch(routes[1], -z)
        return la.sum()-lb.sum(), (la,lb), (fa,fb)

    if split(np.inf)[0] <= 0:
        z = np.inf
    elif split(-np.inf)[0] >= 0:
        z = -np.inf
    else:
        z = brentq(lambda x: split(x)[0], -40.*power, 40.*power, xtol=1e-13)
    diff, lengths, flows = split(z)
    edge, flow = np.zeros_like(c), np.zeros_like(c)
    for r, l, f in zip(routes, lengths, flows):
        edge[r], flow[r] = l, f
    # One unused return edge. The induced shortest-path quasimetric realizes the other lengths.
    goal = int(d.goals[0])
    v = shortest_to_goal(d, goal, edge)
    for r in routes:
        np.testing.assert_allclose(v[d.src[r[1:]]], np.cumsum(edge[r][::-1])[::-1][1:], atol=1e-10)
    pressure = mu * slope(v, mode)
    divergence = np.bincount(d.src, flow, minlength=d.n) - np.bincount(d.dst, flow, minlength=d.n)
    demand = pressure.copy()
    demand[goal] -= pressure.sum()
    np.testing.assert_allclose(divergence, demand, atol=1e-11, rtol=1e-11)
    primal = mu @ utility(v, mode) - prices @ (edge/c)**power / power
    conjugate = power / (power-1)
    upper = mu @ utility(v, mode) - pressure @ v + prices @ (flow*c/prices)**conjugate / conjugate
    assert abs(upper-primal) < 2e-10
    a, b = st['probe_edges']
    gap = c[b] + v[d.dst[b]] - c[a] - v[d.dst[a]]
    return dict(margin=gap, values=v, edges=edge, flow=flow, fraction_A=expit(z),
                learned_path_gap=-diff, primal=primal, upper=upper, duality_gap=upper-primal)


def main():
    results = {}
    for name in CASES:
        d, st, budget = case(name)
        qrl = solve(d, st, budget, 'qrl')
        a, b = st['probe_edges']
        true = qrl['truth']
        row = dict(qrl=qrl, truth=d.costs[b] + true[d.dst[b]] - d.costs[a] - true[d.dst[a]])
        for mode in ('log8', 'lin8'):
            row[mode] = certificate(d, st, mode, 8)
            row[mode]['unit_weight_gap'] = certificate(d, st, mode, 8, False)['margin']
            row[mode]['unit_weight_gap32'] = certificate(d, st, mode, 32, False)['margin']
            row[mode]['sweep'] = {str(p):certificate(d, st, mode, p)['margin']
                                   for p in (4,8,16,32,64,128,256)}
            print(name, mode, round(qrl['margin'], 4),
                  [round(float(g),4) for g in row[mode]['sweep'].values()],
                  'alternate', round(row[mode]['unit_weight_gap'],4))
        results[name] = row
    save(OUT/'theory.json', results)


if __name__ == '__main__':
    main()
