"""Solve the proposed calibrated maximum-relative-slack objective on small graphs.

The optimizer sees only local edge costs, query weights and quasimetric
inequalities. Shortest-path distances are computed only after optimization,
for checking the recovery theorem and its numerical optimality certificate.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.sparse.csgraph import shortest_path
from scipy.special import expit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.objective_flow_analysis.ranking_threshold import diamond, previous_six_node, solve


def query_matrix(case):
    if 'queries' in case:
        return case['queries']
    n = len(case['mu'])+1
    queries = np.zeros((n, n))
    queries[:-1, -1] = case['mu']
    return queries


def reference(case):
    n = len(query_matrix(case))
    graph = np.full((n, n), np.inf)
    np.fill_diagonal(graph, 0)
    graph[case['src'], case['dst']] = case['cost']
    return shortest_path(graph, directed=True)


def optimize(case, penalty, shaped=False, *, return_field=False):
    """Convex epigraph solve; no value, path or action-order targets."""
    mu = query_matrix(case)
    n = len(mu)
    pairs = [(s, g) for s in range(n) for g in range(n) if s != g]
    index = {pair: j for j, pair in enumerate(pairs)}
    size = len(pairs)+1
    rows = []
    for s, g in pairs:
        for mid in range(n):
            if mid == s or mid == g:
                continue
            row = np.zeros(size)
            row[index[s, g]], row[index[s, mid]], row[index[mid, g]] = 1, -1, -1
            rows.append(row)
    for s, g, cost in zip(case['src'], case['dst'], case['cost']):
        row = np.zeros(size)
        row[index[s, g]], row[-1] = 1, -cost
        rows.append(row)
    matrix = np.asarray(rows)
    weight = np.array([mu[s, g] for s, g in pairs])
    initial = np.r_[np.full(size-1, .1*np.min(case['cost'])), 1.]

    def utility(x):
        return -100*np.logaddexp(0, 5-x/100) if shaped else x

    def derivative(x):
        return expit(5-x/100) if shaped else np.ones_like(x)

    diagonal = np.trace(mu)*utility(0.)
    objective = lambda z: -(weight@utility(z[:-1])+diagonal)+penalty*(z[-1]-1)**2
    gradient = lambda z: np.r_[-weight*derivative(z[:-1]), 2*penalty*(z[-1]-1)]
    solution = minimize(objective, initial, jac=gradient,
                        constraints=[dict(type='ineq', fun=lambda z: -matrix@z, jac=lambda z: -matrix)],
                        bounds=[(0, None)]*(size-1)+[(1, None)], method='SLSQP',
                        options=dict(ftol=1e-12, maxiter=3000))
    assert solution.success, solution.message
    assert np.max(matrix@solution.x) < 1e-7
    field = np.zeros((n, n))
    for (s, g), value in zip(pairs, solution.x[:-1]):
        field[s, g] = value
    scale = max(1., np.max(field[case['src'], case['dst']]/case['cost']))
    calibrated = field/scale
    assert np.max(field[:, None, :]-field[:, :, None]-field[None, :, :]) < 1e-7
    assert np.max(calibrated[case['src'], case['dst']]-case['cost']) < 1e-10
    # Independent reference and scalar optimum are opened only after the solve.
    truth = reference(case)
    nominal = float(np.sum(mu*truth))
    if shaped:
        def radial_gradient(alpha):
            return np.sum(mu*derivative(alpha*truth)*truth)-2*penalty*(alpha-1)
        expected_scale = brentq(radial_gradient, 1., 1.+nominal/(2*penalty), xtol=1e-14)
    else:
        expected_scale = 1+nominal/(2*penalty)
    optimum = float(np.sum(mu*utility(expected_scale*truth))-penalty*(expected_scale-1)**2)
    score = float(np.sum(mu*utility(field))-penalty*(scale-1)**2)
    certificate_gap = optimum-score
    covered_error = float(np.max(np.abs(calibrated[mu > 0]-truth[mu > 0])))
    assert -1e-7 < certificate_gap < 1e-6
    assert abs(scale-expected_scale) < 1e-5
    assert covered_error < 1e-6
    result = dict(penalty=penalty, shaped=shaped, optimizer_iterations=int(solution.nit),
                  scale=float(scale), expected_scale=float(expected_scale),
                  nominal_query_cost=nominal, objective=score, optimal_upper=optimum,
                  certificate_gap=certificate_gap, covered_max_error=covered_error,
                  calibrated_max_edge_violation=float(np.max(calibrated[case['src'], case['dst']]-case['cost'])))
    if 'first' in case:
        ea, eb = case['first']
        a, b, g = case['dst'][ea], case['dst'][eb], n-1
        immediate_gap = case['cost'][eb]-case['cost'][ea]
        result.update(true_gap=float(immediate_gap+truth[b, g]-truth[a, g]),
                      raw_gap=float(immediate_gap+field[b, g]-field[a, g]),
                      calibrated_gap=float(immediate_gap+calibrated[b, g]-calibrated[a, g]))
    return (result, calibrated) if return_field else result


def full_pair_case():
    case = diamond([.105, .42, .14], np.full(5, .2), .02)
    source = np.array([.15, .6, .2, .05])
    goal = np.array([.1, .1, .1, .7])
    case['queries'] = np.outer(source, goal)
    fixed = np.array([.04, .54, .08, .18, .175])
    case['f0'] = fixed+np.array([0, 0, .105, .105, 0])
    case['f1'] = fixed+np.array([.105, .105, 0, 0, 0])
    return case


def error_identity(case):
    mu = query_matrix(case)
    truth = reference(case)
    nominal = np.sum(mu*truth)
    penalty = .7
    optimum_scale = 1+nominal/(2*penalty)
    optimum = nominal+nominal**2/(4*penalty)
    # Deliberately imperfect quasimetric fields, not optimized witnesses.
    candidates = [np.zeros_like(truth), .3*truth, 1.2*truth, 2.7*truth]
    changed = dict(case)
    changed['cost'] = case['cost']*np.linspace(.4, 2., len(case['cost']))
    candidates.append(reference(changed))
    output = []
    for field in candidates:
        scale = max(1., np.max(field[case['src'], case['dst']]/case['cost']))
        normalized_cost = np.sum(mu*field/scale)
        score = np.sum(mu*field)-penalty*(scale-1)**2
        gap = optimum-score
        geometry = scale*(nominal-normalized_cost)
        radial = penalty*(scale-optimum_scale)**2
        assert geometry > -1e-10
        assert abs(gap-geometry-radial) < 1e-10
        output.append(dict(gap=float(gap), geometry_term=float(geometry), scale_term=float(radial)))
    return output


def graph_cases():
    main = diamond([.2, .6, .2], np.full(5, .2), .2)
    unequal = diamond([.2, .6, .2], np.full(5, .2), .5)
    unequal['cost'] = np.array([1., 2., 3., .5, 1.])
    costs = np.array([[0., 1., 4., 8.], [3., 0., 1.5, 6.],
                      [2., 5., 0., 1.], [1., 2., 4., 0.]])
    src, dst = np.where(~np.eye(4, dtype=bool))
    dense = dict(src=src, dst=dst, cost=costs[src, dst],
                 queries=np.outer([.15, .6, .2, .05], [.1, .1, .1, .7]))
    return dict(diamond=main, six_node=previous_six_node(),
                full_pair=full_pair_case(), unequal_first_cost=unequal, dense_cycles=dense)


def run():
    cases = graph_cases()
    results = {}
    for name, case in cases.items():
        rows = [optimize(case, penalty, shaped) for shaped in (False, True) for penalty in (.1, 1., 10.)]
        results[name] = dict(solves=rows)
        if name in ('diamond', 'six_node', 'full_pair'):
            old = solve(case, .05 if name == 'full_pair' else np.sqrt(.05))
            results[name]['previous_mean_square'] = {k: old[k] for k in ('risk', 'learned_gap', 'true_gap')}
        if name == 'unequal_first_cost':
            selected = next(row for row in rows if row['penalty'] == 1 and not row['shaped'])
            assert selected['raw_gap'] < 0 and selected['calibrated_gap'] > 0
    return dict(neural_training_updates=0, environment_episodes=0, convex_solves=30,
                optimizer_uses_shortest_path_targets=False,
                cases=results, gap_identity=error_identity(cases['diamond']),
                note='Exact-arithmetic claims are proved separately. Floating-point certificates and recovery errors verify these finite synthetic instances only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
