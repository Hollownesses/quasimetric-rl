"""Verify normalize-before-push QRL on the five calibrated-maximum graphs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.objective_flow_analysis.calibrated_max import (
    graph_cases, optimize as solve_maximum, query_matrix, reference,
)
from experiments.objective_flow_analysis.ranking_threshold import solve as solve_mean_square


STARTS = ('low', 'source_high', 'all_high')
OBJECTIVES = ('linear', 'softplus')
TOL = 1e-8
LONG_COST = 2.


def excess(edge_distances, costs):
    return np.maximum(edge_distances / costs - 1., 0.)


def normalize(case, field):
    relative = excess(field[case['src'], case['dst']], case['cost'])
    scale = 1. + np.linalg.norm(relative)
    return field / scale, float(scale)


def fit(src, dst, cost, mu, objective, start):
    """Maximize utility(d/a) with a >= 1 + ||[d_E/c - 1]_+||_2."""
    n = len(mu)
    u, g = np.where(~np.eye(n, dtype=bool))
    pair = np.full((n, n), -1, dtype=int)
    pair[u, g] = np.arange(len(u))
    edge = pair[src, dst]
    weight = mu[u, g]
    rows = []
    for s, goal in zip(u, g):
        for k in range(n):
            if k in (s, goal):
                continue
            row = np.zeros(len(u) + 1)
            row[pair[s, k]] = row[pair[k, goal]] = 1.
            row[pair[s, goal]] = -1.
            rows.append(row)
    # These supporting planes are implied by the norm constraint. Keeping them
    # explicit gives SLSQP valid edge slopes even at its nonsmooth vertex.
    for index, c in zip(edge, cost):
        row = np.zeros(len(u) + 1)
        row[index], row[-1] = -1. / c, 1.
        rows.append(row)
    linear = np.array(rows)

    def norm_slack(z):
        return z[-1] - (1. + np.linalg.norm(excess(z[edge], cost)))

    def norm_jac(z):
        direction = excess(z[edge], cost)
        norm = np.linalg.norm(direction)
        if norm > 0.:
            direction /= norm
        edge_grad = np.bincount(edge, weights=direction / cost, minlength=len(u))
        return np.r_[-edge_grad, 1.]

    def loss_and_grad(z):
        x = z[:-1] / z[-1]
        if objective == 'softplus':
            # U(x) - U(0), evaluated without subtracting two numbers near -500.
            value = -100. * np.log1p(expit(5.) * np.expm1(-x / 100.))
            weighted_slope = weight * expit(5. - x / 100.)
        else:
            value = x
            weighted_slope = weight
        return -(weight @ value), np.r_[-weighted_slope, weighted_slope @ x] / z[-1]

    raw_start = np.full(len(u), .1 * cost.min())
    if start == 'source_high':
        raw_start[u == 0] = 2. * cost.max()
    elif start == 'all_high':
        raw_start[:] = 2. * cost.max()
    initial_excess = excess(raw_start[edge], cost)
    initial_scale = 1. + np.linalg.norm(initial_excess)
    sol = minimize(loss_and_grad, np.r_[raw_start, initial_scale], jac=True,
                   bounds=[(0., None)] * len(u) + [(1., None)],
                   constraints=[dict(type='ineq', fun=lambda z: linear @ z, jac=lambda z: linear),
                                dict(type='ineq', fun=norm_slack, jac=norm_jac)],
                   method='SLSQP', options=dict(ftol=1e-12, maxiter=1000))
    if not sol.success:
        raise RuntimeError(f'{objective}/{start}: {sol.message}')
    assert np.min(linear @ sol.x) >= -TOL and norm_slack(sol.x) >= -TOL
    raw = np.zeros_like(mu)
    raw[u, g] = sol.x[:-1]
    return raw, dict(objective=objective, start=start, iterations=int(sol.nit),
                     initial_scale=float(initial_scale), initial_violating_edges=int(np.count_nonzero(initial_excess)),
                     solver_denominator=float(sol.x[-1]))


def branch_gap(case, field):
    a, b = case['first']
    dst, cost = case['dst'], case['cost']
    return float((cost[b] + field[dst[b], -1]) - (cost[a] + field[dst[a], -1]))


def measure(case, truth, field):
    """Recompute the delivered table from raw distances, then check (1) and (5)–(8)."""
    mu = query_matrix(case)
    out, scale = normalize(case, field)
    error = truth - out
    absolute = np.abs(error)
    eta = float(np.sum(mu * truth) - np.sum(mu * out))
    mae = float(np.sum(mu * absolute))
    triangle = float(np.max(out[:, None, :] - out[:, :, None] - out[None, :, :]))
    edge_over = float(np.maximum(out[case['src'], case['dst']] - case['cost'], 0.).max())
    point_over = float(np.maximum(-error, 0.).max())
    assert field.min() >= -TOL and np.all(np.diag(field) == 0.)
    assert max(scale * triangle, edge_over, point_over, abs(eta - mae)) < TOL
    assert np.max(mu * absolute) <= eta + TOL
    far = truth >= LONG_COST
    mass = float(mu[far].sum())
    assert mass > 0.
    far_mae = float(np.sum(mu[far] * absolute[far]) / mass)
    assert mass * far_mae <= eta + TOL
    row = dict(scale=scale, linear_eta=eta, weighted_mae=mae,
               covered_max_error=float(absolute[mu > 0.].max()),
               edge_violation=edge_over, triangle_violation=triangle, all_pairs_overestimate=point_over,
               long_mass=mass, long_mae=far_mae, long_bound=eta / mass)
    if 'first' in case:
        a, b = case['dst'][list(case['first'])]
        true_gap = branch_gap(case, truth)
        gap = branch_gap(case, out)
        residual = gap - true_gap - (error[a, -1] - error[b, -1])
        assert abs(residual) < TOL
        assert -eta / mu[b, -1] - TOL <= gap - true_gap <= eta / mu[a, -1] + TOL
        row.update(true_gap=true_gap, raw_gap=branch_gap(case, field),
                   action_gap=gap, action_identity_residual=float(residual))
    return row


def check_decisions(case, truth, out):
    """Compare optimal action sets, including ties, at every covered branching decision."""
    mu = query_matrix(case)
    decisions = ties = 0
    for s, g in zip(*np.nonzero(mu)):
        edges = np.flatnonzero(case['src'] == s)
        if s == g or len(edges) < 2:
            continue
        children, costs = case['dst'][edges], case['cost'][edges]
        assert np.all((mu[children, g] > 0.) | (children == g))
        expected = costs + truth[children, g]
        observed = costs + out[children, g]
        best = expected <= expected.min() + TOL
        np.testing.assert_array_equal(observed <= observed.min() + TOL, best)
        decisions += 1
        ties += int(best.sum() > 1)
    return dict(branching_decisions=decisions, tied_optima=ties)


def assess_fit(case, truth, raw, info):
    out, _ = normalize(case, raw)
    metrics = measure(case, truth, raw)
    mu = query_matrix(case)
    if info['objective'] == 'softplus':
        def utility(x):
            return -100. * np.logaddexp(0., 5. - x / 100.)
        upper, achieved = (float(np.sum(mu * utility(x))) for x in (truth, out))
        min_slope = expit(5. - truth.max() / 100.)
        assert metrics['linear_eta'] <= (upper - achieved) / min_slope + TOL
    else:
        upper, achieved = (float(np.sum(mu * x)) for x in (truth, out))
    assert abs(info['solver_denominator'] - metrics['scale']) < TOL
    assert abs(upper - achieved) < TOL and metrics['covered_max_error'] < TOL
    return dict(**info, **metrics, objective_value=achieved, optimal_upper=upper,
                objective_gap=upper - achieved, **check_decisions(case, truth, out),
                raw_distance=raw.tolist())


def baselines(name, case):
    maximum = solve_maximum(case, penalty=1.)
    result = dict(maximum_lambda_one=maximum)
    if name in ('diamond', 'six_node', 'full_pair'):
        budget = .0025 if name == 'full_pair' else .05
        old = solve_mean_square(case, np.sqrt(budget))
        # The old optimal field is the shortest-path table for its inflated costs.
        raw = reference(dict(case, cost=case['cost'] + np.array(old['inflation'])))
        out, scale = normalize(case, raw)
        assert abs(branch_gap(case, raw) - old['learned_gap']) < TOL
        assert branch_gap(case, out) < 0. < old['true_gap']
        result['previous_mean_square'] = dict(budget=budget, risk=old['risk'],
                                              raw_gap=old['learned_gap'], scale_A=scale,
                                              posthoc_gap=branch_gap(case, out))
    return result


def imperfect_fields(cases):
    case = cases['diamond']
    truth = reference(case)
    # Use the same five probe fields as the maximum-method report.
    fields = {f'{factor:g} * D': factor * truth for factor in (0., .3, 1.2, 2.7)}
    changed_cost = case['cost'] * np.linspace(.4, 2., len(case['cost']))
    fields['edgewise rescaling'] = reference(dict(case, cost=changed_cost))
    probes = {name: measure(case, truth, field) for name, field in fields.items()}
    # Every diamond edge is tight in D, hence all five exceed their cost by 20%.
    np.testing.assert_allclose(probes['1.2 * D']['scale'], 1. + .2 * np.sqrt(5.), rtol=0., atol=1e-14)

    # Only the test field uses a cheaper b -> g edge. Evaluation keeps the real graph.
    threshold = []
    for discount in (.19, .20, .21):
        changed_cost = case['cost'].copy()
        changed_cost[case['tail_b'][0]] -= discount
        field = reference(dict(case, cost=changed_cost))
        threshold.append(dict(discount=discount, **measure(case, truth, field)))
    np.testing.assert_allclose([p['linear_eta'] for p in threshold], [.038, .04, .044], rtol=0., atol=TOL)
    np.testing.assert_allclose([p['action_gap'] for p in threshold], [.01, 0., -.01], rtol=0., atol=TOL)

    unequal = cases['unequal_first_cost']
    truth = reference(unequal)
    double = measure(unequal, truth, 2. * truth)
    assert double['raw_gap'] < 0. < double['action_gap']
    return dict(diamond=probes, sufficient_condition=threshold, unequal_double_distance=double)


def run():
    cases = graph_cases()
    results = {}
    for name, case in cases.items():
        mu = query_matrix(case)
        fits = [fit(case['src'], case['dst'], case['cost'], mu, objective, start)
                for objective in OBJECTIVES for start in STARTS]
        # Truth, old solutions and decisions are opened only after all fits on this graph.
        truth = reference(case)
        rows = [assess_fit(case, truth, raw, info) for raw, info in fits]
        results[name] = dict(src=case['src'].tolist(), dst=case['dst'].tolist(), cost=case['cost'].tolist(),
                             queries=mu.tolist(), reference_distance=truth.tolist(),
                             fits=rows, **baselines(name, case))
    all_rows = [row for result in results.values() for row in result['fits']]
    summary = dict(fits=len(all_rows), distinct_objectives=len(cases) * len(OBJECTIVES),
                   max_covered_error=max(row['covered_max_error'] for row in all_rows),
                   max_abs_objective_gap=max(abs(row['objective_gap']) for row in all_rows),
                   max_edge_violation=max(row['edge_violation'] for row in all_rows),
                   max_triangle_violation=max(row['triangle_violation'] for row in all_rows),
                   max_all_pairs_overestimate=max(row['all_pairs_overestimate'] for row in all_rows),
                   max_long_mae=max(row['long_mae'] for row in all_rows),
                   decisions_checked=sum(row['branching_decisions'] for row in all_rows),
                   ties_checked=sum(row['tied_optima'] for row in all_rows))
    return dict(method='feasible_normalization', graph_source='calibrated_max.graph_cases',
                numpy_version=np.__version__, scipy_version=scipy.__version__, tolerance=TOL,
                long_cost_threshold=LONG_COST, neural_updates=0, environment_episodes=0,
                summary=summary, cases=results, imperfect_fields=imperfect_fields(cases))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
