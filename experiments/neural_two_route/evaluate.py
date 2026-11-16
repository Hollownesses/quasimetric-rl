"""Post-update finite-graph diagnostics; references never enter gradients."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path

from experiments.neural_two_route.data import incidence


def reference(data):
    n = len(data['states']); goal = int(data['goal'])
    adjacency = np.full((n, n), np.inf); np.fill_diagonal(adjacency, 0.)
    adjacency[data['src'], data['dst']] = data['costs']
    distances = shortest_path(adjacency, directed=True)
    active = data['active']; B = incidence(data)[:-1, active]
    result = linprog(data['costs'][active], A_eq=B, b_eq=data['mu'][:-1],
                     bounds=(0, None), method='highs')
    assert result.success
    optimal = float(data['mu'] @ distances[:, goal])
    assert abs(result.fun - optimal) < 1e-9
    costs = []
    for branch in (data['upper'], data['lower']):
        ids = [int(np.flatnonzero((data['src'] == a) & (data['dst'] == b))[0])
               for a, b in zip(branch[:-1], branch[1:])]
        costs.append(float(data['costs'][ids].sum()))
    return dict(goal_distance=distances[:, goal], all_distances=distances,
                optimal_query_cost=optimal, cheap_cost=costs[0], expensive_cost=costs[1],
                source_gap=costs[1] - costs[0], optimal_flow=result.x,
                source_K=float(np.sqrt(len(data['upper'][:-1]) / data['p'][0])))


def measurements(data, w, u, dg, de, ref, arm):
    w, u, dg, de = [np.atleast_2d(np.asarray(x, dtype='float64')) for x in (w, u, dg, de)]
    src, dst = data['src'], data['dst']; n = len(data['states']); goal = int(data['goal'])
    f = w * data['p']; active = data['active']; cost = data['costs']; mu = data['mu']
    balance = f @ incidence(data).T
    residual = mu[None, :-1] - balance[:, :-1]
    deficits = np.maximum(residual, 0); D = deficits.sum(axis=1)
    A = cost + dg[:, dst] - dg[:, src]
    S = (f * np.maximum(A, 0)).sum(axis=1)
    R = (np.maximum(de - cost, 0) ** 2 * data['p']).sum(axis=1)
    C = f @ cost; P = S + R + 64 * D
    H = S + R + (u[:, :-1] * residual).sum(axis=1)
    outgoing = np.zeros((len(w), n))
    for e in np.flatnonzero(active):
        outgoing[:, src[e]] += f[:, e]
    pi = np.divide(f, outgoing[:, src], out=np.zeros_like(f), where=outgoing[:, src] > 0)
    pi[:, ~active] = 0
    hitting = np.zeros((len(w), n)); hitting[:, goal] = 1
    J = np.zeros_like(hitting)
    for s in range(goal - 1, -1, -1):
        edges = np.flatnonzero((src == s) & active)
        hitting[:, s] = (pi[:, edges] * hitting[:, dst[edges]]).sum(axis=1)
        J[:, s] = (pi[:, edges] * (cost[edges] + J[:, dst[edges]])).sum(axis=1)
    visits = np.broadcast_to(mu, (len(w), n)).copy(); executed = np.zeros_like(f)
    for s in range(goal):
        for e in np.flatnonzero((src == s) & active):
            executed[:, e] = visits[:, s] * pi[:, e]
            visits[:, dst[e]] += executed[:, e]
    ratios = np.divide(f, executed, out=np.full_like(f, np.inf), where=executed > 0)
    coverage = ratios.min(axis=1)
    coverage = np.where(np.isfinite(coverage), coverage, 0.)
    proper = (hitting[:, mu > 0] >= 1 - 1e-8).all(axis=1)
    cheap_probability = pi[:, 0]
    query_cost = J @ mu
    source_out = outgoing[:, 0]
    absorption = f[:, dst == goal].sum(axis=1)
    decision = proper & (cheap_probability >= .9)
    transport = proper & (D <= .01) & (absorption >= .99) & (source_out >= .99 * mu[0])
    inner_gap = P - H
    dual_violation = np.maximum(u[:, src[active]] - u[:, dst[active]] - np.maximum(A[:, active], 0), 0).max(axis=1)
    weighted_error = np.abs(dg - ref['goal_distance']) @ mu
    source_error = np.abs(dg[:, 0] - ref['cheap_cost'])
    edge_triangle_violation = np.maximum(dg[:, src] - dg[:, dst] - de, 0).max(axis=1)
    if arm == 'full':
        fit = (P <= .01 * ref['optimal_query_cost']) & (weighted_error <= .05 * ref['optimal_query_cost']) & (edge_triangle_violation <= 1e-4)
        optimum = 0.
    else:
        fit = P <= 1.05 * ref['optimal_query_cost']
        optimum = ref['optimal_query_cost']
    safe_coverage = np.maximum(np.minimum(coverage, 1.), 1e-300)
    bound = S / (safe_coverage * mu[0]) + ref['source_K'] * np.sqrt(R)
    bound = np.where((coverage > 0) & proper, bound, 1e300)
    certificate = proper & (bound <= .1 * ref['source_gap'])
    first_lower = int(data['branch_length'])
    margin = cost[first_lower] + dg[:, dst[first_lower]] - cost[0] - dg[:, dst[0]]
    greedy_cheap = np.where(margin > 1e-6, 1., np.where(margin < -1e-6, 0., .5))
    positive = mu[:-1] > 0
    relative = (deficits[:, positive] / mu[:-1][positive]).max(axis=1)
    zero_deficit = deficits[:, ~positive].sum(axis=1)
    return dict(P=P, H=H, S=S, R=R, D=D, C=C, penalty_excess=P - optimum,
                inner_gap=inner_gap, absorption=absorption, source_out=source_out,
                proper=proper, cheap_probability=cheap_probability, source_cost=J[:, 0],
                source_regret=J[:, 0] - ref['cheap_cost'], query_cost=query_cost,
                query_regret=query_cost - ref['optimal_query_cost'], candidate_flow_mass=f.sum(axis=1),
                executed_flow_mass=executed.sum(axis=1), occupancy_coverage_min=coverage,
                positive_source_relative_deficit=relative, zero_source_deficit=zero_deficit,
                d_source=dg[:, 0], source_distance_error=source_error,
                weighted_distance_error=weighted_error, maximum_distance_error=np.abs(dg - ref['goal_distance']).max(axis=1),
                distance_edge_violation=np.maximum(de - cost, 0).max(axis=1),
                edge_triangle_violation=edge_triangle_violation,
                greedy_cheap_probability=greedy_cheap, greedy_margin=margin,
                dual_violation=dual_violation, source_regret_bound=bound,
                decision_pass=decision, transport_pass=transport, operational_pass=decision & transport,
                fit_pass=fit, full_pass=decision & transport & fit, certificate_pass=certificate)


def single_metrics(*args):
    return {k: bool(v[0]) if v.dtype == bool else float(v[0]) for k, v in measurements(*args).items()}


def summarize_tail(data, outputs, ref, arm):
    m = measurements(data, *outputs, ref, arm)
    prange = float(np.ptp(m['P'])); limit = .01 * ref['optimal_query_cost']
    out = dict(iterates=len(outputs[0]), P_range=prange, P_range_limit=limit,
               P_min=float(m['P'].min()), P_max=float(m['P'].max()),
               D_max=float(m['D'].max()), R_max=float(m['R'].max()), S_max=float(m['S'].max()),
               cheap_probability_min=float(m['cheap_probability'].min()),
               source_cost_max=float(m['source_cost'].max()), query_regret_max=float(m['query_regret'].max()),
               absorption_min=float(m['absorption'].min()), coverage_min=float(m['occupancy_coverage_min'].min()),
               relative_deficit_max=float(m['positive_source_relative_deficit'].max()),
               dual_violation_max=float(m['dual_violation'].max()),
               weighted_distance_error_max=float(m['weighted_distance_error'].max()),
               source_regret_bound_max=float(m['source_regret_bound'].max()))
    for name in ('decision', 'transport', 'operational', 'fit', 'full', 'certificate'):
        values = m[name + '_pass']
        out[name + '_pass_fraction'] = float(values.mean())
        out['stable_' + name] = bool(values.all() and prange <= limit)
    return out
