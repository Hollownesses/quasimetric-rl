"""Evaluation-only shortest paths and full-graph scalar flow reference."""
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def shortest_to_goal(data, goal, costs=None):
    costs = data.costs if costs is None else np.asarray(costs)
    # CSR sums duplicates; explicitly minimize parallel edge costs instead.
    best = {}
    for s, t, cost in zip(data.src, data.dst, costs):
        best[int(s), int(t)] = min(best.get((int(s), int(t)), np.inf), float(cost))
    rows, cols, values = zip(*((t, s, c) for (s, t), c in best.items()))
    reverse = csr_matrix((values, (rows, cols)), shape=(data.n, data.n))
    return dijkstra(reverse, directed=True, indices=int(goal))


def _route_flows(data, structure, mu):
    f0 = np.zeros(data.e)
    f1 = np.zeros(data.e)
    source = structure["source"]
    for branch_id, route in enumerate(structure["branch_edges"]):
        for flow, chosen in ((f0, 1), (f1, 0)):
            mass = mu[source] if branch_id == chosen else 0.
            for k, edge in enumerate(route):
                if k:
                    mass += mu[data.src[edge]]
                flow[edge] = mass
    for flow in (f0, f1):
        mass = sum(flow[branch[-1]] for branch in structure["branch_edges"])
        for edge in structure["trunk_edges"]:
            mass += mu[data.src[edge]]
            flow[edge] = mass
    return f0, f1


def reference(data, structure, risk_budget):
    if risk_budget < 0 or not np.isfinite(risk_budget):
        raise ValueError("risk budget must be finite and nonnegative")
    if len(data.goals) != 1 or structure["family"] not in ("two_route", "shared_suffix"):
        raise ValueError("this certified reduction requires one goal and two forced branch suffixes")
    goal, mu = int(data.goals[0]), data.mu[0]
    if np.any(mu[np.arange(data.n) != goal] <= 0):
        raise ValueError("reference sign guarantee requires positive nonterminal query mass")
    f0, f1 = _route_flows(data, structure, mu)
    slope = f1 - f0
    p, c, epsilon = data.p_risk, data.costs, np.sqrt(risk_budget)

    def derivative(theta):
        f = f0 + theta * slope
        norm = np.sqrt(np.sum(f * f / p))
        return float(c @ slope + epsilon * np.sum(f * slope / p) / norm)

    if derivative(0) >= 0:
        theta = 0.
    elif derivative(1) <= 0:
        theta = 1.
    else:
        theta = float(brentq(derivative, 0, 1, xtol=1e-14))
    f = f0 + theta * slope
    norm = np.sqrt(np.sum(f * f / p))
    inflation = epsilon * f / (p * norm)
    distances = shortest_to_goal(data, goal, c + inflation)
    truth = shortest_to_goal(data, goal)
    ea, eb = structure["probe_edges"]
    true_gap = float(c[eb] + truth[data.dst[eb]] - c[ea] - truth[data.dst[ea]])
    margin = float(c[eb] + distances[data.dst[eb]] - c[ea] - distances[data.dst[ea]])
    theta_equal = float((f0[eb] / p[eb] - f0[ea] / p[ea]) /
                        (slope[ea] / p[ea] - slope[eb] / p[eb]))
    if not 0 < theta_equal < 1:
        raise ValueError("threshold reduction requires an interior first-edge balance")
    balanced = f0 + theta_equal * slope
    a_tail, b_tail = (branch[1:] for branch in structure["branch_edges"])
    kappa = float((np.sum(balanced[a_tail] / p[a_tail]) - np.sum(balanced[b_tail] / p[b_tail])) /
                  np.sqrt(np.sum(balanced * balanced / p)))
    sign_quantity = true_gap - epsilon * kappa
    tolerance = 1e-8 * max(1., abs(true_gap), abs(epsilon * kappa))
    classification = "active" if sign_quantity < -tolerance else "inactive" if sign_quantity > tolerance else "boundary"
    primal = float(mu @ distances)
    dual = float(c @ f + epsilon * norm)
    divergence = np.bincount(data.src, weights=f, minlength=data.n) - np.bincount(data.dst, weights=f, minlength=data.n)
    injection = mu.copy()
    injection[goal] = -mu.sum()
    conservation_error = float(np.max(abs(divergence - injection)))
    # In this generated topology each edge is its own shortest local connection.
    risk = float(p @ (inflation ** 2))
    if abs(dual - primal) > 1e-7 * max(1., abs(dual)) or conservation_error > 1e-10:
        raise ArithmeticError("reference primal/dual or flow consistency failure")
    if classification != "boundary" and np.sign(margin) != np.sign(sign_quantity):
        raise ArithmeticError("reference margin disagrees with analytic sign threshold")
    return dict(push="linear", risk_budget=risk_budget, epsilon=epsilon,
                mechanism=classification, evidence="analytic_two_route_reduction_with_fp64_checks",
                evidence_limit="structural exact sign theorem plus floating-point checks; not interval arithmetic or a neural optimum certificate",
                theta=theta, theta_equal=theta_equal, kappa=kappa, true_gap=true_gap,
                margin=margin, sign_quantity=sign_quantity, sign_tolerance=tolerance,
                strength=epsilon * kappa / true_gap,
                critical_budget=(true_gap / kappa) ** 2 if kappa > 0 else None,
                primal_value=primal, dual_upper=dual, primal_dual_gap=dual - primal,
                conservation_error=conservation_error, risk=risk,
                goal_distances=distances.tolist(), true_distances=truth.tolist(),
                inflation=inflation.tolist())
