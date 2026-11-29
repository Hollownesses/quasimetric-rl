"""Paired population solves for the five graphs used in the Scheme A experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

from experiments.objective_flow_analysis import calibrated_max as maximum
from experiments.objective_flow_analysis import feasible_normalization as scheme_a
from experiments.objective_flow_analysis.ranking_threshold import solve as flow_qrl
from experiments.qrl_exact_hinge.certificates import CertificateGraph


def constraints(case):
    """Nonnegative off-diagonal d and one z per distinct action edge."""
    mu = maximum.query_matrix(case)
    n, m = len(mu), len(case["cost"])
    u, g = np.where(~np.eye(n, dtype=bool))
    index = np.full((n, n), -1, dtype=int)
    index[u, g] = np.arange(len(u))
    rows, rhs = [], []
    for s, goal in zip(u, g):
        for v in range(n):
            if v in (s, goal):
                continue
            row = np.zeros(len(u) + m)
            row[index[s, goal]], row[index[s, v]], row[index[v, goal]] = 1., -1., -1.
            rows.append(row)
            rhs.append(0.)
    for i, (s, v, cost) in enumerate(zip(case["src"], case["dst"], case["cost"])):
        row = np.zeros(len(u) + m)
        row[index[s, v]], row[len(u) + i] = 1., -1.
        rows.append(row)
        rhs.append(cost)
    return (u, g), np.array(rows), np.array(rhs)


def solve_b(case, algorithm):
    mu = maximum.query_matrix(case)
    pairs, matrix, bound = constraints(case)
    objective = np.r_[-mu[pairs], np.full(len(case["cost"]), 2.)]
    sol = linprog(objective, A_ub=matrix, b_ub=bound, bounds=(0., None), method=algorithm)
    if not sol.success:
        raise RuntimeError(sol.message)
    field = np.zeros_like(mu)
    field[pairs] = sol.x[:len(pairs[0])]
    x = np.maximum(field[case["src"], case["dst"]] - case["cost"], 0.)
    np.testing.assert_allclose(x, sol.x[len(pairs[0]):], rtol=0., atol=1e-9)
    return field, -float(sol.fun)


def qrl(case, name, p):
    budget = .0025 if name == "full_pair" else .05
    if name in ("diamond", "six_node", "full_pair"):
        solution = flow_qrl(case, np.sqrt(budget))
        return maximum.reference(dict(case, cost=case["cost"] + solution["inflation"])), budget
    # The previous flow reduction only covers the three archived reversal examples.
    # Use the general convex squared-budget problem for the two remaining graphs.
    mu = maximum.query_matrix(case)
    pairs, matrix, bound = constraints(case)
    n = len(pairs[0])
    objective = np.r_[-mu[pairs], np.zeros_like(p)]
    z0 = np.r_[np.full(n, .1 * min(case["cost"])), np.zeros_like(p)]
    sol = minimize(lambda z: objective @ z, z0, jac=lambda z: objective, method="SLSQP",
        bounds=[(0., None)] * len(z0),
        constraints=[dict(type="ineq", fun=lambda z: bound - matrix @ z, jac=lambda z: -matrix),
                     dict(type="ineq", fun=lambda z: budget - p @ z[n:]**2,
                          jac=lambda z: np.r_[np.zeros(n), -2. * p * z[n:]])],
        options=dict(ftol=1e-12, maxiter=2000))
    if not sol.success:
        raise RuntimeError(sol.message)
    field = np.zeros_like(mu)
    field[pairs] = sol.x[:n]
    x = np.maximum(field[case["src"], case["dst"]] - case["cost"], 0.)
    assert p @ x**2 <= budget + 1e-9
    # The tangent to the convex quadratic risk gives an LP outer bound.
    tangent = np.r_[np.zeros(n), 2. * p * sol.x[n:]]
    outer = linprog(objective, A_ub=np.vstack([matrix, tangent]),
                    b_ub=np.r_[bound, budget + p @ sol.x[n:]**2],
                    bounds=[(0., None)] * n + [(0., upper) for upper in np.sqrt(budget / p)])
    assert outer.success and abs(sol.fun - outer.fun) < 1e-6, (name, sol.fun, outer.fun)
    return field, budget


def check_table(field):
    triangle = (field[:, None, :] - field[:, :, None] - field[None, :, :]).max()
    assert field.min() >= -1e-8 and np.max(abs(np.diag(field))) <= 1e-8 and triangle <= 1e-8
    return float(triangle)


def probes(case, graph):
    truth = graph.truth.T
    fields = {f"scale_{k}": k * truth for k in (0., .3, 1.2, 2.7)}
    fields["edgewise"] = maximum.reference(dict(case, cost=case["cost"] * np.linspace(.4, 2., len(case["cost"]))))
    for discount in (.19, .20, .21):
        costs = case["cost"].copy()
        costs[case["tail_b"][0]] -= discount
        fields[f"discount_{discount}"] = maximum.reference(dict(case, cost=costs))
    out = {}
    for name, field in fields.items():
        check_table(field)
        out[name] = dict(**graph.audit(field.T, field[case["src"], case["dst"]]),
                         **graph.action(field.T, -1, case["first"]))
    return out


def run(root):
    results, endpoints = {}, []
    for name, case in maximum.graph_cases().items():
        mu = maximum.query_matrix(case)
        p = case.get("p", np.full(len(case["cost"]), 1. / len(case["cost"])))
        fits = {algorithm: solve_b(case, algorithm) for algorithm in ("highs-ds", "highs-ipm")}
        graph = CertificateGraph(case["src"], case["dst"], case["cost"], p, np.arange(len(mu)), mu.T)
        np.testing.assert_allclose(graph.truth.T, maximum.reference(case), atol=1e-12, rtol=0.)
        pair = case.get("first", (0, 1))  # Dense graph: 0->1 and 0->2, goal 3.
        b = {}
        for algorithm, (field, score) in fits.items():
            audit = graph.audit(field.T, field[case["src"], case["dst"]])
            np.testing.assert_allclose([audit["eta"], audit["S"], audit["max_query_error"],
                                        audit["J_exact"] - score], 0., atol=1e-8, rtol=0.)
            assert all(r["optimal_set_correct"] for r in audit["decisions"])
            b[algorithm] = dict(**audit, triangle_violation=check_table(field), raw_table=field.tolist())
        old, budget = qrl(case, name, p)
        _, max_field = maximum.optimize(case, 1., return_field=True)
        raw_a, _ = scheme_a.fit(case["src"], case["dst"], case["cost"], mu, "linear", "low")
        a, _ = scheme_a.normalize(case, raw_a)
        fields = dict(qrl=old, maximum=max_field, scheme_a=a, scheme_b=fits["highs-ds"][0])
        for method, field in fields.items():
            check_table(field)
            endpoints.append(dict(graph=name, method=method, **graph.action(field.T, -1, pair),
                                  **graph.distances(field.T)))
        results[name] = dict(qrl_budget=budget, p=p.tolist(), query_mass=mu.tolist(), src=graph.src.tolist(),
                             dst=graph.dst.tolist(), cost=graph.costs.tolist(), probe_edges=list(pair),
                             truth=graph.truth.T.tolist(), true_action=graph.action(graph.truth, -1, pair),
                             solves=b, delivered_tables={k: v.tolist() for k, v in fields.items()})
        if name == "diamond":
            results[name]["probes"] = probes(case, graph)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "verification.json").open("w") as f:
        json.dump(results, f, allow_nan=False, indent=2)
        f.write("\n")
    with (root / "endpoints.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=endpoints[0])
        writer.writeheader()
        writer.writerows(endpoints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    run(parser.parse_args().root)
