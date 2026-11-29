"""Exact frozen fits, finite-precision certificates and the restricted four-state example."""
import argparse
from pathlib import Path

import numpy as np

from experiments.objective_flow_analysis import calibrated_max as maximum
from experiments.objective_flow_analysis import feasible_normalization as scheme_a
from experiments.qrl_exact_hinge import finite as previous
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.qrl_paired_bellman.support import (
    BellmanSupport, MODES, ZETA, energies, nonterminal_weights, objective, residual_metrics,
)
from mechanism_suite.io import write_json


def designs(nu, goals, pairs, mode):
    """Weighted least squares on each column; normalizations use the joint measures."""
    matrices = []
    for k, goal in enumerate(goals):
        n = nu.shape[1]
        eye = np.eye(n)[:, np.arange(n) != goal]
        matrix = np.sqrt(nu[k, :, None]) * eye
        selected = pairs[pairs[:, 0] == k, 1:]
        if mode != "plain" and len(selected):
            u, v = selected.T
            extra = np.vstack((eye[u], eye[v])) if mode == "separate" else eye[u] - eye[v]
            matrix = np.vstack((matrix, np.sqrt(ZETA / len(pairs)) * extra))
        matrices.append(matrix)
    return matrices


def solve_table(support, nu, mode):
    values = np.zeros_like(nu)
    history = []
    matrices = designs(nu, support.goals, support.pairs, mode)
    for iteration in range(1, 2 * support.n + 2):
        target = support.backup(values)
        for k, (goal, matrix) in enumerate(zip(support.goals, matrices)):
            active = np.arange(support.n) != goal
            x, _, rank, _ = np.linalg.lstsq(matrix, matrix @ target[k, active], rcond=None)
            assert rank == len(x)
            values[k, active] = x
        frozen = objective(mode, energies(values - target, nu, support.pairs))
        residuals = residual_metrics(support, values, nu, support.pairs)
        history.append(dict(round=iteration, F=frozen, **residuals))
        if np.max(abs(values - support.backup(values))) < 1e-12:
            return values, history
    raise AssertionError("full-table fits did not reach a Bellman fixed point")


def path_sum(support, start, goal, next_edges, residual):
    seen = set()
    total = 0.
    while start != goal:
        assert start not in seen
        seen.add(start)
        total += residual[start]
        start = support.dst[next_edges[start]]
    return total


def certificate(support, nu, values, truth):
    """Check (4)–(7) on every state and every action pair when their hypotheses hold."""
    r = values - support.backup(values)
    eta = objective("paired", energies(r, nu, support.pairs))
    quadratic = 0.
    checked = dict(qualified_goals=0, path_bounds=0, action_bounds=0, certified_forks=0,
                   exact_branches=0, exact_ties=0)
    tol = 1e-9
    for k, goal in enumerate(support.goals):
        nonterminal = np.arange(support.n) != goal
        m = np.diag(nu[k])
        for _, u, v in support.pairs[support.pairs[:, 0] == k]:
            z = np.eye(support.n)[u] - np.eye(support.n)[v]
            m += (ZETA / len(support.pairs)) * np.outer(z, z)
        quadratic += r[k] @ m @ r[k]
        minimum = min(nu[k, nonterminal])
        cmin = min(support.costs)
        K2 = np.sum(1. / nu[k, nonterminal])
        if eta >= minimum * cmin**2:
            continue
        checked["qualified_goals"] += 1
        q = support.costs + values[k, support.dst]
        qstar = support.costs + truth[k, support.dst]
        errors = values[k] - truth[k]
        greedy = np.zeros(support.n, dtype=int)
        optimal = greedy.copy()
        for s in np.flatnonzero(nonterminal):
            edges = support.edges[s]
            greedy[s], optimal[s] = edges[np.argmin(q[edges])], edges[np.argmin(qstar[edges])]
            best = edges[q[edges] <= q[greedy[s]] + tol]
            true_best = edges[qstar[edges] <= qstar[optimal[s]] + tol]
            assert np.all(values[k, s] > values[k, support.dst[best]])
            if len(edges) < 2:
                continue
            pair_error = (q - qstar)[edges]
            assert np.ptp(pair_error) <= np.sqrt(K2 * eta) + tol
            checked["action_bounds"] += len(edges) * (len(edges) - 1)
            if np.max(abs(r)) < 1e-12:
                np.testing.assert_array_equal(best, true_best)
                checked["exact_branches"] += 1
                checked["exact_ties"] += int(len(true_best) > 1)
            if len(true_best) == 1:
                gap = np.partition(qstar[edges], 1)[1] - min(qstar[edges])
                if eta < min(minimum * cmin**2, gap**2 / K2):
                    np.testing.assert_array_equal(best, true_best)
                    checked["certified_forks"] += 1
        for s in np.flatnonzero(nonterminal):
            left = path_sum(support, s, goal, greedy, r[k])
            right = path_sum(support, s, goal, optimal, r[k])
            assert left - tol <= errors[s] <= right + tol
            assert abs(errors[s]) <= np.sqrt(K2 * eta) + tol
            checked["path_bounds"] += 1
    np.testing.assert_allclose(quadratic, eta, atol=1e-11, rtol=1e-12)
    return dict(eta_20=eta, **checked)


def restricted_values(theta):
    u, v = .2 + .8 * theta, .4 + .1 * theta
    return np.array([[1. + min(u, v), u, v, 0.]])


def restricted():
    # All remaining off-diagonal edges have cost 10, as in section 5.
    costs = np.full((4, 4), 10.)
    costs[0, [1, 2]], costs[[1, 2], 3] = 1., [1., 3.]
    src, dst = np.where(~np.eye(4, dtype=bool))
    support = BellmanSupport(4, src, dst, costs[src, dst], [3])
    pairs = np.array([[0, 1, 2]])
    weights = np.array([[1/3, 1/3, 1/3, 0.]])
    graph = CertificateGraph(src, dst, costs[src, dst], np.ones(len(src))/len(src), [3], weights)
    first = [np.flatnonzero((src == 0) & (dst == child)).item() for child in (1, 2)]
    rows = {}

    def score(theta, target, mode):
        return objective(mode, energies(restricted_values(theta) - target, weights, pairs))

    for mode in MODES:
        theta = 0.
        for iteration in range(1, 101):
            target = support.backup(restricted_values(theta))
            # The source is the minimum of two affine functions. Solve the quadratic
            # regression on each affine piece, including both endpoints.
            matrix, = designs(weights, [3], pairs, mode)
            candidates = []
            for left, right in ((0., 2/7), (2/7, 1.)):
                start = restricted_values(left)[0, :3]
                direction = matrix @ ((restricted_values(right)[0, :3] - start) / (right-left))
                offset = matrix @ (start - target[0, :3])
                candidates.append(np.clip(left - direction @ offset / (direction @ direction), left, right))
            new = min(candidates, key=lambda t: score(t, target, mode))
            delta, theta = abs(new-theta), new
            if delta < 1e-13:
                break
        else:
            raise AssertionError("restricted frozen fits did not converge")
        values = restricted_values(theta)
        row = dict(theta=theta, rounds=iteration, F=score(theta, target, mode),
                   **residual_metrics(support, values, weights, pairs), **graph.distances(values),
                   **graph.action(values, 0, first))
        expected = (90 - 378 * ZETA) / (65 + 147 * ZETA) if mode == "paired" else 1.
        np.testing.assert_allclose(theta, expected, atol=1e-12, rtol=0.)
        rows[mode] = row
    # In this family every modified edge cost is <= the observed cost. All four
    # historic linear-push objectives reduce to the same increasing mean distance.
    for theta in (0., 2/7, 1.):
        modified = costs.copy()
        modified[[1, 2], 3] = restricted_values(theta)[0, 1:3]
        field = maximum.reference(dict(src=src, dst=dst, cost=modified[src, dst], mu=weights[0, :3]))
        previous.check_table(field)
        assert np.all(field[src, dst] <= costs[src, dst])
        np.testing.assert_allclose(field[:, 3], restricted_values(theta)[0])
    values = restricted_values(1.)
    for name in ("qrl", "maximum", "A", "B"):
        rows[name] = dict(theta=1., F=None, **residual_metrics(support, values, weights, pairs),
                          **graph.distances(values), **graph.action(values, 0, first))
    return rows


def run(root):
    graphs = {}
    for name, case in maximum.graph_cases().items():
        mu = maximum.query_matrix(case).T
        goals = np.flatnonzero(mu.sum(axis=1) > 0)
        mu = mu[goals]
        nu = nonterminal_weights(mu, goals)
        support = BellmanSupport(mu.shape[1], case["src"], case["dst"], case["cost"], goals)
        p = case.get("p", np.full(len(support.src), 1./len(support.src)))
        graph = CertificateGraph(support.src, support.dst, support.costs, p, goals, mu)
        first = case.get("first", (0, 1))
        old, _ = previous.qrl(case, name, p)
        _, max_table = maximum.optimize(case, 1., return_field=True)
        raw_a, _ = scheme_a.fit(support.src, support.dst, support.costs, maximum.query_matrix(case), "linear", "low")
        a, _ = scheme_a.normalize(case, raw_a)
        b, _ = previous.solve_b(case, "highs-ds")
        fields = {label: table.T[goals] for label, table in
                  (("qrl", old), ("maximum", max_table), ("A", a), ("B", b))}
        history, checks, rows = {}, {}, {}
        for mode in MODES:
            fields[mode], history[mode] = solve_table(support, nu, mode)
            np.testing.assert_allclose(fields[mode], graph.truth, atol=1e-12, rtol=0.)
            checks[mode] = certificate(support, nu, fields[mode], graph.truth)
        for scale in (0., .98, 1.01, 1.2):
            checks[str(scale)] = certificate(support, nu, scale*graph.truth, graph.truth)
        for label, field in fields.items():
            rows[label] = dict(**graph.action(field, -1, first), **graph.distances(field),
                               **residual_metrics(support, field, nu, support.pairs),
                               F=history[label][-1]["F"] if label in history else None)
            # The dense graph also supplies a direct action. Check the actual start
            # decision over the whole log, rather than assuming a two-action policy.
            edges = support.edges[support.src[first[0]]]
            scores = support.costs[edges] + field[-1, support.dst[edges]]
            rows[label]["chosen_edges"] = edges[scores <= min(scores) + 1e-8]
            assert len(rows[label]["chosen_edges"]) == 1
            choice = first[0] if rows[label]["route"] == "a" else first[1]
            assert rows[label]["chosen_edges"][0] == choice
        graphs[name] = dict(rows=rows, history=history, checks=checks,
                            true_action=graph.action(graph.truth, -1, first))
    results = dict(graphs=graphs, restricted=restricted())
    write_json(root / "verification.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
