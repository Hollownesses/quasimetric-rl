"""Post-training checks for B2–B5. Distance arrays are indexed by (goal index, source)."""
from itertools import permutations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class CertificateGraph:
    def __init__(self, src, dst, costs, p, goals, mu, *, gamma=1., rho=0., tol=1e-8):
        self.src, self.dst = np.asarray(src), np.asarray(dst)
        self.costs, self.p = (np.asarray(x, dtype=float) for x in (costs, p))
        self.mu = np.asarray(mu, dtype=float)
        self.goals = np.asarray(goals)
        self.gamma, self.rho, self.tol = gamma, rho, tol
        if not (np.isfinite(gamma) and gamma > 0 and np.isfinite(rho) and rho >= 0):
            raise ValueError("require finite gamma > 0 and rho >= 0")
        if not (np.all(self.costs > 0) and np.all(self.p > 0) and np.isclose(self.p.sum(), 1.)
                and np.all(self.mu >= 0) and np.isclose(self.mu.sum(), 1.)):
            raise ValueError("expected positive costs and normalized edge/query weights")
        self.covered = self.mu > 0
        self.truth = self.shortest(self.costs)
        if not np.isfinite(self.truth).all():
            raise ValueError("expected a path from every state to every evaluation goal")
        self.nominal = float(np.sum(self.mu * self.truth))
        self.branches = []
        for k, goal in enumerate(self.goals):
            for state in np.flatnonzero(self.covered[k]):
                edges = np.flatnonzero(self.src == state)
                if state != goal and len(edges) > 1:
                    children = self.dst[edges]
                    if np.any((children != goal) & ~self.covered[k, children]):
                        raise ValueError("uncovered successor at evaluated branch")
                    self.branches.append((k, int(state), edges))

    def shortest(self, costs):
        # Reverse the edges to solve to all requested goals. Parallel actions
        # remain distinct in S, but shortest paths use the cheaper parallel edge.
        n = self.mu.shape[1]
        reverse = np.full((n, n), np.inf)
        np.minimum.at(reverse, (self.dst, self.src), costs)
        reverse[~np.isfinite(reverse)] = 0.
        return dijkstra(csr_matrix(reverse), indices=self.goals, directed=True)

    def distances(self, values):
        error = np.abs(values - self.truth)
        return dict(max_query_error=float(error[self.covered].max()),
                    weighted_mae=float(np.sum(self.mu * error)))

    def action(self, values, k, pair, *, tie_tolerance=None):
        a, b = pair
        va, vb = values[k, self.dst[[a, b]]]
        gap = (self.costs[b] + vb) - (self.costs[a] + va)
        tol = self.tol if tie_tolerance is None else tie_tolerance
        route = "a" if gap > tol else "b" if gap < -tol else "tie"
        return dict(d_a=float(va), d_b=float(vb), action_gap=float(gap), route=route)

    def audit(self, values, local):
        values, local = np.asarray(values, dtype=float), np.asarray(local, dtype=float)
        if values.shape != self.mu.shape or local.shape != self.costs.shape:
            raise ValueError("misaligned goal values or edge distances")
        x = np.maximum(local - self.costs, 0.)
        total, square = float(x.sum()), float(self.p @ x**2)
        inflated = self.shortest(self.costs + x) if total else self.truth
        xi, beta = inflated - self.truth, inflated - values
        phi, phi_xi, phi_beta = (float(np.sum(self.mu * v)) for v in (values, xi, beta))
        objective = phi - (1. + self.gamma) * total - self.rho * square
        eta = self.nominal - objective
        lower = self.gamma * total + self.rho * square + phi_beta
        slack = total - phi_xi
        residual = eta - lower - slack
        tol = self.tol
        assert abs(residual) <= tol and slack >= -tol and eta >= lower - tol and eta >= -tol
        assert xi.min() >= -tol and xi.max() <= total + tol and beta.min() >= -tol
        error = values - self.truth
        assert np.all(error[self.covered] <= eta / self.gamma + tol)
        assert np.max(-self.mu * error) <= eta + tol
        row = dict(C_star=self.nominal, phi=phi, S=total, H_p=square, J_exact=objective, eta=eta,
                   phi_xi=phi_xi, phi_beta=phi_beta, b2_lower=lower, b2_slack=slack,
                   b2_identity_residual=residual, **self.distances(values))
        decisions = []
        for k, state, edges in self.branches:
            children = self.dst[edges]
            actual = self.costs[edges] + values[k, children]
            target = self.costs[edges] + self.truth[k, children]
            # A direct-to-goal action has identically zero successor error.
            inv_mass = [1. / self.mu[k, u] if self.covered[k, u] else 0. for u in children]
            b3_margins, b4_margins = [], []
            for a, b in permutations(range(len(edges)), 2):
                delta = target[b] - target[a]
                gap = actual[b] - actual[a]
                ua, ub = children[[a, b]]
                identity = xi[k, ub] - xi[k, ua] + beta[k, ua] - beta[k, ub]
                assert abs(gap - delta - identity) <= tol
                b3_margins.append(gap - delta + eta * max(1. / self.gamma, inv_mass[b]))
                b4_margins.append(eta * max(1. / self.gamma, inv_mass[a], inv_mass[b]) - abs(gap - delta))
            assert min(b3_margins) >= -tol and min(b4_margins) >= -tol
            best = np.flatnonzero(target <= target.min() + tol)
            observed = np.flatnonzero(actual <= actual.min() + tol)
            correct = np.array_equal(best, observed)
            threshold, qualifies = None, False
            if len(best) == 1:
                a = best[0]
                threshold = float(min((target[b] - target[a]) / max(1. / self.gamma, inv_mass[b])
                                      for b in range(len(edges)) if b != a))
                qualifies = bool(eta < threshold - tol)
                if qualifies:
                    assert actual[a] < np.min(np.delete(actual, a))
            decisions.append(dict(state=state, goal=int(self.goals[k]), best_edges=edges[best].tolist(),
                predicted_edges=edges[observed].tolist(), optimal_set_correct=correct,
                b3_min_slack=float(min(b3_margins)), b4_min_slack=float(min(b4_margins)),
                b5_threshold=threshold, b5_certifies=qualifies))
        return dict(**row, decisions=decisions)
