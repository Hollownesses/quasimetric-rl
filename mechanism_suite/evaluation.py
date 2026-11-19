"""Independent policy evaluation, including cycles, undefined actions and parallel edges."""
import warnings

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def normalize_edge_mass(data, mass, goal):
    mass = np.asarray(mass, dtype=np.float64).copy()
    if mass.shape != (data.e,) or np.any(mass < 0) or not np.isfinite(mass).all():
        raise ValueError("invalid candidate action mass")
    mass[data.src == goal] = 0.
    totals = np.bincount(data.src, weights=mass, minlength=data.n)
    return np.divide(mass, totals[data.src], out=np.zeros_like(mass), where=totals[data.src] > 0)


def greedy_policy(data, values, goal, tie_tolerance=1e-7):
    scores = data.costs + np.asarray(values)[data.dst]
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite learned action score")
    minimum = np.full(data.n, np.inf)
    np.minimum.at(minimum, data.src, scores)
    return normalize_edge_mass(data, (scores <= minimum[data.src] + tie_tolerance).astype(float), goal)


def _reverse_reachable(matrix, initial):
    reverse = matrix.transpose().tocsr()
    marked = np.zeros(matrix.shape[0], dtype=bool)
    stack = list(np.flatnonzero(initial))
    marked[stack] = True
    while stack:
        node = stack.pop()
        predecessors = reverse.indices[reverse.indptr[node]:reverse.indptr[node + 1]]
        for predecessor in predecessors:
            if not marked[predecessor]:
                marked[predecessor] = True
                stack.append(int(predecessor))
    return marked


def _solve(matrix, rhs):
    if len(rhs) == 0:
        return np.empty(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        answer = np.asarray(spsolve(matrix.tocsc(), rhs))
    residual = np.max(abs(matrix @ answer - rhs))
    if not np.isfinite(answer).all() or residual > 1e-7 * max(1., np.max(abs(rhs))):
        raise ArithmeticError("policy evaluation linear system failed residual check")
    return answer


def evaluate_policy(data, policy, goal, query_mass, horizon):
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("positive integer horizon required")
    mu = np.asarray(query_mass, dtype=float)
    if mu.shape != (data.n,) or np.any(mu < 0) or not np.isclose(mu.sum(), 1):
        raise ValueError("evaluation query mass must be normalized")
    pi = np.asarray(policy, dtype=float).copy()
    if pi.shape != (data.e,) or np.any(pi < 0) or not np.isfinite(pi).all():
        raise ValueError("policy probabilities must be finite and nonnegative")
    pi[data.src == goal] = 0
    totals = np.bincount(data.src, weights=pi, minlength=data.n)
    defined = (totals > 0)
    defined[goal] = True
    if np.any(abs(totals[(totals > 0)] - 1) > 1e-6):
        raise ValueError("nonzero action probabilities must sum to one within each state")
    # Renormalize only numeric roundoff, never introduce fallback actions at zero-flow states.
    pi = np.divide(pi, totals[data.src], out=np.zeros_like(pi), where=totals[data.src] > 0)
    keep = pi > 0
    absorbing = np.flatnonzero(~defined | (np.arange(data.n) == goal))
    rows = np.r_[data.src[keep], absorbing]
    cols = np.r_[data.dst[keep], absorbing]
    values = np.r_[pi[keep], np.ones(len(absorbing))]
    transition = csr_matrix((values, (rows, cols)), shape=(data.n, data.n))
    number, labels = connected_components(transition, directed=True, connection="strong")
    rr, cc = transition.nonzero()
    closed = np.ones(number, dtype=bool)
    closed[labels[rr[labels[rr] != labels[cc]]]] = False
    bad_bottom = closed[labels] & (labels != labels[goal])
    improper = _reverse_reachable(transition, bad_bottom)
    undefined_reachable = _reverse_reachable(transition, ~defined)
    proper = ~improper
    hitting = proper.astype(float)
    mixed = np.flatnonzero(improper & ~bad_bottom)
    if len(mixed):
        hitting[mixed] = _solve(eye(len(mixed), format="csr") - transition[mixed][:, mixed],
                               np.asarray(transition[mixed][:, proper].sum(axis=1)).ravel())
    if np.min(hitting) < -1e-7 or np.max(hitting) > 1 + 1e-7:
        raise ArithmeticError("invalid hitting probability")
    hitting = np.clip(hitting, 0, 1)
    running = np.bincount(data.src, weights=pi * data.costs, minlength=data.n)
    transient = np.flatnonzero(proper & (np.arange(data.n) != goal))
    costs = np.full(data.n, np.inf)
    costs[goal] = 0.
    matrix = eye(len(transient), format="csr") - transition[transient][:, transient]
    costs[transient] = _solve(matrix, running[transient])
    finite_hitting = np.zeros(data.n)
    finite_hitting[goal] = 1
    finite_cost = np.zeros(data.n)
    for _ in range(horizon):
        finite_hitting = transition @ finite_hitting
        finite_cost = running + transition @ finite_cost
    all_proper = bool(np.all(proper[mu > 0]))
    all_defined = bool(not np.any(undefined_reachable[mu > 0]))
    occupancy = None
    if all_proper:
        visits = np.zeros(data.n)
        visits[transient] = _solve(matrix.T, mu[transient])
        occupancy = visits[data.src] * pi
    return dict(proper=all_proper, policy_defined_on_reachable_states=all_defined,
                hitting_probability=hitting, proper_states=proper,
                undefined_states=np.flatnonzero(~defined), state_cost=costs,
                success_probability=float(mu @ hitting), nonarrival_mass=float(mu @ (1 - hitting)),
                horizon=horizon, horizon_success=float(mu @ finite_hitting),
                expected_cost=float(mu[mu > 0] @ costs[mu > 0]) if all_proper else None,
                truncated_cost=float(mu @ finite_cost) if all_defined else None,
                truncated_cost_status="defined" if all_defined else "undefined_policy_no_imputed_cost",
                executed_flow=occupancy, policy=pi)


def decision_metrics(data, policy, truth, state, tolerance=1e-7, correction_threshold=0.1):
    edges = np.flatnonzero(data.src == state)
    pi = np.asarray(policy)[edges]
    if len(edges) == 0 or pi.sum() <= 0:
        return dict(defined=False, bad_probability=None, action_regret=None,
                    corrected=False, action_edges=edges.tolist(), probabilities=pi.tolist())
    pi = pi / pi.sum()
    scores = data.costs[edges] + truth[data.dst[edges]]
    if not np.isfinite(scores.min()):
        return dict(defined=False, bad_probability=None, action_regret=None,
                    corrected=False, reason="no supported route to goal")
    gaps = scores - scores.min()
    bad = float(pi[gaps > tolerance].sum())
    selected = pi > 0
    regret = float(pi[selected] @ gaps[selected])
    return dict(defined=True, bad_probability=bad, action_regret=regret,
                corrected=bool(bad <= correction_threshold),
                action_edges=edges.tolist(), probabilities=pi.tolist(), true_action_gaps=gaps.tolist())
