"""Convex readout and price sampling for the neural QRL design.

The inputs are learned bounded quasimetric features, local costs, and queries.
No shortest-path distances or preferred actions are inputs.  This is a reference
solver, not an OGBench trainer or a certificate for unseen environment edges.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Readout:
    weights: np.ndarray
    prices: np.ndarray
    budget_price: float
    objective: float
    dual_objective: float
    active_rows: np.ndarray
    max_edge_ratio: float
    roundoff_scale: float


def solve_readout(edge_features, query_features, costs, query_mass, budget,
                  active_rows=None, add_per_pass=128):
    """Solve max mu' Q w, with A w <= c, w >= 0, and sum(w) <= budget.

    Each separation pass scans *all* rows of A.  The caller must recompute A
    after changing any shared encoder/head/preprocessing.  Accepting a cached
    A from a previous network would invalidate the local-cost guarantee.
    """
    a = np.asarray(edge_features, dtype=np.float64)
    q = np.asarray(query_features, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    mu = np.asarray(query_mass, dtype=np.float64)
    if a.ndim != 2 or q.ndim != 2 or a.shape[1] != q.shape[1]:
        raise ValueError("Expected edge/query matrices with the same feature width")
    if c.shape != (len(a),) or mu.shape != (len(q),) or not len(a):
        raise ValueError("Invalid costs or query masses")
    if not all(np.isfinite(x).all() for x in (a, q, c, mu)):
        raise ValueError("Non-finite input")
    if (a < 0).any() or (q < 0).any() or (a > 1).any() or (q > 1).any():
        raise ValueError("The reference design uses features in [0, 1]")
    if (c <= 0).any() or (mu < 0).any() or not np.isclose(mu.sum(), 1):
        raise ValueError("Positive costs and a probability measure are required")
    if not np.isfinite(budget) or budget <= 0 or add_per_pass < 1:
        raise ValueError("Invalid budget/separation batch")
    active = np.array([], dtype=np.int64) if active_rows is None else np.unique(active_rows).astype(np.int64)
    if ((active < 0) | (active >= len(a))).any():
        raise ValueError("Active row out of range")
    value = mu @ q
    while True:
        rows = np.vstack((a[active], np.ones(a.shape[1])))
        rhs = np.r_[c[active], budget]
        sol = linprog(-value, A_ub=rows, b_ub=rhs, bounds=(0, None),
                      method="highs", options={"dual_feasibility_tolerance": 1e-9,
                                              "primal_feasibility_tolerance": 1e-9})
        if not sol.success:
            raise RuntimeError(sol.message)
        weights = np.maximum(0., sol.x)
        ratios = a @ weights / c
        missing = np.setdiff1d(np.flatnonzero(ratios > 1 + 1e-9), active)
        if not len(missing):
            break
        take = missing[np.argsort(ratios[missing])[-add_per_pass:]]
        active = np.union1d(active, take)
    # This corrects solver roundoff only.  A substantive violation must never be
    # hidden by shrinking the entire critic, as in a max-calibration fallback.
    scale = max(1., float(ratios.max()), float(weights.sum() / budget))
    if scale > 1 + 1e-7:
        raise ArithmeticError("Unresolved local-cost violation")
    weights = weights / scale
    prices = np.zeros(len(a))
    prices[active] = np.maximum(0., -sol.ineqlin.marginals[:-1])
    nu = max(0., float(-sol.ineqlin.marginals[-1]))
    # A conservative dual correction gives an upper bound for this dictionary.
    nu = max(nu, float(np.max(value - a.T @ prices)))
    primal = float(value @ weights)
    dual = float(c @ prices + budget * nu)
    if dual < primal - 1e-8:
        raise ArithmeticError("Primal/dual values disagree")
    return Readout(weights, prices, nu, primal, dual, active,
                   float(np.max(a @ weights / c)), scale)


def price_sampling(prices, exploration=0., base=None):
    """Return proposal r and exact lambda/r; never use inverse log frequency.

    A positive exploration mixture is a sampling choice, not a constraint or
    permanent regularizer on the dual.  For total price Lambda > 0,
    lambda_e/r_e <= Lambda/(1-exploration).
    """
    lam = np.asarray(prices, dtype=np.float64)
    if lam.ndim != 1 or not len(lam) or (lam < 0).any() or not np.isfinite(lam).all():
        raise ValueError("Invalid edge prices")
    if not 0 <= exploration < 1:
        raise ValueError("Exploration must lie in [0, 1)")
    p = np.full(len(lam), 1 / len(lam)) if base is None else np.asarray(base, dtype=np.float64)
    if p.shape != lam.shape or (p <= 0).any() or not np.isfinite(p).all() or not np.isclose(p.sum(), 1):
        raise ValueError("The exploration base needs full support")
    total = lam.sum()
    r = (1-exploration) * lam/total + exploration*p if total else p.copy()
    ratio = np.divide(lam, r, out=np.zeros_like(lam), where=r > 0)
    return r, ratio
