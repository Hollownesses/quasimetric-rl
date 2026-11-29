"""One-step targets and losses on a logged deterministic graph, in [goal, state] order."""
from itertools import combinations

import numpy as np


MODES = ("plain", "separate", "paired")
ZETA = .20
REFRESH = 25


class BellmanSupport:
    def __init__(self, n, src, dst, costs, goals):
        self.n = n
        self.src, self.dst, self.goals = (np.asarray(x, dtype=int) for x in (src, dst, goals))
        self.costs = np.asarray(costs, dtype=float)
        if self.src.shape != self.dst.shape or self.costs.shape != self.src.shape:
            raise ValueError("one source, successor and cost are required per edge")
        if not np.all(np.isfinite(self.costs) & (self.costs > 0)):
            raise ValueError("positive finite costs required")
        if any(a.ndim != 1 or a.size == 0 or a.min() < 0 or a.max() >= n
               for a in (self.src, self.dst, self.goals)):
            raise ValueError("invalid state or goal IDs")
        self.edges = [np.flatnonzero(self.src == s) for s in range(n)]
        triples = []
        for k, goal in enumerate(self.goals):
            for s, edges in enumerate(self.edges):
                if s == goal:
                    continue
                if not len(edges):
                    raise ValueError("missing outgoing actions for a nonterminal state")
                triples.extend((k, u, v) for u, v in combinations(np.unique(self.dst[edges]), 2))
        self.pairs = np.asarray(triples, dtype=int).reshape(-1, 3)

    def backup(self, values):
        """Scan every outgoing action, then impose absorbing evaluation at each goal."""
        v = np.asarray(values)
        if v.shape != (len(self.goals), self.n):
            raise ValueError("expected [goal, state] distances")
        out = np.full(v.shape, np.inf, dtype=v.dtype)
        for k, goal in enumerate(self.goals):
            np.minimum.at(out[k], self.src, self.costs.astype(v.dtype) + v[k, self.dst])
            out[k, goal] = 0.
        return out


def nonterminal_weights(mu, goals):
    weights = np.array(mu, dtype=float, copy=True)
    weights[np.arange(len(goals)), goals] = 0.
    if np.any(weights < 0) or not np.isfinite(weights).all() or not weights.sum() > 0:
        raise ValueError("expected positive total nonterminal mass")
    return weights / weights.sum()


def energies(errors, weights, pairs):
    """Return B, independent successor squares, and squared successor difference."""
    base = float(np.sum(weights * np.square(errors)))
    if not len(pairs):
        return base, 0., 0.
    k, u, v = pairs.T
    a, b = errors[k, u], errors[k, v]
    return base, float(np.mean(a*a + b*b)), float(np.mean((a-b)**2))


def objective(mode, terms):
    base, separate, paired = terms
    if mode == "plain":
        return base
    if mode == "separate":
        return base + ZETA * separate
    if mode == "paired":
        return base + ZETA * paired
    raise ValueError(f"unknown loss {mode}")


def residual_metrics(support, values, weights, pairs):
    current = energies(values - support.backup(values), weights, pairs)
    return dict(eta_0=current[0], eta_20=objective("paired", current))
