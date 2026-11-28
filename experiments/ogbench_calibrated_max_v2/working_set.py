"""Current-weight finite working-set maximization with a separation certificate.

This stores indices, never accumulated dual log weights or historical scores.
All candidates are re-evaluated before each neural update. The full-support
separation oracle reports the approximation gap *before* refreshing the set.
"""
import numpy as np


def largest_unique(indices, scores, capacity):
    """Rank raw distances, preserving proximity of still-feasible constraints."""
    indices, scores = np.asarray(indices, np.int64), np.asarray(scores, np.float64)
    if indices.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("invalid candidate scores")
    unique, first = np.unique(indices, return_index=True)
    values = scores[first]
    if len(unique) < capacity:
        raise ValueError("not enough distinct logged candidates")
    # Full scans use argpartition before sorting the small selected tail.
    take = np.argpartition(values, len(values)-capacity)[-capacity:]
    take = take[np.lexsort((unique[take], -values[take]))]
    return unique[take]


class WorkingSet:
    def __init__(self, indices, capacity=1024):
        self.capacity = int(capacity)
        self.indices = np.asarray(indices, np.int64).copy()
        if self.indices.shape != (self.capacity,) or len(np.unique(self.indices)) != self.capacity:
            raise ValueError("working set must have exactly capacity distinct logged edges")
        self.updates = 0
        self.full_refreshes = 1

    def candidates(self, native_indices):
        return np.concatenate([self.indices, np.asarray(native_indices, np.int64)])

    def choose_and_retain(self, candidates, current_distances):
        candidates = np.asarray(candidates, np.int64)
        current_distances = np.asarray(current_distances, np.float64)
        best = int(np.argmax(current_distances))
        chosen, distance = int(candidates[best]), float(current_distances[best])
        self.indices = largest_unique(candidates, current_distances, self.capacity)
        assert chosen in self.indices or np.count_nonzero(current_distances == distance) > 1
        self.updates += 1
        return chosen, distance

    def refresh(self, full_indices, full_current_distances):
        self.indices = largest_unique(full_indices, full_current_distances, self.capacity)
        self.full_refreshes += 1

    def state_dict(self):
        return dict(capacity=self.capacity, indices=self.indices.copy(),
                    updates=self.updates, full_refreshes=self.full_refreshes)

    @classmethod
    def from_state_dict(cls, state):
        obj = cls(state["indices"], state["capacity"])
        obj.updates, obj.full_refreshes = state["updates"], state["full_refreshes"]
        return obj


def separation_certificate(full_risks, full_indices, working_indices, atol=1e-4, rtol=.01):
    full_risks = np.asarray(full_risks, np.float64)
    full_indices = np.asarray(full_indices, np.int64)
    positions = np.searchsorted(full_indices, working_indices)
    np.testing.assert_array_equal(full_indices[positions], working_indices)
    maximum, working = float(full_risks.max()), float(full_risks[positions].max())
    gap = max(0., maximum-working)
    return dict(global_max_risk=maximum, working_max_before_refresh=working,
                inner_gap_before_refresh=gap, relative_inner_gap_before_refresh=gap/max(maximum, 1e-12),
                allowed_gap=atol+rtol*maximum, passed=bool(gap <= atol+rtol*maximum),
                global_worst_source_row=int(full_indices[int(full_risks.argmax())]),
                applies_to="current fixed neural parameters, before any full-scan witness insertion")
