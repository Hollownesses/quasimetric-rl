"""Finite-log data contract and paired samplers; deliberately no oracle imports."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np


@dataclass
class LoggedGraph:
    observations: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    actions: np.ndarray
    costs: np.ndarray
    p_log: np.ndarray
    p_risk: np.ndarray
    goals: np.ndarray
    mu: np.ndarray  # joint mass, [goal index, source node]
    goal_mass: np.ndarray  # fixed reference marginal for nu_ref

    @property
    def n(self):
        return len(self.observations)

    @property
    def e(self):
        return len(self.src)

    def validate(self):
        if self.observations.ndim != 2 or self.actions.ndim != 2:
            raise ValueError("observations/actions must be feature matrices")
        if self.n < 2 or self.e < 1 or len(self.actions) != self.e:
            raise ValueError("empty or inconsistent log")
        if len(np.unique(self.observations, axis=0)) != self.n:
            raise ValueError("observation aliasing is not supported in this deterministic suite")
        for ids in (self.src, self.dst, self.goals):
            if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= self.n:
                raise ValueError("invalid state IDs")
        if self.src.shape != (self.e,) or self.dst.shape != (self.e,):
            raise ValueError("edge endpoint shape mismatch")
        for array in (self.observations, self.actions, self.costs, self.mu):
            if not np.all(np.isfinite(array)):
                raise ValueError("nonfinite training data")
        if self.costs.shape != (self.e,) or np.any(self.costs <= 0):
            raise ValueError("v1 requires strictly positive per-step costs")
        for p, size in ((self.p_log, self.e), (self.p_risk, self.e),
                        (self.goal_mass, len(self.goals))):
            if p.shape != (size,) or np.any(p <= 0) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1):
                raise ValueError("sampling measures must be positive and normalized")
        if self.mu.shape != (len(self.goals), self.n) or np.any(self.mu < 0) or not np.isclose(self.mu.sum(), 1):
            raise ValueError("mu must be a normalized joint goal/source distribution")
        if any(self.mu[k, goal] != 0 for k, goal in enumerate(self.goals)):
            raise ValueError("terminal queries must have zero injection")
        # Distinct actions can share a successor, but deterministic (s,a) cannot disagree.
        seen = {}
        for i in range(self.e):
            key = (int(self.src[i]), self.actions[i].tobytes())
            result = (int(self.dst[i]), float(self.costs[i]))
            if key in seen:
                raise ValueError("log must aggregate duplicate (s,a) records before loading")
            seen[key] = result
        return self

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as archive:
            return cls(**{name: archive[name] for name in cls.__dataclass_fields__}).validate()


class Sampler:
    """Separate RNG streams preserve edge draws across query interventions."""
    def __init__(self, data, seed, mode="iid"):
        if mode not in ("iid", "stratified"):
            raise ValueError("unknown sampling mode")
        self.data = data
        self.mode = mode
        self.edge_rng = np.random.default_rng(seed)
        self.goal_rng = np.random.default_rng(seed + 1)
        self.query_rng = np.random.default_rng(seed + 2)
        self.edge_hash = "0" * 64
        self.query_hash = "0" * 64
        self.samples = 0
        self.edge_counts = np.zeros(data.e, dtype=np.int64)

    @staticmethod
    def draw(rng, probabilities, count):
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.0
        return np.searchsorted(cumulative, rng.random(count), side="right")

    def sample(self, count):
        d = self.data
        draw = self.draw if self.mode == "iid" else self.stratified_draw
        edges = draw(self.edge_rng, d.p_log, count)
        gi = draw(self.goal_rng, d.goal_mass, count)
        queries = draw(self.query_rng, d.mu.ravel(), count)
        qg, qs = np.divmod(queries, d.n)
        goal, qgoal = d.goals[gi], d.goals[qg]
        self.edge_hash = hashlib.sha256(bytes.fromhex(self.edge_hash) + edges.astype("<i8").tobytes()).hexdigest()
        self.query_hash = hashlib.sha256(bytes.fromhex(self.query_hash) + queries.astype("<i8").tobytes()).hexdigest()
        self.samples += count
        self.edge_counts += np.bincount(edges, minlength=d.e)
        # Algorithms receive features and local quantities, never node IDs or true distances.
        return dict(s=d.observations[d.src[edges]], a=d.actions[edges],
                    next_s=d.observations[d.dst[edges]], cost=d.costs[edges],
                    goal=d.observations[goal], active=(d.src[edges] != goal),
                    next_active=(d.dst[edges] != goal),
                    risk_weight=d.p_risk[edges] / d.p_log[edges],
                    query_s=d.observations[qs], query_goal=d.observations[qgoal])

    def state_dict(self):
        return {"mode": self.mode, "rng": [r.bit_generator.state for r in (self.edge_rng, self.goal_rng, self.query_rng)],
                "edge_hash": self.edge_hash, "query_hash": self.query_hash, "samples": self.samples,
                "edge_counts": self.edge_counts.copy()}

    def load_state_dict(self, state):
        if state.get("mode", "iid") != self.mode:
            raise ValueError("sampler mode differs from checkpoint")
        for rng, saved in zip((self.edge_rng, self.goal_rng, self.query_rng), state["rng"]):
            rng.bit_generator.state = saved
        self.edge_hash, self.query_hash, self.samples = state["edge_hash"], state["query_hash"], state["samples"]
        self.edge_counts = state["edge_counts"].copy()

    @staticmethod
    def stratified_draw(rng, probabilities, count):
        """Unbiased randomized CDF strata, independently shuffled for each stream."""
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.0
        uniforms = (np.arange(count) + rng.random(count)) / count
        rng.shuffle(uniforms)
        return np.searchsorted(cumulative, uniforms, side="right")
