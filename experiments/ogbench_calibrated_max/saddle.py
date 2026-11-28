"""Full logged-support maximum as an unregularized simplex saddle problem.

For r_i(theta) = relu(d_theta(s_i, s'_i) - 1)^2,
    max_i r_i = max_{q in simplex(N)} sum_i q_i r_i.
The exploration mixture is a sampling proposal, NOT a lower bound on q.
Both stochastic gradients are importance corrected. Entropic mirror ascent
specifies the optimizer; no entropy term is added to the objective.
"""
import copy

import numpy as np


class SimplexAdversary:
    def __init__(self, size, batch_size=1024, rate=1e-4, exploration=.5, seed=1701):
        if size <= 0 or batch_size <= 0 or rate <= 0 or not 0 < exploration < 1:
            raise ValueError("positive sizes/rate and 0 < exploration < 1 required")
        self.size, self.batch_size = int(size), int(batch_size)
        self.rate, self.exploration = float(rate), float(exploration)
        self.log_weights = np.zeros(self.size, np.float64)
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    def probabilities(self):
        weights = np.exp(self.log_weights - self.log_weights.max())
        return weights / weights.sum()

    def sample(self):
        q = self.probabilities()
        proposal = (1 - self.exploration) * q + self.exploration / self.size
        cdf = np.cumsum(proposal)
        cdf[-1] = 1.
        indices = np.searchsorted(cdf, self.rng.random(self.batch_size), side="right")
        return indices, q[indices] / proposal[indices], proposal[indices]

    def update(self, indices, proposal_probabilities, risks):
        indices = np.asarray(indices)
        risks = np.asarray(risks, np.float64)
        probabilities = np.asarray(proposal_probabilities, np.float64)
        if not (indices.shape == risks.shape == probabilities.shape == (self.batch_size,)):
            raise ValueError("incorrect adversary batch shape")
        if not np.isfinite(risks).all() or np.any(risks < 0) or np.any(probabilities <= 0):
            raise ValueError("invalid stochastic risk/proposal")
        # Duplicate draws must be added, not overwritten. Conditional expectation
        # of this sparse vector is the full risk vector, irrespective of proposal.
        np.add.at(self.log_weights, indices,
                  self.rate * risks / (self.batch_size * probabilities))
        self.log_weights -= self.log_weights.max()
        if not np.isfinite(self.log_weights).all():
            raise FloatingPointError("nonfinite adversary state")
        self.steps += 1

    def state_dict(self):
        return dict(size=self.size, batch_size=self.batch_size, rate=self.rate,
                    exploration=self.exploration, steps=self.steps,
                    log_weights=self.log_weights.copy(), rng=copy.deepcopy(self.rng.bit_generator.state))

    @classmethod
    def from_state_dict(cls, state):
        result = cls(**{key: state[key] for key in ("size", "batch_size", "rate", "exploration")})
        result.log_weights = state["log_weights"].copy()
        result.steps = state["steps"]
        result.rng.bit_generator.state = copy.deepcopy(state["rng"])
        return result

    def diagnostics(self):
        q = self.probabilities()
        positive = q > 0
        return dict(max_probability=float(q.max()), effective_edges=float(1 / np.dot(q, q)),
                    entropy=float(-np.dot(q[positive], np.log(q[positive]))), steps=self.steps)
