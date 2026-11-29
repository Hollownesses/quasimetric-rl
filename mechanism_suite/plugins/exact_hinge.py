"""Full-support IQE with raw cost-unit hinge penalties and unscaled policy distances."""
from dataclasses import dataclass

import numpy as np

from mechanism_suite.exact_hinge import exact_penalty
from mechanism_suite.full_support import FullSupportDistance, SupportSchedule
from mechanism_suite.methods import register


@dataclass
class HingeConfig(SupportSchedule):
    gamma: float = 1.
    rho: float = 0.
    trace_every: int = 100

    def validate(self):
        super().validate()
        if not (np.isfinite(self.gamma) and self.gamma > 0 and np.isfinite(self.rho) and self.rho >= 0):
            raise ValueError("exact hinge requires finite gamma > 0 and rho >= 0")
        return self


@register("exact_hinge")
class ExactHinge(FullSupportDistance):
    config_type = HingeConfig

    def bind_edge_weights(self, weights):
        self.edge_weights = self.tensor(weights)

    def edge_statistic(self, local, costs):
        return exact_penalty(local, costs, gamma=self.cfg.gamma, rho=self.cfg.rho, edge_weights=self.edge_weights)

    def distance_loss(self, push, penalty):
        return -push + penalty

    def statistic_metrics(self, penalty):
        return dict(exact_penalty=penalty)

    def output_normalization(self, local, costs):
        return dict(enabled=False, alpha=1., rule="use raw IQE distances in original cost units")

    def reference_spec(self):
        return dict(objective="exact_hinge", push="linear", gamma=self.cfg.gamma, rho=self.cfg.rho)
