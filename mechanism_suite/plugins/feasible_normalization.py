"""Push sampled query distances after differentiable all-edge L2 normalization."""
from dataclasses import dataclass

import numpy as np
import torch

from mechanism_suite.full_support import FullSupportDistance, SupportSchedule
from mechanism_suite.methods import register


@dataclass
class NormalizationConfig(SupportSchedule):
    trace_every: int = 100


@register("feasible_normalization")
class FeasibleNormalization(FullSupportDistance):
    config_type = NormalizationConfig

    def relative_statistic(self, relative):
        return torch.linalg.vector_norm(relative)

    def distance_loss(self, push, norm):
        return -push / (1. + norm)

    def statistic_metrics(self, norm):
        return dict(relative_l2=norm, alpha=1. + norm)

    def output_normalization(self, local, costs):
        norm = float(np.linalg.norm(np.maximum(local / costs - 1., 0.)))
        return dict(alpha=1. + norm, relative_l2=norm,
                    rule="divide by one plus the L2 norm of all positive relative edge excesses")

    def reference_spec(self):
        return dict(objective="feasible_normalization", push="linear")
