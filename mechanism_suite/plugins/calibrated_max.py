"""Maximum relative square penalty on the complete logged edge support."""
from dataclasses import dataclass
import math

import numpy as np

from mechanism_suite.full_support import FullSupportDistance, SupportSchedule
from mechanism_suite.methods import register


@dataclass
class MaxConfig(SupportSchedule):
    penalty: float = 5.
    trace_every: int = 100

    def validate(self):
        super().validate()
        if not np.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError("penalty must be finite and positive")
        return self


@register("calibrated_max")
class CalibratedMax(FullSupportDistance):
    config_type = MaxConfig

    def relative_statistic(self, relative):
        return relative.square().amax()

    def distance_loss(self, push, maximum):
        return -push + self.cfg.penalty * maximum

    def statistic_metrics(self, maximum):
        return dict(max_relative_square=maximum, alpha=1 + math.sqrt(maximum))

    def output_normalization(self, local, costs):
        alpha = max(1., float(np.max(local / costs)))
        return dict(alpha=alpha, max_relative_square=(alpha - 1) ** 2,
                    rule="divide by global logged maximum relative edge scale; no QRL risk budget")

    def reference_spec(self):
        return dict(objective="calibrated_max", push="linear", penalty=self.cfg.penalty)
