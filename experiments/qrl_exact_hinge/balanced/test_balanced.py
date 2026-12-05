from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.qrl_exact_hinge.balanced.assess import action_scores, paired
from experiments.qrl_exact_hinge.balanced.train import comparison_case
from mechanism_suite.tasks import generate


def test_balanced_generator_changes_only_the_two_middle_query_masses():
    old, _ = generate(nodes=256, seed=0, arm="cheap")
    new, structure = generate(nodes=256, seed=0, arm="balanced")
    info = comparison_case(old, new, structure)
    np.testing.assert_allclose(info["balanced_mass"], [.425 + 1 / 2540] * 2)
    np.testing.assert_allclose(new.mu[0, info["successors"]], [1 / 2540] * 2)
    with pytest.raises(AssertionError):
        comparison_case(old, replace(new, p_risk=np.roll(new.costs, 1)), structure)


def test_larger_gap_can_have_larger_error_and_same_route():
    data = SimpleNamespace(costs=np.ones(2), dst=np.array([0, 1]))
    def endpoint(long_distance):
        scores = action_scores(data, np.array([126., long_distance]), np.array([126., 128.]), np.arange(2), 1e-7)
        return dict(seed=2001, method="qrl", route_cost=127., max_query_error=abs(128. - long_distance),
                    mae_training=abs(128. - long_distance) / 2., **scores)
    row = paired(endpoint(127.8), endpoint(128.35))
    assert row["route_cheap"] == row["route_balanced"] == "short"
    assert row["gap_balanced"] > row["gap_cheap"]
    assert row["gap_error_reduction"] == pytest.approx(-.15)
