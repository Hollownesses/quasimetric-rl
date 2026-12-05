import numpy as np
import pytest

from experiments.qrl_exact_hinge.balanced_successor_weighted.assess import interaction
from experiments.qrl_exact_hinge.balanced_successor_weighted.train import combine
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.tasks import generate


def test_combination_changes_only_queries_and_keeps_the_direct_successor_bonus():
    cheap, _ = generate(arm="cheap")
    balanced, structure = generate(arm="balanced")
    data, masses = combine(cheap, balanced, structure)
    cheap_successor, r, _ = successor_queries(cheap)
    for field in vars(balanced).keys() - {"mu"}:
        np.testing.assert_array_equal(getattr(data, field), getattr(balanced, field))
    assert len(masses["forks"]) == 1
    np.testing.assert_array_equal(masses["successor_distribution"], r)
    np.testing.assert_array_equal(data.mu, .5 * balanced.mu + .5 * r)
    np.testing.assert_allclose(data.mu - cheap_successor.mu, .5 * (balanced.mu - cheap.mu), atol=1e-15, rtol=0.)
    np.testing.assert_allclose(data.mu[0, masses["anchors"]], .2126968503937008)
    np.testing.assert_allclose(data.mu[0, masses["successors"]], .2501968503937008)


def test_interaction_compares_error_reductions_even_when_the_gap_overshoots():
    rows = {arm: dict(seed=2001, gap_error=abs(gap - 2.)) for arm, gap in
            dict(cheap=1.5, balanced=1.8, cheap_successor=1.7, combined=2.3).items()}
    effect = interaction(rows)
    assert effect["successor_gain_cheap"] == pytest.approx(.2)
    assert effect["successor_gain_balanced"] == pytest.approx(-.1)
    assert effect["interaction"] == pytest.approx(-.3)
