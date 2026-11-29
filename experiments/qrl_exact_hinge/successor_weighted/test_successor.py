from dataclasses import replace

import numpy as np
import pytest

from experiments.qrl_exact_hinge.successor_weighted.assess import ranking_bounds, replay_queries
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.data import Sampler
from mechanism_suite.tasks import generate


def test_forks_and_distinct_children_have_separate_equal_weights():
    data, _ = generate(nodes=8)
    # State 2 has two actions to the same successor. Terminal state 5 also branches.
    # Nonterminal forks 0 and 1 have unequal child counts and shared children.
    data = replace(data, src=np.array([0, 0, 0, 1, 1, 1, 2, 2, 5, 5]),
                   dst=np.array([2, 3, 3, 2, 3, 5, 0, 0, 0, 4]), goals=np.array([5]))
    weighted, r, forks = successor_queries(data)
    expected = np.zeros_like(data.mu)
    expected[0, [2, 3, 5]] = [5/12, 5/12, 1/6]
    assert set(forks) == {0, 1}
    np.testing.assert_allclose(r, expected)
    np.testing.assert_allclose(weighted.mu, (data.mu + expected) / 2)
    assert weighted.src is data.src and weighted.p_log is data.p_log
    with pytest.raises(ValueError, match="no nonterminal"):
        successor_queries(replace(data, src=np.array([2, 2]), dst=np.array([0, 0])))


def test_replayed_shared_uniforms_recover_both_archived_sampler_hashes():
    data, _ = generate(nodes=16)
    weighted, _, _ = successor_queries(data)
    streams = replay_queries(dict(mu=data.mu, nu=weighted.mu), 3001, 12, 32)
    samplers = [Sampler(d, 3001, "stratified") for d in (data, weighted)]
    for _ in range(12):
        a, b = (sampler.sample(32) for sampler in samplers)
        np.testing.assert_array_equal(a["s"], b["s"])
    for k, sampler in zip(("mu", "nu"), samplers):
        assert streams["mapped_hashes"][k] == sampler.query_hash
        assert streams["rng_state"] == sampler.query_rng.bit_generator.state
    assert samplers[0].query_hash != samplers[1].query_hash


def test_sign_and_accuracy_certificates_use_their_own_strict_thresholds():
    assert not ranking_bounds(.5, .25, .25, 2.)["cert_sign"]
    assert ranking_bounds(.499, .25, .25, 2.)["cert_sign"]
    assert not ranking_bounds(.05, .25, .25, 2.)["cert_error_lt_0p2"]
    assert ranking_bounds(.049, .25, .25, 2.)["cert_error_lt_0p2"]
    result = ranking_bounds(.02, .001, .25, 2.)
    assert result["sign_lower"] == pytest.approx(1.92) and result["gap_error_upper"] == 20.
