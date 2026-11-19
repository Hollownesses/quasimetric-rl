import numpy as np
import pytest

from mechanism_suite.data import LoggedGraph
from mechanism_suite.evaluation import evaluate_policy, normalize_edge_mass, greedy_policy, decision_metrics
from mechanism_suite.references import shortest_to_goal


def graph(src, dst, costs, n, goal):
    e = len(src)
    mu = np.zeros((1, n)); mu[0, 0] = 1
    return LoggedGraph(np.arange(n, dtype=float)[:, None], np.array(src), np.array(dst),
                       np.arange(e, dtype=float)[:, None], np.array(costs, dtype=float),
                       np.full(e, 1/e), np.full(e, 1/e), np.array([goal]), mu, np.ones(1)).validate()


def test_parallel_actions_and_exact_stochastic_cost():
    data = graph([0, 0, 1, 2], [1, 1, 2, 0], [1, 3, 2, 1], 3, 2)
    truth = shortest_to_goal(data, 2)
    np.testing.assert_array_equal(truth, [3., 2., 0.])
    result = evaluate_policy(data, [.25, .75, 1., 0.], 2, [1., 0., 0.], 10)
    assert result["proper"]
    assert result["expected_cost"] == pytest.approx(4.5)
    assert result["executed_flow"] == pytest.approx([.25, .75, 1, 0])
    probe = decision_metrics(data, np.array([.25, .75, 1., 0.]), truth, 0)
    assert probe["bad_probability"] == .75
    assert probe["action_regret"] == 1.5


def test_closed_cycle_and_mixed_arrival_are_not_solved_as_proper():
    data = graph([0, 0, 1, 2], [1, 2, 1, 0], [1, 1, 1, 1], 3, 2)
    result = evaluate_policy(data, [.4, .6, 1., 0.], 2, [1., 0., 0.], 5)
    assert not result["proper"]
    assert result["success_probability"] == pytest.approx(.6)
    assert result["horizon_success"] == pytest.approx(.6)
    assert result["expected_cost"] is None
    assert result["executed_flow"] is None
    assert result["truncated_cost"] == pytest.approx(1 + 4 * .4)


def test_proper_policy_with_repeated_self_loop():
    data = graph([0, 0, 1], [0, 1, 0], [1, 1, 1], 2, 1)
    result = evaluate_policy(data, [.75, .25, 0.], 1, [1., 0.], 4)
    assert result["proper"]
    assert result["expected_cost"] == pytest.approx(4.)
    assert result["horizon_success"] == pytest.approx(1 - .75**4)
    assert result["executed_flow"] == pytest.approx([3, 1, 0])


def test_undefined_flow_has_no_implicit_fallback_or_cheap_cost():
    data = graph([0, 0, 1, 2], [1, 2, 2, 0], [1, 2, 1, 1], 3, 2)
    pi = normalize_edge_mass(data, [1e-250, 0., 0., 0.], 2)
    assert pi[0] == 1  # do not destroy tiny but positive masses with a denominator epsilon
    result = evaluate_policy(data, pi, 2, [1., 0., 0.], 5)
    assert not result["proper"]
    assert not result["policy_defined_on_reachable_states"]
    assert result["expected_cost"] is None
    assert result["truncated_cost"] is None
    empty = decision_metrics(data, np.zeros(data.e), shortest_to_goal(data, 2), 0)
    assert not empty["defined"] and not empty["corrected"]


def test_unreachable_bad_component_does_not_invalidate_good_query():
    data = graph([0, 1, 2], [2, 1, 0], [2, 1, 1], 3, 2)
    result = evaluate_policy(data, [1, 1, 0], 2, [1., 0., 0.], 4)
    assert result["proper"]
    assert result["expected_cost"] == 2
    assert np.isinf(result["state_cost"][1])


def test_ties_are_split_and_not_strictly_wrong():
    data = graph([0, 0, 1, 2, 3], [1, 2, 3, 3, 0], [1, 1, 1, 1, 1], 4, 3)
    truth = shortest_to_goal(data, 3)
    pi = greedy_policy(data, truth, 3)
    assert pi[:2] == pytest.approx([.5, .5])
    assert decision_metrics(data, pi, truth, 0)["bad_probability"] == 0


def test_density_requires_reference_action_mass_and_scale_cancels():
    data = graph([0, 0, 1, 2], [1, 2, 2, 0], [1, 3, 1, 1], 3, 2)
    data.p_log = np.array([.1, .3, .3, .3])
    density = np.array([3., 1., 1., 0.])
    a = normalize_edge_mass(data, data.p_log * density, 2)
    b = normalize_edge_mass(data, 1000 * data.p_log * density, 2)
    assert a[:2] == pytest.approx([.5, .5])
    np.testing.assert_allclose(a, b, atol=1e-15)


@pytest.mark.parametrize("pi", [[-.1, 1.1, 0], [.2, .2, 0], [np.nan, 1, 0]])
def test_invalid_policy_rejected(pi):
    data = graph([0, 0, 1], [0, 1, 0], [1, 1, 1], 2, 1)
    with pytest.raises(ValueError):
        evaluate_policy(data, pi, 1, [1., 0.], 3)
