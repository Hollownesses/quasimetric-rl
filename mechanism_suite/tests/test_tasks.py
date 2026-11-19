import numpy as np
import pytest

from mechanism_suite.data import LoggedGraph, Sampler
from mechanism_suite.references import reference, shortest_to_goal
from mechanism_suite.tasks import generate, prepare_case
from mechanism_suite.runner import verify_case


@pytest.mark.parametrize("nodes", [128, 256, 512, 2048])
@pytest.mark.parametrize("family", ["two_route", "shared_suffix"])
def test_large_graph_reference_and_matched_intervention(nodes, family):
    graphs = []
    for arm in ("cheap", "balanced", "expensive"):
        data, spec = generate(nodes, family, arm, seed=11)
        ref = reference(data, spec, .05)
        assert data.n == nodes
        assert np.all(np.isfinite(ref["true_distances"]))
        assert ref["true_gap"] == 2
        assert ref["mechanism"] == ("active" if arm == "cheap" else "inactive")
        assert abs(ref["primal_dual_gap"]) < 1e-7
        assert abs(ref["risk"] - .05) < 1e-12
        assert ref["conservation_error"] < 1e-12
        graphs.append(data)
    for other in graphs[1:]:
        for key in ("observations", "src", "dst", "actions", "costs", "p_log", "p_risk", "goals"):
            np.testing.assert_array_equal(getattr(graphs[0], key), getattr(other, key))
    first, second = Sampler(graphs[0], 23), Sampler(graphs[2], 23)
    for _ in range(3):
        a, b = first.sample(512), second.sample(512)
        np.testing.assert_array_equal(a["s"], b["s"])
        np.testing.assert_array_equal(a["next_s"], b["next_s"])
    assert first.edge_hash == second.edge_hash
    assert first.query_hash != second.query_hash


def test_exact_threshold_and_zero_budget_on_full_graph():
    data, spec = generate(256, "shared_suffix")
    critical = reference(data, spec, .05)["critical_budget"]
    assert reference(data, spec, critical * .25)["mechanism"] == "inactive"
    boundary = reference(data, spec, critical)
    assert boundary["mechanism"] == "boundary"
    assert abs(boundary["margin"]) < 1e-8
    assert reference(data, spec, critical * 4)["mechanism"] == "active"
    zero = reference(data, spec, 0.)
    np.testing.assert_allclose(zero["goal_distances"], zero["true_distances"], atol=0, rtol=0)


def test_six_node_historical_regression():
    src, dst = np.array([0, 1, 2, 0, 3, 4, 5]), np.array([1, 2, 5, 3, 4, 5, 0])
    data = LoggedGraph(np.arange(6, dtype=float)[:, None], src, dst,
                       np.arange(7, dtype=float)[:, None], np.array([1., 1., 1., 1., 1., 1.25, 1.]),
                       np.full(7, 1/7), np.full(7, 1/7), np.array([5]),
                       np.array([[.05, .01, .92, .01, .01, 0.]]), np.ones(1)).validate()
    spec = dict(family="two_route", source=0, branch_edges=[[0, 1, 2], [3, 4, 5]],
                trunk_edges=[], return_edge=6, probe_edges=[0, 3])
    answer = reference(data, spec, .05)
    assert answer["margin"] == pytest.approx(-.261996, abs=1e-6)
    assert answer["critical_budget"] == pytest.approx(.00989517743, abs=1e-10)


def test_risk_measure_is_separate_from_log_and_query_sampling():
    a, spec = generate(128)
    b, _ = generate(128, risk_frequency_ratio=.1)
    np.testing.assert_array_equal(a.p_log, b.p_log)
    np.testing.assert_array_equal(a.mu, b.mu)
    assert not np.array_equal(a.p_risk, b.p_risk)
    risk_signal = np.linspace(0., 1., b.e)
    assert np.sum(b.p_log * (b.p_risk / b.p_log) * risk_signal) == pytest.approx(b.p_risk @ risk_signal)
    assert reference(a, spec, .05)["margin"] != reference(b, spec, .05)["margin"]


def test_sampler_recovery_and_information_boundary():
    data, _ = generate(128)
    a = Sampler(data, 7)
    a.sample(31)
    b = Sampler(data, 999)
    b.load_state_dict(a.state_dict())
    left, right = a.sample(53), b.sample(53)
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])
    assert a.edge_hash == b.edge_hash
    assert a.query_hash == b.query_hash
    assert not {"src", "dst", "mu", "truth", "reference", "route", "optimal_action"}.intersection(left)


def test_manifest_tamper_detection(tmp_path):
    case = tmp_path / "case"
    prepare_case(case, dict(nodes=128))
    verify_case(case)
    with (case / "evaluation/protocol.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_case(case)


@pytest.mark.parametrize("options", [dict(nodes=127), dict(nodes=6), dict(family="unknown"),
                                      dict(source_mass=0.), dict(risk_frequency_ratio=0.)])
def test_invalid_generators_rejected(options):
    with pytest.raises(ValueError):
        generate(**options)
