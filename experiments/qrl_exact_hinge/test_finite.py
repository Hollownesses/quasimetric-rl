import numpy as np

from experiments.objective_flow_analysis.calibrated_max import graph_cases, query_matrix
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.qrl_exact_hinge.finite import probes, solve_b


def test_lp_and_strict_ranking_boundary():
    case = graph_cases()["diamond"]
    mu = query_matrix(case)
    graph = CertificateGraph(case["src"], case["dst"], case["cost"], case["p"], np.arange(4), mu.T)
    field, score = solve_b(case, "highs-ds")
    np.testing.assert_allclose(score, 1.24)
    np.testing.assert_allclose(field[:-1, -1], [2., 1., 1.2])
    rows = probes(case, graph)
    cases = [rows[key] for key in ("discount_0.19", "discount_0.2", "discount_0.21")]
    np.testing.assert_allclose([r["eta"] for r in cases], [.038, .04, .044])
    assert [r["route"] for r in cases] == ["a", "tie", "b"]
    assert [r["decisions"][0]["b5_certifies"] for r in cases] == [True, False, False]
    high = rows["scale_1.2"]
    np.testing.assert_allclose([high["S"], high["b2_lower"], high["b2_slack"],
                                high["weighted_mae"], high["eta"]], [1.04, 1.04, .792, .248, 1.832])


def test_parallel_actions_share_distance_but_pay_separate_raw_cost_excesses():
    graph = CertificateGraph([0, 0, 1], [1, 1, 0], [1., 2., 1.], [.2, .5, .3],
                             [1], [[1., 0.]], gamma=.5, rho=2.)
    result = graph.audit([[2.5, 0.]], [2.5, 2.5, 1.])
    np.testing.assert_allclose([result["C_star"], result["S"], result["H_p"], result["J_exact"]],
                               [1., 2., .575, -1.65])
