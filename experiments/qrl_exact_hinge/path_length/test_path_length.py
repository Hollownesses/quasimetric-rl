from dataclasses import replace

import numpy as np
import pytest

from experiments.qrl_exact_hinge.path_length.train import TASK, prepare_cases
from experiments.qrl_exact_hinge.successor_weighted.assess import Evaluation, paired, tails
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.assessment import assess
from mechanism_suite.cli import main
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import read_json
from mechanism_suite.methods import create_method
from mechanism_suite.tasks import generate, prepare_case


def test_short_preset_matches_cli_and_only_changes_training_mass(tmp_path):
    duplicate = tmp_path / "cli"
    assert main(["prepare", "--task-config", str(TASK), "--out", str(duplicate)]) == 0
    prepare_cases(tmp_path, read_json(TASK), .5)
    mu, nu = (LoggedGraph.load(tmp_path / "cases" / arm / "train/log.npz") for arm in ("mu", "nu"))
    from_cli = LoggedGraph.load(duplicate / "train/log.npz")
    for k, v in vars(mu).items():
        np.testing.assert_array_equal(v, getattr(from_cli, k))
        if k != "mu":
            np.testing.assert_array_equal(v, getattr(nu, k))
    np.testing.assert_array_equal(nu.mu, successor_queries(mu)[0].mu)
    children = mu.dst[read_json(duplicate / "evaluation/structure.json")["probe_edges"]]
    np.testing.assert_allclose(mu.mu[0, children], 1 / 620)
    np.testing.assert_allclose(nu.mu[0, children], .25 + .5 / 620)
    model = create_method("exact_hinge", mu, {}, seed=2001)
    model.finalize(mu)
    diag = assess(model, mu, duplicate)["diagnostics"]["distance"]
    assert diag["positive_query_count"] == 63
    assert [q["state"] for q in diag["probe_successors"]] == children.tolist()
    assert [q["true_distance"] for q in diag["probe_successors"]] == [30., 32.]
    assert [q["estimate"] for q in diag["probe_successors"]] == diag["goal_values"][children].tolist()
    overridden = tmp_path / "override"
    assert main(["prepare", "--task-config", str(TASK), "--nodes", "256", "--out", str(overridden)]) == 0
    assert read_json(overridden / "evaluation/structure.json")["branch_lengths"] == [127, 129]


@pytest.mark.parametrize("nodes,gap,truth,n_far", [(64, 2, [30, 32], 0), (256, 2, [126, 128], 55),
                                                   (34, 4, [14, 18], 0)])
def test_read_truth_and_counts_from_each_graph(tmp_path, nodes, gap, truth, n_far):
    task = dict(nodes=nodes, gap=gap, seed=9)
    graph, _ = generate(**task)
    case = tmp_path / "case"
    prepare_case(case, task)
    ev = Evaluation(graph, successor_queries(graph)[0].mu, case)
    row = ev.measure(ev.truth, graph.costs)
    assert [row["true_short"], row["true_long"]] == truth
    assert row["query_count"] == nodes - 1 and row["remaining_count"] == nodes - 3
    assert row["other_long_count"] == n_far and (row["other_long_mae"] is None) == (n_far == 0)
    assert row["other_long_max"] == (0. if n_far else None)
    assert row["gap"] == gap and row["gap_error"] == row["eta_mu"] == row["eta_nu"] == 0.
    trace = [dict(row, step=i) for i in (14000, 15000)]
    assert paired(1, row, row)["other_mae_change"] == (0. if n_far else None)
    assert tails(1, trace, trace)["other_long_mae_new_min"] == (0. if n_far else None)


def test_probe_orders_actions_by_total_cost_even_if_successor_order_reverses(tmp_path):
    graph, structure = generate(nodes=64)
    case = tmp_path / "case"
    prepare_case(case, dict(nodes=64))
    a, b = structure["probe_edges"]
    costs = graph.costs.copy()
    costs[a] += 3.
    graph = replace(graph, costs=costs)
    ev = Evaluation(graph, successor_queries(graph)[0].mu, case)
    assert list(ev.edges) == [b, a]
    assert ev.measure(ev.truth, graph.costs)["gap"] == ev.true_gap == 1.
