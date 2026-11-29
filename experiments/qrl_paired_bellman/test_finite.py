import numpy as np

from experiments.qrl_paired_bellman.finite import designs, restricted, solve_table
from experiments.qrl_paired_bellman.support import (
    BellmanSupport, MODES, energies, nonterminal_weights, objective, residual_metrics,
)


def test_min_over_child_actions_and_terminal():
    # A source offers two distinct actions to 1, an expensive direct action and a self-loop.
    graph = BellmanSupport(3, [0, 0, 0, 0, 1, 1, 2], [1, 1, 2, 0, 2, 0, 1],
                           [8., 2., 20., 1., 3., 1., 9.], [2])
    old = np.array([[8., 5., 0.]])
    target = graph.backup(old)
    np.testing.assert_array_equal(target, [[7., 3., 0.]])
    np.testing.assert_array_equal(graph.pairs, [[0, 0, 1], [0, 0, 2], [0, 1, 2], [0, 0, 2]])
    np.testing.assert_array_equal(old, [[8., 5., 0.]])


def test_cross_term_joint_weights_and_swapping():
    nu = nonterminal_weights([[.3, .1, .1], [.1, .2, .2]], [0, 1])
    pairs = np.array([[0, 0, 1], [1, 0, 2], [1, 1, 2]])
    err = np.array([[0., -2., 3.], [1., 0., -.75]])
    terms = energies(err, nu, pairs)
    np.testing.assert_allclose(terms, energies(err, nu, pairs[:, [0, 2, 1]]))
    for mode in MODES:
        mats = designs(nu, [0, 1], pairs, mode)
        design_energy = sum(np.linalg.norm(m @ np.delete(err[k], k))**2 for k, m in enumerate(mats))
        np.testing.assert_allclose(design_energy, objective(mode, terms))


def test_frozen_loss_precedes_current_residual_and_no_fork_fallback():
    graph = BellmanSupport(4, [0, 1, 2, 3], [1, 2, 3, 0], np.ones(4), [3])
    nu = np.array([[1/3, 1/3, 1/3, 0.]])
    assert graph.pairs.shape == (0, 3)
    for mode in MODES:
        table, history = solve_table(graph, nu, mode)
        np.testing.assert_allclose(table, [[3., 2., 1., 0.]])
        assert history[0]["F"] < 1e-20 and history[0]["eta_20"] > .6
        assert residual_metrics(graph, table, nu, graph.pairs)["eta_20"] < 1e-20


def test_restricted_fixed_points_and_true_gap():
    rows = restricted()
    np.testing.assert_allclose([rows[m]["theta"] for m in MODES], [1., 1., 9/59], atol=1e-12)
    np.testing.assert_allclose([rows[m]["action_gap"] for m in MODES], [-.5, -.5, 11/118])
    np.testing.assert_allclose(rows["paired"]["F"], rows["paired"]["eta_20"])
