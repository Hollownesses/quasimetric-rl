import numpy as np
import pytest
import torch

from experiments.qrl_paired_bellman.neural import freeze_targets, frozen_loss
from experiments.qrl_paired_bellman.support import BellmanSupport, MODES, ZETA, energies, objective


@pytest.mark.parametrize("mode", MODES)
def test_frozen_gradient_and_two_sided_update(mode):
    target = torch.tensor([[1., 3., 0.]], dtype=torch.double, requires_grad=True)
    values = torch.tensor([[.8, .4, 0.]], dtype=torch.double, requires_grad=True)
    weights = torch.tensor([[.6, .4, 0.]], dtype=torch.double)
    pairs = torch.tensor([[0, 0, 1]])
    loss = frozen_loss(mode, values, target, weights, pairs)
    loss.backward()
    err = (values-target).detach().numpy()
    np.testing.assert_allclose(loss.item(), objective(mode, energies(err, weights.numpy(), pairs.numpy())))
    grad = 2 * weights.numpy() * err
    if mode == "separate":
        grad[0, :2] += 2 * ZETA * err[0, :2]
    if mode == "paired":
        grad[0, :2] += 2 * ZETA * (err[0, 0]-err[0, 1]) * np.array([1., -1.])
    np.testing.assert_allclose(values.grad.numpy(), grad)
    assert target.grad is None


def test_frozen_self_loop_moves_online_value_and_target_survives_update():
    graph = BellmanSupport(2, [0, 0], [0, 1], [1., 100.], [1])
    values = torch.tensor([[4., 0.]], requires_grad=True)
    target = freeze_targets(graph, values)
    assert not target.requires_grad and target.tolist() == [[5., 0.]]
    frozen_loss("plain", values, target, torch.tensor([[1., 0.]]), torch.from_numpy(graph.pairs)).backward()
    assert values.grad.tolist() == [[-2., 0.]]
    with torch.no_grad():
        values[0, 0] += 1.
    assert target.tolist() == [[5., 0.]] and freeze_targets(graph, values).tolist() == [[6., 0.]]
