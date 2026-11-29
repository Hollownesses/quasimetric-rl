import pytest
import torch

from mechanism_suite.exact_hinge import exact_penalty


def test_raw_edge_sum_gradients_and_optional_square():
    edges = torch.tensor([1., 2.5, 2., 1.5], dtype=torch.float64, requires_grad=True)
    costs = torch.tensor([1., 2., 1., 2.], dtype=torch.float64)
    p = torch.tensor([.1, .2, .3, .4], dtype=torch.float64)
    loss = exact_penalty(edges, costs, gamma=.5, rho=2., edge_weights=p)
    assert loss.item() == pytest.approx(1.5 * 1.5 + 2 * (.2 * .25 + .3))
    loss.backward()
    torch.testing.assert_close(edges.grad, edges.new_tensor([0., 1.9, 2.7, 0.]))
    assert exact_penalty(edges, costs).item() == pytest.approx(3.)
