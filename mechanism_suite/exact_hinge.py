"""Exact hinge penalty on one complete set of distinct action edges (B1)."""
import torch


def exact_penalty(local, costs, *, gamma=1., rho=0., edge_weights=None):
    """Charge raw cost excess once per edge. PyTorch ReLU selects zero at equality."""
    excess = torch.relu(local - costs)
    penalty = (1. + gamma) * excess.sum()
    if rho:
        if edge_weights is None:
            raise ValueError("the quadratic term requires the graph's edge weights")
        penalty = penalty + rho * torch.dot(edge_weights, excess.square())
    return penalty
