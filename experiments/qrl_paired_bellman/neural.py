"""Finite-log fitted value iteration. Cache the detached target column for each round."""
import torch

from experiments.qrl_paired_bellman.support import ZETA


def freeze_targets(support, values):
    old = values.detach().cpu().numpy()
    return torch.as_tensor(support.backup(old), dtype=values.dtype, device=values.device)


def frozen_loss(mode, values, target, weights, pairs):
    """Both successor predictions differentiate through the same online network."""
    errors = values - target.detach()
    base = (weights * errors.square()).sum()
    if mode == "plain" or not len(pairs):
        return base
    g, u, v = pairs.T
    a, b = errors[g, u], errors[g, v]
    if mode == "separate":
        return base + ZETA * (a.square() + b.square()).mean()
    if mode == "paired":
        return base + ZETA * (a - b).square().mean()
    raise ValueError(f"unknown loss {mode}")
