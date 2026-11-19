"""Shared neural feature encoders; no node lookup parameters."""
import torch
from torch import nn
import torchqmet


def mlp(input_dim, hidden_dims, output_dim, layer_norm=True):
    layers = []
    for width in hidden_dims:
        layers.extend((nn.Linear(input_dim, width), nn.GELU()))
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class Distance(nn.Module):
    def __init__(self, observation_dim, hidden_dims, latent_dim, component_dim, layer_norm):
        super().__init__()
        self.encoder = mlp(observation_dim, hidden_dims, latent_dim, layer_norm)
        self.head = torchqmet.IQE(latent_dim, component_dim)

    def forward(self, source, target):
        return self.head(self.encoder(source), self.encoder(target))


class Scalar(nn.Module):
    def __init__(self, input_dim, hidden_dims, bias, layer_norm):
        super().__init__()
        self.net = mlp(input_dim, hidden_dims, 1, layer_norm)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, bias)

    def forward(self, features):
        return self.net(features).squeeze(-1)
