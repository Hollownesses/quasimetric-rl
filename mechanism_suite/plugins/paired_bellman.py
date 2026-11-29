"""Frozen fitted value iteration with three losses on the same logged IQE support."""
from dataclasses import dataclass

import numpy as np
import torch

from experiments.qrl_paired_bellman.neural import freeze_targets, frozen_loss
from experiments.qrl_paired_bellman.support import (
    BellmanSupport, MODES, REFRESH, ZETA, energies, objective, residual_metrics,
)
from mechanism_suite.full_support import SupportSchedule
from mechanism_suite.methods import Method, register


@dataclass
class BellmanConfig(SupportSchedule):
    mode: str = "paired"
    refresh: int = REFRESH
    trace_every: int = 100

    def validate(self):
        super().validate()
        if self.mode not in MODES or not isinstance(self.refresh, int) or self.refresh < 1:
            raise ValueError("invalid Bellman loss or target refresh period")
        return self


@register("paired_bellman")
class FittedBellman(Method):
    def __init__(self, spec, config, seed):
        cfg = BellmanConfig(**config).validate()
        super().__init__(spec, cfg.base(), seed)
        self.cfg = cfg
        self.optimizers = {"distance": torch.optim.Adam(self.networks["distance"].parameters(), lr=cfg.lr)}
        self.origin = self.target = None
        self.origin_step = None
        self.trace = []

    def bind_bellman_support(self, sources, successors, costs, goals):
        # State IDs only index identical observation vectors in the logged support.
        # The encoder receives the continuous observations for both online predictions.
        self.observations, indices = np.unique(np.concatenate((sources, successors)), axis=0, return_inverse=True)
        self.row_dtype = np.dtype([(str(i), self.observations.dtype) for i in range(self.observations.shape[1])])
        self.keys = np.ascontiguousarray(self.observations).view(self.row_dtype).ravel()
        g = self.indices(goals)
        self.support = BellmanSupport(len(self.keys), indices[:len(costs)], indices[len(costs):], costs, g)
        self.goal_rows = np.full(len(self.keys), -1, dtype=int)
        self.goal_rows[g] = np.arange(len(g))
        self.features = self.tensor(self.observations)
        self.pairs = torch.as_tensor(self.support.pairs, device=self.device)

    def indices(self, features):
        rows = np.ascontiguousarray(features, dtype=self.observations.dtype).view(self.row_dtype).ravel()
        index = np.searchsorted(self.keys, rows)
        if np.any(index == len(self.keys)) or not np.array_equal(self.keys[index], rows):
            raise ValueError("observation outside the logged support")
        return index

    def columns(self):
        model = self.networks["distance"]
        z = model.encoder(self.features)
        return torch.stack([model.head(z, z[g].expand_as(z)) for g in self.support.goals])

    def batch_weights(self, batch):
        s = self.indices(batch["query_s"])
        goals = batch["query_goal"]
        if len(self.support.goals) == 1 and np.all(goals == self.observations[self.support.goals[0]]):
            flat = s
        else:
            g = self.goal_rows[self.indices(goals)]
            if np.any(g < 0):
                raise ValueError("unknown training goal")
            flat = g * self.support.n + s
        shape = (len(self.support.goals), self.support.n)
        counts = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape)
        return self.tensor(counts / len(s))

    def snapshot(self, values):
        record = dict(step=self.steps, origin_step=self.origin_step, origin=self.origin.detach().cpu().numpy(),
                      target=self.target.detach().cpu().numpy(), values=values.detach().cpu().numpy())
        if self.trace and self.trace[-1]["step"] == self.steps:
            self.trace[-1] = record
        else:
            self.trace.append(record)

    def update(self, batch):
        values = self.columns()
        if self.trace and self.trace[-1]["step"] == self.steps and self.steps % self.cfg.trace_every:
            self.trace.pop()  # Discard a partial run's off-cadence final snapshot on resume.
        # At a boundary the diagnostic scores the round just completed. Its target
        # must be captured before preparing the next round, including after resume.
        if self.target is not None and self.cfg.trace_every and self.steps % self.cfg.trace_every == 0:
            self.snapshot(values)
        if self.steps % self.cfg.refresh == 0:
            self.origin, self.origin_step = values.detach(), self.steps
            self.target = freeze_targets(self.support, self.origin)
        if self.steps == 0 and self.cfg.trace_every:
            self.snapshot(values)
        lr = self.cfg.learning_rate(self.steps)
        self.optimizers["distance"].param_groups[0]["lr"] = lr
        loss = frozen_loss(self.cfg.mode, values, self.target, self.batch_weights(batch), self.pairs)
        self._step(loss)
        return dict(loss=float(loss.detach()), lr=lr, origin_step=self.origin_step, gradient_evaluations=1)

    @torch.no_grad()
    def finalize(self, data):
        values = self.columns()
        if self.target is None:
            self.origin, self.origin_step = values.detach(), self.steps
            self.target = freeze_targets(self.support, values)
        if self.cfg.trace_every:
            self.snapshot(values)
        order = self.indices(data.observations)
        v = values.cpu().numpy().astype(float)
        mu = data.mu[:, np.argsort(order)]
        frozen = energies(v - self.target.cpu().numpy(), mu, self.support.pairs)
        return dict(F=objective(self.cfg.mode, frozen), **residual_metrics(self.support, v, mu, self.support.pairs),
                    origin_step=self.origin_step, refreshes=1 + self.origin_step // self.cfg.refresh,
                    zeta=0. if self.cfg.mode == "plain" else ZETA, pairs=len(self.support.pairs), output_scale=1.)

    def capabilities(self):
        return ["distance"]

    def export_policy(self, data, goal_index=0):
        from mechanism_suite.evaluation import greedy_policy
        goal = int(data.goals[goal_index])
        return greedy_policy(data, self.distance(data.observations, data.observations[goal]), goal)

    def state_dict(self):
        return dict(super().state_dict(), origin=self.origin, origin_step=self.origin_step,
                    target=self.target, trace=self.trace)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.origin, self.origin_step, self.target = state["origin"], state["origin_step"], state["target"]
        self.trace = state["trace"]
