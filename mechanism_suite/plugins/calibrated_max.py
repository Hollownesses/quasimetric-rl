"""Exact log-support maximum relative slack, with calibrated policy extraction.

Only logged local transitions and sampled queries enter optimization. No graph
solver, full query measure, value labels or optimal actions are used here.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch

from mechanism_suite.methods import Config, Method, register


@dataclass
class MaxConfig:
    hidden_dims: tuple = (64, 64)
    latent_dim: int = 64
    component_dim: int = 8
    layer_norm: bool = True
    dtype: str = "float32"
    device: str = "cpu"
    lr: float = .0003
    lr_decay_start: int = 5000
    lr_decay_end: int = 15000
    lr_final_ratio: float = 1 / 300
    penalty: float = 5.
    trace_every: int = 100

    def base(self):
        return {k: v for k, v in asdict(self).items() if k in Config.__dataclass_fields__}

    def validate(self):
        Config(**self.base()).validate()
        if not np.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError("penalty must be finite and positive")
        if int(self.trace_every) != self.trace_every or self.trace_every < 0:
            raise ValueError("trace_every must be a nonnegative integer")
        return self


@register("calibrated_max")
class CalibratedMax(Method):
    def __init__(self, spec, config, seed):
        cfg = MaxConfig(**config).validate()
        super().__init__(spec, cfg.base(), seed)
        self.cfg = cfg
        self.optimizers = {"distance": torch.optim.Adam(self.networks["distance"].parameters(), lr=cfg.lr)}
        self.support = None
        self.postprocess = {}
        self.trace = []
        self.constraint_evaluations = 0
        self.query_evaluations = 0
        self.diagnostic_query_evaluations = 0
        self.finalization_edge_evaluations = 0

    def bind_transition_support(self, support):
        """Runner supplies feature-only s, next_s, cost; no IDs or full mu."""
        if set(support) != {"s", "next_s", "cost"}:
            raise ValueError("unexpected transition support fields")
        if len(support["cost"]) == 0 or np.any(support["cost"] <= 0):
            raise ValueError("complete positive-cost transition support required")
        self.support = {k: self.tensor(v) for k, v in support.items()}
        self.trace_observations = np.unique(np.concatenate([support["s"], support["next_s"]]), axis=0)

    def objective(self, batch):
        if self.support is None:
            raise RuntimeError("full transition support has not been bound")
        d, support = self.networks["distance"], self.support
        local = d(support["s"], support["next_s"])
        relative = torch.relu(local / support["cost"] - 1.)
        maximum = relative.square().amax()
        push = d(self.tensor(batch["query_s"]), self.tensor(batch["query_goal"])).mean()
        return -push + self.cfg.penalty * maximum, push, maximum, local

    @torch.no_grad()
    def _snapshot(self, goals, local):
        if not self.cfg.trace_every:
            return
        d = self.networks["distance"]
        sources = self.tensor(self.trace_observations)
        values = [d(sources, self.tensor(np.broadcast_to(g, self.trace_observations.shape).copy()))
                  .cpu().numpy().astype(float).tolist() for g in goals]
        self.diagnostic_query_evaluations += len(sources) * len(goals)
        row = dict(step=self.steps, goals=np.asarray(goals).tolist(), values=values,
                   edge_distances=local.detach().cpu().numpy().astype(float).tolist())
        if self.trace and self.trace[-1]["step"] == self.steps:
            self.trace[-1] = row
        else:
            self.trace.append(row)

    def update(self, batch):
        self.output_scale, self.postprocess = 1., {}
        if self.cfg.lr_decay_end:
            fraction = min(1., max(0., (self.steps - self.cfg.lr_decay_start) /
                                     max(1, self.cfg.lr_decay_end - self.cfg.lr_decay_start - 1)))
            ratio = self.cfg.lr_final_ratio + (1 - self.cfg.lr_final_ratio) * (1 + math.cos(math.pi * fraction)) / 2
            self.optimizers["distance"].param_groups[0]["lr"] = self.cfg.lr * ratio
        loss, push, maximum, local = self.objective(batch)
        if self.cfg.trace_every and self.steps % self.cfg.trace_every == 0:
            self._snapshot(np.unique(batch["query_goal"], axis=0), local)
        self._step(loss)
        self.constraint_evaluations += len(self.support["cost"])
        self.query_evaluations += len(batch["query_s"])
        return dict(loss=float(loss.detach()), push=float(push.detach()),
                    max_relative_square=float(maximum.detach()),
                    alpha=1 + math.sqrt(float(maximum.detach())),
                    lr=self.optimizers["distance"].param_groups[0]["lr"],
                    gradient_evaluations=1, full_support_edges=len(self.support["cost"]))

    def finalize(self, data):
        self.output_scale = 1.
        local = self.distance(data.observations[data.src], data.observations[data.dst])
        alpha = max(1., float(np.max(local / data.costs)))
        self._snapshot(data.observations[data.goals], torch.as_tensor(local))
        self.finalization_edge_evaluations += data.e
        self.output_scale = 1 / alpha
        self.postprocess = dict(enabled=True, alpha=alpha, scale=self.output_scale,
            edge_evaluations=data.e, raw_risk=float(data.p_risk @ np.maximum(local - data.costs, 0.) ** 2),
            max_relative_square=(alpha - 1) ** 2,
            calibrated_max_edge_violation=float(np.max(local / alpha - data.costs)),
            rule="divide by global logged maximum relative edge scale; no QRL risk budget", oracle_labels=False)
        return self.postprocess

    def capabilities(self):
        return ["distance"]

    def reference_spec(self):
        return dict(objective="calibrated_max", push="linear", penalty=self.cfg.penalty)

    def optimization_diagnostics(self):
        return dict(output_scale=self.output_scale, postprocess=self.postprocess)

    def optimization_trace(self):
        return dict(observations=self.trace_observations, records=self.trace)

    def data_access(self):
        return dict(full_support_records=len(self.support["cost"]),
                    training_constraint_pair_evaluations=self.constraint_evaluations,
                    training_query_pair_evaluations=self.query_evaluations,
                    diagnostic_query_pair_evaluations=self.diagnostic_query_evaluations,
                    finalization_edge_evaluations=self.finalization_edge_evaluations,
                    sampled_transition_records_used_for_loss=0,
                    note="paired sampler still reads its transition batch; loss uses cached complete support instead")

    def state_dict(self):
        return dict(super().state_dict(), postprocess=self.postprocess, trace=self.trace,
                    constraint_evaluations=self.constraint_evaluations, query_evaluations=self.query_evaluations,
                    diagnostic_query_evaluations=self.diagnostic_query_evaluations,
                    finalization_edge_evaluations=self.finalization_edge_evaluations)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.postprocess, self.trace = state["postprocess"], state["trace"]
        for key in ("constraint_evaluations", "query_evaluations", "diagnostic_query_evaluations",
                    "finalization_edge_evaluations"):
            setattr(self, key, state[key])

    def export_policy(self, data, goal_index=0):
        from mechanism_suite.evaluation import greedy_policy
        if not self.postprocess:
            raise RuntimeError("finalize must calibrate output before policy extraction")
        goal = int(data.goals[goal_index])
        return greedy_policy(data, self.distance(data.observations, data.observations[goal]), goal)
