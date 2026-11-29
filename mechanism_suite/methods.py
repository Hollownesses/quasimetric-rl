"""Method registry. Plugins own optimization; the runner owns data and evaluation."""
from dataclasses import dataclass, asdict
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import Distance, Scalar


REGISTRY = {}


def register(name):
    def add(cls):
        if name in REGISTRY:
            raise ValueError("duplicate method: " + name)
        REGISTRY[name] = cls
        return cls
    return add


@dataclass
class Config:
    hidden_dims: tuple = (64, 64)
    latent_dim: int = 64
    component_dim: int = 8
    layer_norm: bool = True
    dtype: str = "float32"
    device: str = "cpu"
    lr: float = 0.0003
    dual_lr: float = 0.003
    risk_budget: float = 0.05
    initial_lam: float = 1.0
    risk_weight: float = 1.0
    rho: float = 0.0  # 0 resolves to logged state count * maximum one-step cost
    flow_initial: float = 1.0
    flow_scale: float = 1.0
    dual_initial: float = 1.0
    lr_decay_start: int = 0
    lr_decay_end: int = 0  # 0 disables the primal/dual learning-rate schedule
    lr_final_ratio: float = 0.01
    dual_lr_final_ratio: float = 1.0  # 1 retains the legacy constant multiplier rate
    feasible_output: bool = False  # optional, training-log-only radial feasibility recovery
    saddle_optimizer: str = "adam"
    saddle_beta1: float = 0.9

    def validate(self):
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        if self.latent_dim < 1 or self.component_dim < 1 or self.latent_dim % self.component_dim:
            raise ValueError("latent dimension must be divisible by component dimension")
        if not self.hidden_dims or any(int(w) != w or w < 1 for w in self.hidden_dims):
            raise ValueError("invalid hidden dimensions")
        for key in ("lr", "dual_lr", "initial_lam", "risk_weight", "flow_initial", "flow_scale", "dual_initial"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError("positive finite " + key + " required")
        if not np.isfinite(self.risk_budget) or self.risk_budget < 0 or not np.isfinite(self.rho) or self.rho < 0:
            raise ValueError("invalid risk budget or rho")
        if (int(self.lr_decay_start) != self.lr_decay_start or int(self.lr_decay_end) != self.lr_decay_end or
            self.lr_decay_start < 0 or self.lr_decay_end < 0 or
            (self.lr_decay_end and self.lr_decay_end <= self.lr_decay_start) or
            not 0 < self.lr_final_ratio <= 1 or not 0 < self.dual_lr_final_ratio <= 1):
            raise ValueError("invalid learning-rate schedule")
        if not isinstance(self.feasible_output, bool):
            raise ValueError("feasible_output must be boolean")
        if self.saddle_optimizer not in ("adam", "extraadam") or not 0 <= self.saddle_beta1 < 1:
            raise ValueError("invalid saddle optimizer")
        return self


class Method:
    """Optional capability hooks may be absent in external plugins.

    Required: update(batch), export_policy(data, goal_index), state_dict(),
    load_state_dict(state), capabilities(). No oracle or complete mu is passed to update.
    """
    def __init__(self, spec, config, seed):
        self.spec, self.cfg = spec, Config(**config).validate()
        self.seed, self.steps = int(seed), 0
        self.output_scale = 1.0
        self.dtype = getattr(torch, self.cfg.dtype)
        self.device = torch.device(self.cfg.device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            distance = Distance(spec["observation_dim"], self.cfg.hidden_dims, self.cfg.latent_dim,
                                self.cfg.component_dim, self.cfg.layer_norm)
        self.networks = nn.ModuleDict(dict(distance=distance)).to(device=self.device, dtype=self.dtype)
        self.optimizers = {}

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values), device=self.device, dtype=self.dtype)

    def batch(self, batch):
        return {key: self.tensor(value) for key, value in batch.items()}

    def resolved_config(self):
        return asdict(self.cfg)

    def parameter_count(self):
        return sum(p.numel() for p in self.networks.parameters())

    def reference_spec(self):
        return None

    def flow_diagnostic_spec(self):
        return None

    def state_dict(self):
        return dict(networks=self.networks.state_dict(), optimizers={k: o.state_dict() for k, o in self.optimizers.items()},
                    steps=self.steps, config=asdict(self.cfg), seed=self.seed, spec=self.spec,
                    output_scale=self.output_scale)

    def load_state_dict(self, state):
        self.networks.load_state_dict(state["networks"])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.steps = state["steps"]
        self.output_scale = state.get("output_scale", 1.0)

    def _step(self, loss, ascent=(), restore=None, count=True):
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training objective")
        loss.backward()
        for parameter in self.networks.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("nonfinite gradient before optimizer update")
        for name in ascent:
            for parameter in self.networks[name].parameters():
                if parameter.grad is not None:
                    parameter.grad.neg_()
        if restore is not None:
            with torch.no_grad():
                for parameter, original in zip(self.networks.parameters(), restore):
                    parameter.copy_(original)
        for optimizer in self.optimizers.values():
            optimizer.step()
        self.steps += int(count)

    def _extra_step(self, objective, ascent=()):
        """Two Adam moment updates; the correction is applied to the original point."""
        original = [p.detach().clone() for p in self.networks.parameters()]
        first, _ = objective()
        self._step(first, ascent, count=False)
        second, metrics = objective()
        self._step(second, ascent, restore=original)
        return second, dict(metrics, predictor_H=first.detach())

    @torch.no_grad()
    def distance(self, source, target, chunk=1024):
        target = np.broadcast_to(target, np.shape(source))
        result = []
        for start in range(0, len(source), chunk):
            result.append(self.networks["distance"](self.tensor(source[start:start + chunk]),
                                                   self.tensor(target[start:start + chunk].copy())).cpu().numpy())
        return self.output_scale * np.concatenate(result).astype(float)


class Multiplier(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.log_value = nn.Parameter(torch.tensor(math.log(initial)))

    def forward(self):
        return self.log_value.exp()


@register("qrl")
class QRL(Method):
    def __init__(self, spec, config, seed):
        super().__init__(spec, config, seed)
        self.postprocess = {}
        self.networks["lam"] = Multiplier(self.cfg.initial_lam).to(device=self.device, dtype=self.dtype)
        self.optimizers = dict(distance=torch.optim.Adam(self.networks["distance"].parameters(), lr=self.cfg.lr),
                               lam=torch.optim.Adam(self.networks["lam"].parameters(), lr=self.cfg.dual_lr))

    @staticmethod
    def saddle_loss(push, risk, lam, budget):
        # Simultaneous primal descent and multiplier ascent, with detached cross terms.
        return -push + lam.detach() * risk + lam * (budget - risk.detach())

    def update(self, batch):
        self.output_scale = 1.0
        self.postprocess = {}
        if self.cfg.lr_decay_end:
            fraction = min(1., max(0., (self.steps - self.cfg.lr_decay_start) /
                                     max(1, self.cfg.lr_decay_end - self.cfg.lr_decay_start - 1)))
            ratio = self.cfg.lr_final_ratio + (1 - self.cfg.lr_final_ratio) * (1 + math.cos(math.pi * fraction)) / 2
            for group in self.optimizers["distance"].param_groups:
                group["lr"] = self.cfg.lr * ratio
            dual_ratio = self.cfg.dual_lr_final_ratio + (1 - self.cfg.dual_lr_final_ratio) * (1 + math.cos(math.pi * fraction)) / 2
            for group in self.optimizers["lam"].param_groups:
                group["lr"] = self.cfg.dual_lr * dual_ratio
        b = self.batch(batch)
        d = self.networks["distance"]
        risk = (b["risk_weight"] * F.relu(d(b["s"], b["next_s"]) - b["cost"]).square()).mean()
        push = d(b["query_s"], b["query_goal"]).mean()
        lam = self.networks["lam"]()
        loss = self.saddle_loss(push, risk, lam, self.cfg.risk_budget)
        self._step(loss)
        with torch.no_grad():
            self.networks["lam"].log_value.clamp_(-20, 20)
        return dict(loss=float(loss.detach()), risk=float(risk.detach()), push=float(push.detach()),
                    lam=float(lam.detach()), lr=self.optimizers["distance"].param_groups[0]["lr"],
                    dual_lr=self.optimizers["lam"].param_groups[0]["lr"],
                    gradient_evaluations=1)

    def finalize(self, data):
        """Recover feasibility using only logged one-step constraints, never references.

        Positive scaling preserves quasimetric inequalities. This optional, declared
        solver step never expands distances and is not a checkpoint selection rule.
        """
        self.output_scale = 1.0
        if not self.cfg.feasible_output:
            self.postprocess = dict(enabled=False, edge_evaluations=0)
            return self.postprocess
        local = self.distance(data.observations[data.src], data.observations[data.dst])
        def risk(scale):
            return float(data.p_risk @ np.maximum(scale * local - data.costs, 0.) ** 2)
        raw = risk(1.)
        if raw > self.cfg.risk_budget:
            low, high = 0., 1.
            for _ in range(64):
                mid = (low + high) / 2
                if risk(mid) <= self.cfg.risk_budget:
                    low = mid
                else:
                    high = mid
            self.output_scale = float(np.nextafter(low, 0.))
        self.postprocess = dict(enabled=True, scale=self.output_scale, raw_risk=raw,
                                final_risk=risk(self.output_scale), edge_evaluations=data.e,
                                rule="shrink only to the original squared-risk budget using the training log",
                                oracle_labels=False)
        return self.postprocess

    def state_dict(self):
        return dict(super().state_dict(), postprocess=self.postprocess)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.postprocess = state.get("postprocess", {})

    def optimization_diagnostics(self):
        return dict(postprocess=self.postprocess, output_scale=self.output_scale)

    def capabilities(self):
        return ["distance"]

    def reference_spec(self):
        return dict(push="linear", risk_budget=self.cfg.risk_budget)

    def export_policy(self, data, goal_index=0):
        from .evaluation import greedy_policy
        goal = int(data.goals[goal_index])
        return greedy_policy(data, self.distance(data.observations, data.observations[goal]), goal)


@register("local_complementarity")
class LocalComplementarity(Method):
    def __init__(self, spec, config, seed):
        super().__init__(spec, config, seed)
        self.rho = self.cfg.rho or float(spec["num_states"] * spec["max_cost"])
        if not 0 < self.cfg.dual_initial < self.rho:
            raise ValueError("dual_initial must lie strictly inside the multiplier box")
        ratio = self.cfg.flow_initial / self.cfg.flow_scale
        flow_bias = ratio + math.log(-math.expm1(-ratio))
        dual_bias = math.log(self.cfg.dual_initial / (self.rho - self.cfg.dual_initial))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 100)
            self.networks["flow"] = Scalar(2 * spec["observation_dim"] + spec["action_dim"],
                                            self.cfg.hidden_dims, flow_bias, self.cfg.layer_norm)
            self.networks["dual"] = Scalar(2 * spec["observation_dim"], self.cfg.hidden_dims,
                                            dual_bias, self.cfg.layer_norm)
        self.networks.to(device=self.device, dtype=self.dtype)
        self.optimizers = {name: torch.optim.Adam(module.parameters(),
                            lr=self.cfg.dual_lr if name == "dual" else self.cfg.lr,
                            betas=(self.cfg.saddle_beta1, .999))
                           for name, module in self.networks.items()}

    def weight(self, s, a, goal, active):
        return active * self.cfg.flow_scale * F.softplus(self.networks["flow"](torch.cat([s, a, goal], dim=-1)))

    def potential(self, s, goal, active):
        return active * self.rho * torch.sigmoid(self.networks["dual"](torch.cat([s, goal], dim=-1)))

    def objective(self, b):
        d = self.networks["distance"]
        A = b["cost"] + d(b["next_s"], b["goal"]) - d(b["s"], b["goal"])
        w = self.weight(b["s"], b["a"], b["goal"], b["active"])
        us = self.potential(b["s"], b["goal"], b["active"])
        ut = self.potential(b["next_s"], b["goal"], b["next_active"])
        source = self.potential(b["query_s"], b["query_goal"], torch.ones_like(b["cost"])).mean()
        S = (w * F.relu(A)).mean()
        R = (b["risk_weight"] * F.relu(d(b["s"], b["next_s"]) - b["cost"]).square()).mean()
        coupling = (w * (ut - us)).mean()
        H = S + self.cfg.risk_weight * R + source + coupling
        return H, dict(S=S, risk=R, source=source, coupling=coupling, w_mean=w.mean())

    def update(self, batch):
        if self.cfg.lr_decay_end:
            fraction = min(1., max(0., (self.steps - self.cfg.lr_decay_start) /
                                     max(1, self.cfg.lr_decay_end - self.cfg.lr_decay_start - 1)))
            ratio = self.cfg.lr_final_ratio + (1 - self.cfg.lr_final_ratio) * (1 + math.cos(math.pi * fraction)) / 2
            dual_ratio = self.cfg.dual_lr_final_ratio + (1 - self.cfg.dual_lr_final_ratio) * (1 + math.cos(math.pi * fraction)) / 2
            for name, optimizer in self.optimizers.items():
                for group in optimizer.param_groups:
                    group["lr"] = self.cfg.dual_lr * dual_ratio if name == "dual" else self.cfg.lr * ratio
        b = self.batch(batch)
        if self.cfg.saddle_optimizer == "extraadam":
            H, metrics = self._extra_step(lambda: self.objective(b), ascent=("dual",))
            evaluations = 2
        else:
            H, metrics = self.objective(b)
            self._step(H, ascent=("dual",))
            evaluations = 1
        return dict(H=float(H.detach()), **{k: float(v.detach()) for k, v in metrics.items()},
                    lr=self.optimizers["distance"].param_groups[0]["lr"],
                    dual_lr=self.optimizers["dual"].param_groups[0]["lr"], gradient_evaluations=evaluations)

    def capabilities(self):
        return ["distance", "flow_density", "multipliers"]

    def flow_diagnostic_spec(self):
        return dict(objective="local_complementarity", rho=self.rho, risk_weight=self.cfg.risk_weight)

    @torch.no_grad()
    def auxiliaries(self, data, goal_index=0, chunk=1024):
        goal = int(data.goals[goal_index])
        density, potential = [], []
        for start in range(0, data.e, chunk):
            ids = np.arange(start, min(start + chunk, data.e))
            s = self.tensor(data.observations[data.src[ids]])
            g = self.tensor(np.broadcast_to(data.observations[goal], s.shape).copy())
            density.append(self.weight(s, self.tensor(data.actions[ids]), g,
                                       self.tensor(data.src[ids] != goal)).cpu().numpy())
        for start in range(0, data.n, chunk):
            ids = np.arange(start, min(start + chunk, data.n))
            s = self.tensor(data.observations[ids])
            g = self.tensor(np.broadcast_to(data.observations[goal], s.shape).copy())
            potential.append(self.potential(s, g, self.tensor(ids != goal)).cpu().numpy())
        return np.concatenate(density).astype(float), np.concatenate(potential).astype(float)

    def export_policy(self, data, goal_index=0):
        from .evaluation import normalize_edge_mass
        weights, _ = self.auxiliaries(data, goal_index)
        return normalize_edge_mass(data, data.p_log * data.goal_mass[goal_index] * weights,
                                   int(data.goals[goal_index]))


def create_method(name, data, config, seed):
    if name not in REGISTRY:
        raise ValueError("unknown method %s; registered: %s" % (name, sorted(REGISTRY)))
    spec = dict(observation_dim=data.observations.shape[1], action_dim=data.actions.shape[1],
                num_states=data.n, max_cost=float(data.costs.max()))
    method = REGISTRY[name](spec, config, seed)
    if hasattr(method, "bind_transition_support"):
        # Opt-in full local support, without node IDs, query masses or evaluation labels.
        method.bind_transition_support(dict(s=data.observations[data.src].copy(),
                                            next_s=data.observations[data.dst].copy(), cost=data.costs.copy()))
    if hasattr(method, "bind_edge_weights"):
        method.bind_edge_weights(data.p_risk.copy())
    if hasattr(method, "bind_bellman_support"):
        method.bind_bellman_support(data.observations[data.src], data.observations[data.dst],
                                    data.costs.copy(), data.observations[data.goals])
    return method
