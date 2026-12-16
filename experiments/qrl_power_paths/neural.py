"""Cost-aware power loss in the original six-node and 256-state Torch protocols."""
import argparse
import math
import time

import numpy as np
import torch

from experiments.qrl_b_six_node_paired.run import (
    EDGE_WEIGHTS, edges, iqe, rare_model, shared, uv_rate,
)
from experiments.qrl_budget_transfer.common import ROOT, digest, read, save
from experiments.qrl_budget_transfer.theory import case, UV, CASES
from mechanism_suite.data import Sampler
from mechanism_suite.methods import QRL

OUT = ROOT / "results/qrl_power_paths_20261213"
REF = ROOT / "results/qrl_budget_transfer_20261213/graphs"
SEEDS = dict(u_heavy=[0], v_heavy=[0], rare=list(range(606,611)),
             uniform=list(range(606,611)), long=[2001,2004,2005,2006,2007])


def power_loss(mode, edge, cost, query, probs=None, weights=None):
    # For costs in units of time, integrate the per-unit power of the distance rate.
    p = int(mode[3:])
    penalty = cost * (edge / cost).pow(p) / p
    utility = query.log1p() if mode.startswith("log") else query / 100.
    return ((penalty.mean() if probs is None else probs @ penalty) -
            (utility.mean() if weights is None else weights @ utility))


def six(name, mode, d, folder, seed):
    uv = name.endswith("heavy")
    src, dst = torch.tensor(d.src), torch.tensor(d.dst)
    cost = torch.tensor(d.costs, dtype=torch.float32 if uv else torch.float64)
    if uv:
        model = shared.make_model()
        model.load_state_dict(torch.load(UV/"initial.pt", map_location="cpu", weights_only=True))
        obs = torch.tensor(d.observations, dtype=torch.float32)
        field = lambda: shared.distance_matrix(model(obs))
        p, w = None, torch.tensor(d.mu[0,:5], dtype=torch.float32)
        n, rate = 10000, uv_rate
    else:
        model = rare_model(seed)
        field = model.full
        original_cost, original_p = edges.graph(1, EDGE_WEIGHTS[name])
        np.testing.assert_array_equal(original_cost, d.costs)
        np.testing.assert_allclose(original_p, d.p_risk, atol=3e-17, rtol=0.)
        p, w = torch.from_numpy(original_p), None
        n, rate = iqe.STEPS, iqe.rate
    opt = torch.optim.Adam(model.parameters(), lr=rate(0), foreach=False)
    init = shared.state_hash(model.state_dict())
    with torch.no_grad():
        start = field().numpy().copy()
    trace = []
    for i in range(n):
        opt.param_groups[0]['lr'] = rate(i)
        opt.zero_grad(set_to_none=True)
        v = field()
        loss = power_loss(mode, v[src,dst], cost, v[:5,5], p, w)
        loss.backward()
        opt.step()
        if (i+1) % 100 == 0:
            with torch.no_grad():
                trace.append(field().numpy().copy())
    assert np.isfinite(trace).all()
    np.savez_compressed(folder/"trace.npz", initial=start, fields=trace)
    torch.save(dict(network=model.state_dict(), optimizer=opt.state_dict(), steps=n), folder/"model.pt")
    v = trace[-1]
    return v[d.src,d.dst], v[:,5], dict(steps=n, initial=init, trained=shared.state_hash(model.state_dict()))


class Power(QRL):
    def update(self, batch):
        c = self.cfg
        f = min(1., max(0., (self.steps-c.lr_decay_start)/(c.lr_decay_end-c.lr_decay_start-1)))
        r = c.lr_final_ratio
        self.optimizers['distance'].param_groups[0]["lr"] = c.lr*(r+(1-r)*(1+math.cos(math.pi*f))/2)
        b = self.batch(batch)
        dist = self.networks["distance"]
        self._step(power_loss(self.mode, dist(b['s'], b['next_s']), b['cost'],
                              dist(b['query_s'], b['query_goal'])))


def long(mode, d, folder, seed):
    assert np.array_equal(d.p_risk, d.p_log)
    frozen = read(ROOT/"configs/mechanism_suite/local_comparison.json")
    cfg = frozen["methods"][0]["config"].copy()
    cfg["feasible_output"] = False
    method = Power({"observation_dim":2}, cfg, seed)
    method.mode = mode
    init = shared.state_hash(method.networks.state_dict())
    sampler = Sampler(d, 3001, "stratified")
    n = frozen["training"]["steps"]
    trace = []
    for i in range(n):
        method.update(sampler.sample(512))
        if (i+1) % 500 == 0:
            edge = method.distance(d.observations[d.src], d.observations[d.dst])
            v = method.distance(d.observations, d.observations[d.goals[0]])
            trace.append(np.r_[edge,v])
            if (i+1) % 2500 == 0:
                print(mode, seed, i+1, "mean D", round(float(v.mean()), 3), flush=True)
    assert np.isfinite(trace).all() and n == 15000
    np.savez_compressed(folder/"trace.npz", edge_values=trace)
    torch.save(method.state_dict(), folder/"model.pt")
    return edge, v, dict(steps=n, initial=init, trained=shared.state_hash(method.networks.state_dict()),
                         samples=sampler.samples, edge_hash=sampler.edge_hash, query_hash=sampler.query_hash)


def train(name, mode, seed):
    assert seed in SEEDS[name]
    folder = OUT/"graphs"/name/mode/str(seed)
    if (folder/"end.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    d, st, _ = case(name)
    t = time.monotonic()
    if name == 'long':
        edge, v, info = long(mode, d, folder, seed)
    else:
        edge, v, info = six(name, mode, d, folder, seed)
    a, z = st["probe_edges"]
    margin = float(d.costs[z] + v[d.dst[z]] - d.costs[a] - v[d.dst[a]])
    info.update(seconds=time.monotonic()-t, method=mode, seed=seed, name=name,
                file_sha=digest(folder/"model.pt"), margin=margin, edges=edge, values=v)
    print(name, mode, seed, "gap", margin, "seconds", round(info["seconds"],2), flush=True)
    save(folder/"end.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["lin8","log8","log32","lin32","log128"])
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in args.cases:
        for seed in args.seeds or SEEDS[name]:
            train(name, args.mode, seed)
