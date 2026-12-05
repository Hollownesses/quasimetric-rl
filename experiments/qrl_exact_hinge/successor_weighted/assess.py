"""Paired endpoint, tail, common-random-number and cross-objective audits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.qrl_exact_hinge.long_assess import write_rows
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from experiments.qrl_exact_hinge.successor_weighted.train import BASE, DEFAULT, METHOD, SEEDS
from experiments.suite_calibrated_max.audit import network_hash
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import exact_hinge
from mechanism_suite.references import shortest_to_goal


def ranking_bounds(eta, mass_short, mass_long, true_gap):
    lower = true_gap - eta * max(1., 1. / mass_long)
    upper = eta * max(1., 1. / mass_long, 1. / mass_short)
    return dict(sign_lower=lower, gap_error_upper=upper,
                cert_sign=bool(lower > 0.), cert_error_lt_0p2=bool(upper < .2))


def replay_queries(measures, sampler_seed, steps, batch_size):
    """Independently apply both CDFs to each shared shuffled block of uniforms."""
    rng = np.random.default_rng(sampler_seed + 2)
    cdfs = {k: np.cumsum(w.ravel()) for k, w in measures.items()}
    for cdf in cdfs.values():
        cdf[-1] = 1.
    hashes = {k: bytes(32) for k in cdfs}
    counts = {k: np.zeros(len(v), dtype=np.int64) for k, v in cdfs.items()}
    uniform_hash = hashlib.sha256()
    strata = np.arange(batch_size)
    for _ in range(steps):
        u = (strata + rng.random(batch_size)) / batch_size
        rng.shuffle(u)
        uniform_hash.update(u.astype("<f8", copy=False).tobytes())
        for k, cdf in cdfs.items():
            ids = np.searchsorted(cdf, u, side="right")
            hashes[k] = hashlib.sha256(hashes[k] + ids.astype("<i8", copy=False).tobytes()).digest()
            counts[k] += np.bincount(ids, minlength=len(cdf))
    return dict(uniform_sha256=uniform_hash.hexdigest(), rng_state=rng.bit_generator.state,
                mapped_hashes={k: val.hex() for k, val in hashes.items()}, counts=counts)


class Evaluation:
    def __init__(self, data, nu, case=BASE / "case"):
        self.data = data
        self.weights = {"mu": data.mu, "nu": nu}
        self.graphs = {k: CertificateGraph(data.src, data.dst, data.costs, data.p_risk, data.goals, w, tol=3e-5)
                       for k, w in self.weights.items()}
        goal, = data.goals
        self.truth = shortest_to_goal(data, int(goal))
        for graph in self.graphs.values():
            np.testing.assert_array_equal(graph.truth[0], self.truth)
        self.covered = data.mu[0] > 0
        np.testing.assert_array_equal(self.covered, nu[0] > 0)
        protocol = read_json(Path(case) / "evaluation/protocol.json")
        probe, = protocol["probes"]
        edges = np.flatnonzero(data.src == probe["state"])
        if len(edges) != 2 or len(set(data.dst[edges])) != 2:
            raise ValueError("evaluation probe must have two distinct successors")
        costs = data.costs[edges] + self.truth[data.dst[edges]]
        self.edges = edges[np.argsort(costs)]
        self.short, self.long = data.dst[self.edges]
        self.true_gap = float(np.ptp(costs))
        if self.true_gap <= 0 or not self.covered[[self.short, self.long]].all():
            raise ValueError("ranking bounds require distinct route costs and covered successors")
        self.tie_tol = protocol["tie_tolerance"]
        self.remaining = self.covered.copy()
        self.remaining[[self.short, self.long]] = False
        self.other = self.remaining & (self.truth >= 100.)
        self.other_ids = np.flatnonzero(self.other)

    def measure(self, values, local):
        signed = values - self.truth
        errors = abs(signed)
        gap = float(np.diff(self.data.costs[self.edges] + values[[self.short, self.long]]).item())
        gap_error = abs(gap - self.true_gap)
        total = float(np.maximum(local - self.data.costs, 0.).sum())
        row = dict(d_short=values[self.short], signed_short=signed[self.short], abs_short=errors[self.short],
                   d_long=values[self.long], signed_long=signed[self.long], abs_long=errors[self.long],
                   gap=gap, gap_error=gap_error, actual_error_lt_0p2=bool(gap_error < .2),
                   route="short" if gap > self.tie_tol else "long" if gap < -self.tie_tol else "tie",
                   mu_mae=float(self.weights["mu"][0] @ errors), max_query_error=errors[self.covered].max(),
                   true_short=self.truth[self.short], true_long=self.truth[self.long], true_gap=self.true_gap,
                   query_count=int(self.covered.sum()), remaining_count=int(self.remaining.sum()),
                   remaining_mae=errors[self.remaining].mean() if self.remaining.any() else None,
                   other_long_count=len(self.other_ids),
                   other_long_mae=errors[self.other].mean() if self.other_ids.size else None,
                   other_long_max=errors[self.other].max() if self.other_ids.size else None,
                   other_worst_state=self.other_ids[np.argmax(errors[self.other])] if self.other_ids.size else None,
                   S=total)
        for k, w in self.weights.items():
            # Evaluate the signed full-support expression directly, independently
            # of the training measure and of the shortest-path gap decomposition.
            eta = float(w[0, self.covered] @ (-signed[self.covered]) + 2. * total)
            audit = self.graphs[k].audit(values[None, :], local)
            np.testing.assert_allclose([eta, total], [audit["eta"], audit["S"]], atol=2e-12, rtol=0.)
            bound = ranking_bounds(eta, w[0, self.short], w[0, self.long], self.true_gap)
            assert gap >= bound["sign_lower"] - 3e-5 and gap_error <= bound["gap_error_upper"] + 3e-5
            row.update({f"{name}_{k}": v for name, v in dict(eta=eta, **bound,
                        b2_residual=audit["b2_identity_residual"]).items()})
        return row


def score_run(path, arm, seed, data, ev, config, streams, plan, plan_hash):
    steps, batch = plan["training"]["steps"], plan["training"]["batch_size"]
    record = read_json(path / "run.json")
    checkpoint = path / "checkpoint.pt"
    assert record["status"] == "completed" and record["checkpoint_sha256"] == file_hash(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    meta, state, sampler = saved["metadata"], saved["method"], saved["sampler"]
    assert meta["seed"] == seed and meta["method_config"] == config and meta["sampler_seed"] == plan["sampler_seed"]
    assert state["steps"] == saved["gradient_evaluations"] == record["steps"] == steps
    assert all(int(o["step"]) == steps for o in state["optimizers"]["distance"]["state"].values())
    assert not state["postprocess"]["enabled"] and state["output_scale"] == 1.
    assert record["data_access"]["training_constraint_pair_evaluations"] == steps * data.e
    assert record["data_access"]["training_query_pair_evaluations"] == sampler["samples"] == steps * batch
    assert sampler["mode"] == "stratified" and sampler["edge_hash"] == record["edge_hash"]
    assert sampler["rng"][2] == streams["rng_state"]
    assert sampler["query_hash"] == record["query_hash"] == streams["mapped_hashes"][arm]
    if "training_query" in meta:
        assert meta["training_query"] == arm
        assert meta["plan_sha256"] == plan_hash and meta["settings"] == plan["training"]
    else:
        assert meta["sampling"] == "stratified" and meta["batch_size"] == batch
        assert not record["budget_changed"]

    model = create_method(METHOD, data, config, seed)
    initial = network_hash(model)
    if "initial_sha256" in meta:
        assert initial == meta["initial_sha256"]
    model.load_state_dict(state)
    values = model.distance(data.observations, data.observations[data.goals[0]])
    local = model.distance(data.observations[data.src], data.observations[data.dst])
    end = dict(seed=seed, arm=arm, step=steps, **ev.measure(values, local))
    policy = model.export_policy(data)
    expected = {"short": [1., 0.], "long": [0., 1.], "tie": [.5, .5]}
    np.testing.assert_array_equal(policy[ev.edges], expected[end["route"]])
    if "training_query" not in meta:
        evaluation = read_json(path / "evaluation.json")
        public = evaluation["diagnostics"]
        np.testing.assert_array_equal(public["distance"]["goal_values"], values)
        np.testing.assert_array_equal(public["distance"]["edge_distances"], local)
        np.testing.assert_allclose(public[METHOD]["objective_gap"], end["eta_" + arm], atol=1e-10, rtol=0.)
        assert evaluation["execution"]["success_probability"] == 1.
        route_cost = policy[ev.edges] @ (data.costs[ev.edges] + ev.truth[data.dst[ev.edges]])
        np.testing.assert_allclose(evaluation["execution"]["expected_cost"], route_cost, atol=1e-9, rtol=0.)

    trace = model.optimization_trace()
    lookup = {tuple(obs): i for i, obs in enumerate(trace["observations"])}
    order = [lookup[tuple(obs)] for obs in data.observations]
    assert [r["step"] for r in trace["records"]] == [*range(0, steps, config["trace_every"]), steps]
    snapshots = []
    for r in trace["records"]:
        np.testing.assert_array_equal(r["goals"], data.observations[data.goals])
        v = np.asarray(r["values"][0])[order]
        edges = np.asarray(r["edge_distances"])
        snapshots.append(dict(seed=seed, arm=arm, step=r["step"], **ev.measure(v, edges)))
    np.testing.assert_allclose(v, values, atol=3e-5, rtol=0.)
    np.testing.assert_array_equal(edges, local)
    return end, snapshots, values, dict(initial=initial, first=trace["records"][0], sampler=sampler, source=meta["source"])


PAIR_METRICS = ("d_short", "signed_short", "abs_short", "d_long", "signed_long", "abs_long", "gap", "gap_error",
                "route", "mu_mae", "max_query_error", "other_long_count", "other_long_mae", "other_long_max",
                "S", "eta_mu", "eta_nu")


def paired(seed, old, new):
    row = dict(seed=seed)
    for key in PAIR_METRICS:
        row[key + "_old"], row[key + "_new"] = old[key], new[key]
    row.update(gap_error_reduction=old["gap_error"] - new["gap_error"], long_abs_error_reduction=old["abs_long"] - new["abs_long"],
               short_abs_error_change=new["abs_short"] - old["abs_short"], shift_long=new["d_long"] - old["d_long"],
               shift_short=new["d_short"] - old["d_short"],
               other_mae_change=new["other_long_mae"] - old["other_long_mae"] if old["other_long_count"] else None,
               other_max_change=new["other_long_max"] - old["other_long_max"] if old["other_long_count"] else None)
    np.testing.assert_allclose(new["gap"] - old["gap"], row["shift_long"] - row["shift_short"], atol=1e-12)
    return row


def tails(seed, old, new):
    start = old[-1]["step"] - 1000
    old, new = ([r for r in seq if r["step"] >= start] for seq in (old, new))
    steps = [r["step"] for r in old]
    assert steps == [r["step"] for r in new]
    row = dict(seed=seed, snapshots=len(steps))
    for name, seq in (("old", old), ("new", new)):
        row["correct_" + name] = sum(r["route"] == "short" for r in seq)
        row["actual_error_lt_0p2_" + name] = sum(r["actual_error_lt_0p2"] for r in seq)
        for k in ("d_short", "d_long", "abs_short", "abs_long", "gap", "gap_error", "mu_mae", "max_query_error",
                  "other_long_mae", "other_long_max", "S", "eta_mu", "eta_nu"):
            values = [r[k] for r in seq if r[k] is not None]
            row[f"{k}_{name}_min"] = min(values, default=None)
            row[f"{k}_{name}_max"] = max(values, default=None)
    for metric in ("gap_error", "abs_long", "abs_short", "other_long_mae", "other_long_max"):
        pairs = [(a[metric], b[metric]) for a, b in zip(old, new) if a[metric] is not None and b[metric] is not None]
        row[metric + "_lower_with_nu"] = sum(b < a for a, b in pairs) if pairs else None
    return row


def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = read_json(root / "plan.json")
    plan_hash = file_hash(root / "plan.json")
    matrix = read_json(root / "matrix.json")
    assert matrix["plan_sha256"] == plan_hash and matrix["updates"] == 75000
    assert file_hash(root / "PROTOCOL.md") == plan["protocol_sha256"]
    assert file_hash(BASE / "selection.json") == plan["baseline_selection_sha256"]
    assert file_hash(BASE / "case/train/log.npz") == plan["train_log_sha256"]
    assert file_hash(Path(__file__).with_name("train.py")) == plan["train_source_sha256"]
    assert file_hash(Path(__file__).with_name("queries.py")) == plan["query_source_sha256"]
    cfg = plan["method_config"]
    assert read_json(BASE / "selection.json")["selected"]["config"] == cfg
    data = LoggedGraph.load(BASE / "case/train/log.npz")
    weighted, r, forks = successor_queries(data)
    assert file_hash(root / "query_measures.npz") == plan["query_measures_sha256"]
    with np.load(root / "query_measures.npz") as saved:
        for k, val in (("mu", data.mu), ("nu", weighted.mu), ("r", r)):
            np.testing.assert_array_equal(saved[k], val)
    ev = Evaluation(data, weighted.mu)
    children, = forks.values()
    assert set(children) == {ev.short, ev.long}
    measures = ev.weights
    streams = replay_queries(measures, plan["sampler_seed"], plan["training"]["steps"], plan["training"]["batch_size"])
    archive = read_json(BASE / "verification.json")
    old_hash = {r["seed"]: r["checkpoint_sha256"] for r in archive["checkpoints"] if r["method"] == METHOD}
    slots = {arm: {j["seed"]: directory / j["path"] for j in m["runs"]}
             for arm, directory, m in (("mu", BASE, read_json(BASE / "matrix.json")), ("nu", root, matrix))}
    assert tuple(plan["seeds"]) == SEEDS and all(set(s) == set(SEEDS) for s in slots.values())
    endpoints, paired_rows, tail_rows, snapshots, other_queries, checks = [], [], [], [], [], []
    for seed in SEEDS:
        end, trace, estimates, audits = {}, {}, {}, {}
        for arm, paths in slots.items():
            end[arm], trace[arm], estimates[arm], audits[arm] = score_run(
                paths[seed], arm, seed, data, ev, cfg, streams, plan, plan_hash)
            endpoints.append(end[arm])
            snapshots.extend(trace[arm])
        old, new = audits["mu"], audits["nu"]
        assert old["initial"] == new["initial"] == archive["network_initial_sha256"][str(seed)]
        assert old["first"] == new["first"]
        assert old["sampler"]["rng"] == new["sampler"]["rng"]
        assert old["sampler"]["edge_hash"] == new["sampler"]["edge_hash"]
        np.testing.assert_array_equal(old["sampler"]["edge_counts"], new["sampler"]["edge_counts"])
        for k in ("files", "method_source_hash", "versions", "torchqmet_sources"):
            assert old["source"][k] == new["source"][k]
        digests = {k: file_hash(paths[seed] / "checkpoint.pt") for k, paths in slots.items()}
        assert digests["mu"] == old_hash[seed]
        checks.append(dict(seed=seed, initial_sha256=new["initial"], checkpoints=digests,
                           edge_hash=new["sampler"]["edge_hash"], matched_step_zero=True, matched_source=True))
        paired_rows.append(paired(seed, end["mu"], end["nu"]))
        tail_rows.append(tails(seed, trace["mu"], trace["nu"]))
        for state in ev.other_ids:
            other_queries.append(dict(seed=seed, state=state, truth=ev.truth[state], old=estimates["mu"][state],
                                      new=estimates["nu"][state], abs_old=abs(estimates["mu"][state] - ev.truth[state]),
                                      abs_new=abs(estimates["nu"][state] - ev.truth[state])))
    old_eta_nu = [r["eta_nu"] for r in endpoints if r["arm"] == "mu"]
    np.testing.assert_allclose([min(old_eta_nu), max(old_eta_nu)], [.4868, .4980], atol=5e-5, rtol=0.)
    write_rows(root / "endpoints.csv", endpoints)
    write_rows(root / "paired.csv", paired_rows)
    write_rows(root / "tail.csv", tail_rows)
    write_rows(root / "snapshots.csv", snapshots)
    write_rows(root / "other_long_queries.csv", other_queries)
    counts = []
    for arm in measures:
        group = [r for r in endpoints if r["arm"] == arm]
        for w in measures:
            counts.append(dict(arm=arm, measure=w, certified_sign=sum(r["cert_sign_" + w] for r in group),
                certified_error_lt_0p2=sum(r["cert_error_lt_0p2_" + w] for r in group),
                actual_correct=sum(r["route"] == "short" for r in group),
                actual_error_lt_0p2=sum(r["actual_error_lt_0p2"] for r in group)))
    write_json(root / "verification.json", dict(checks=checks, query_stream=streams, forks=forks, endpoint_counts=counts,
               C_star={k: g.nominal for k, g in ev.graphs.items()}, covered=ev.covered.sum(), other_count=len(ev.other_ids),
               other_states=ev.other_ids, old_eta_nu=old_eta_nu, snapshots=len(snapshots),
               max_b2_residual=max(abs(row["b2_residual_" + k]) for row in snapshots for k in measures)))
    from experiments.qrl_exact_hinge.successor_weighted.plot import comparison
    comparison(root, endpoints, tail_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    run(parser.parse_args().root.resolve())
