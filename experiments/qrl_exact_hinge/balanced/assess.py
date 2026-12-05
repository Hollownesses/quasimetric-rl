"""Reload matched checkpoints and score the delivered action gap on both query arms."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.train import CHEAP, DEFAULT, LABELS, REPO, SEEDS, SOURCE_KEYS, execute, get_job
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.references import shortest_to_goal


def action_scores(data, values, truth, edges, tie_tolerance):
    costs = data.costs[edges]
    children = data.dst[edges]
    true_q = costs + truth[children]
    gap = float(np.diff(costs + values[children]).item())
    true_gap = float(np.diff(true_q).item())
    route = "short" if gap > tie_tolerance else "long" if gap < -tie_tolerance else "tie"
    return dict(d_short=values[children[0]], d_long=values[children[1]],
                signed_short_error=values[children[0]] - truth[children[0]],
                signed_long_error=values[children[1]] - truth[children[1]],
                gap=gap, gap_error=abs(gap - true_gap), true_gap=true_gap, route=route)


def score(state, data, structure, other_mu, job, arm, tie_tolerance):
    method = create_method(job["method"], data, job["config"], job["seed"])
    method.load_state_dict(state["method"])
    assert method.steps == state["gradient_evaluations"] == 15000
    optimizers = state["method"]["optimizers"]
    assert set(optimizers) == ({"distance"} if job["method"] == "exact_hinge" else {"distance", "lam"})
    assert all(o["state"] and all(int(s["step"]) == 15000 for s in o["state"].values()) for o in optimizers.values())
    assert object_hash(method.resolved_config()) == object_hash(state["metadata"]["resolved_method_config"])
    goal, = data.goals
    truth = shortest_to_goal(data, int(goal))
    probe = np.asarray(structure["probe_edges"])
    edges = probe[np.argsort(data.costs[probe] + truth[data.dst[probe]])]
    np.testing.assert_array_equal(truth[data.dst[edges]], [126., 128.])
    np.testing.assert_array_equal(data.costs[edges], [1., 1.])
    values = method.distance(data.observations, data.observations[goal])
    row = action_scores(data, values, truth, edges, tie_tolerance)
    assert row["true_gap"] == 2.
    policy = method.export_policy(data)[edges]
    expected = {"short": [1., 0.], "long": [0., 1.], "tie": [.5, .5]}[row["route"]]
    np.testing.assert_array_equal(policy, expected)
    error = abs(values - truth)
    covered = data.mu[0] > 0.
    assert covered.sum() == 255
    weights = {arm: data.mu[0], ("cheap" if arm == "balanced" else "balanced"): other_mu}
    row.update(seed=job["seed"], method=job["label"], arm=arm, output_scale=method.output_scale,
               route_cost=float(policy @ (data.costs[edges] + truth[data.dst[edges]])),
               max_query_error=error[covered].max(), mae_cheap=float(weights["cheap"] @ error),
               mae_balanced=float(weights["balanced"] @ error), mae_training=float(data.mu[0] @ error))
    objective = None
    if job["method"] == "exact_hinge":
        assert method.output_scale == 1. and not state["method"]["postprocess"]["enabled"]
        assert state["method"]["constraint_evaluations"] == 15000 * 257
        local = method.distance(data.observations[data.src], data.observations[data.dst])
        graph = CertificateGraph(data.src, data.dst, data.costs, data.p_risk, data.goals, data.mu, tol=3e-5)
        audit = graph.audit(values[None, :], local)
        eta = float(data.mu[0] @ (truth - values) + 2 * np.maximum(local - data.costs, 0.).sum())
        np.testing.assert_allclose(eta, audit["eta"], rtol=0., atol=1e-12)
        objective = {k: audit[k] for k in ("C_star", "phi", "S", "J_exact", "eta", "b2_identity_residual")}
    else:
        assert state["method"]["postprocess"]["enabled"] and 0. < method.output_scale <= 1.
        assert state["method"]["postprocess"]["final_risk"] <= job["config"]["risk_budget"] + 1e-12
    return row, values, objective


def paired(old, new):
    r = dict(seed=old["seed"], method=old["method"])
    assert (new["seed"], new["method"], new["true_gap"]) == (r["seed"], r["method"], old["true_gap"])
    for k in ("d_short", "d_long", "signed_short_error", "signed_long_error", "gap", "gap_error",
              "route", "route_cost", "max_query_error", "mae_training"):
        r[k + "_cheap"], r[k + "_balanced"] = old[k], new[k]
    r.update(short_shift=new["d_short"] - old["d_short"], long_shift=new["d_long"] - old["d_long"],
             gap_error_reduction=old["gap_error"] - new["gap_error"])
    np.testing.assert_allclose(new["gap"] - old["gap"], r["long_shift"] - r["short_shift"], rtol=0., atol=1e-12)
    return r


def evaluate_pair(root, job):
    if job["method"] == "exact_hinge":
        from mechanism_suite.plugins import exact_hinge  # register the archived plugin
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old_path, new_path = REPO / job["old_path"], root / job["path"]
    data = {arm: LoggedGraph.load(case / "train/log.npz") for arm, case in
            (("cheap", CHEAP / "case"), ("balanced", root / "case"))}
    structure = read_json(root / "case/evaluation/structure.json")
    tol = read_json(root / "case/evaluation/protocol.json")["tie_tolerance"]
    record = read_json(new_path / "run.json")
    assert record["status"] == record["evaluation_status"] == "completed" and not record["budget_changed"]
    assert record["task_manifest_hash"] == file_hash(root / "case/manifest.json")
    assert record["query_samples"] == record["transition_samples"] == 15000 * 512
    rows, samplers, objectives, checkpoints, step_zero = {}, {}, [], [], []
    for arm, path, digest, other in (("cheap", old_path, job["old_sha256"], "balanced"),
                                      ("balanced", new_path, record["checkpoint_sha256"], "cheap")):
        assert file_hash(path / "checkpoint.pt") == digest
        state = torch.load(path / "checkpoint.pt", weights_only=False, map_location="cpu")
        meta = state["metadata"]
        assert meta["method"] == job["method"] and meta["method_config"] == job["config"] and meta["label"] == job["label"]
        assert meta["seed"] == job["seed"] and meta["task_config"]["arm"] == arm
        assert all(meta["source"][k] == record["source"][k] for k in SOURCE_KEYS)
        assert object_hash(meta["resolved_method_config"]) == object_hash(record["resolved_method_config"])
        assert state["sampler"]["samples"] == 15000 * 512 and state["sampler"]["mode"] == "stratified"
        rows[arm], values, objective = score(state, data[arm], structure, data[other].mu[0], job, arm, tol)
        if arm == "balanced":
            evaluation = read_json(path / "evaluation.json")
            published = evaluation["diagnostics"]["distance"]
            np.testing.assert_array_equal(values, published["goal_values"])
            np.testing.assert_allclose(rows[arm]["gap"], published["margin"], rtol=0., atol=1e-10)
            np.testing.assert_allclose(rows[arm]["route_cost"], evaluation["execution"]["expected_cost"], atol=1e-8)
            assert evaluation["execution"]["success_probability"] == 1.
        checkpoints.append(digest)
        samplers[arm] = state["sampler"]
        if objective is not None:
            objectives.append(dict(seed=job["seed"], arm=arm, **objective))
            step_zero.append(state["method"]["trace"][0])
    old, new = samplers["cheap"], samplers["balanced"]
    assert old["rng"] == new["rng"] and old["edge_hash"] == new["edge_hash"] == record["edge_hash"]
    np.testing.assert_array_equal(old["edge_counts"], new["edge_counts"])
    assert old["query_hash"] != new["query_hash"] == record["query_hash"]
    if step_zero:
        assert step_zero[0] == step_zero[1] and step_zero[0]["step"] == 0
    initial = read_json(root / "initial" / (new_path.name + ".json"))
    assert initial["distance_sha256"] == job["distance_init"] and initial["step"] == 0 and initial["empty_adam"]
    audit = dict(seed=job["seed"], method=job["label"], checkpoints=checkpoints, initial=initial,
                 edge_hash=old["edge_hash"], query_hash={a: s["query_hash"] for a, s in samplers.items()},
                 query_rng_state=new["rng"][2])
    write_json(root / "scores" / (new_path.name + ".json"), dict(endpoints=rows, pair=paired(rows["cheap"], rows["balanced"]),
                                                                objectives=objectives, audit=audit))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(root, workers):
    from experiments.qrl_exact_hinge.successor_weighted.assess import replay_queries
    plan, matrix = read_json(root / "plan.json"), read_json(root / "matrix.json")
    assert matrix["plan_sha256"] == file_hash(root / "plan.json") and matrix["runs"] == 15 and matrix["new_updates"] == 225000
    assert plan["protocol_sha256"] == file_hash(root / "PROTOCOL.md")
    assert plan["case_sha256"] == file_hash(root / "case/manifest.json") and plan["cheap_train_sha256"] == file_hash(CHEAP / "case/train/log.npz")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: execute(root, "assess", j), plan["jobs"]))
    reports = [read_json(root / "scores" / (Path(j["path"]).name + ".json")) for j in plan["jobs"]]
    weights = {a: LoggedGraph.load(p / "case/train/log.npz").mu for a, p in (("cheap", CHEAP), ("balanced", root))}
    streams = replay_queries(weights, plan["sampler_seed"], plan["training"]["steps"], plan["training"]["batch_size"])
    audits = [r["audit"] for r in reports]
    assert all(a["query_hash"] == streams["mapped_hashes"] and a["query_rng_state"] == streams["rng_state"] for a in audits)
    assert len({a["edge_hash"] for a in audits}) == 1
    pairs = [r["pair"] for r in reports]
    assert {(r["method"], r["seed"]) for r in pairs} == {(m, s) for m in LABELS for s in SEEDS}
    ends = [r["endpoints"][a] for r in reports for a in ("cheap", "balanced")]
    summary = []
    for label in LABELS:
        group = [r for r in pairs if r["method"] == label]
        reduction = np.array([r["gap_error_reduction"] for r in group])
        row = dict(method=label, improved=int(sum(reduction > 0)), equal=int(sum(reduction == 0)),
                   worse=int(sum(reduction < 0)), mean_error_reduction=float(reduction.mean()))
        for arm in weights:
            for key in ("d_short", "d_long", "gap", "gap_error"):
                row[f"mean_{key}_{arm}"] = float(np.mean([r[f"{key}_{arm}"] for r in group]))
            row[f"correct_{arm}"] = sum(r["route_" + arm] == "short" for r in group)
        summary.append(row)
    write_csv(root / "paired.csv", pairs)
    write_csv(root / "endpoints.csv", ends)
    write_csv(root / "summary.csv", summary)
    write_csv(root / "b_objectives.csv", [v for r in reports for v in r["objectives"]])
    write_json(root / "verification.json", dict(checkpoints=audits, query_streams=streams, cases=plan["masses"],
                                               cheap_reloads=15, balanced_reloads=15, new_updates=matrix["new_updates"]))
    from experiments.qrl_exact_hinge.balanced.plot import plot
    plot(root, pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--job", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.job:
        evaluate_pair(root, get_job(read_json(root / "plan.json"), *args.job))
    else:
        run(root, args.workers)
