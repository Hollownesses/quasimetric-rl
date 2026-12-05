"""Evaluate the delivered QRL and B distances on the same 31/33 graph."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.assess import action_scores, write_csv
from experiments.qrl_exact_hinge.balanced.train import CHEAP, REPO, SEEDS, SOURCE_KEYS, digest_network, execute, get_job
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.references import shortest_to_goal


PACKAGE = "experiments.qrl_exact_hinge.path_length"
SHORT = CHEAP.parent / "short_path_64_cheap_successor_weighted"
DEFAULT = SHORT / "qrl_comparison"
CASE = SHORT / "cases/nu"
QRL_METHODS = ("qrl", "qrl_tight")
METHODS = ("b_original", "b_weighted", *QRL_METHODS)
METRICS = ("d_short", "d_long", "signed_short_error", "signed_long_error", "gap", "gap_error",
           "route", "route_cost", "mu_mae", "nu_mae", "max_query_error", "remaining_mae")


class Evaluation:
    def __init__(self, original_case=SHORT / "cases/mu", weighted_case=None):
        self.original = LoggedGraph.load(original_case / "train/log.npz")
        self.data, _, _ = successor_queries(self.original, .5)
        if weighted_case is not None:
            saved = LoggedGraph.load(weighted_case / "train/log.npz")
            for name, value in vars(self.data).items():
                np.testing.assert_array_equal(getattr(saved, name), value, err_msg=name)
        self.goal, = self.data.goals
        self.truth = shortest_to_goal(self.data, self.goal)
        protocol = read_json(original_case / "evaluation/protocol.json")
        start, = protocol["probes"]
        probe = np.flatnonzero(self.data.src == start["state"])
        if len(probe) != 2 or len(set(self.data.dst[probe])) != 2:
            raise ValueError("expected two distinct successors at the evaluation source")
        self.edges = probe[np.argsort(self.data.costs[probe] + self.truth[self.data.dst[probe]])]
        self.children = self.data.dst[self.edges]
        self.costs = self.data.costs[self.edges] + self.truth[self.children]
        self.tol = protocol["tie_tolerance"]
        self.covered = self.data.mu[0] > 0.
        self.remaining = self.covered.copy()
        self.remaining[self.children] = False
        np.testing.assert_array_equal(self.covered, self.original.mu[0] > 0.)

    def measure(self, method, seed, values, local, public, scale, budget=None):
        row = action_scores(self.data, values, self.truth, self.edges, self.tol)
        err = abs(values - self.truth)
        risk = float(self.data.p_risk @ np.maximum(local - self.data.costs, 0.) ** 2)
        route_cost = {"short": self.costs[0], "long": self.costs[1], "tie": self.costs.mean()}[row["route"]]
        if public is not None:
            assert public["evaluated_steps"] == 15000 and public["execution"]["success_probability"] == 1.
            diagnostics = public["diagnostics"]["distance"]
            np.testing.assert_array_equal(values, diagnostics["goal_values"])
            np.testing.assert_array_equal(local, diagnostics["edge_distances"])
            np.testing.assert_allclose([risk, row["gap"], route_cost],
                                       [diagnostics["risk"], diagnostics["margin"], public["execution"]["expected_cost"]],
                                       atol=1e-10, rtol=0.)
        return dict(method=method, seed=seed, step=15000, **row, route_cost=route_cost,
                    mu_mae=float(self.original.mu[0] @ err), nu_mae=float(self.data.mu[0] @ err),
                    max_query_error=err[self.covered].max(), remaining_mae=err[self.remaining].mean(),
                    risk=risk, risk_budget=budget, output_scale=scale)


def evaluate_qrl(root, job):
    from mechanism_suite import runner

    assert Path(runner.__file__).resolve().parents[1] == root / "sources/qrl"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = root / job["path"]
    record = read_json(path / "run.json")
    digest = file_hash(path / "checkpoint.pt")
    assert record["status"] == record["evaluation_status"] == "completed" and not record["budget_changed"]
    assert record["checkpoint_sha256"] == digest and record["task_manifest_hash"] == file_hash(CASE / "manifest.json")
    assert record["transition_samples"] == record["query_samples"] == 15000 * 512
    old = torch.load(REPO / job["old_path"] / "checkpoint.pt", weights_only=False, map_location="cpu")["metadata"]
    saved = torch.load(path / "checkpoint.pt", weights_only=False, map_location="cpu")
    meta, state, sampler = saved["metadata"], saved["method"], saved["sampler"]
    assert all(meta["source"][k] == old["source"][k] for k in SOURCE_KEYS)
    assert meta["method"] == job["method"] == "qrl" and meta["method_config"] == job["config"]
    assert (meta["label"], meta["seed"], meta["sampler_seed"], meta["batch_size"]) == (job["label"], job["seed"], 3001, 512)
    assert state["steps"] == saved["gradient_evaluations"] == record["steps"] == 15000
    assert set(state["optimizers"]) == {"distance", "lam"}
    assert all(o["state"] and all(int(s["step"]) == 15000 for s in o["state"].values()) for o in state["optimizers"].values())
    assert sampler["mode"] == "stratified" and sampler["samples"] == 15000 * 512
    assert sampler["edge_hash"] == record["edge_hash"] and sampler["query_hash"] == record["query_hash"]
    initial = read_json(root / "initial" / (path.name + ".json"))
    assert initial["step"] == 0 and initial["empty_adam"] and initial["distance_sha256"] == job["distance_init"]
    evaluation = Evaluation(weighted_case=CASE)
    data = evaluation.data
    learner = create_method("qrl", data, job["config"], job["seed"])
    assert digest_network(learner.networks) == initial["network_sha256"]
    assert digest_network(learner.networks["distance"]) == initial["distance_sha256"]
    assert object_hash(learner.resolved_config()) == object_hash(meta["resolved_method_config"])
    learner.load_state_dict(state)
    values = learner.distance(data.observations, data.observations[evaluation.goal])
    local = learner.distance(data.observations[data.src], data.observations[data.dst])
    budget = job["config"]["risk_budget"]
    assert state["postprocess"]["enabled"] and 0. < learner.output_scale <= 1.
    row = evaluation.measure(job["label"], job["seed"], values, local, read_json(path / "evaluation.json"),
                             learner.output_scale, budget)
    np.testing.assert_allclose(row["risk"], state["postprocess"]["final_risk"], atol=1e-13, rtol=0.)
    assert row["risk"] <= budget + 1e-12
    policy = learner.export_policy(data)[evaluation.edges]
    np.testing.assert_array_equal(policy, {"short": [1., 0.], "long": [0., 1.], "tie": [.5, .5]}[row["route"]])
    write_json(root / "scores" / (path.name + ".json"), dict(
        endpoint=row, check=dict(initial=initial, checkpoint_sha256=digest, sampler=sampler)))


def archive_b(evaluation, short_plan, streams):
    from experiments.qrl_exact_hinge.path_length.assess import describe_graph
    from experiments.qrl_exact_hinge.successor_weighted.assess import score_run

    case = SHORT / "cases/mu"
    ev, description = describe_graph(case, short_plan)
    assert description["length"] == "31/33"
    expected = {(r["seed"], r["arm"]): r for r in read_json(SHORT / "verification.json")["checkpoints"]
                if r["length"] == "31/33"}
    rows, audits = [], {}
    for job in short_plan["jobs"]:
        arm, seed = job["label"], job["seed"]
        path = SHORT / job["path"]
        digest = file_hash(path / "checkpoint.pt")
        assert digest == expected[seed, arm]["checkpoint_sha256"]
        end, _, values, audit = score_run(path, arm, seed, ev.data, ev, job["config"], streams,
                                         short_plan, file_hash(SHORT / "plan.json"))
        assert audit["initial"] == expected[seed, arm]["initial"] == job["distance_init"]
        assert audit["sampler"]["query_hash"] == expected[seed, arm]["query_hash"]
        assert audit["sampler"]["edge_hash"] == expected[seed, arm]["edge_hash"]
        public = read_json(path / "evaluation.json")
        local = np.asarray(public["diagnostics"]["distance"]["edge_distances"])
        label = "b_original" if arm == "mu" else "b_weighted"
        row = evaluation.measure(label, seed, values, local, public, scale=1.)
        np.testing.assert_allclose([row[k] for k in ("mu_mae", "max_query_error", "remaining_mae", "gap_error")],
                                   [end[k] for k in ("mu_mae", "max_query_error", "remaining_mae", "gap_error")],
                                   atol=1e-12, rtol=0.)
        rows.append(row)
        audits[seed, arm] = dict(initial=audit["initial"], checkpoint_sha256=digest, sampler=audit["sampler"])
    return rows, audits


def summarize(endpoints):
    by_key = {(r["method"], r["seed"]): r for r in endpoints}
    assert len(by_key) == len(endpoints) == len(METHODS) * len(SEEDS)
    paired, summary = [], []
    for label in METHODS:
        group = [by_key[label, seed] for seed in SEEDS]
        row = dict(method=label, short=sum(r["route"] == "short" for r in group),
                   gap_error_lt_0p2=sum(r["gap_error"] < .2 for r in group),
                   max_query_error_lt_0p025=sum(r["max_query_error"] < .025 for r in group))
        for key in ("d_short", "d_long", "gap", "gap_error", "mu_mae", "nu_mae",
                    "max_query_error", "remaining_mae", "output_scale", "risk"):
            row["mean_" + key] = float(np.mean([r[key] for r in group]))
        row["mean_abs_short_error"] = float(np.mean([abs(r["signed_short_error"]) for r in group]))
        row["mean_abs_long_error"] = float(np.mean([abs(r["signed_long_error"]) for r in group]))
        summary.append(row)
        if label in QRL_METHODS:
            for current in group:
                reference = by_key["b_weighted", current["seed"]]
                pair = dict(method=label, seed=current["seed"])
                for key in METRICS:
                    pair[key + "_qrl"], pair[key + "_b_weighted"] = current[key], reference[key]
                pair["gap_error_minus_b_weighted"] = current["gap_error"] - reference["gap_error"]
                paired.append(pair)
    return paired, summary


def run(root, workers):
    from experiments.qrl_exact_hinge.successor_weighted.assess import replay_queries
    from mechanism_suite.runner import verify_case

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, matrix = read_json(root / "plan.json"), read_json(root / "matrix.json")
    assert matrix == dict(plan_sha256=file_hash(root / "plan.json"), runs=10, new_updates=150000)
    assert plan["protocol_sha256"] == file_hash(root / "PROTOCOL.md")
    assert plan["original_plan_sha256"] == file_hash(SHORT / "plan.json")
    assert plan["source_sha256"] == file_hash(Path(__file__).with_name("qrl_train.py"))
    assert plan["case_sha256"] == file_hash(CASE / "manifest.json") and verify_case(CASE)["task_config"]["successor_mix"] == .5
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: execute(root, "qrl_assess", j, package=PACKAGE), plan["jobs"]))

    evaluation = Evaluation(weighted_case=CASE)
    streams = replay_queries({"mu": evaluation.original.mu, "nu": evaluation.data.mu}, plan["sampler_seed"], 15000, 512)
    endpoints, controls = archive_b(evaluation, read_json(SHORT / "plan.json"), streams)
    checks = []
    for job in plan["jobs"]:
        score = read_json(root / "scores" / (Path(job["path"]).name + ".json"))
        row, check = score["endpoint"], score["check"]
        baseline = controls[row["seed"], "nu"]
        assert check["initial"]["distance_sha256"] == baseline["initial"]
        sampler = check["sampler"]
        assert sampler["rng"] == baseline["sampler"]["rng"]
        assert sampler["edge_hash"] == baseline["sampler"]["edge_hash"]
        assert sampler["query_hash"] == baseline["sampler"]["query_hash"] == streams["mapped_hashes"]["nu"]
        np.testing.assert_array_equal(sampler["edge_counts"], baseline["sampler"]["edge_counts"])
        checks.append(dict(method=row["method"], seed=row["seed"], qrl=check, b_weighted_sha256=baseline["checkpoint_sha256"]))
        endpoints.append(row)
    paired, summary = summarize(endpoints)
    write_csv(root / "endpoints.csv", endpoints)
    write_csv(root / "paired.csv", paired)
    write_csv(root / "summary.csv", summary)
    write_json(root / "verification.json", dict(checks=checks, endpoints=len(endpoints), updates=matrix["new_updates"],
               weighted_successor_draws=streams["counts"]["nu"][evaluation.children],
               weighted_successor_mass=evaluation.data.mu[0, evaluation.children], uniform_sha256=streams["uniform_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--job", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.job:
        evaluate_qrl(root, get_job(read_json(root / "plan.json"), *args.job))
    else:
        run(root, args.workers)
