"""Verify all archived and combined endpoints under the common evaluation measures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.assess import action_scores, write_csv
from experiments.qrl_exact_hinge.balanced.train import LABELS, SEEDS, SOURCE_KEYS, digest_network, execute, get_job
from experiments.qrl_exact_hinge.balanced_successor_weighted.train import (
    BALANCED, CHEAP, CHEAP_SUCCESSOR, DEFAULT, REPO, TAU,
)
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.references import shortest_to_goal
from mechanism_suite.runner import verify_case


PACKAGE = "experiments.qrl_exact_hinge.balanced_successor_weighted"
ARMS = ("cheap", "balanced", "cheap_successor", "combined")


def graphs(root):
    data = {name: LoggedGraph.load(path / "case/train/log.npz") for name, path in
            (("cheap", CHEAP), ("balanced", BALANCED), ("combined", root))}
    data["cheap_successor"], _, _ = successor_queries(data["cheap"], TAU)
    with np.load(CHEAP_SUCCESSOR / "query_measures.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["nu"], data["cheap_successor"].mu)
    return data


class Evaluation:
    def __init__(self, root):
        self.data = graphs(root)
        base = self.data["cheap"]
        self.goal, = base.goals
        self.truth = shortest_to_goal(base, self.goal)
        structure = read_json(root / "case/evaluation/structure.json")
        probe = np.asarray(structure["probe_edges"])
        self.edges = probe[np.argsort(base.costs[probe] + self.truth[base.dst[probe]])]
        self.children = base.dst[self.edges]
        np.testing.assert_array_equal(self.truth[self.children], [126., 128.])
        np.testing.assert_array_equal(base.costs[self.edges], [1., 1.])
        self.tolerance = read_json(root / "case/evaluation/protocol.json")["tie_tolerance"]
        self.covered = base.mu[0] > 0.
        self.other = self.covered & (self.truth >= 100.)
        self.other[self.children] = False
        assert base.e == 257 and self.covered.sum() == 255 and self.other.sum() == 55
        self.weights = {arm: self.data[arm].mu[0] for arm in ARMS}
        for w in self.weights.values():
            np.testing.assert_array_equal(w > 0., self.covered)
        self.certificates = {arm: CertificateGraph(base.src, base.dst, base.costs, base.p_risk, base.goals,
                                                    w[None, :], tol=3e-5) for arm, w in self.weights.items()}

    def measure(self, path, job, arm, method, state):
        data = self.data[arm]
        values = method.distance(data.observations, data.observations[self.goal])
        local = method.distance(data.observations[data.src], data.observations[data.dst])
        err = abs(values - self.truth)
        row = action_scores(data, values, self.truth, self.edges, self.tolerance)
        assert row["true_gap"] == 2.
        policy = method.export_policy(data)[self.edges]
        expected = {"short": [1., 0.], "long": [0., 1.], "tie": [.5, .5]}
        np.testing.assert_array_equal(policy, expected[row["route"]])
        row.update(method=job["label"], seed=job["seed"], arm=arm, output_scale=method.output_scale,
                   route_cost=float(policy @ (data.costs[self.edges] + self.truth[self.children])),
                   max_query_error=err[self.covered].max(), other_long_count=int(self.other.sum()),
                   other_long_mae=err[self.other].mean(), other_long_max=err[self.other].max(),
                   **{f"mae_{name}": float(w @ err) for name, w in self.weights.items()})
        if arm != "cheap_successor":
            public = read_json(path / "evaluation.json")
            np.testing.assert_array_equal(values, public["diagnostics"]["distance"]["goal_values"])
            np.testing.assert_array_equal(local, public["diagnostics"]["distance"]["edge_distances"])
            np.testing.assert_allclose(row["route_cost"], public["execution"]["expected_cost"], atol=1e-8, rtol=0.)
            assert public["execution"]["success_probability"] == 1.

        objectives = []
        postprocess = state["method"]["postprocess"]
        if job["method"] == "exact_hinge":
            assert method.output_scale == 1. and not postprocess["enabled"]
            assert state["method"]["constraint_evaluations"] == 15000 * data.e
            assert state["method"]["query_evaluations"] == 15000 * 512
            S = float(np.maximum(local - data.costs, 0.).sum())
            a, b = self.children
            for measure, graph in self.certificates.items():
                w = self.weights[measure]
                eta = float(w @ (self.truth - values) + 2. * S)
                audit = graph.audit(values[None, :], local)
                np.testing.assert_allclose([eta, S], [audit["eta"], audit["S"]], atol=1e-12, rtol=0.)
                lower = row["true_gap"] - eta * max(1., 1. / w[b])
                upper = eta * max(1., 1. / w[a], 1. / w[b])
                assert row["gap"] >= lower - 3e-5
                assert row["gap_error"] <= upper + 3e-5
                if arm == measure and arm != "cheap_successor":
                    np.testing.assert_allclose(eta, public["diagnostics"]["exact_hinge"]["objective_gap"], atol=1e-10, rtol=0.)
                objectives.append(dict(seed=job["seed"], arm=arm, measure=measure, S=S, eta=eta,
                                       C_star=audit["C_star"], J_exact=audit["J_exact"],
                                       b2_residual=audit["b2_identity_residual"], sign_lower=lower,
                                       gap_error_upper=upper, cert_sign=bool(lower > 0.),
                                       cert_error_lt_0p2=bool(upper < .2)))
        else:
            assert postprocess["enabled"] and 0. < method.output_scale <= 1.
            assert postprocess["final_risk"] <= job["config"]["risk_budget"] + 1e-12
        return row, objectives


def evaluate_job(root, job):
    if job["method"] == "exact_hinge":
        from mechanism_suite.plugins import exact_hinge  # register the archived plugin
    from mechanism_suite import runner

    assert Path(runner.__file__).resolve().parents[1] == root / "sources" / job["method"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluation = Evaluation(root)
    label, seed, run_path = job["label"], job["seed"], job["path"]
    balanced = next(x for x in read_json(BALANCED / "verification.json")["checkpoints"]
                    if (x["method"], x["seed"]) == (label, seed))
    assert balanced["checkpoints"][0] == job["old_sha256"]
    initial = read_json(root / "initial" / (Path(run_path).name + ".json"))
    assert initial == balanced["initial"]
    assert initial["distance_sha256"] == job["distance_init"] and initial["step"] == 0 and initial["empty_adam"]
    combined = read_json(root / run_path / "run.json")
    assert combined["status"] == combined["evaluation_status"] == "completed" and not combined["budget_changed"]
    assert combined["task_manifest_hash"] == file_hash(root / "case/manifest.json")
    assert combined["transition_samples"] == combined["query_samples"] == 15000 * 512
    paths = dict(cheap=(REPO / job["old_path"], job["old_sha256"]),
                 balanced=(BALANCED / run_path, balanced["checkpoints"][1]),
                 combined=(root / run_path, combined["checkpoint_sha256"]))
    if label == "exact_hinge":
        old = next(x for x in read_json(CHEAP_SUCCESSOR / "verification.json")["checks"] if x["seed"] == seed)
        assert old["initial_sha256"] == initial["distance_sha256"]
        paths["cheap_successor"] = CHEAP_SUCCESSOR / "runs" / f"nu_s{seed}", old["checkpoints"]["nu"]
    rows, objectives, states = {}, [], {}
    sampler, first = None, None
    for arm, (path, expected) in paths.items():
        assert file_hash(path / "checkpoint.pt") == expected
        saved = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)
        meta, state, stream = saved["metadata"], saved["method"], saved["sampler"]
        assert meta["method"] == job["method"] and meta["method_config"] == job["config"] and meta["seed"] == seed
        assert all(meta["source"][k] == combined["source"][k] for k in SOURCE_KEYS)
        assert stream["samples"] == 15000 * 512 and stream["mode"] == "stratified"
        assert state["steps"] == saved["gradient_evaluations"] == 15000
        assert set(state["optimizers"]) == ({"distance"} if label == "exact_hinge" else {"distance", "lam"})
        assert all(o["state"] and all(int(s["step"]) == 15000 for s in o["state"].values()) for o in state["optimizers"].values())
        learner = create_method(job["method"], evaluation.data[arm], job["config"], seed)
        assert digest_network(learner.networks) == initial["network_sha256"]
        if arm == "cheap_successor":
            assert meta["training_query"] == "nu" and meta["tau"] == TAU
        else:
            assert meta["label"] == label and meta["sampler_seed"] == 3001 and meta["batch_size"] == 512
            assert object_hash(learner.resolved_config()) == object_hash(meta["resolved_method_config"])
        learner.load_state_dict(state)
        row, audit = evaluation.measure(path, job, arm, learner, saved)
        rows[arm] = row
        objectives.extend(audit)
        if sampler is None:
            sampler = stream
        assert sampler["rng"] == stream["rng"] and sampler["edge_hash"] == stream["edge_hash"] == combined["edge_hash"]
        np.testing.assert_array_equal(sampler["edge_counts"], stream["edge_counts"])
        if label == "exact_hinge":
            trace_zero = state["trace"][0]
            assert trace_zero["step"] == 0
            if first is None:
                first = trace_zero
            assert first == trace_zero
        states[arm] = dict(checkpoint=expected, query_hash=stream["query_hash"], query_rng_state=stream["rng"][2])
    write_json(root / "scores" / (Path(run_path).name + ".json"), dict(
        rows=rows, objectives=objectives, seed=seed, method=label, initial=initial,
        edge_hash=sampler["edge_hash"], checkpoints=states))


def pair(old, new):
    row = dict(method=new["method"], seed=new["seed"], control=old["arm"])
    assert (row["method"], row["seed"]) == (old["method"], old["seed"])
    for key in ("d_short", "d_long", "signed_short_error", "signed_long_error", "gap", "gap_error", "route",
                "route_cost", "mae_cheap", "max_query_error", "other_long_mae", "other_long_max"):
        row[key + "_control"], row[key + "_combined"] = old[key], new[key]
    row["gap_error_reduction"] = old["gap_error"] - new["gap_error"]
    return row


def interaction(rows):
    error = {arm: rows[arm]["gap_error"] for arm in ARMS}
    increase_on_cheap = error["cheap"] - error["cheap_successor"]
    increase_on_balanced = error["balanced"] - error["combined"]
    return dict(seed=rows["combined"]["seed"], successor_gain_cheap=increase_on_cheap,
                successor_gain_balanced=increase_on_balanced, interaction=increase_on_balanced - increase_on_cheap)


def summarize(pairs):
    summary = []
    for method in LABELS:
        for control in ARMS[:-1]:
            group = [r for r in pairs if (r["method"], r["control"]) == (method, control)]
            if not group:
                continue
            assert {r["seed"] for r in group} == set(SEEDS) and len(group) == len(SEEDS)
            gains = np.array([r["gap_error_reduction"] for r in group])
            row = dict(method=method, control=control, improved=int(sum(gains > 0.)),
                       equal=int(sum(gains == 0.)), worse=int(sum(gains < 0.)), mean_error_reduction=gains.mean())
            for arm in ("control", "combined"):
                for key in ("d_short", "d_long", "gap", "gap_error", "mae_cheap",
                            "max_query_error", "other_long_mae", "other_long_max"):
                    row[f"mean_{key}_{arm}"] = np.mean([r[f"{key}_{arm}"] for r in group])
                row[f"correct_{arm}"] = sum(r[f"route_{arm}"] == "short" for r in group)
            summary.append(row)
    return summary


def run(root, workers):
    from experiments.qrl_exact_hinge.successor_weighted.assess import replay_queries

    plan, matrix = read_json(root / "plan.json"), read_json(root / "matrix.json")
    assert matrix["plan_sha256"] == file_hash(root / "plan.json") and matrix["runs"] == 15 and matrix["new_updates"] == 225000
    assert plan["protocol_sha256"] == file_hash(root / "PROTOCOL.md")
    assert plan["case_sha256"] == file_hash(root / "case/manifest.json")
    assert plan["balanced_plan_sha256"] == file_hash(BALANCED / "plan.json")
    for name, path in (("cheap_train", CHEAP / "case/train/log.npz"),
                       ("balanced_train", BALANCED / "case/train/log.npz"),
                       ("source", Path(__file__).with_name("train.py")),
                       ("successor_source", Path(__file__).parents[1] / "successor_weighted/queries.py")):
        assert plan[name + "_sha256"] == file_hash(path)
    assert verify_case(root / "case")["task_config"] == plan["task"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: execute(root, "assess", j, package=PACKAGE), plan["jobs"]))
    reports = [read_json(root / "scores" / (Path(j["path"]).name + ".json")) for j in plan["jobs"]]
    assert {(r["method"], r["seed"]) for r in reports} == {(m, s) for m in LABELS for s in SEEDS}
    data = graphs(root)
    streams = replay_queries({arm: data[arm].mu for arm in ARMS}, plan["sampler_seed"], 15000, 512)
    assert len({r["edge_hash"] for r in reports}) == 1
    for report in reports:
        for arm, audit in report["checkpoints"].items():
            assert audit["query_hash"] == streams["mapped_hashes"][arm] and audit["query_rng_state"] == streams["rng_state"]
    ends = [r["rows"][arm] for r in reports for arm in ARMS if arm in r["rows"]]
    objectives = [row for report in reports for row in report["objectives"]]
    pairs = [pair(r["rows"][arm], r["rows"]["combined"]) for r in reports for arm in ARMS[:-1] if arm in r["rows"]]
    effects = [interaction(r["rows"]) for r in reports if r["method"] == "exact_hinge"]
    assert (len(ends), len(objectives), len(pairs), len(effects)) == (50, 80, 35, 5)
    write_csv(root / "endpoints.csv", ends)
    write_csv(root / "paired.csv", pairs)
    write_csv(root / "summary.csv", summarize(pairs))
    write_csv(root / "b_objectives.csv", objectives)
    write_csv(root / "b_interactions.csv", effects)
    checks = [{k: r[k] for k in ("method", "seed", "initial", "edge_hash", "checkpoints")} for r in reports]
    write_json(root / "verification.json", dict(checkpoints=checks, query_streams=streams, masses=plan["masses"],
                                               endpoints=len(ends), new_updates=matrix["new_updates"]))
    from experiments.qrl_exact_hinge.balanced_successor_weighted.plot import plot
    plot(root, ends, pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--job", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.job:
        evaluate_job(root, get_job(read_json(root / "plan.json"), *args.job))
    else:
        run(root, args.workers)
