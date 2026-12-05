"""Reload the paired QRL and B checkpoints on all three cheap graphs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.assess import write_csv
from experiments.qrl_exact_hinge.balanced.train import CHEAP, LABELS, REPO, SEEDS, SOURCE_KEYS, digest_network, execute, get_job
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.qrl_exact_hinge.path_length.middle_report import SIZES, expected_keys, plot, tables
from experiments.qrl_exact_hinge.path_length.qrl_assess import Evaluation, SHORT
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.runner import source_manifest, verify_case


DEFAULT = CHEAP.parent / "mid_path_128_cheap_successor_weighted"
LONG_WEIGHTED = CHEAP.parent / "long_path_256_successor_weighted"
PACKAGE = "experiments.qrl_exact_hinge.path_length"


def inventory(root):
    """Join explicit archive receipts and newly completed slots before scoring."""
    entries = []

    def add(n, base, arm, seed, path, digest, origin, initial=None):
        entries.append(dict(nodes=n, base=base, arm=arm, seed=seed, path=os.path.relpath(path, root),
                            sha256=digest, origin=origin, initial=os.path.relpath(initial, root) if initial else None))

    for nodes, folder, total in ((128, root, 30), (64, root / "short_original_qrl", 10)):
        plan = read_json(folder / "plan.json")
        assert plan["protocol_sha256"] == file_hash(folder / "PROTOCOL.md") and plan["task"]["nodes"] == nodes
        assert plan["tau"] == .5 and plan["old_plan_sha256"] == file_hash(LONG_WEIGHTED / "plan.json")
        for arm, case_hash in plan["graph"]["cases"].items():
            original, weighted = case_dirs(root, nodes)
            case = original if arm == "mu" else weighted
            assert file_hash(case / "manifest.json") == case_hash
        assert read_json(folder / "matrix.json") == dict(plan_sha256=file_hash(folder / "plan.json"), runs=total,
                                                         new_updates=total * plan["training"]["steps"])
        for j in plan["jobs"]:
            path = folder / j["path"]
            add(nodes, j["base_label"], j["arm"], j["seed"], path, read_json(path / "run.json")["checkpoint_sha256"],
                "new", folder / "initial" / (path.name + ".json"))
            if nodes == 128 and j["arm"] == "mu":
                add(256, j["base_label"], "mu", j["seed"], REPO / j["old_path"], j["old_sha256"], "archive")

    b_checks = {(c["length"], c["seed"], c["arm"]): c for c in read_json(SHORT / "verification.json")["checkpoints"]}
    for j in read_json(SHORT / "plan.json")["jobs"]:
        arm, seed, path = j["label"], j["seed"], SHORT / j["path"]
        add(64, "exact_hinge", arm, seed, path, b_checks["31/33", seed, arm]["checkpoint_sha256"],
            "archive", SHORT / "initial" / (path.name + ".json"))
    for j in read_json(LONG_WEIGHTED / "matrix.json")["runs"]:
        seed = j["seed"]
        add(256, "exact_hinge", "nu", seed, LONG_WEIGHTED / j["path"],
            b_checks["127/129", seed, "nu"]["checkpoint_sha256"], "archive")
    folder = SHORT / "qrl_comparison"
    q_checks = {(c["method"], c["seed"]): c["qrl"] for c in read_json(folder / "verification.json")["checks"]}
    for j in read_json(folder / "plan.json")["jobs"]:
        base, seed, path = j["label"], j["seed"], folder / j["path"]
        add(64, base, "nu", seed, path, q_checks[base, seed]["checkpoint_sha256"],
            "archive", folder / "initial" / (path.name + ".json"))
    keys = {(r["nodes"], r["base"], r["arm"], r["seed"]) for r in entries}
    assert keys == expected_keys() and len(keys) == len(entries) and len({r["path"] for r in entries}) == len(entries)
    return entries


def case_dirs(root, nodes):
    if nodes == 256:
        return CHEAP / "case", None
    folder = {64: SHORT, 128: root}[nodes]
    return folder / "cases/mu", folder / "cases/nu"


def score(root, item, graph, source, control):
    nodes, base, arm, seed = (item[k] for k in ("nodes", "base", "arm", "seed"))
    path = root / item["path"]
    record = read_json(path / "run.json")
    digest = file_hash(path / "checkpoint.pt")
    assert record["status"] == "completed" and digest == item["sha256"] == record["checkpoint_sha256"]
    saved = torch.load(path / "checkpoint.pt", weights_only=False, map_location="cpu")
    meta, state, sampler = (saved[k] for k in ("metadata", "method", "sampler"))
    assert (meta["method"], meta["method_config"], meta["seed"]) == (control["method"], control["config"], seed)
    assert all(meta["source"][k] == source[k] for k in SOURCE_KEYS)
    assert state["steps"] == saved["gradient_evaluations"] == record["steps"] == 15000
    assert meta["sampler_seed"] == 3001 and sampler["mode"] == "stratified" and sampler["samples"] == 15000 * 512
    assert [sampler[k] for k in ("edge_hash", "query_hash")] == [record[k] for k in ("edge_hash", "query_hash")]
    public = None
    if "training_query" in meta:
        assert (nodes, base, arm) == (256, "exact_hinge", "nu") and meta["training_query"] == arm
        assert meta["plan_sha256"] == file_hash(LONG_WEIGHTED / "plan.json") and meta["tau"] == .5
    else:
        original, weighted = case_dirs(root, nodes)
        case = original if arm == "mu" else weighted
        assert meta["task_manifest_hash"] == file_hash(case / "manifest.json") and meta["task_config"]["arm"] == "cheap"
        assert record["evaluation_status"] == "completed" and not record["budget_changed"]
        public = read_json(path / "evaluation.json")

    data = graph.original if arm == "mu" else graph.data
    model = create_method(control["method"], data, control["config"], seed)
    distance_init, network_init = digest_network(model.networks["distance"]), digest_network(model.networks)
    assert distance_init == control["distance_init"]
    if item["initial"]:
        initial = read_json(root / item["initial"])
        assert initial["step"] == 0 and initial["empty_adam"]
        assert (initial["distance_sha256"], initial["network_sha256"]) == (distance_init, network_init)
    if "initial_sha256" in meta:
        assert meta["initial_sha256"] == distance_init
    model.load_state_dict(state)
    assert all(o["state"] and all(int(v["step"]) == 15000 for v in o["state"].values())
               for o in state["optimizers"].values())
    values = model.distance(data.observations, data.observations[graph.goal])
    local = model.distance(data.observations[data.src], data.observations[data.dst])
    budget = control["config"].get("risk_budget")
    row = graph.measure(base, seed, values, local, public, model.output_scale, budget)
    policy = model.export_policy(data)[graph.edges]
    np.testing.assert_array_equal(policy, {"short": [1., 0.], "long": [0., 1.], "tie": [.5, .5]}[row["route"]])
    row.update(nodes=nodes, length="/".join(f"{c:g}" for c in graph.costs), arm=arm, origin=item["origin"],
               true_short=graph.truth[graph.children[0]],
               true_long=graph.truth[graph.children[1]], query_count=int(graph.covered.sum()))
    objectives = []
    if base == "exact_hinge":
        assert set(state["optimizers"]) == {"distance"} and model.output_scale == 1. and not state["postprocess"]["enabled"]
        assert state["constraint_evaluations"] == 15000 * data.e and state["query_evaluations"] == 15000 * 512
        for w, mass in (("mu", graph.original.mu), ("nu", graph.data.mu)):
            cert = CertificateGraph(data.src, data.dst, data.costs, data.p_risk, data.goals, mass, tol=3e-5)
            audit = cert.audit(values[None, :], local)
            eta = float(mass[0] @ (graph.truth - values) + 2 * np.maximum(local - data.costs, 0.).sum())
            np.testing.assert_allclose(eta, audit["eta"], atol=1e-10, rtol=0.)
            if public and w == arm:
                np.testing.assert_allclose(eta, public["diagnostics"]["exact_hinge"]["objective_gap"], atol=1e-10, rtol=0.)
            objectives.append(dict(nodes=nodes, seed=seed, arm=arm, weight=w,
                                   **{k: audit[k] for k in ("S", "C_star", "J_exact", "eta", "b2_identity_residual")}))
    else:
        assert set(state["optimizers"]) == {"distance", "lam"} and state["postprocess"]["enabled"]
        assert 0. < model.output_scale <= 1. and row["risk"] <= budget + 1e-12
        np.testing.assert_allclose(row["risk"], state["postprocess"]["final_risk"], atol=1e-13, rtol=0.)
    audit = dict(**item, distance_init=distance_init, network_init=network_init, edge_hash=sampler["edge_hash"],
                 edge_counts=sampler["edge_counts"], query_hash=sampler["query_hash"], rng=sampler["rng"])
    return dict(endpoint=row, objectives=objectives, audit=audit)


def evaluate_seed(root, base, seed):
    control = get_job(read_json(root / "plan.json"), base + "_mu", seed)
    if base == "exact_hinge":
        from mechanism_suite.plugins import exact_hinge  # register the archived learner
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = source_manifest(control["method"])
    entries = read_json(root / "evaluation_plan.json")
    results = []
    for n in SIZES:
        graph = Evaluation(*case_dirs(root, n))
        for entry in entries:
            if (entry["nodes"], entry["base"], entry["seed"]) == (n, base, seed):
                results.append(score(root, entry, graph, source, control))
    write_json(root / "scores" / f"{base}_s{seed}.json", results)


def check_old_values(rows):
    short_labels = {"b_original": ("exact_hinge", "mu"), "b_weighted": ("exact_hinge", "nu"),
                    "qrl": ("qrl", "nu"), "qrl_tight": ("qrl_tight", "nu")}
    expected = {}

    def read(path):
        with path.open() as stream:
            return list(csv.DictReader(stream))

    for r in read(SHORT / "qrl_comparison/endpoints.csv"):
        base, arm = short_labels[r["method"]]
        expected[64, base, arm, int(r["seed"])] = r
    for r in read(CHEAP / "endpoints.csv"):
        if r["method"] in LABELS:
            expected[256, r["method"], "mu", int(r["seed"])] = dict(
                d_short=r["d_a"], d_long=r["d_b"], gap=r["action_gap"],
                route={"a": "short", "b": "long", "tie": "tie"}[r["route"]],
                max_query_error=r["max_query_error"], mu_mae=r["weighted_mae"])
    for r in read(LONG_WEIGHTED / "endpoints.csv"):
        if r["arm"] == "nu":
            expected[256, "exact_hinge", "nu", int(r["seed"])] = r
    for row in rows:
        if row["origin"] == "archive":
            old = expected.pop((row["nodes"], row["method"], row["arm"], row["seed"]))
            assert old["route"] == row["route"]
            for k in ("d_short", "d_long", "gap", "max_query_error", "mu_mae"):
                np.testing.assert_allclose(row[k], float(old[k]), atol=1e-10, rtol=0.)
            old_error = old.get("gap_error", abs(float(old["gap"]) - row["true_gap"]))
            np.testing.assert_allclose(row["gap_error"], float(old_error), atol=1e-10, rtol=0.)
    assert not expected


def run(root, workers):
    from experiments.qrl_exact_hinge.path_length.assess import describe_graph
    from experiments.qrl_exact_hinge.successor_weighted.assess import replay_queries

    plan = read_json(root / "plan.json")
    entries = inventory(root)
    write_json(root / "evaluation_plan.json", entries)
    jobs = [dict(j, label=j["base_label"]) for j in plan["jobs"] if j["arm"] == "mu"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: execute(root, "middle_assess", j, package=PACKAGE), jobs))
    results = [r for j in jobs for r in read_json(root / "scores" / f"{j['label']}_s{j['seed']}.json")]
    rows = [r["endpoint"] for r in results]
    check_old_values(rows)
    checks = [r["audit"] for r in results]
    graphs = {}
    for n in SIZES:
        original, weighted = case_dirs(root, n)
        if weighted:
            verify_case(weighted)
        ev, graph = describe_graph(original, plan)
        if weighted is None:
            with np.load(LONG_WEIGHTED / "query_measures.npz", allow_pickle=False) as archived:
                for arm, values in ev.weights.items():
                    np.testing.assert_array_equal(values, archived[arm])
        streams = replay_queries(ev.weights, plan["sampler_seed"], plan["training"]["steps"], plan["training"]["batch_size"])
        group = [c for c in checks if c["nodes"] == n]
        for c in group:
            assert c["query_hash"] == streams["mapped_hashes"][c["arm"]] and c["rng"][2] == streams["rng_state"]
        assert len({(c["edge_hash"], object_hash(c["edge_counts"]), object_hash(c["rng"])) for c in group}) == 1
        graphs[n] = dict(**graph, uniform_sha256=streams["uniform_sha256"],
                         successor_draws={arm: counts[graph["children"]] for arm, counts in streams["counts"].items()})
    assert len({g["uniform_sha256"] for g in graphs.values()}) == 1
    assert len({object_hash(g["generator"]) for g in graphs.values()}) == 1
    for seed in SEEDS:
        assert len({c["distance_init"] for c in checks if c["seed"] == seed}) == 1
        for base in LABELS:
            assert len({c["network_init"] for c in checks if (c["seed"], c["base"]) == (seed, base)}) == 1
    summary, paired = tables(rows)
    write_csv(root / "endpoints.csv", rows)
    write_csv(root / "by_seed.csv", paired)
    write_csv(root / "summary.csv", summary)
    write_csv(root / "b_objectives.csv", [o for r in results for o in r["objectives"]])
    write_json(root / "verification.json", dict(graphs=graphs, checkpoints=checks, archived=sum(r["origin"] == "archive" for r in rows),
                                               new_updates=sum(r["step"] for r in rows if r["origin"] == "new")))
    plot(root, rows, graphs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--job", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.job:
        evaluate_seed(args.root.resolve(), args.job[0], int(args.job[1]))
    else:
        run(args.root.resolve(), args.workers)
