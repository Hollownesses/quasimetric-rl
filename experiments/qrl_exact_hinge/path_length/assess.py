"""Reload both graph lengths and verify same-seed B endpoints and sampling streams."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.train import CHEAP, SEEDS, SOURCE_KEYS
from experiments.qrl_exact_hinge.long_assess import write_rows
from experiments.qrl_exact_hinge.path_length.train import ARMS, DEFAULT, LONG_WEIGHTED, TASK
from experiments.qrl_exact_hinge.successor_weighted.assess import Evaluation, paired, replay_queries, score_run, tails
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.runner import verify_case


def describe_graph(case, plan):
    graph = LoggedGraph.load(case / verify_case(case)["train_file"])
    weighted, r, forks = successor_queries(graph, plan["tau"])
    ev = Evaluation(graph, weighted.mu, case)
    source, = forks
    children = [ev.short, ev.long]
    np.testing.assert_array_equal(np.sort(children), forks[source])
    np.testing.assert_array_equal(r[0, children], [.5, .5])
    structure = read_json(case / "evaluation/structure.json")
    base = structure["uniform_mass"] / (graph.n - 2)
    np.testing.assert_allclose(graph.mu[0, children], base, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(weighted.mu[0, children], (1. - plan["tau"]) * base + plan["tau"] / 2,
                               atol=1e-14, rtol=0.)
    costs = graph.costs[ev.edges] + ev.truth[children]
    length = "/".join(f"{c:g}" for c in costs)
    generator = {k: structure[k] for k in ("family", "arm", "seed", "source_mass", "uniform_mass",
                                           "risk_frequency_ratio", "shared_tail", "true_cost_gap")}
    assert structure["arm"] == "cheap" and structure["true_cost_gap"] == ev.true_gap
    metadata = dict(length=length, generator=generator, nodes=graph.n, edges=graph.e, goal=int(graph.goals[0]), source=source,
                    children=children, true_successors=ev.truth[children], route_costs=costs, true_gap=ev.true_gap,
                    query_count=ev.covered.sum(), remaining_count=ev.remaining.sum(), other_long_count=ev.other.sum(),
                    successor_mass={arm: w[0, children] for arm, w in ev.weights.items()},
                    C_star={arm: cert.nominal for arm, cert in ev.graphs.items()})
    return ev, metadata


def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = read_json(root / "plan.json")
    matrix = read_json(root / "matrix.json")
    assert matrix == dict(plan_sha256=file_hash(root / "plan.json"), runs=len(ARMS) * len(SEEDS),
                          new_updates=len(ARMS) * len(SEEDS) * plan["training"]["steps"])
    assert plan["protocol_sha256"] == file_hash(root / "PROTOCOL.md") and plan["task"] == read_json(TASK)
    assert plan["old_plan_sha256"] == file_hash(LONG_WEIGHTED / "plan.json")
    archive = read_json(LONG_WEIGHTED / "plan.json")
    assert all(plan[k] == archive[k] for k in ("tau", "training", "sampler_seed", "query_source_sha256"))
    archived = {r["seed"]: r for r in read_json(LONG_WEIGHTED / "verification.json")["checks"]}
    with (LONG_WEIGHTED / "endpoints.csv").open() as stream:
        old_rows = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(stream)}
    short_paths = {(j["seed"], j["label"]): root / j["path"] for j in plan["jobs"]}
    long_paths = {(j["seed"], arm): folder / j["path"] for arm, folder in (("mu", CHEAP), ("nu", LONG_WEIGHTED))
                  for j in read_json(folder / "matrix.json")["runs"]}
    endpoints, pairs, tail_rows, objectives, checks = [], [], [], [], []
    info, source_hashes = {}, set()
    for is_short, case, paths, plan_path in ((True, root / "cases/mu", short_paths, root / "plan.json"),
                                             (False, CHEAP / "case", long_paths, LONG_WEIGHTED / "plan.json")):
        assert set(paths) == {(s, arm) for s in SEEDS for arm in ARMS}
        graph_plan = read_json(plan_path)
        ev, description = describe_graph(case, graph_plan)
        data = ev.data
        length = description["length"]
        if is_short:
            for arm in ARMS:
                variant = root / "cases" / arm
                manifest = verify_case(variant)
                assert plan["graph"]["cases"][arm] == file_hash(variant / "manifest.json")
                saved = LoggedGraph.load(variant / manifest["train_file"])
                for key, val in vars(data).items():
                    np.testing.assert_array_equal(getattr(saved, key), ev.weights[arm] if key == "mu" else val)
        else:
            assert file_hash(case / "train/log.npz") == archive["train_log_sha256"]
            with np.load(LONG_WEIGHTED / "query_measures.npz", allow_pickle=False) as measures:
                for arm in ARMS:
                    np.testing.assert_array_equal(measures[arm], ev.weights[arm])
        streams = replay_queries(ev.weights, plan["sampler_seed"], plan["training"]["steps"], plan["training"]["batch_size"])
        info[length] = dict(**description, uniform_sha256=streams["uniform_sha256"], query_hash=streams["mapped_hashes"],
                            successor_draws={k: v[description["children"]] for k, v in streams["counts"].items()})
        for seed in SEEDS:
            ends, traces, audits = {}, {}, {}
            for arm in ARMS:
                path = paths[seed, arm]
                digest = file_hash(path / "checkpoint.pt")
                if is_short:
                    initial = read_json(root / "initial" / (path.name + ".json"))
                    assert initial["step"] == 0 and initial["empty_adam"]
                    assert initial["distance_sha256"] == archived[seed]["initial_sha256"]
                    record = read_json(path / "run.json")
                    assert record["label"] == arm and record["task_manifest_hash"] == plan["graph"]["cases"][arm]
                else:
                    assert digest == archived[seed]["checkpoints"][arm]
                end, trace, _, audit = score_run(path, arm, seed, data, ev, archive["method_config"], streams,
                                                graph_plan, file_hash(plan_path))
                assert audit["initial"] == archived[seed]["initial_sha256"]
                source_hashes.add(object_hash({k: audit["source"][k] for k in SOURCE_KEYS}))
                if not is_short:
                    old = old_rows[seed, arm]
                    assert end["route"] == old["route"]
                    for k in ("d_short", "d_long", "gap", "gap_error", "mu_mae", "max_query_error",
                              "other_long_mae", "other_long_max", "S", "eta_mu", "eta_nu"):
                        np.testing.assert_allclose(end[k], float(old[k]), atol=1e-10, rtol=0.)
                ends[arm], traces[arm], audits[arm] = end, trace, audit
                endpoints.append(dict(length=length, **end))
                for w in ARMS:
                    cstar = description["C_star"][w]
                    objectives.append(dict(length=length, seed=seed, arm=arm, weight=w, S=end["S"], C_star=cstar,
                        J_exact=cstar - end["eta_" + w], eta=end["eta_" + w], actual_gap_error=end["gap_error"],
                        sign_lower=end["sign_lower_" + w], gap_error_upper=end["gap_error_upper_" + w],
                        certified_sign=end["cert_sign_" + w], certified_error_lt_0p2=end["cert_error_lt_0p2_" + w]))
                checks.append(dict(length=length, seed=seed, arm=arm, checkpoint_sha256=digest, initial=audit["initial"],
                                   edge_hash=audit["sampler"]["edge_hash"], query_hash=audit["sampler"]["query_hash"]))
            assert audits["mu"]["first"] == audits["nu"]["first"]
            left, right = (audits[k]["sampler"] for k in ARMS)
            assert left["rng"] == right["rng"] and left["edge_hash"] == right["edge_hash"]
            np.testing.assert_array_equal(left["edge_counts"], right["edge_counts"])
            pairs.append(dict(length=length, true_short=ends["mu"]["true_short"], true_long=ends["mu"]["true_long"],
                              true_gap=ev.true_gap, **paired(seed, ends["mu"], ends["nu"]),
                              remaining_mae_mu=ends["mu"]["remaining_mae"], remaining_mae_nu=ends["nu"]["remaining_mae"]))
            tail_rows.append(dict(length=length, **tails(seed, traces["mu"], traces["nu"])))
    assert len(source_hashes) == len({g["uniform_sha256"] for g in info.values()}) == 1
    assert len(info) == 2 and len(endpoints) == len(checks) == 4 * len(SEEDS)
    assert len({object_hash(g["generator"]) for g in info.values()}) == 1
    write_rows(root / "endpoints.csv", endpoints)
    write_rows(root / "paired.csv", pairs)
    by_key = {(r["length"], r["seed"], r["arm"]): r for r in endpoints}
    short, long = sorted(info, key=lambda length: info[length]["route_costs"][0])
    length_pairs = []
    for seed in SEEDS:
        for arm in ARMS:
            s, l = (by_key[k, seed, arm] for k in (short, long))
            row = dict(seed=seed, arm=arm, shorter_graph=short, longer_graph=long)
            for key in ("d_short", "d_long", "signed_short", "signed_long", "gap", "gap_error", "route"):
                row[key + "_shorter"], row[key + "_longer"] = s[key], l[key]
            row["gap_error_reduction_on_shorter_graph"] = l["gap_error"] - s["gap_error"]
            length_pairs.append(row)
    write_rows(root / "length_pairs.csv", length_pairs)
    write_rows(root / "tail.csv", tail_rows)
    write_rows(root / "objectives.csv", objectives)
    write_json(root / "verification.json", dict(graphs=info, checkpoints=checks, source_sha256=source_hashes.pop(),
               new_updates=matrix["new_updates"], plan_sha256=matrix["plan_sha256"]))
    from experiments.qrl_exact_hinge.path_length.plot import comparison
    comparison(root, pairs, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    run(p.parse_args().root.resolve())
