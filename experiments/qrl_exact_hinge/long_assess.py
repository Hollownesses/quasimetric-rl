"""Re-evaluate 25 paired endpoints and verify B2–B5 from every selected B snapshot."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.suite_calibrated_max.audit import network_hash
from experiments.suite_feasible_normalization.assess import MAXIMUM, reload_endpoints, score_snapshots
from experiments.suite_feasible_normalization.run import BASELINE, METHOD as A
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import exact_hinge
from mechanism_suite.runner import verify_case


B = "exact_hinge"
A_ROOT = BASELINE.parents[1] / "qrl_feasible_normalization_20261129/long_path_256"


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def verify_selection(root):
    plan = read_json(root / "plan.json")
    freeze = read_json(root / "selection.json")
    matrix = read_json(root / "matrix.json")
    assert matrix["status"] == "completed" and matrix["new_updates"] == 120000 and matrix["new_training_runs"] == 8
    assert file_hash(root / "plan.json") == freeze["plan_sha256"]
    assert file_hash(root / "selection.json") == matrix["selection_sha256"]
    assert file_hash(root / "PROTOCOL.md") == plan["protocol_sha256"]
    choices = freeze["candidates"]
    assert len(choices) == 4 and {c["candidate"] for c in choices} == set(plan["candidates"])
    for c in choices:
        path = root / c["path"]
        record = read_json(path / "run.json")
        assert record["seed"] == freeze["development_seed"] == 2001
        assert record["steps"] == record["gradient_evaluations"] == 15000
        assert record["checkpoint_sha256"] == file_hash(path / "checkpoint.pt") == c["checkpoint_sha256"]
        d = read_json(path / "evaluation.json")["diagnostics"][B]
        assert (c["objective_gap"], c["max_query_error"]) == (d["objective_gap"], d["query_max_absolute_error"])
    selected = min(choices, key=lambda c: (c["objective_gap"], c["max_query_error"], c["candidate"]))
    assert freeze["selected"] == selected
    assert [s["seed"] for s in matrix["runs"]] == plan["seeds"] == [2001, 2004, 2005, 2006, 2007]
    assert matrix["runs"][0]["path"] == selected["path"]
    return plan, selected, matrix["runs"]


def audit_b_trace(path, graph, pair, seed, public, order):
    state = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)["method"]
    assert state["output_scale"] == 1. and not state["postprocess"]["enabled"]
    assert all(int(s["step"]) == 15000 for s in state["optimizers"]["distance"]["state"].values())
    diag = public["diagnostics"][B]
    assert [r["step"] for r in state["trace"]] == list(range(0, 15001, 100)) == [r["step"] for r in diag["trace"]]
    certs = []
    for snap, check in zip(state["trace"], diag["trace"]):
        values = np.asarray(snap["values"])[:, order]
        row = graph.audit(values, snap["edge_distances"])
        decision, = row.pop("decisions")
        action = graph.action(values, 0, pair, tie_tolerance=1e-7)
        row.update(seed=seed, step=snap["step"], **action, relative_eta=row["eta"] / graph.nominal,
                   b3_min_slack=decision["b3_min_slack"], b4_min_slack=decision["b4_min_slack"],
                   b5_threshold=decision["b5_threshold"], b5_certifies=decision["b5_certifies"])
        for key, diagnostic in (("S", "S"), ("eta", "objective_gap"), ("J_exact", "J_exact"),
                                ("max_query_error", "query_max_absolute_error"), ("weighted_mae", "query_weighted_absolute_error")):
            np.testing.assert_allclose(row[key], check[diagnostic], atol=1e-9, rtol=0.)
        certs.append(row)
    np.testing.assert_allclose(values[0], public["diagnostics"]["distance"]["goal_values"], atol=graph.tol, rtol=0.)
    return certs, state["trace"][0]


def endpoint(graph, pair, protocol, slot, path):
    ev = read_json(path / "evaluation.json")
    dist = ev["diagnostics"]["distance"]
    values = np.asarray(dist["goal_values"])[None, :]
    action = graph.action(values, 0, pair, tie_tolerance=protocol["tie_tolerance"])
    prob = ev["probes"][0]["bad_probability"]
    np.testing.assert_allclose(action["action_gap"], dist["margin"], atol=1e-9, rtol=0.)
    assert prob == {"a": 0., "b": 1., "tie": .5}[action["route"]]
    execution = ev["execution"]
    assert execution["proper"] and execution["success_probability"] == 1.
    np.testing.assert_allclose(execution["expected_cost"], 127. + 2. * prob, rtol=0., atol=1e-9)
    errors = np.abs(values[0] - graph.truth[0])
    worst = int(np.argmax(np.where(graph.covered[0], errors, -np.inf)))
    return dict(seed=slot["seed"], role="development" if slot["seed"] == 2001 else "heldout", method=slot["label"],
                **action, cost=execution["expected_cost"], long_probability=prob, success_probability=execution["success_probability"],
                **graph.distances(values), worst_state=worst, worst_truth=graph.truth[0, worst],
                worst_estimate=values[0, worst], worst_mass=graph.mu[0, worst]), ev


def plot(root, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    steps = np.arange(0, 15001, 100)
    for ax, key, title in zip(axes, ("weighted_mae", "max_error", "action_gap"),
                              ("Query-weighted absolute error", "Maximum covered query error", "Start action gap (long minus short)")):
        for method, label, color in ((MAXIMUM, "Calibrated max", "#b56622"), (A, "Scheme A", "#167e83"),
                                      (B, "Scheme B", "#5848aa")):
            v = np.array([[r[key] for r in trace] for trace in curves[method]])
            ax.fill_between(steps, v.min(0), v.max(0), color=color, alpha=.12)
            ax.plot(steps, np.median(v, axis=0), color=color, label=label, lw=1.5)
        if key != "action_gap":
            ax.set_yscale("log")
        if key == "max_error":
            ax.axhline(.025, c="black", ls=":", lw=1., label="0.025 threshold")
        if key == "action_gap":
            ax.axhline(0., c="black", lw=.6)
            ax.axhline(2., c="black", ls=":", lw=1., label="True gap")
        ax.set(title=title, xlabel="Adam updates", xlim=(0, 15000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k" if x else "0"))
        ax.grid(axis="y", alpha=.17)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(root / "training.png", dpi=170)
    plt.close(fig)


def run(root):
    torch.set_num_threads(1)
    plan, selected, b_slots = verify_selection(root)
    a_slots = read_json(A_ROOT / "matrix.json")["runs"]
    old_slots = [s for s in read_json(BASELINE / "matrix.json")["runs"] if s["label"] in ("qrl", "qrl_tight", MAXIMUM)]
    case = root / "case"
    manifest = verify_case(case)
    case_hash = file_hash(case / "manifest.json")
    assert case_hash == plan["case_manifest_sha256"] == file_hash(A_ROOT / "case/manifest.json")
    assert case_hash == file_hash(BASELINE / "cases/fixed_graph/manifest.json")
    data = LoggedGraph.load(case / manifest["train_file"])
    graph = CertificateGraph(data.src, data.dst, data.costs, data.p_risk, data.goals, data.mu, tol=3e-5)
    structure = read_json(case / "evaluation/structure.json")
    pair = structure["probe_edges"]
    protocol = read_json(case / "evaluation/protocol.json")
    assert graph.covered.sum() == 255 and data.e == 257
    np.testing.assert_array_equal(graph.truth[0, data.dst[pair]], [126., 128.])
    _, order = np.unique(data.observations, axis=0, return_inverse=True)
    known_hashes = {r["seed"]: r["distance_network_hash"] for r in
                    read_json(BASELINE.parent / "verification.json")["initialization_pairing"]}
    indexed = {(s["seed"], s["label"]): (s, base / s["path"])
               for base, slots in ((BASELINE, old_slots), (A_ROOT, a_slots), (root, b_slots)) for s in slots}
    assert len(indexed) == 25
    rows, certs, b_endpoints, initial_hashes = [], [], [], {}
    curves = {m: [] for m in (MAXIMUM, A, B)}
    for seed in plan["seeds"]:
        streams, starts = [], []
        initial_hashes[seed] = network_hash(create_method(B, data, selected["config"], seed))
        assert initial_hashes[seed] == known_hashes[seed]
        for method in ("qrl", "qrl_tight", MAXIMUM, A, B):
            slot, path = indexed[seed, method]
            record = read_json(path / "run.json")
            assert record["status"] == record["evaluation_status"] == "completed" and not record["budget_changed"]
            assert record["task_manifest_hash"] == case_hash and record["seed"] == seed
            assert record["steps"] == record["gradient_evaluations"] == 15000
            assert record["sampling"] == "stratified" and record["sampler_seed"] == 3001 and record["batch_size"] == 512
            assert record["transition_samples"] == record["query_samples"] == 7680000
            streams.append((record["edge_hash"], record["query_hash"]))
            row, ev = endpoint(graph, pair, protocol, slot, path)
            rows.append(row)
            if method in (A, MAXIMUM):
                curve, _, first = score_snapshots(path, data, graph.truth[0], structure, method)
                curves[method].append(curve)
                starts.append(first)
            if method == B:
                assert record["method_config"] == selected["config"] and record["parameters"] == 8769
                access = record["data_access"]
                assert access["training_constraint_pair_evaluations"] == 15000 * data.e
                assert access["training_query_pair_evaluations"] == 7680000
                assert access["finalization_edge_evaluations"] == data.e
                assert access["diagnostic_query_pair_evaluations"] == 151 * data.n
                series, first = audit_b_trace(path, graph, pair, seed, ev, order)
                starts.append(first)
                certs.extend(series)
                curves[B].append([dict(max_error=r["max_query_error"], **r) for r in series])
                d = ev["diagnostics"]["distance"]
                end = graph.audit(np.asarray(d["goal_values"])[None, :], d["edge_distances"])
                for key in ("eta", "J_exact", "max_query_error", "weighted_mae"):
                    np.testing.assert_allclose(end[key], series[-1][key], atol=graph.tol, rtol=0.)
                decision, = end.pop("decisions")
                tail = series[-11:]
                assert tail[0]["step"] == 14000 and tail[-1]["step"] == 15000
                max_relative_eta = max(r["relative_eta"] for r in tail)
                max_tail_error = max(r["max_query_error"] for r in tail)
                b_endpoints.append(dict(seed=seed, role=row["role"], **end, relative_eta=end["eta"] / graph.nominal,
                    b3_min_slack=decision["b3_min_slack"], b4_min_slack=decision["b4_min_slack"],
                    b5_threshold=decision["b5_threshold"], b5_certifies=decision["b5_certifies"],
                    coarse_pass=end["eta"] / graph.nominal <= plan["coarse_threshold"],
                    strict_pass=end["max_query_error"] < plan["strict_threshold"],
                    tail_coarse_pass=max_relative_eta <= plan["coarse_threshold"],
                    tail_strict_pass=max_tail_error < plan["strict_threshold"],
                    tail_correct=sum(r["route"] == "a" for r in tail), tail_max_relative_eta=max_relative_eta,
                    tail_max_query_error=max_tail_error))
        assert len(set(streams)) == 1 and starts[0] == starts[1] == starts[2]
    checks = reload_endpoints(root, b_slots, old_slots, plugins=(MAXIMUM, B))
    checks += reload_endpoints(A_ROOT, a_slots, [])
    assert len(checks) == 25 and len(certs) == 755
    write_rows(root / "endpoints.csv", rows)
    write_rows(root / "b_endpoints.csv", b_endpoints)
    write_rows(root / "certificates.csv", certs)
    write_json(root / "verification.json", dict(checkpoints=checks, network_initial_sha256=initial_hashes,
        all_sampling_streams_paired=True, observed_initial_snapshots_paired=True, selection=selected,
        B_snapshots=len(certs), max_b2_residual=max(abs(r["b2_identity_residual"]) for r in certs),
        min_b3_slack=min(r["b3_min_slack"] for r in certs), min_b4_slack=min(r["b4_min_slack"] for r in certs),
        b5_certified=sum(r["b5_certifies"] for r in certs)))
    plot(root, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    run(parser.parse_args().root.resolve())
