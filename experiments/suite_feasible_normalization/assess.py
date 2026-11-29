"""Audit all paired endpoints with their archived code and compare delivered distances."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from experiments.suite_calibrated_max.audit import network_hash
from experiments.suite_feasible_normalization.run import BASELINE, METHOD
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import feasible_normalization
from mechanism_suite.references import shortest_to_goal
from mechanism_suite.report import collect, paired_summary


MAXIMUM = "calibrated_max"


def reload_endpoints(root, slots, old_slots, *, plugins=(MAXIMUM, METHOD)):
    historical_hashes = read_json(BASELINE.parent / "delivery_manifest.json")["files"]
    checked = []
    with tempfile.TemporaryDirectory() as temporary:
        for base, runs in ((BASELINE, old_slots), (root, slots)):
            for slot in runs:
                path = base / slot["path"]
                if base == BASELINE:
                    for key in ("checkpoint.pt", "evaluation.json", "run.json"):
                        assert file_hash(path / key) == historical_hashes[f"comparison/{slot['path']}/{key}"]
                out = Path(temporary) / (slot["label"] + str(slot["seed"]) + ".json")
                cmd = [sys.executable, "-m", "mechanism_suite", "evaluate", "--run", str(path), "--out", str(out)]
                if slot["label"] in plugins:
                    cmd += ["--plugin", "mechanism_suite.plugins." + slot["label"]]
                source = BASELINE / slot["source_directory"] if base == BASELINE else root / "source"
                result = subprocess.run(cmd, cwd=source, capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(f"Checkpoint re-evaluation failed for {path}: {result.stderr}")
                assert read_json(out) == read_json(path / "evaluation.json")
                checked.append(dict(method=slot["label"], seed=slot["seed"], identical=True,
                                    checkpoint_sha256=file_hash(path / "checkpoint.pt")))
    return checked


def score_snapshots(path, data, truth, structure, method):
    """Rebuild every score from raw checkpoint entries in the original graph order."""
    state = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)["method"]
    steps = state["steps"]
    counts = [int(s["step"].item()) for s in state["optimizers"]["distance"]["state"].values()]
    assert counts and all(n == steps == 15000 for n in counts)
    public = read_json(path / "evaluation.json")
    diag = public["diagnostics"][method]
    _, order = np.unique(data.observations, axis=0, return_inverse=True)
    mu = data.mu[0]
    covered = mu > 0.
    a, b = structure["probe_edges"]
    ua, ub = data.dst[[a, b]]
    actual_steps = [r["step"] for r in state["trace"]]
    assert actual_steps == list(range(0, steps + 1, 100)) == [r["step"] for r in diag["trace"]]
    curve = []
    for record, check in zip(state["trace"], diag["trace"]):
        np.testing.assert_array_equal(record["goals"], data.observations[data.goals])
        local = np.asarray(record["edge_distances"])
        excess = np.maximum(local / data.costs - 1., 0.)
        alpha = 1. + (np.linalg.norm(excess) if method == METHOD else excess.max())
        values = np.asarray(record["values"][0])[order] / alpha
        error = truth - values
        eta = float(mu @ truth - mu @ values)
        mae = float(mu @ abs(error))
        maximum = float(np.max(abs(error[covered])))
        margin = float(data.costs[b] + values[ub] - data.costs[a] - values[ua])
        np.testing.assert_allclose([alpha, mae, maximum],
            [check[k] for k in ("alpha", "query_weighted_absolute_error", "query_max_absolute_error")], rtol=0., atol=1e-9)
        if method == METHOD:
            np.testing.assert_allclose(eta, check["objective_gap"], rtol=0., atol=1e-10)
        curve.append(dict(step=record["step"], alpha=float(alpha), weighted_mae=mae, max_error=maximum,
                          action_gap=margin, relative_objective_gap=check["relative_objective_gap"],
                          identity_residual=abs(eta - mae), edge_excess=float(np.maximum(local / alpha - data.costs, 0.).max()),
                          query_overestimate=float(np.maximum(-error[covered], 0.).max())))
    np.testing.assert_allclose(values, public["diagnostics"]["distance"]["goal_values"], atol=3e-5, rtol=0.)
    np.testing.assert_allclose(margin, public["diagnostics"]["distance"]["margin"], atol=3e-5, rtol=0.)
    assert np.isclose(state["output_scale"] * alpha, 1., rtol=0., atol=1e-10)
    worst = int(np.flatnonzero(covered)[np.argmax(np.abs(error[covered]))])
    details = dict(worst_state=worst, worst_mass=float(mu[worst]), worst_true=float(truth[worst]),
                   worst_delivered=float(values[worst]), cheap_successor_value=float(values[ua]),
                   expensive_successor_value=float(values[ub]), normalized_values=values.tolist())
    return curve, details, state["trace"][0]


def plot(root, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    for ax, key, title in zip(axes, ("weighted_mae", "max_error", "action_gap"),
                              ("Query-weighted absolute error", "Maximum covered query error", "Start-state action cost gap")):
        for method, name, color in ((MAXIMUM, "Calibrated max", "#b36112"), (METHOD, "Scheme A", "#00737b")):
            series = curves[method]
            x = [r["step"] for r in series[0]]
            values = np.array([[r[key] for r in trace] for trace in series])
            ax.fill_between(x, values.min(axis=0), values.max(axis=0), alpha=.16, color=color)
            ax.plot(x, np.median(values, axis=0), color=color, lw=1.6, label=name)
        ax.set_title(title, fontsize=11, loc="left")
        if key != "action_gap":
            ax.set_yscale("log")
        if key == "max_error":
            ax.axhline(.025, color="#465263", ls=":", label="0.025 threshold")
        if key == "action_gap":
            ax.axhline(0., color="#777777", lw=.7)
            ax.axhline(2., color="#465263", ls=":", label="True gap = 2")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k" if n else "0"))
        ax.set(xlabel="Adam updates", xlim=(0, 15000))
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(root / "training.png", dpi=170)
    plt.close(fig)


def main(root):
    torch.set_num_threads(1)
    plan, freeze, matrix = (read_json(root / f) for f in ("plan.json", "selection.json", "matrix.json"))
    old_matrix = read_json(BASELINE / "matrix.json")
    assert matrix["status"] == old_matrix["status"] == "completed"
    assert file_hash(root / "selection.json") == matrix["selection_sha256"]
    assert file_hash(root / "plan.json") == freeze["plan_sha256"]
    selected = freeze["selected"]
    assert selected == min(freeze["candidates"], key=lambda r: (r["objective_gap"], r["max_query_error"], r["candidate"]))
    for candidate in freeze["candidates"]:
        path = root / candidate["path"]
        run = read_json(path / "run.json")
        diag = read_json(path / "evaluation.json")["diagnostics"][METHOD]
        assert run["seed"] == freeze["development_seed"] and run["steps"] == run["gradient_evaluations"] == 15000
        assert candidate["checkpoint_sha256"] == file_hash(path / "checkpoint.pt") == run["checkpoint_sha256"]
        assert (candidate["objective_gap"], candidate["max_query_error"]) == (diag["objective_gap"], diag["query_max_absolute_error"])
    assert matrix["new_training_runs"] == 8 and matrix["new_updates"] == 120000
    case = root / "case"
    assert file_hash(case / "manifest.json") == file_hash(BASELINE / "cases/fixed_graph/manifest.json") == plan["case_manifest_sha256"]
    data = LoggedGraph.load(case / "train/log.npz")
    structure = read_json(case / "evaluation/structure.json")
    truth = shortest_to_goal(data, int(data.goals[0]))
    rows = collect(BASELINE) + collect(root)
    assert len(rows) == 25
    by_seed = {(r["seed"], r["label"]): r for r in rows}
    old_initial = {r["seed"]: r["distance_network_hash"] for r in read_json(BASELINE.parent / "verification.json")["initialization_pairing"]}
    verification = reload_endpoints(root, matrix["runs"], old_matrix["runs"])
    paired = []
    curves = {METHOD: [], MAXIMUM: []}
    for slot in matrix["runs"]:
        seed = slot["seed"]
        cohort = [r for r in rows if r["seed"] == seed]
        assert len(cohort) == 5 and len({r["label"] for r in cohort}) == 5
        for k in ("task_id", "sampler_seed", "sampling", "steps", "gradient_evaluations", "transition_samples", "edge_hash", "query_hash"):
            assert len({r[k] for r in cohort}) == 1, (seed, k)
        assert all(r["status"] == r["evaluation_status"] == "completed" and not r["budget_changed"] for r in cohort)
        new_run = read_json(root / slot["path"] / "run.json")
        assert new_run["method_config"] == selected["config"] and new_run["parameters"] == 8769
        access = new_run["data_access"]
        assert access["training_constraint_pair_evaluations"] == 15000 * data.e
        assert access["training_query_pair_evaluations"] == new_run["query_samples"] == 7680000
        assert access["finalization_edge_evaluations"] == data.e == 257
        assert access["diagnostic_query_pair_evaluations"] == 151 * data.n
        initial = network_hash(create_method(METHOD, data, selected["config"], seed))
        assert initial == old_initial[seed]
        protocols = ((MAXIMUM, BASELINE / by_seed[seed, MAXIMUM]["run"]), (METHOD, root / slot["path"]))
        starts = []
        pair = dict(seed=seed, role="development" if seed == freeze["development_seed"] else "heldout", initial_sha256=initial)
        for method, path in protocols:
            trace, details, first = score_snapshots(path, data, truth, structure, method)
            curves[method].append(trace)
            starts.append(first)
            end, tail = trace[-1], trace[-11:]
            assert tail[0]["step"] == 14000
            ev = read_json(path / "evaluation.json")
            diag = ev["diagnostics"][method]
            coarse, strict = plan["coarse_threshold"], plan["strict_threshold"]
            pair[method] = dict(**end, **details, objective_gap=diag["objective_gap"],
                endpoint_coarse_pass=bool(diag["relative_objective_gap"] <= coarse), endpoint_strict_pass=bool(end["max_error"] < strict),
                tail_coarse_pass=all(r["relative_objective_gap"] <= coarse for r in tail),
                tail_strict_pass=all(r["max_error"] < strict for r in tail),
                tail={k: [min(r[k] for r in tail), max(r[k] for r in tail)] for k in ("relative_objective_gap", "max_error", "action_gap")},
                max_identity_residual=max(r["identity_residual"] for r in trace), max_edge_excess=max(r["edge_excess"] for r in trace),
                max_query_overestimate=max(r["query_overestimate"] for r in trace),
                correct=ev["probes"][0]["corrected"], bad_probability=ev["probes"][0]["bad_probability"],
                proper=ev["execution"]["proper"], cost=ev["execution"]["expected_cost"], success=ev["execution"]["success_probability"])
        assert starts[0] == starts[1], "actual step-zero edge and query snapshots differ"
        paired.append(pair)
    assert [p["seed"] for p in paired] == plan["seeds"]
    assert read_json(BASELINE / "baseline_qualification.json")["passed"]
    write_json(root / "verification.json", dict(checkpoint_rechecks=verification, step_zero_snapshots_identical=True,
               network_hashes_match_archived_seeds=True, paired_streams_verified=True, frozen_selection_sha256=matrix["selection_sha256"]))
    write_json(root / "comparison.json", dict(nominal_query_cost=float(data.mu[0] @ truth), covered=int(np.sum(data.mu[0] > 0)),
               source=structure["source"], successors=data.dst[structure["probe_edges"]], truth=truth, query_mass=data.mu[0],
               paired=paired, versus_wide=paired_summary(rows)[METHOD], versus_tight=paired_summary(rows, "qrl_tight")[METHOD]))
    with (root / "endpoints.csv").open("w", newline="") as f:
        fields = ["seed", "role", "method", "alpha", "objective_gap", "relative_objective_gap", "weighted_mae", "max_error",
                  "action_gap", "bad_probability", "cost", "endpoint_coarse_pass", "tail_coarse_pass",
                  "endpoint_strict_pass", "tail_strict_pass"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for pair in paired:
            for method in (METHOD, MAXIMUM):
                writer.writerow(dict(seed=pair["seed"], role=pair["role"], method=method, **{k: pair[method][k] for k in fields[3:]}))
    plot(root, curves)
    print("Verified 25 paired endpoints and all five initializations.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    main(parser.parse_args().root.resolve())
