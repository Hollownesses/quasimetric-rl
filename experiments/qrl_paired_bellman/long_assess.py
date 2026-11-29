"""Independent checkpoint, frozen-target, action and query audits on the fixed long graph."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.qrl_exact_hinge import long_assess as old
from experiments.qrl_exact_hinge.certificates import CertificateGraph
from experiments.qrl_paired_bellman.long_train import BASELINE, CASE, PLUGIN, REPO, SEEDS, select
from experiments.qrl_paired_bellman.support import BellmanSupport, MODES, REFRESH, energies, objective
from experiments.suite_calibrated_max.audit import network_hash
from experiments.suite_feasible_normalization.assess import reload_endpoints
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, plain, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import paired_bellman
from mechanism_suite.runner import reevaluate, verify_case


B_ROOT = BASELINE.parents[1] / "qrl_exact_hinge_20261129/long_path_256"


class ActionScan:
    """Independent dense action-axis minimum, with infinity padding for absent actions."""
    def __init__(self, data):
        self.goal, = data.goals
        degree = np.bincount(data.src, minlength=data.n)
        self.dest = np.zeros((data.n, max(degree)), dtype=int)
        self.cost = np.full_like(self.dest, np.inf, dtype=float)
        for s in range(data.n):
            e = np.flatnonzero(data.src == s)
            self.dest[s, :len(e)], self.cost[s, :len(e)] = data.dst[e], data.costs[e]

    def __call__(self, values):
        backup = np.min(self.cost.astype(values.dtype) + values[:, self.dest], axis=-1)
        backup[:, self.goal] = 0.
        return backup


def selection(root):
    plan, freeze, matrix = (read_json(root / name) for name in ("plan.json", "selection.json", "matrix.json"))
    assert file_hash(root / "plan.json") == freeze["plan_sha256"]
    here = Path(__file__).parent
    for path in (here/"long_train.py", here/"support.py", here/"neural.py", REPO/"mechanism_suite/plugins/paired_bellman.py"):
        assert file_hash(path) == plan["source_sha256"][path.name]
    assert file_hash(here / "long_protocol.md") == plan["protocol_sha256"]
    assert file_hash(root / "selection.json") == matrix["selection_sha256"]
    assert select(freeze["development"]) == (freeze["selected"], freeze["scores"])
    assert matrix["total_updates"] == 360000
    assert len(matrix["runs"]) == 15 and {(j["seed"], j["mode"]) for j in matrix["runs"]} == {
        (s, m) for s in SEEDS for m in MODES}
    for j in freeze["development"] + matrix["runs"]:
        path = root / j["path"]
        record = read_json(path / "run.json")
        assert (record["postprocess"]["eta_20"], record["checkpoint_sha256"], record["method_config"]) == (
            j["eta_20"], file_hash(path / "checkpoint.pt"), j["config"])
        assert record["checkpoint_sha256"] == j["checkpoint_sha256"]
        assert all(j["config"][k] == x for k, x in plan["candidates"][j["schedule"]].items())
    for j in matrix["runs"]:
        assert j["schedule"] == freeze["selected"] and j["config"]["refresh"] == REFRESH
        assert j["config"]["mode"] == j["mode"]
    assert plan["case_manifest"] == file_hash(CASE / "manifest.json")
    return matrix["runs"]


def energy_now(values, scan, graph, pairs):
    terms = energies(values - scan(values), graph.mu, pairs)
    return dict(eta_0=terms[0], eta_20=objective("paired", terms))


def check_trace(path, mode, order, scan, graph, pair, pairs, initial, public):
    state = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)["method"]
    assert state["steps"] == 15000 and state["output_scale"] == 1. and state["origin_step"] == 14975
    assert all(int(o["step"]) == 15000 for o in state["optimizers"]["distance"]["state"].values())
    trace = state["trace"]
    assert [r["step"] for r in trace] == list(range(0, 15001, 100))
    np.testing.assert_array_equal(trace[0]["values"], initial)
    np.testing.assert_array_equal(trace[-1]["target"], state["target"].numpy())
    np.testing.assert_array_equal(trace[-1]["origin"], state["origin"].numpy())
    series = []
    for snap in trace:
        step = snap["step"]
        assert snap["origin_step"] == max(step-1, 0) // REFRESH * REFRESH
        target = snap["target"][:, order]
        np.testing.assert_array_equal(scan(snap["origin"][:, order]), target)
        values = snap["values"][:, order].astype(float)
        F = objective(mode, energies(values - target, graph.mu, pairs))
        series.append(dict(step=step, F=F, **energy_now(values, scan, graph, pairs),
                           **graph.action(values, 0, pair, tie_tolerance=1e-7), **graph.distances(values)))
    np.testing.assert_allclose(values[0], public["diagnostics"]["distance"]["goal_values"], rtol=0, atol=3e-5)
    metrics = read_json(path / "run.json")["postprocess"]
    for key in ("F", "eta_0", "eta_20"):
        np.testing.assert_allclose(metrics[key], series[-1][key], atol=1e-12, rtol=1e-12)
    assert metrics["refreshes"] == 600 and metrics["pairs"] == 1
    return series


def plot(root, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), sharex=True, constrained_layout=True)
    steps = np.arange(0, 15001, 100)
    panels = [("action_gap", "Start action gap (long minus short)"),
              ("max_query_error", "Maximum query error"),
              ("F", "Fit to the frozen target (own loss)"),
              ("eta_20", "Current Bellman residual (common ζ = 0.20)")]
    for ax, (key, title) in zip(axes.flat, panels):
        for mode, color, label in zip(MODES, ("#526377", "#c07822", "#007e78"), ("Plain", "Separate", "Paired")):
            values = np.array([[snap[key] for snap in curves[seed, mode]] for seed in SEEDS])
            ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=.13, linewidth=0)
            ax.plot(steps, np.median(values, axis=0), color=color, label=label, lw=1.25)
        if key == "action_gap":
            ax.axhline(2., lw=1., ls=":", color="black", label="True gap")
            ax.axhline(0., lw=.6, color="black")
            ax.set_yscale("symlog", linthresh=2.)
            ticks = [-100, -10, -2, 0, 2, 10, 100]
            ax.set_yticks(ticks, labels=[str(t) for t in ticks])
            ax.legend(ncol=2, fontsize=8, frameon=False)
        else:
            ax.set_yscale("log")
        if key == "max_query_error":
            ax.axhline(.025, lw=1., ls=":", color="black", label="0.025 threshold")
            ax.legend(handles=[ax.lines[-1]], fontsize=8, frameon=False)
        ax.set(title=title, xlim=(0, 15000))
        ax.set_xticks(np.arange(0, 15001, 3000))
        ax.grid(axis="y", alpha=.15)
    for ax in axes[1]:
        ax.set_xlabel("Adam updates")
    fig.savefig(root / "training.png", dpi=170)
    plt.close(fig)


def run(root):
    torch.set_num_threads(1)
    slots = selection(root)
    data = LoggedGraph.load(CASE / verify_case(CASE)["train_file"])
    graph = CertificateGraph(data.src, data.dst, data.costs, data.p_risk, data.goals, data.mu)
    scan = ActionScan(data)
    structure = read_json(CASE / "evaluation/structure.json")
    protocol = read_json(CASE / "evaluation/protocol.json")
    pair = structure["probe_edges"]
    support = BellmanSupport(data.n, data.src, data.dst, data.costs, data.goals)
    np.testing.assert_array_equal(support.pairs[0, 1:], sorted(data.dst[pair]))
    np.testing.assert_array_equal(graph.truth[0, data.dst[pair]], [126., 128.])
    assert data.e == 257 and len(support.pairs) == 1 and graph.covered.sum() == 255
    # Unit-cost propagation check starting from an independent zero table.
    tab = np.zeros_like(graph.truth)
    propagation = []
    for h in range(129):
        np.testing.assert_array_equal(tab, np.minimum(graph.truth, h))
        if h >= 125:
            propagation.append(dict(round=h, **graph.action(tab, 0, pair)))
        tab = scan(tab)
    old_slots = [s for s in read_json(BASELINE / "matrix.json")["runs"] if s["label"] in ("qrl", "qrl_tight", old.MAXIMUM)]
    a_slots, b_slots = (read_json(base / "matrix.json")["runs"] for base in (old.A_ROOT, B_ROOT))
    case_hash = file_hash(CASE / "manifest.json")
    assert all(case_hash == file_hash(base / "case/manifest.json") for base in (old.A_ROOT, B_ROOT))
    ordered = [dict(s, base=base) for base, group in ((BASELINE, old_slots), (old.A_ROOT, a_slots), (B_ROOT, b_slots))
               for s in group] + [dict(s, label=s["mode"], base=root) for s in slots]
    index = {(s["seed"], s["label"]): s for s in ordered}
    known = read_json(BASELINE.parent / "verification.json")["initialization_pairing"]
    hashes = {row["seed"]: row["distance_network_hash"] for row in known}
    _, order = np.unique(data.observations, axis=0, return_inverse=True)
    for candidate in read_json(root / "selection.json")["development"]:
        ck = torch.load(root / candidate["path"] / "checkpoint.pt", map_location="cpu", weights_only=False)
        values = ck["method"]["trace"][-1]["values"][:, order].astype(float)
        score = energy_now(values, scan, graph, support.pairs)["eta_20"]
        np.testing.assert_allclose(score, candidate["eta_20"], atol=1e-12, rtol=1e-12)
    rows, checks, curves = [], [], {}
    with TemporaryDirectory() as temp:
        for seed in SEEDS:
            streams = set()
            m = index[seed, old.MAXIMUM]
            original = torch.load(m["base"]/m["path"]/"checkpoint.pt", weights_only=False)["method"]["trace"][0]
            initial = np.asarray(original["values"])
            for label in ("qrl", "qrl_tight", old.MAXIMUM, old.A, old.B, *MODES):
                s = index[seed, label]
                path = s["base"] / s["path"]
                record = read_json(path / "run.json")
                assert record["status"] == record["evaluation_status"] == "completed" and not record["budget_changed"]
                assert record["seed"] == seed and record["task_manifest_hash"] == case_hash
                assert record["steps"] == record["gradient_evaluations"] == 15000 and record["parameters"] >= 8769
                assert (record["sampler_seed"], record["sampling"], record["batch_size"]) == (3001, "stratified", 512)
                assert record["query_samples"] == record["transition_samples"] == 7680000
                streams.add((record["edge_hash"], record["query_hash"]))
                row, ev = old.endpoint(graph, pair, protocol, s, path)
                values = np.array(ev["diagnostics"]["distance"]["goal_values"])[None, :]
                row.update(F=None, **energy_now(values, scan, graph, support.pairs))
                if label in MODES:
                    assert record["parameters"] == 8769
                    assert network_hash(create_method(PLUGIN, data, s["config"], seed)) == hashes[seed]
                    replay = reevaluate(path, Path(temp) / f"{label}_s{seed}.json")
                    assert plain(replay) == ev
                    curve = check_trace(path, label, order, scan, graph, pair, support.pairs, initial, ev)
                    curves[seed, label] = curve
                    row["F"] = curve[-1]["F"]
                    checks.append(dict(method=label, seed=seed, identical=True, checkpoint_sha256=file_hash(path / "checkpoint.pt")))
                rows.append(row)
            assert len(streams) == 1
    checks.extend(reload_endpoints(B_ROOT, b_slots, old_slots, plugins=(old.MAXIMUM, old.B)))
    checks.extend(reload_endpoints(old.A_ROOT, a_slots, []))
    assert len(rows) == len(checks) == 40 and len(curves) == 15
    old.write_rows(root / "endpoints.csv", rows)
    old.write_rows(root / "snapshots.csv", [dict(seed=s, method=m, **r) for (s, m), runs in curves.items() for r in runs])
    write_json(root / "verification.json", dict(checkpoints=checks, initial_network_sha256=hashes,
               common_sampler_hashes=True, unit_cost_propagation=propagation, snapshots=sum(map(len, curves.values()))))
    plot(root, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root.resolve())
