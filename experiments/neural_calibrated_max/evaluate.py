"""Read-only evaluation of the four completed neural runs.

Shortest paths and analytic optima occur only in this process, after training.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train import CONFIG, distance_matrix, make_model, sha256, state_hash, write_json


def shortest_paths(config, costs):
    field = np.full((len(config["nodes"]), len(config["nodes"])), np.inf)
    np.fill_diagonal(field, 0.)
    field[config["src"], config["dst"]] = costs
    for node in range(len(field)):
        field = np.minimum(field, field[:, node, None] + field[None, node, :])
    return field


def analytic_reference(config, query_name, aggregation):
    """Closed one-dimensional flow problem, independently checked in primal."""
    mu = np.asarray(config["queries"][query_name], dtype=float)
    costs = np.asarray(config["costs"], dtype=float)
    probability = np.asarray(config["edge_probability"], dtype=float)
    lam = config["penalty"]
    truth = shortest_paths(config, costs)
    true_values = truth[config["query_sources"], config["goal"]]
    nominal = float(mu @ true_values)
    if aggregation == "max":
        scale = 1 + nominal / (2 * lam)
        raw = scale * truth
        optimal_score = nominal + nominal ** 2 / (4 * lam)
        flow = np.array([mu[0], mu[0] + mu[1], mu[0] + mu[1] + mu[2],
                         0., mu[3], mu[3] + mu[4], 0.])
        split = 1.
    else:
        # t is the fraction of s-demand using s->a. No positive-cost cycles.
        r, ma, mu_u, mb, mv = mu
        f0 = np.array([0., ma, ma + mu_u, r, r + mb, r + mb + mv, 0.])
        direction = r * np.array([1., 1., 1., -1., -1., -1., 0.])
        curvature = np.sum(costs ** 2 * direction ** 2 / (2 * lam * probability))
        slope0 = costs @ direction + np.sum(costs ** 2 * f0 * direction / (2 * lam * probability))
        split = float(np.clip(-slope0 / curvature, 0., 1.))
        flow = f0 + split * direction
        inflation = costs ** 2 * flow / (2 * lam * probability)
        raw = shortest_paths(config, costs + inflation)
        scale = max(1., np.max(raw[config["src"], config["dst"]] / costs))
        optimal_score = costs @ flow + np.sum(costs ** 2 * flow ** 2 / (4 * lam * probability))
    relative = np.maximum(raw[config["src"], config["dst"]] / costs - 1, 0)
    risk = np.max(relative ** 2) if aggregation == "max" else np.mean(relative ** 2)
    primal_score = mu @ raw[config["query_sources"], config["goal"]] - lam * risk
    assert abs(primal_score - optimal_score) < 1e-12
    calibrated = raw / scale
    return {
        "nominal_query_cost": nominal, "optimal_loss": float(-optimal_score),
        "optimal_score": float(optimal_score), "alpha": float(scale),
        "source_flow_fraction_a": split, "flow": flow.tolist(),
        "raw_queries": raw[config["query_sources"], config["goal"]].tolist(),
        "calibrated_queries": calibrated[config["query_sources"], config["goal"]].tolist(),
        "calibrated_action_gap": float(calibrated[3, 5] - calibrated[1, 5]),
        "primal_dual_absolute_difference": float(abs(primal_score - optimal_score)),
    }


def trajectory(config, field, query_name, aggregation, reference, truth):
    mu = np.asarray(config["queries"][query_name], dtype=float)
    costs = np.asarray(config["costs"], dtype=float)
    relative = np.maximum(field[:, config["src"], config["dst"]] / costs - 1., 0.)
    alpha = 1. + relative.max(1)
    values = field[:, config["query_sources"], config["goal"]]
    calibrated = values / alpha[:, None]
    true_values = truth[config["query_sources"], config["goal"]]
    error = true_values[None, :] - calibrated
    squared = relative ** 2
    risk = squared.mean(1) if aggregation == "mean" else squared.max(1)
    loss = -(values @ mu) + config["penalty"] * risk
    output = {
        "alpha": alpha, "loss": loss, "objective_gap": loss - reference["optimal_loss"],
        "calibrated_queries": calibrated, "query_signed_underestimate": error,
        "query_max_absolute_error": np.max(np.abs(error), axis=1),
        "own_optimum_query_max_error": np.max(np.abs(calibrated - reference["calibrated_queries"]), axis=1),
        "action_gap": calibrated[:, 3] - calibrated[:, 1],
        "relative_edge_slack": relative, "worst_edge": np.argmax(relative, axis=1),
    }
    if aggregation == "max":
        output["geometry_gap"] = alpha * (error @ mu)
        output["scale_gap"] = config["penalty"] * (alpha - reference["alpha"]) ** 2
        output["gap_identity_residual"] = output["objective_gap"] - output["geometry_gap"] - output["scale_gap"]
    return output


def greedy_rollout(config, calibrated):
    state, goal = 0, config["goal"]
    nodes, edges, cost = [state], [], 0.
    for _ in range(2 * len(config["nodes"])):
        if state == goal:
            return {"reached_goal": True, "nodes": [config["nodes"][s] for s in nodes],
                    "edges": edges, "cost": cost}
        outgoing = [e for e, s in enumerate(config["src"]) if s == state]
        # Deterministic first-index tie rule; final strict gaps are reported.
        edge = min(outgoing, key=lambda e: config["costs"][e] + calibrated[config["dst"][e], goal])
        state = config["dst"][edge]
        cost += config["costs"][edge]
        nodes.append(state)
        edges.append(edge)
    raise AssertionError("Greedy rollout did not reach goal")


def span(values):
    return {"min": float(np.min(values)), "max": float(np.max(values)),
            "mean": float(np.mean(values)), "std": float(np.std(values))}


def plot(output, all_metrics, references):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"mean_u_heavy": "#ad5d0b", "mean_v_heavy": "#dfb45b",
              "max_u_heavy": "#116a9e", "max_v_heavy": "#53a9c5"}
    labels = {name: name.replace("_", " ") for name in all_metrics}
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), constrained_layout=True)
    for name, metrics in all_metrics.items():
        x = np.arange(len(metrics["alpha"]))
        take = np.r_[np.arange(0, len(x), 10), len(x) - 1]
        style = dict(color=colors[name], label=labels[name], linewidth=.85, alpha=.8)
        axes[0, 0].semilogy(x[take], np.maximum(metrics["objective_gap"][take], 1e-10), **style)
        axes[0, 1].plot(x[take], metrics["action_gap"][take], **style)
        axes[1, 0].semilogy(x[take], np.maximum(metrics["query_max_absolute_error"][take], 1e-8), **style)
        axes[1, 1].plot(x[take], metrics["alpha"][take], **style)
        axes[1, 1].axhline(references[name]["alpha"], color=colors[name], linestyle=":", linewidth=.7)
    axes[0, 0].set_title("Objective gap to each objective's analytic optimum")
    axes[0, 1].set_title("Calibrated action gap: Q_b - Q_a")
    axes[0, 1].axhline(0, color="black", linewidth=.7)
    axes[0, 1].axhline(.25, color="black", linestyle=":", linewidth=.7, label="true gap = 0.25")
    axes[1, 0].set_title("Maximum calibrated query error vs. true distance")
    axes[1, 0].axhline(.025, color="black", linestyle=":", linewidth=.8, label="threshold = 0.025")
    axes[1, 1].set_title("Scale alpha (dotted: analytic optimum)")
    for column, name in enumerate(("max_u_heavy", "max_v_heavy")):
        metrics = all_metrics[name]
        x = np.arange(len(metrics["alpha"]))[-1000:]
        for key, color in (("objective_gap", "black"), ("geometry_gap", "#116a9e"), ("scale_gap", "#ad5d0b")):
            axes[2, column].semilogy(x, np.maximum(metrics[key][-1000:], 1e-12),
                                      color=color, linewidth=.6, alpha=.8, label=key.replace("_", " "))
        axes[2, column].set_title(name.replace("_", " ") + ": final 1000 updates")
    for ax in axes.flat:
        ax.set_xlabel("Adam updates")
        ax.grid(alpha=.15)
        ax.legend(fontsize=7)
    fig.suptitle("One shared initialization; four fixed 10,000-update endpoints\nFull-batch unsmoothed objectives; first four panels display every tenth iterate", fontsize=12)
    fig.savefig(output / "training.png", dpi=180)
    fig.savefig(output / "training.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Completed training directory")
    args = parser.parse_args()
    root = args.output
    assert (root / "completed.json").exists(), "All four training runs must finish before evaluation"
    assert not (root / "evaluation.json").exists(), "Evaluation results are never overwritten"
    config = json.loads((root / "config.json").read_text())
    assert config == CONFIG
    started = json.loads((root / "started.json").read_text())
    assert sha256(root / "config.json") == started["config_sha256"]
    for name, digest in started["source_sha256"].items():
        assert sha256(root / "source" / name) == digest
    torch.set_num_threads(1)
    initial = torch.load(root / "initial.pt", map_location="cpu", weights_only=True)
    assert state_hash(initial) == started["initial_parameter_sha256"]
    truth = shortest_paths(config, np.asarray(config["costs"]))
    all_metrics, references, rows = {}, {}, []
    initial_distances = []
    for name, aggregation, query_name in config["groups"]:
        directory = root / name
        saved = np.load(directory / "trace.npz")
        field = saved["distances"].astype(float)
        assert np.array_equal(saved["step"], np.arange(config["updates"] + 1))
        assert np.isfinite(field).all()
        initial_distances.append(field[0])
        reference = analytic_reference(config, query_name, aggregation)
        metrics = trajectory(config, field, query_name, aggregation, reference, truth)
        references[name], all_metrics[name] = reference, metrics
        assert np.max(np.abs(metrics["loss"] - saved["loss"])) < 2e-6
        assert np.min(metrics["objective_gap"]) > -2e-6
        checkpoint = torch.load(directory / "endpoint.pt", map_location="cpu", weights_only=True)
        model = make_model()
        model.load_state_dict(checkpoint["model"])
        with torch.no_grad():
            reloaded = distance_matrix(model(torch.tensor(config["observations"], dtype=torch.float32))).numpy()
        assert np.array_equal(reloaded, saved["distances"][-1])
        audit = json.loads((directory / "training.json").read_text())
        assert state_hash(checkpoint["model"]) == audit["final_sha256"]
        assert audit["initial_sha256"] == started["initial_parameter_sha256"]
        assert audit["optimizer_steps"] == [config["updates"]] * 6
        for index in (0, 2, 4):
            assert audit["parameter_change_l2"][f"{index}.weight"] > 0
        triangle_violation = np.max(field[:, :, None, :] - field[:, :, :, None] - field[:, None, :, :])
        assert triangle_violation < 2e-6
        assert np.min(field) >= 0 and np.max(np.abs(np.diagonal(field, axis1=1, axis2=2))) == 0
        alpha = metrics["alpha"][-1]
        calibrated = field[-1] / alpha
        rollout = greedy_rollout(config, calibrated)
        end = {key: float(metrics[key][-1]) for key in (
            "alpha", "loss", "objective_gap", "action_gap", "query_max_absolute_error",
            "own_optimum_query_max_error")}
        desired_sign = -1 if name == "mean_u_heavy" else 1
        last = slice(-1000, None)
        last_stats = {key: span(metrics[key][last]) for key in (
            "alpha", "objective_gap", "action_gap", "query_max_absolute_error")}
        last_stats["correct_action_fraction"] = float(np.mean(metrics["action_gap"][last] > 0))
        last_stats["desired_sign_fraction"] = float(np.mean(desired_sign * metrics["action_gap"][last] > 0))
        last_stats["query_error_below_0025_fraction"] = float(np.mean(metrics["query_max_absolute_error"][last] < .025))
        last_stats["worst_edge_switches"] = int(np.count_nonzero(np.diff(metrics["worst_edge"][last])))
        last_stats["worst_edge_frequency"] = np.bincount(metrics["worst_edge"][last], minlength=7).tolist()
        last_stats["mean_gradient_norm_by_parameter"] = saved["gradient_norms"][-1000:].mean(0).tolist()
        row = {
            "name": name, "aggregation": aggregation, "query": query_name,
            **end, "reference": reference, "rollout": rollout,
            "raw_query_distances": field[-1, config["query_sources"], config["goal"]].tolist(),
            "calibrated_query_distances": metrics["calibrated_queries"][-1].tolist(),
            "query_signed_underestimates": metrics["query_signed_underestimate"][-1].tolist(),
            "relative_edge_slacks": metrics["relative_edge_slack"][-1].tolist(),
            "fixed_endpoint_decision_pass": bool(desired_sign * end["action_gap"] > 0),
            "fixed_endpoint_error_below_0025": bool(end["query_max_absolute_error"] < .025),
            "last_1000": last_stats,
            "max_triangle_violation_all_steps": float(triangle_violation),
            "max_calibrated_edge_violation_endpoint": float(np.max(calibrated[config["src"], config["dst"]] - config["costs"])),
            "endpoint_reload_identical": True,
            "parameter_change_l2": audit["parameter_change_l2"],
        }
        if aggregation == "max":
            row["geometry_gap"] = float(metrics["geometry_gap"][-1])
            row["scale_gap"] = float(metrics["scale_gap"][-1])
            row["gap_identity_max_residual_all_steps"] = float(np.max(np.abs(metrics["gap_identity_residual"])))
            assert row["gap_identity_max_residual_all_steps"] < 1e-12
            row["last_1000"]["geometry_gap"] = span(metrics["geometry_gap"][last])
            row["last_1000"]["scale_gap"] = span(metrics["scale_gap"][last])
        snapshots = []
        for step in (0, 100, 1000, 2000, 5000, 8000, 9000, 9500, 9900, 10000):
            point = {key: float(metrics[key][step]) for key in (
                "alpha", "objective_gap", "action_gap", "query_max_absolute_error")}
            point["step"] = step
            if aggregation == "max":
                point.update(geometry_gap=float(metrics["geometry_gap"][step]),
                             scale_gap=float(metrics["scale_gap"][step]))
            snapshots.append(point)
        row["fixed_trace_snapshots"] = snapshots
        rows.append(row)
        np.savez_compressed(directory / "evaluated_trace.npz", **metrics)
        with (directory / "evaluated_trace.csv").open("x", newline="") as handle:
            columns = ["step", "alpha", "loss", "objective_gap", "action_gap", "query_max_absolute_error"]
            if aggregation == "max":
                columns += ["geometry_gap", "scale_gap"]
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for step in range(len(field)):
                writer.writerow({key: step if key == "step" else float(metrics[key][step]) for key in columns})
    assert all(np.array_equal(initial_distances[0], field) for field in initial_distances)
    expected = [-.175310, .652343, .25, .25]
    assert all(abs(row["reference"]["calibrated_action_gap"] - value) < 5e-7 for row, value in zip(rows, expected))
    acceptance = {
        "mean_paired_sign_reversal": bool(rows[0]["action_gap"] < 0 < rows[1]["action_gap"]),
        "max_both_route_cost_3": all(row["rollout"]["cost"] == 3. for row in rows[2:]),
        "max_both_query_error_below_0025": all(row["fixed_endpoint_error_below_0025"] for row in rows[2:]),
    }
    acceptance["all_pass"] = all(acceptance.values())
    evaluation = {"groups": rows, "acceptance": acceptance,
                  "truth_queries": truth[config["query_sources"], config["goal"]].tolist(),
                  "updates": 40000, "shared_initialization_verified": True,
                  "oracle_used_only_after_all_training": True}
    write_json(root / "evaluation.json", evaluation)
    with (root / "summary.csv").open("x", newline="") as handle:
        columns = ["name", "alpha", "query_max_absolute_error", "action_gap", "route_cost",
                   "loss", "optimal_loss", "objective_gap", "geometry_gap", "scale_gap"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key, "") for key in columns}
            record.update(route_cost=row["rollout"]["cost"], optimal_loss=row["reference"]["optimal_loss"])
            writer.writerow(record)
    plot(root, all_metrics, references)
    print(json.dumps({"acceptance": acceptance, "endpoints": [
        {key: row[key] for key in ("name", "alpha", "query_max_absolute_error", "action_gap", "objective_gap")}
        for row in rows]}, indent=2))


if __name__ == "__main__":
    main()
