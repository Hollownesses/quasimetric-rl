"""Evaluate fixed six-node endpoints and replay the four paired historical controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import run
from diagnose import capacity_witness
from evaluate import analytic_reference, greedy_rollout, shortest_paths, span


def read(path):
    return json.loads(path.read_text())


def forward(state, config):
    model = run.shared.make_model()
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        obs = torch.tensor(config["observations"], dtype=torch.float32)
        return run.shared.distance_matrix(model(obs)).numpy()


def assess_group(root, config, group, initial, first_field, truth, threshold):
    name, method, query = group
    directory = root / name
    steps = config["updates"]
    checkpoint = torch.load(directory / "endpoint.pt", map_location="cpu", weights_only=True)
    training = read(directory / "training.json")
    assert checkpoint["step"] == steps and checkpoint["query"] == query and checkpoint["aggregation"] == method
    counters = [int(item["step"].item()) for item in checkpoint["optimizer"]["state"].values()]
    assert counters == [steps] * len(initial) == training["optimizer_steps"]
    assert training["initial_sha256"] == run.shared.state_hash(initial)
    assert training["final_sha256"] == run.shared.state_hash(checkpoint["model"])
    for key, old in initial.items():
        if key.endswith(".weight"):
            assert not torch.equal(checkpoint["model"][key], old)
    with np.load(directory / "trace.npz") as saved:
        np.testing.assert_array_equal(saved["step"], np.arange(steps + 1))
        assert saved["gradient_norms"].shape == (steps, len(initial)) and np.isfinite(saved["gradient_norms"]).all()
        raw = saved["distances"].astype(np.float64)
        recorded = saved["loss"]
    np.testing.assert_array_equal(first_field, raw[0])
    np.testing.assert_array_equal(forward(checkpoint["model"], config), raw[-1])
    assert np.isfinite(raw).all() and raw.min() >= 0. and not np.diagonal(raw, axis1=1, axis2=2).any()

    src, dst, costs = (np.asarray(config[key]) for key in ("src", "dst", "costs"))
    sources, goal = config["query_sources"], config["goal"]
    weights = np.asarray(config["queries"][query])
    relative = np.maximum(raw[:, src, dst] / costs - 1., 0.)
    if method == "scheme_a":
        alpha = 1. + np.linalg.norm(relative, axis=1)
    else:
        alpha = 1. + relative.max(axis=1)
    out = raw / alpha[:, None, None]
    values = out[:, sources, goal]
    errors = truth[sources, goal] - values
    nominal = float(truth[sources, goal] @ weights)
    score = values @ weights
    eta = nominal - score
    mae = np.abs(errors) @ weights
    max_error = np.abs(errors).max(axis=1)
    first_a, first_b = np.flatnonzero(src == 0)
    a, b = dst[[first_a, first_b]]
    immediate = costs[first_b] - costs[first_a]
    gap = immediate + out[:, b, goal] - out[:, a, goal]
    true_gap = float(immediate + truth[b, goal] - truth[a, goal])
    certificate = float(weights[sources.index(int(b))] * true_gap)
    if method == "scheme_a":
        loss, optimal_loss = -score, -nominal
    else:
        squared = relative ** 2
        risk = squared.mean(axis=1) if method == "mean" else squared.max(axis=1)
        loss = -(raw[:, sources, goal] @ weights) + config["penalty"] * risk
        optimal_loss = analytic_reference(config, query, method)["optimal_loss"]

    # Evaluate in float64 from the recorded float32 model outputs.
    action_residual = gap - true_gap - ((truth[a, goal] - out[:, a, goal]) - (truth[b, goal] - out[:, b, goal]))
    checks = dict(
        saved_loss_max_difference=float(np.max(np.abs(loss - recorded))),
        max_edge_violation=float(np.maximum(out[:, src, dst] - costs, 0.).max()),
        max_all_pairs_overestimate=float(np.maximum(out - truth, 0.).max()),
        max_raw_triangle_violation=float(np.max(raw[:, :, None, :] - raw[:, :, :, None] - raw[:, None, :, :])),
        weighted_error_identity_residual=float(np.max(np.abs(eta - mae))),
        action_identity_residual=float(np.max(np.abs(action_residual))),
    )
    assert max(checks.values()) < 2e-6 and (loss - optimal_loss).min() >= -2e-6
    rollout = greedy_rollout(config, out[-1])
    last = slice(-1000, None)
    return dict(
        name=name, method=method, query=query, source="new" if method == "scheme_a" else "179a6040",
        C_star=nominal, delivered_score=float(score[-1]), alpha=float(alpha[-1]),
        loss=float(loss[-1]), optimal_loss=optimal_loss, objective_gap=float(loss[-1] - optimal_loss),
        weighted_mae=float(mae[-1]), query_max_absolute_error=float(max_error[-1]), action_gap=float(gap[-1]),
        action_gap_truth=true_gap, raw_queries=raw[-1, sources, goal].tolist(), delivered_queries=values[-1].tolist(),
        underestimates=errors[-1].tolist(), relative_edge_excess=relative[-1].tolist(), rollout=rollout,
        correct_route=bool(rollout["reached_goal"] and rollout["cost"] == truth[0, goal] and gap[-1] > 0.),
        distance_pass=bool(max_error[-1] < threshold), sufficient_eta_threshold=certificate,
        last_1000=dict(max_query_error=span(max_error[last]), action_gap=span(gap[last]), alpha=span(alpha[last]),
                       correct_action_fraction=float(np.mean(gap[last] > 0.)),
                       distance_pass_fraction=float(np.mean(max_error[last] < threshold)),
                       alpha_one_fraction=float(np.mean(alpha[last] == 1.)),
                       sufficient_eta_fraction=float(np.mean(eta[last] < certificate))),
        checks=checks, endpoint_reload_identical=True, optimizer_steps=counters,
        final_parameter_sha256=training["final_sha256"],
    ), dict(alpha=alpha, action_gap=gap, max_query_error=max_error, weighted_mae=mae, objective_gap=loss - optimal_loss)


def plot(root, curves, threshold, true_gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    styles = [("mean", "Mean-square", "#747986"), ("max", "Calibrated max", "#b36112"),
              ("scheme_a", "Scheme A", "#006f78")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), sharex=True, sharey="row")
    for col, query in enumerate(("u_heavy", "v_heavy")):
        top, bottom = axes[:, col]
        top.set_title(("U-heavy queries", "V-heavy queries")[col], loc="left", weight="bold")
        for method, label, color in styles:
            curve = curves[f"{method}_{query}"]
            take = np.arange(0, len(curve["action_gap"]), 10)
            for ax, key in ((top, "max_query_error"), (bottom, "action_gap")):
                series = curve[key]
                ax.plot(take, series[take], label=label, color=color, lw=.85, alpha=.9)
                ax.plot(len(series) - 1, series[-1], "o", ms=4, color=color, clip_on=False)
        top.set_yscale("log")
        top.axhline(threshold, color="#263341", ls=":", lw=1.)
        bottom.axhline(0., color="#6b7280", lw=.7)
        bottom.axhline(true_gap, color="#263341", ls=":", lw=1.)
        bottom.set_xlabel("Adam updates")
        bottom.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k" if n else "0"))
        for ax in (top, bottom):
            ax.set_xlim(0, len(curve["action_gap"]) - 1)
            ax.grid(axis="y", alpha=.13)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Maximum query error")
    axes[1, 0].set_ylabel("Action cost gap  (Qb − Qa)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(root / "training.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=run.SHARED.parents[1] / "results/neural_calibrated_max_20261119")
    args = parser.parse_args()
    root, baseline = args.output, args.baseline
    config, old = (read(folder / "config.json") for folder in (root, baseline))
    completion = read(root / "completed.json")
    assert completion["actual_neural_updates"] == config["updates"] * len(config["groups"])
    assert config == run.CONFIG
    for key in old.keys() - {"groups", "penalty"}:
        assert config[key] == old[key], key
    started = read(root / "started.json")
    assert run.shared.sha256(root / "config.json") == started["config_sha256"]
    torch.set_num_threads(1)
    initial, old_initial = (torch.load(path / "initial.pt", map_location="cpu", weights_only=True)
                            for path in (root, baseline))
    assert run.shared.state_hash(initial) == started["initial_parameter_sha256"] == run.shared.state_hash(old_initial)
    first_field = forward(initial, config)
    truth = shortest_paths(config, np.asarray(config["costs"]))
    witness = capacity_witness(config["observations"], truth)
    assert witness["float64_all_pairs_max_error"] < 1e-12 and witness["float32_all_pairs_max_error"] < 1e-5
    threshold = config["max_query_error_threshold"]
    # If every raw distance is within eps of D, each positive edge excess is at most eps / c_e.
    eps = witness["float32_all_pairs_max_error"]
    excess_norm_bound = eps * np.linalg.norm(1. / np.asarray(config["costs"]))
    witness["normalized_float32_error_upper"] = float(eps + truth.max() * excess_norm_bound)
    assert witness["normalized_float32_error_upper"] < threshold
    archived = {group["name"]: group for group in read(baseline / "evaluation.json")["groups"]}
    rows, curves = [], {}
    for folder, cfg in ((baseline, old), (root, config)):
        for group in cfg["groups"]:
            row, metrics = assess_group(folder, cfg, group, initial, first_field, truth, threshold)
            if folder == baseline:
                previous = archived[row["name"]]
                for key in ("alpha", "action_gap", "query_max_absolute_error", "loss", "objective_gap"):
                    np.testing.assert_allclose(row[key], previous[key], rtol=0, atol=1e-12)
                assert row["rollout"] == previous["rollout"]
            else:
                np.savez_compressed(folder / row["name"] / "evaluated_trace.npz", **metrics)
            rows.append(row)
            curves[row["name"]] = metrics
    fresh = [r for r in rows if r["method"] == "scheme_a"]
    evaluation = dict(groups=rows, new_neural_updates=completion["actual_neural_updates"],
                      truth_queries=truth[config["query_sources"], config["goal"]].tolist(),
                      shared_initial_sha256=started["initial_parameter_sha256"], archived_controls_replayed=len(archived),
                      capacity_witness=witness, both_routes_pass=all(r["correct_route"] for r in fresh),
                      both_distance_thresholds_pass=all(r["distance_pass"] for r in fresh))
    (root / "evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n")
    columns = ["name", "source", "alpha", "weighted_mae", "query_max_absolute_error", "action_gap", "route_cost",
               "objective_gap", "last_1000_correct_action_fraction", "last_1000_distance_pass_fraction"]
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            record = {key: row[key] for key in columns if key in row}
            record.update(route_cost=row["rollout"]["cost"],
                          last_1000_correct_action_fraction=row["last_1000"]["correct_action_fraction"],
                          last_1000_distance_pass_fraction=row["last_1000"]["distance_pass_fraction"])
            writer.writerow(record)
    plot(root, curves, threshold, fresh[0]["action_gap_truth"])
    print(json.dumps({r["name"]: [r["rollout"]["cost"], r["query_max_absolute_error"], r["objective_gap"]]
                      for r in fresh}, indent=2))


if __name__ == "__main__":
    main()
