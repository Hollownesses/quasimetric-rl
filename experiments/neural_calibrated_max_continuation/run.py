"""Paired continuations of the two six-node max-slack Adam endpoints."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch


BASE_CODE = Path(__file__).resolve().parents[1] / "neural_calibrated_max"
sys.path.insert(0, str(BASE_CODE))
from train import CONFIG, distance_matrix, local_objective, make_model, sha256, state_hash, write_json


BASE_STEPS = 10000
EXTRA_STEPS = 10000
RAMP_STEPS = 8000
LOW_RATE = 1e-5
TAIL_STEPS = 1000
TOLERANCE = .025
QUERIES = ("u_heavy", "v_heavy")
ARMS = ("fixed", "decay")


def base_name(query):
    return f"max_{query}"


def rates(arm):
    start = CONFIG["learning_rate"]
    if arm == "fixed":
        return np.full(EXTRA_STEPS, start)
    phase = np.minimum(np.arange(EXTRA_STEPS) / (RAMP_STEPS - 1), 1.)
    return LOW_RATE + (start - LOW_RATE) * (.5 + .5 * np.cos(np.pi * phase))


def load_torch(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_steps(optimizer_state, steps):
    states = list(optimizer_state["state"].values())
    assert len(states) == 6
    assert all(int(state["step"].item()) == steps for state in states)
    assert all(torch.isfinite(state[key]).all() for state in states for key in ("exp_avg", "exp_avg_sq"))


def source_identity(baseline):
    assert json.loads((baseline / "config.json").read_text()) == CONFIG
    recorded = json.loads((baseline / "started.json").read_text())["source_sha256"]
    assert all(sha256(BASE_CODE / name) == recorded[name] for name in ("train.py", "evaluate.py"))
    inputs = ["config.json", "started.json", "completed.json"]
    inputs += [f"{base_name(query)}/{name}" for query in QUERIES for name in ("endpoint.pt", "trace.npz")]
    hashes = {name: sha256(baseline / name) for name in inputs}
    manifest = baseline / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())["files"]
        assert all(digest == saved[name] for name, digest in hashes.items())
    return hashes


def continue_run(baseline, output, query, arm):
    original = baseline / base_name(query)
    destination = output / f"{base_name(query)}_{arm}"
    destination.mkdir()
    # Load fresh state in each branch because Adam mutates the moment tensors.
    checkpoint = load_torch(original / "endpoint.pt")
    assert (checkpoint["step"], checkpoint["aggregation"], checkpoint["query"]) == (BASE_STEPS, "max", query)
    check_steps(checkpoint["optimizer"], BASE_STEPS)
    model = make_model()
    model.load_state_dict(checkpoint["model"])
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"], foreach=False)
    optimizer.load_state_dict(checkpoint["optimizer"])
    assert len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert group["lr"] == CONFIG["learning_rate"]
    assert group["betas"] == tuple(CONFIG["betas"])
    assert group["eps"] == CONFIG["epsilon"] and group["weight_decay"] == CONFIG["weight_decay"]
    assert group["foreach"] is False
    initial_hash = state_hash(model.state_dict())

    observations = torch.tensor(CONFIG["observations"], dtype=torch.float32)
    src, dst = torch.tensor(CONFIG["src"]), torch.tensor(CONFIG["dst"])
    costs = torch.tensor(CONFIG["costs"], dtype=torch.float32)
    sources = torch.tensor(CONFIG["query_sources"])
    weights = torch.tensor(CONFIG["queries"][query], dtype=torch.float32)
    steps = BASE_STEPS + np.arange(EXTRA_STEPS + 1)
    learning_rates = rates(arm)
    distances = np.empty((len(steps), len(observations), len(observations)), dtype=np.float32)
    losses = np.empty(len(steps), dtype=np.float64)
    with np.load(original / "trace.npz") as trace:
        assert int(trace["step"][-1]) == BASE_STEPS
        original_field, original_loss = trace["distances"][-1], trace["loss"][-1]
    begin = time.monotonic()
    for offset, step in enumerate(steps):
        optimizer.zero_grad(set_to_none=True)
        field = distance_matrix(model(observations))
        loss = local_objective(field, src, dst, costs, sources, CONFIG["goal"], weights, "max")
        distances[offset] = field.detach().numpy()
        losses[offset] = loss.detach().item()
        if not np.isfinite(losses[offset]):
            raise FloatingPointError(f"Nonfinite loss in {destination.name} at step {step}")
        if offset == 0:
            assert np.array_equal(distances[0], original_field)
            assert losses[0] == original_loss
        if offset % 2000 == 0:
            print(f"{destination.name}  step={step}  loss={losses[offset]:.9f}", flush=True)
        if offset == EXTRA_STEPS:
            break
        group["lr"] = float(learning_rates[offset])
        loss.backward()
        optimizer.step()

    optimizer_state = optimizer.state_dict()
    check_steps(optimizer_state, BASE_STEPS + EXTRA_STEPS)
    torch.save({"model": model.state_dict(), "optimizer": optimizer_state,
                "step": BASE_STEPS + EXTRA_STEPS, "aggregation": "max", "query": query, "arm": arm},
               destination / "endpoint.pt")
    np.savez_compressed(destination / "trace.npz", step=steps, distances=distances,
                        loss=losses, lr_by_update=learning_rates)
    return {
        "name": destination.name, "query": query, "arm": arm, "initial_param_hash": initial_hash,
        "source_checkpoint_sha256": sha256(original / "endpoint.pt"),
        "final_param_hash": state_hash(model.state_dict()),
        "initial_step": BASE_STEPS, "final_step": BASE_STEPS + EXTRA_STEPS,
        "additional_updates": EXTRA_STEPS, "seconds": time.monotonic() - begin,
    }


def train(baseline, output):
    inputs = source_identity(baseline)
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CONFIG["seed"])
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), output / "source.py")
    write_json(output / "protocol.json", {
        "baseline": str(baseline.resolve()), "source_hashes": inputs,
        "config": CONFIG, "queries": QUERIES, "arms": ARMS,
        "initial_step": BASE_STEPS, "additional_updates_per_arm": EXTRA_STEPS,
        "ramp_steps": RAMP_STEPS, "final_rate": LOW_RATE,
        "decay": "cosine from 1e-3 to 1e-5 over 8000 updates, then hold for 2000 updates",
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "primary_error_tolerance": TOLERANCE, "tail_steps": TAIL_STEPS,
        "stable_pass": "all final 1000 steps have calibrated max query error < 0.025",
        "resume_model_and_adam": True, "oracle_in_training": False,
    })
    runs = [continue_run(baseline, output, query, arm) for query in QUERIES for arm in ARMS]
    for fixed, decay in zip(runs[::2], runs[1::2]):
        assert fixed["initial_param_hash"] == decay["initial_param_hash"]
        assert fixed["source_checkpoint_sha256"] == decay["source_checkpoint_sha256"]
    assert source_identity(baseline) == inputs
    write_json(output / "completed.json", {
        "runs": runs, "total_additional_updates": sum(run["additional_updates"] for run in runs),
    })


def measure(metrics, steps):
    distance_error = metrics["query_max_absolute_error"]
    gap = metrics["objective_gap"]
    last = slice(-TAIL_STEPS, None)
    tail_error = distance_error[last]
    return {
        "step": int(steps[-1]), "alpha": float(metrics["alpha"][-1]),
        "objective_gap": float(gap[-1]),
        "geometry_gap": float(metrics["geometry_gap"][-1]),
        "scale_gap": float(metrics["scale_gap"][-1]),
        "query_max_absolute_error": float(distance_error[-1]),
        "query_signed_underestimates": metrics["query_signed_underestimate"][-1].tolist(),
        "endpoint_pass": bool(distance_error[-1] < TOLERANCE),
        "tail": {
            "first_step": int(steps[last][0]), "last_step": int(steps[-1]),
            "error_median": float(np.median(tail_error)),
            "error_p95": float(np.quantile(tail_error, .95)),
            "error_max": float(np.max(tail_error)),
            "distance_pass_fraction": float(np.mean(tail_error < TOLERANCE)),
            "stable_pass": bool(np.all(tail_error < TOLERANCE)),
            "objective_gap_mean": float(np.mean(gap[last])),
            "objective_gap_p95": float(np.quantile(gap[last], .95)),
            "objective_gap_max": float(np.max(gap[last])),
            "geometry_gap_mean": float(np.mean(metrics["geometry_gap"][last])),
            "scale_gap_mean": float(np.mean(metrics["scale_gap"][last])),
            "worst_edge_switches": int(np.count_nonzero(np.diff(metrics["worst_edge"][last]))),
        },
    }


def plot(output, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    keys = ("query_max_absolute_error", "objective_gap")
    titles = ("Max calibrated distance error", "Gap to analytic optimum")
    colors = {"baseline": "#687386", "fixed": "#b75d26", "decay": "#175b96"}
    labels = {"baseline": "Original run", "fixed": "Fixed LR", "decay": "Decayed LR"}
    for col, query in enumerate(QUERIES):
        for row, (key, title) in enumerate(zip(keys, titles)):
            ax = axes[row, col]
            for arm, color in colors.items():
                steps, metrics = curves[query, arm]
                selected = np.arange(max(0, len(steps) - 2001) if arm == "baseline" else 0, len(steps))
                values = np.maximum(1e-9, metrics[key])
                ax.semilogy(steps[selected[::5]], values[selected[::5]], color=color, alpha=.16, linewidth=.55)
                end = selected[1:].reshape(-1, 1000)
                ax.semilogy(steps[end[:, -1]], np.quantile(values[end], .95, axis=1),
                            color=color, marker="o", markersize=2.5, label=labels[arm])
            if row == 0:
                ax.axhline(TOLERANCE, color="#282828", linestyle="--", linewidth=.7, label="0.025 tolerance")
            ax.axvline(BASE_STEPS, color="#282828", linestyle=":", linewidth=.8)
            ax.axvline(BASE_STEPS + RAMP_STEPS, color="#175b96", linestyle=":", linewidth=.8)
            ax.set_title(f"{query[0].upper()}-heavy  |  {title}")
            ax.set_xlabel("Adam updates")
            ax.grid(alpha=.14)
            if row == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Six-node continuation  |  Lines and dots show 1,000-step 95th percentiles")
    fig.savefig(output / "continuation.png", dpi=170)
    plt.close(fig)


def evaluate(baseline, output):
    from evaluate import analytic_reference, greedy_rollout, shortest_paths, trajectory

    completed = json.loads((output / "completed.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    assert completed["total_additional_updates"] == 40000
    assert source_identity(baseline) == protocol["source_hashes"]
    assert not (output / "evaluation.json").exists()
    torch.set_num_threads(CONFIG["threads"])
    truth = shortest_paths(CONFIG, np.asarray(CONFIG["costs"]))
    observations = torch.tensor(CONFIG["observations"], dtype=torch.float32)
    curves, summaries = {}, []
    for query in QUERIES:
        reference = analytic_reference(CONFIG, query, "max")
        for arm in ("baseline", *ARMS):
            directory = (baseline / base_name(query) if arm == "baseline"
                         else output / f"{base_name(query)}_{arm}")
            with np.load(directory / "trace.npz") as trace:
                steps, fields, losses = trace["step"], trace["distances"], trace["loss"]
                if arm != "baseline":
                    assert np.array_equal(trace["lr_by_update"], rates(arm))
            expected_steps = (np.arange(BASE_STEPS + 1) if arm == "baseline"
                              else BASE_STEPS + np.arange(EXTRA_STEPS + 1))
            assert np.array_equal(steps, expected_steps)
            metrics = trajectory(CONFIG, fields.astype(np.float64), query, "max", reference, truth)
            assert np.max(np.abs(metrics["gap_identity_residual"])) < 1e-12
            assert np.max(np.abs(metrics["loss"] - losses)) < 2e-6
            assert np.min(metrics["query_signed_underestimate"]) > -2e-6
            assert np.min(metrics["objective_gap"]) > -2e-6
            if arm != "baseline":
                checkpoint = load_torch(directory / "endpoint.pt")
                assert checkpoint["step"] == BASE_STEPS + EXTRA_STEPS
                check_steps(checkpoint["optimizer"], checkpoint["step"])
                model = make_model()
                model.load_state_dict(checkpoint["model"])
                with torch.no_grad():
                    assert np.array_equal(distance_matrix(model(observations)).numpy(), fields[-1])
                assert np.array_equal(fields[0], baseline_field)
                np.savez_compressed(directory / "evaluated_trace.npz", step=steps, **metrics)
            else:
                baseline_field = fields[-1]
            row = measure(metrics, steps)
            # The distance and objective metrics above are computed before action readout.
            calibrated = fields[-1].astype(np.float64) / row["alpha"]
            row.update(query=query, arm=arm, optimal_loss=reference["optimal_loss"],
                       alpha_star=reference["alpha"], action_gap=float(metrics["action_gap"][-1]),
                       rollout=greedy_rollout(CONFIG, calibrated))
            summaries.append(row)
            curves[query, arm] = steps, metrics

    plot(output, curves)
    write_json(output / "evaluation.json", {"rows": summaries})
    for row in summaries:
        tail = row["tail"]
        print(f"{row['query']:8s} {row['arm']:8s} step={row['step']} "
              f"gap={row['objective_gap']:.8f} error={row['query_max_absolute_error']:.6f} "
              f"tail_p95={tail['error_p95']:.6f} tail_pass={tail['distance_pass_fraction']:.1%} "
              f"route_cost={row['rollout']['cost']:g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "train":
        train(args.baseline, args.output)
    else:
        evaluate(args.baseline, args.output)


if __name__ == "__main__":
    main()
