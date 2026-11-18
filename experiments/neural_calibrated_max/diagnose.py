"""Post-training capacity certificate and analysis of saved trajectories only.

No optimizer, gradient update, checkpoint selection or new training run.
The constructed oracle-dependent interpolants are evaluation witnesses only.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from evaluate import shortest_paths
from train import distance_matrix, make_model, sha256, write_json


def capacity_witness(observations, target):
    """Interpolate six directed-distance coordinates with five ReLU hinges."""
    projection = np.asarray(observations) @ np.array([1., .1])
    order = np.argsort(projection)
    knots = projection[order]
    assert np.min(np.diff(knots)) > 0
    values = target[order]
    slopes = np.diff(values, axis=0) / np.diff(knots)[:, None]
    coefficients = np.vstack([slopes[0], np.diff(slopes, axis=0)])
    model = make_model().double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model[0].weight[:5] = torch.tensor([[1., .1]] * 5, dtype=torch.float64)
        model[0].bias[:5] = torch.tensor(-knots[:-1], dtype=torch.float64)
        model[2].weight[:5, :5] = torch.eye(5, dtype=torch.float64)
        model[4].weight[:6, :5] = torch.tensor(coefficients.T, dtype=torch.float64)
        model[4].bias[:6] = torch.tensor(values[0], dtype=torch.float64)
        actual = distance_matrix(model(torch.tensor(observations, dtype=torch.float64))).numpy()
        model.float()
        actual32 = distance_matrix(model(torch.tensor(observations, dtype=torch.float32))).numpy()
    return {"float64_all_pairs_max_error": float(np.max(np.abs(actual - target))),
            "float32_all_pairs_max_error": float(np.max(np.abs(actual32 - target))),
            "distinct_projection_values": knots.tolist(),
            "training_updates": 0, "used_for_training_or_selection": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output
    config = json.loads((root / "config.json").read_text())
    results = json.loads((root / "evaluation.json").read_text())
    torch.set_num_threads(1)
    costs = np.asarray(config["costs"])
    rows = []
    for result in results["groups"]:
        name = result["name"]
        ref = result["reference"]
        if result["aggregation"] == "max":
            target = ref["alpha"] * shortest_paths(config, costs)
        else:
            inflation = costs ** 2 * ref["flow"] / (2 * config["penalty"] * np.asarray(config["edge_probability"]))
            target = shortest_paths(config, costs + inflation)
        witness = capacity_witness(config["observations"], target)
        assert witness["float64_all_pairs_max_error"] < 1e-12
        assert witness["float32_all_pairs_max_error"] < 1e-5
        saved = np.load(root / name / "trace.npz")
        row = {"name": name, "capacity_witness": witness,
               "edge_feature_switches_last1000": np.count_nonzero(
                   np.diff(saved["edge_feature_argmax"][-1000:], axis=0), axis=0).tolist()}
        if result["aggregation"] == "max":
            metrics = np.load(root / name / "evaluated_trace.npz")
            risk = metrics["relative_edge_slack"][-1000:] ** 2
            maximizers = risk == risk.max(1, keepdims=True)
            empirical = (maximizers / maximizers.sum(1, keepdims=True)).mean(0)
            qstar = costs * ref["flow"] / ref["nominal_query_cost"]
            row.update(
                empirical_maximizer_distribution=empirical.tolist(),
                optimal_subgradient_distribution=qstar.tolist(),
                max_distribution_l1_distance=float(np.abs(empirical - qstar).sum()),
                geometry_fraction_of_endpoint_gap=result["geometry_gap"] / result["objective_gap"],
                exact_tied_maximum_iterates=int(np.sum(maximizers.sum(1) > 1)),
            )
        rows.append(row)
    destination = root / "source" / Path(__file__).name
    shutil.copy2(Path(__file__), destination)
    write_json(root / "diagnostics.json", {
        "phase": "post-training read-only diagnostic", "additional_training_updates": 0,
        "diagnostic_code_sha256": sha256(destination), "groups": rows,
        "note": "The oracle interpolants certify representation capacity; they never enter the four trained networks.",
    })
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
