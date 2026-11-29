"""Four fixed-budget neural runs; no path solver, value labels or action labels.

Run evaluation separately, after all four endpoints have been written.
"""
import argparse
import copy
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn


CONFIG = {
    "nodes": ["s", "a", "u", "b", "v", "g"],
    "observations": [[0., 0.], [1., 1.], [2., 1.],
                     [1., -1.], [2., -1.], [3., 0.]],
    "src": [0, 1, 2, 0, 3, 4, 5],
    "dst": [1, 2, 5, 3, 4, 5, 0],
    "costs": [1., 1., 1., 1., 1., 1.25, 1.],
    "edge_probability": [1. / 7.] * 7,
    "query_sources": [0, 1, 2, 3, 4],
    "goal": 5,
    "queries": {
        "u_heavy": [.05, .01, .92, .01, .01],
        "v_heavy": [.05, .01, .01, .01, .92],
    },
    "groups": [
        ["mean_u_heavy", "mean", "u_heavy"],
        ["mean_v_heavy", "mean", "v_heavy"],
        ["max_u_heavy", "max", "u_heavy"],
        ["max_v_heavy", "max", "v_heavy"],
    ],
    "widths": [2, 128, 128, 64],
    "activation": "ReLU after each hidden layer; linear output",
    "distance": "relu(amax_j(f_j(x)-f_j(y)))",
    "max_subgradient": "torch.amax: equal shares at exact ties",
    "penalty": 5.,
    "optimizer": "Adam",
    "learning_rate": .001,
    "betas": [.9, .999],
    "epsilon": 1e-8,
    "weight_decay": 0.,
    "updates": 10000,
    "seed": 0,
    "device": "cpu",
    "dtype": "float32",
    "threads": 1,
    "checkpoint_selection": "fixed endpoint after 10000 updates",
    "oracle_in_training": False,
}


def write_json(path, obj):
    with Path(path).open("x") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def make_model():
    return nn.Sequential(nn.Linear(2, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64))


def distance_matrix(embeddings):
    return (embeddings[:, None, :] - embeddings[None, :, :]).amax(-1).relu()


def local_objective(field, src, dst, costs, sources, goal, weights, aggregation):
    relative = (field[src, dst] / costs - 1.).relu()
    squared = relative.square()
    risk = squared.mean() if aggregation == "mean" else squared.amax()
    push = (weights * field[sources, goal]).sum()
    return -push + CONFIG["penalty"] * risk


def train_group(name, aggregation, query_name, initial, output, *, objective=None, config=CONFIG,
                after_step=None):
    directory = output / name
    directory.mkdir()
    model = make_model()
    model.load_state_dict(copy.deepcopy(initial))
    assert state_hash(model.state_dict()) == state_hash(initial)
    model.train()
    if objective is None:
        objective = partial(local_objective, aggregation=aggregation)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"],
        betas=tuple(config["betas"]), eps=config["epsilon"],
        weight_decay=config["weight_decay"], foreach=False,
    )
    obs = torch.tensor(config["observations"], dtype=torch.float32)
    src, dst = torch.tensor(config["src"]), torch.tensor(config["dst"])
    costs = torch.tensor(config["costs"], dtype=torch.float32)
    sources = torch.tensor(config["query_sources"])
    weights = torch.tensor(config["queries"][query_name], dtype=torch.float32)
    steps = config["updates"]
    fields = np.empty((steps + 1, 6, 6), dtype=np.float32)
    losses = np.empty(steps + 1, dtype=np.float64)
    gradient_norms = np.empty((steps, 6), dtype=np.float64)
    feature_winners = np.empty((steps + 1, 7), dtype=np.int16)
    started = time.monotonic()
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        embeddings = model(obs)
        field = distance_matrix(embeddings)
        loss = objective(field, src, dst, costs, sources, config["goal"], weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective in {name}, step {step}")
        fields[step] = field.detach().numpy()
        losses[step] = loss.item()
        feature_winners[step] = (embeddings[src] - embeddings[dst]).argmax(-1).detach().numpy()
        if step % 2000 == 0 or step == steps:
            print(json.dumps({"group": name, "step": step,
                              "loss": float(loss.detach()),
                              "elapsed_seconds": time.monotonic() - started}), flush=True)
        if step == steps:
            break
        loss.backward()
        gradient_norms[step] = [p.grad.detach().norm().item() for p in model.parameters()]
        if not np.isfinite(gradient_norms[step]).all():
            raise FloatingPointError(f"Nonfinite gradient in {name}, step {step}")
        optimizer.step()
        if after_step is not None:
            after_step()

    final_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
    audit = {
        "group": name, "aggregation": aggregation, "query": query_name,
        "initial_sha256": state_hash(initial),
        "final_sha256": state_hash(final_state),
        "optimizer_steps": [int(item["step"].item()) for item in optimizer.state.values()],
        "parameter_names": list(initial),
        "parameter_change_l2": {
            key: float((final_state[key] - initial[key]).double().norm()) for key in initial
        },
        "parameter_counts": {key: tensor.numel() for key, tensor in initial.items()},
        "elapsed_seconds": time.monotonic() - started,
        "final_loss_float32": float(loss.detach()),
    }
    assert audit["optimizer_steps"] == [steps] * 6
    torch.save({"model": final_state, "optimizer": optimizer.state_dict(),
                "step": steps, "aggregation": aggregation, "query": query_name},
               directory / "endpoint.pt")
    np.savez_compressed(directory / "trace.npz", step=np.arange(steps + 1),
                        distances=fields, loss=losses, gradient_norms=gradient_norms,
                        edge_feature_argmax=feature_winners)
    write_json(directory / "training.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="A new directory. Existing directories are never overwritten.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    initial_model = make_model()
    initial = {key: tensor.detach().clone() for key, tensor in initial_model.state_dict().items()}
    torch.save(initial, args.output / "initial.pt")
    write_json(args.output / "config.json", CONFIG)
    source = args.output / "source"
    source.mkdir()
    for file in Path(__file__).resolve().parent.glob("*.py"):
        shutil.copy2(file, source / file.name)
    protocol = Path(__file__).with_name("PROTOCOL.md")
    if protocol.exists():
        shutil.copy2(protocol, args.output / "PROTOCOL.md")
    write_json(args.output / "started.json", {
        "utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
        "argv": sys.argv, "initial_parameter_sha256": state_hash(initial),
        "config_sha256": sha256(args.output / "config.json"),
        "source_sha256": {file.name: sha256(file) for file in source.glob("*.py")},
    })
    audits = [train_group(*group, initial, args.output) for group in CONFIG["groups"]]
    assert len({row["initial_sha256"] for row in audits}) == 1
    write_json(args.output / "completed.json", {
        "utc": datetime.now(timezone.utc).isoformat(), "groups": audits,
        "actual_neural_updates": sum(row["optimizer_steps"][0] for row in audits),
        "independent_initializations": 1, "endpoint_selection": "fixed budget",
    })


if __name__ == "__main__":
    main()
