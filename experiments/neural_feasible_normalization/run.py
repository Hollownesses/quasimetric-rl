"""Train the two normalize-before-push networks using the six-node Adam loop."""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

SHARED = Path(__file__).resolve().parents[1] / "neural_calibrated_max"
sys.path.insert(0, str(SHARED))
import train as shared


CONFIG = {key: value for key, value in shared.CONFIG.items() if key not in ("groups", "penalty")}
CONFIG.update(
    reference_commit="179a6040",
    groups=[[f"scheme_a_{query}", "scheme_a", query] for query in CONFIG["queries"]],
    objective="negative weighted raw query distance / (1 + L2 norm of all positive relative edge excesses)",
    zero_norm_subgradient=0., max_query_error_threshold=.025,
)


def loss(field, src, dst, costs, sources, goal, weights):
    relative_excess = (field[src, dst] / costs - 1.).relu()
    scale = 1. + torch.linalg.vector_norm(relative_excess)
    return -(weights * field[sources, goal]).sum() / scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    initial = shared.make_model().state_dict()
    torch.save(initial, output / "initial.pt")
    shared.write_json(output / "config.json", CONFIG)
    shared.write_json(output / "started.json", dict(
        utc=datetime.now(timezone.utc).isoformat(), torch=torch.__version__, numpy=np.__version__,
        python=sys.version, initial_parameter_sha256=shared.state_hash(initial),
        config_sha256=shared.sha256(output / "config.json"),
        run_sha256=shared.sha256(__file__), shared_loop_sha256=shared.sha256(shared.__file__),
        protocol_sha256=shared.sha256(Path(__file__).with_name("PROTOCOL.md")),
    ))
    audits = [shared.train_group(*group, initial, output, objective=loss, config=CONFIG)
              for group in CONFIG["groups"]]
    shared.write_json(output / "completed.json", dict(
        utc=datetime.now(timezone.utc).isoformat(), groups=audits,
        actual_neural_updates=sum(row["optimizer_steps"][0] for row in audits),
    ))


if __name__ == "__main__":
    main()
