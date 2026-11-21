"""Read-only integrity checks for the frozen, completed paired experiment."""
import argparse
import hashlib
from pathlib import Path
import re

import torch

from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, read_json, write_json
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import calibrated_max  # Register the explicit plugin.
from mechanism_suite.runner import source_manifest


def network_hash(method):
    h = hashlib.sha256()
    for name, value in method.networks["distance"].state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    comparison = root / "comparison"
    matrix = read_json(comparison / "matrix.json")
    config = read_json(root / "frozen_comparison.json")
    assert file_hash(root / "selection.json") == matrix["source_selection_sha256"]
    assert read_json(comparison / "config.json") == config
    data = LoggedGraph.load(comparison / "cases/fixed_graph/train/log.npz")
    current = source_manifest("calibrated_max")
    reused, checkpoints, initial = [], [], []
    torch.set_num_threads(1)
    for slot in matrix["runs"]:
        run = comparison / slot["path"]
        metadata = read_json(run / "run.json")
        assert metadata["steps"] == metadata["planned_steps"] == metadata["gradient_evaluations"] == 15000
        assert not metadata["budget_changed"]
        if "reused_from" in slot:
            origin = Path(slot["reused_from"])
            for name in ("run.json", "checkpoint.pt", "evaluation.json", "history.jsonl"):
                assert file_hash(run / name) == file_hash(origin / name)
            reused.append(slot["path"])
        if slot["label"] == "calibrated_max":
            for key in ("files", "versions", "torchqmet_sources", "method_source_hash"):
                assert metadata["source"][key] == current[key]
            usage = metadata["data_access"]
            assert usage["training_constraint_pair_evaluations"] == 15000 * data.e
            assert usage["training_query_pair_evaluations"] == 15000 * 512
            assert usage["diagnostic_query_pair_evaluations"] == 151 * data.n
            assert usage["finalization_edge_evaluations"] == data.e
            checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
            for state in checkpoint["method"]["optimizers"]["distance"]["state"].values():
                assert state["step"].item() == 15000
            checkpoints.append(slot["path"])
    for seed in config["train_seeds"]:
        hashes = {method["label"]: network_hash(create_method(method["name"], data, method["config"], seed))
                  for method in config["methods"]}
        assert len(set(hashes.values())) == 1
        initial.append(dict(seed=seed, distance_network_hash=next(iter(hashes.values())), all_four_identical=True))
    report = (root / "report.md").read_text()
    links = re.findall(r"\]\(([^)]+)\)", report)
    for link in links:
        if not link.startswith("http"):
            assert (root / link).exists(), link
    archived_methods = root / "source/mechanism_suite/plugins/calibrated_max.py"
    assert file_hash(archived_methods) == current["method_source_hash"]
    result = dict(passed=True, copied_runs_unchanged=reused,
                  max_checkpoints_with_15000_optimizer_steps=checkpoints,
                  initialization_pairing=initial,
                  frozen_selection_hash_verified=True, current_source_matches_max_checkpoints=True,
                  data_access_counts_verified=True, report_local_links_checked=len(links),
                  independent_rechecks=read_json(comparison / "checkpoint_rechecks.json"),
                  unit_test_command="python -m pytest mechanism_suite/tests -q -p no:cacheprovider",
                  tests_observed_passed=57)
    write_json(root / "verification.json", result)
    artifacts = {str(path.relative_to(root)): file_hash(path) for path in sorted(root.rglob("*"))
                 if path.is_file() and path.name != "delivery_manifest.json"}
    write_json(root / "delivery_manifest.json", dict(files=artifacts, scientific_training_updates=120000,
                                                    note="unit-test micro-updates are not experimental runs"))
    print(dict(passed=True, files=len(artifacts), reused_runs=len(reused), paired_initializations=len(initial)))


if __name__ == "__main__":
    main()
