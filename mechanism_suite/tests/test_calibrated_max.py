import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from mechanism_suite.data import Sampler
from mechanism_suite.methods import create_method
from mechanism_suite.plugins.calibrated_max import CalibratedMax
from mechanism_suite.runner import train, resume_run, reevaluate
from mechanism_suite.tasks import generate, prepare_case


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)


def test_same_iqe_initialization_and_feature_only_support():
    data, _ = generate(128)
    a = create_method("qrl", data, {}, 2001)
    b = create_method("calibrated_max", data, {}, 2001)
    for key, value in a.networks["distance"].state_dict().items():
        torch.testing.assert_close(value, b.networks["distance"].state_dict()[key], rtol=0, atol=0)
    assert set(b.support) == {"s", "next_s", "cost"}
    assert b.support["cost"].shape == (data.e,)
    with pytest.raises(TypeError):
        create_method("calibrated_max", data, {"risk_budget": .05}, 2001)


def test_true_global_relative_maximum_gradient_even_when_batch_misses_worst_edge():
    class Constant(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = nn.Parameter(torch.tensor(.8, dtype=torch.float64))

        def forward(self, source, target):
            return self.value.expand(len(source))

    data, _ = generate(128)
    data.costs[0] = .5  # This edge alone is violated; mean/max and relative/absolute differ.
    model = create_method("calibrated_max", data,
                          dict(dtype="float64", lr_decay_end=0, trace_every=0), 1)
    model.networks["distance"] = Constant()
    model.optimizers = {"distance": torch.optim.SGD(model.networks["distance"].parameters(), lr=.01)}
    batch = Sampler(data, 3).sample(17)
    batch["cost"][:] = 100  # Ignored sampled transitions cannot hide the global worst edge.
    batch["risk_weight"][:] = 0
    metrics = model.update(batch)
    # -z + 5(z/.5-1)^2: derivative is -1+10*.6/.5 = 11.
    assert metrics["loss"] == pytest.approx(1.)
    assert model.networks["distance"].value.item() == pytest.approx(.69)
    assert model.data_access()["training_constraint_pair_evaluations"] == data.e
    assert model.data_access()["training_query_pair_evaluations"] == 17


def test_output_calibration_idempotence_and_resume(tmp_path):
    case = tmp_path / "case"
    prepare_case(case, dict(nodes=128))
    cfg = dict(hidden_dims=[8], latent_dim=16, component_dim=4,
               lr_decay_start=1, lr_decay_end=6, lr_final_ratio=.01, trace_every=2)
    a = train(case, tmp_path / "whole", "calibrated_max", cfg,
              steps=6, batch_size=32, sampling="stratified", checkpoint_every=2)
    train(case, tmp_path / "split", "calibrated_max", cfg,
          steps=3, batch_size=32, sampling="stratified", checkpoint_every=2)
    b = resume_run(tmp_path / "split", steps=6)
    assert a["status"] == b["status"] == "completed"
    assert a["evaluation_status"] == b["evaluation_status"] == "completed"
    x = torch.load(tmp_path / "whole/checkpoint.pt", weights_only=False)
    y = torch.load(tmp_path / "split/checkpoint.pt", weights_only=False)
    for key, value in x["method"]["networks"].items():
        torch.testing.assert_close(value, y["method"]["networks"][key], rtol=0, atol=0)
    assert x["method"]["output_scale"] == y["method"]["output_scale"]
    assert b["gradient_evaluations"] == 6 and b["query_samples"] == 192
    assert a["query_hash"] == b["query_hash"] and a["edge_hash"] == b["edge_hash"]
    result = reevaluate(tmp_path / "split", tmp_path / "split/recheck.json")
    maximum = result["diagnostics"]["calibrated_max"]
    assert abs(maximum["gap_identity_residual"]) < 1e-10
    assert maximum["objective_gap"] >= 0
    assert maximum["trace"][-1]["step"] == 6
    assert "risk_within_budget" not in result["diagnostics"]["distance"]
    from mechanism_suite.io import read_json, plain
    assert plain(result) == read_json(tmp_path / "split/evaluation.json")
    data, _ = generate(128)
    model = create_method("calibrated_max", data, cfg, 1)
    model.load_state_dict(x["method"])
    stats = model.finalize(data)
    before = model.distance(data.observations, data.observations[data.goals[0]])
    assert model.finalize(data) == stats
    np.testing.assert_array_equal(before, model.distance(data.observations, data.observations[data.goals[0]]))
    assert stats["calibrated_max_edge_violation"] <= 1e-10


def test_reference_and_gap_split_for_exact_scaled_truth():
    from mechanism_suite.assessment import calibrated_max_diagnostics
    from mechanism_suite.references import shortest_to_goal
    from scipy.sparse.csgraph import shortest_path
    data, _ = generate(128)
    matrix = np.full((data.n, data.n), np.inf)
    np.fill_diagonal(matrix, 0)
    matrix[data.src, data.dst] = data.costs
    truth = shortest_path(matrix, directed=True)
    nominal = data.mu[0] @ shortest_to_goal(data, int(data.goals[0]))
    alpha = 1 + nominal / 10
    lookup = {tuple(obs): i for i, obs in enumerate(data.observations)}

    class Exact:
        def distance(self, source, target):
            targets = np.broadcast_to(target, np.shape(source))
            return np.asarray([truth[lookup[tuple(s)], lookup[tuple(g)]] for s, g in zip(source, targets)])

        def optimization_diagnostics(self):
            return dict(output_scale=1 / alpha)

    answer = calibrated_max_diagnostics(Exact(), data, 5.)
    assert abs(answer["objective_gap"]) < 1e-10
    assert abs(answer["geometry_gap"]) < 1e-10
    assert answer["scale_gap"] < 1e-10
    assert answer["query_max_absolute_error"] < 1e-10


def test_existing_methods_unchanged_against_frozen_implementation():
    package = Path(__file__).resolve().parents[2] / "results/neural_local_optimization_20261119/comparison/sources/current/mechanism_suite"
    if not package.exists():
        pytest.skip("historical source archive is local experimental evidence")
    spec = importlib.util.spec_from_file_location("_before_max_plugin", package / "__init__.py", submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    original = importlib.import_module("_before_max_plugin.methods")
    data, _ = generate(128)
    for method in ("qrl", "local_complementarity"):
        cfg = dict(lr_decay_start=1, lr_decay_end=6, lr_final_ratio=.01)
        old, new = original.create_method(method, data, cfg, 2001), create_method(method, data, cfg, 2001)
        sampler = Sampler(data, 3001, "stratified")
        for _ in range(6):
            batch = sampler.sample(32)
            old.update(batch)
            new.update(batch)
            for key, value in old.networks.state_dict().items():
                torch.testing.assert_close(value, new.networks.state_dict()[key], rtol=0, atol=0)


def test_frozen_plugin_configuration_uses_standard_matrix_entry(tmp_path):
    from mechanism_suite.cli import run_matrix
    from mechanism_suite.io import read_json
    root = Path(__file__).resolve().parents[2]
    config = read_json(root / "configs/mechanism_suite/calibrated_max_comparison.json")
    config["train_seeds"] = [2001]
    config["training"].update(steps=2, batch_size=16, checkpoint_every=1, wall_seconds=20)
    for method in config["methods"]:
        method["config"].update(hidden_dims=[8], latent_dim=16, component_dim=4)
    result = run_matrix(config, tmp_path / "matrix")
    assert result["status"] == "completed" and len(result["runs"]) == 4
    last = result["runs"][-1]
    record = read_json(tmp_path / "matrix" / last["path"] / "run.json")
    assert record["data_access"]["training_constraint_pair_evaluations"] == 2 * 257
    assert record["data_access"]["training_query_pair_evaluations"] == 32
    evaluation = read_json(tmp_path / "matrix" / last["path"] / "evaluation.json")
    assert evaluation["diagnostics"]["calibrated_max"]["trace"][-1]["step"] == 2
