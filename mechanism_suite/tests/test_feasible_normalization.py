import numpy as np
import pytest
import torch
from torch import nn

from mechanism_suite.data import Sampler
from mechanism_suite.io import plain, read_json
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import feasible_normalization
from mechanism_suite.runner import reevaluate, resume_run, train
from mechanism_suite.tasks import generate, prepare_case


@pytest.mark.parametrize("value", [.25, .5, .75])
def test_full_edge_quotient_gradient(value):
    class Constant(nn.Module):
        def __init__(self):
            super().__init__()
            self.z = nn.Parameter(torch.tensor(value, dtype=torch.float64))

        def forward(self, source, target):
            return self.z.expand(len(source))

    data, _ = generate(128)
    data.costs[:] = 2.
    data.costs[:2] = [.5, .625]
    model = create_method("feasible_normalization", data, dict(dtype="float64"), 2001)
    model.networks["distance"] = Constant()
    batch = Sampler(data, 3001).sample(17)
    batch["cost"][:] = 1000.
    loss, _, norm, _ = model.objective(batch)
    loss.backward()
    r = np.maximum(value / data.costs - 1., 0.)
    length = np.linalg.norm(r)
    alpha = 1. + length
    d_alpha = np.sum(r / data.costs) / length if length else 0.
    assert norm.item() == pytest.approx(length)
    assert loss.item() == pytest.approx(-value / alpha)
    assert model.networks["distance"].z.grad.item() == pytest.approx(-1. / alpha + value * d_alpha / alpha**2)
    assert model.output_normalization(np.full(data.e, value), data.costs)["alpha"] == pytest.approx(alpha)
    with pytest.raises(TypeError):
        create_method("feasible_normalization", data, {"penalty": 5.}, 2001)


def test_resume_full_support_trace_and_evaluation(tmp_path):
    case = tmp_path / "case"
    prepare_case(case, dict(nodes=128))
    options = dict(batch_size=32, checkpoint_every=2, sampling="stratified")
    cfg = dict(hidden_dims=[8], latent_dim=16, component_dim=4, trace_every=2)
    full = train(case, tmp_path / "full", "feasible_normalization", cfg, steps=6, **options)
    train(case, tmp_path / "split", "feasible_normalization", cfg, steps=4, **options)
    resumed = resume_run(tmp_path / "split", steps=6)
    assert full["status"] == resumed["status"] == full["evaluation_status"] == "completed"
    assert full["edge_hash"] == resumed["edge_hash"] and full["query_hash"] == resumed["query_hash"]
    e = reevaluate(tmp_path / "split", tmp_path / "verified.json")
    assert plain(e) == read_json(tmp_path / "full/evaluation.json")
    d = e["diagnostics"]["feasible_normalization"]
    assert full["data_access"]["training_constraint_pair_evaluations"] == 6 * 129
    assert [r["step"] for r in d["trace"]] == [0, 2, 4, 6]
    assert abs(d["objective_gap"] - d["query_weighted_absolute_error"]) < 1e-8
    assert d["max_edge_violation"] < 1e-12
