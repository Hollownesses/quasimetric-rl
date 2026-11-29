import numpy as np
import pytest
import torch
from torch import nn

from mechanism_suite.data import Sampler
from mechanism_suite.io import plain, read_json
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import exact_hinge
from mechanism_suite.runner import train, reevaluate
from mechanism_suite.tasks import generate, prepare_case


def test_cost_unit_gradient_on_all_edges_with_nonuniform_weights():
    class Constant(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = nn.Parameter(torch.tensor(1., dtype=torch.float64))

        def forward(self, src, dst):
            return self.value.expand(len(src))

    data, _ = generate(128, risk_frequency_ratio=2.)
    data.costs[:] = 2.
    data.costs[:3] = [.25, .75, 1.]
    model = create_method("exact_hinge", data, dict(gamma=.5, rho=2., dtype="float64"), 2001)
    model.networks["distance"] = Constant()
    batch = Sampler(data, 3001).sample(16)
    batch["cost"][:] = 99.
    loss, push, penalty, _ = model.objective(batch)
    loss.backward()
    x = np.maximum(1. - data.costs, 0.)
    assert push.item() == 1.
    assert penalty.item() == pytest.approx(1.5 * x.sum() + 2. * data.p_risk @ x**2)
    assert model.networks["distance"].value.grad.item() == pytest.approx(-1. + 3. + 4. * data.p_risk @ x)
    assert model.output_normalization(np.full(data.e, 10.), data.costs)["alpha"] == 1.
    with pytest.raises(ValueError):
        create_method("exact_hinge", data, dict(gamma=0.), 2001)


def test_identity_export_and_complete_objective_reloaded(tmp_path):
    case = tmp_path / "case"
    prepare_case(case, dict(nodes=128))
    cfg = dict(hidden_dims=[8], latent_dim=8, component_dim=4, rho=.4, trace_every=2)
    run = train(case, tmp_path / "run", "exact_hinge", cfg, steps=4, batch_size=16, checkpoint_every=2)
    assert run["evaluation_status"] == "completed" and run["postprocess"]["scale"] == 1.
    assert not run["postprocess"]["enabled"]
    ev = reevaluate(tmp_path / "run", tmp_path / "reload.json")
    assert plain(ev) == read_json(tmp_path / "run/evaluation.json")
    diag = ev["diagnostics"]["exact_hinge"]
    assert [x["step"] for x in diag["trace"]] == [0, 2, 4]
    assert diag["objective_gap"] == pytest.approx(diag["nominal_query_cost"] - diag["push"]
                                                  + 2. * diag["S"] + .4 * diag["H_p"])
