import json
import numpy as np
import pytest
import torch

from mechanism_suite.data import Sampler
from mechanism_suite.methods import create_method
from mechanism_suite.runner import train, resume_run, reevaluate
from mechanism_suite.tasks import generate, prepare_case
from mechanism_suite.report import paired_summary, write_report


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)


def test_shared_encoder_initialization_and_quasimetric_structure():
    data, _ = generate(128)
    cfg = dict(hidden_dims=[16], latent_dim=16, component_dim=4, dtype="float64")
    a, b = create_method("qrl", data, cfg, 42), create_method("local_complementarity", data, cfg, 42)
    for key, value in a.networks["distance"].state_dict().items():
        torch.testing.assert_close(value, b.networks["distance"].state_dict()[key], rtol=0, atol=0)
    rng = np.random.default_rng(43)
    x, y, z = (data.observations[rng.integers(0, data.n, 64)] for _ in range(3))
    assert np.all(a.distance(x, x) == 0)
    assert np.min(a.distance(x, y)) >= 0
    assert np.max(a.distance(x, z) - a.distance(x, y) - a.distance(y, z)) < 1e-10
    larger, _ = generate(512)
    c = create_method("qrl", larger, cfg, 42)
    assert a.parameter_count() == c.parameter_count()  # no per-node free embeddings


def test_local_objective_matches_independent_full_sum():
    data, _ = generate(128, risk_frequency_ratio=.2)
    model = create_method("local_complementarity", data,
                          dict(hidden_dims=[8], latent_dim=16, component_dim=4, dtype="float64"), 4)
    goal = int(data.goals[0])
    # Repeat edges/queries to realize a known nonuniform empirical minibatch; audit directly.
    raw = Sampler(data, 5).sample(37)
    batch = model.batch(raw)
    H, metrics = model.objective(batch)
    d = model.networks["distance"]
    w = model.weight(batch["s"], batch["a"], batch["goal"], batch["active"])
    us = model.potential(batch["s"], batch["goal"], batch["active"])
    ut = model.potential(batch["next_s"], batch["goal"], batch["next_active"])
    v = d(batch["s"], batch["goal"])
    nv = d(batch["next_s"], batch["goal"])
    risk = (batch["risk_weight"] * torch.relu(d(batch["s"], batch["next_s"]) - batch["cost"]) ** 2).mean()
    expected = (w * (torch.relu(batch["cost"] + nv - v) + ut - us)).mean() + metrics["source"] + risk
    torch.testing.assert_close(H, expected, atol=1e-12, rtol=1e-12)
    weights, potentials = model.auxiliaries(data)
    assert np.all(weights[data.src == goal] == 0)
    assert potentials[goal] == 0
    # Direction of the independent source term must be ascent for the multiplier.
    before = model.networks["dual"].net[-1].bias.detach().clone()
    model.update(raw)
    assert model.networks["dual"].net[-1].bias.item() > before.item()


@pytest.mark.parametrize("method", ["qrl", "local_complementarity"])
def test_checkpoint_resume_matches_uninterrupted_training(tmp_path, method):
    case = tmp_path / "case"
    prepare_case(case, dict(nodes=128))
    config = dict(hidden_dims=[8], latent_dim=16, component_dim=4)
    continuous, split = tmp_path / "continuous", tmp_path / "split"
    a = train(case, continuous, method, config, steps=4, batch_size=16, checkpoint_every=2)
    train(case, split, method, config, steps=2, batch_size=16, checkpoint_every=2)
    b = resume_run(split, steps=4)
    assert a["status"] == b["status"] == "completed"
    assert a["evaluation_status"] == b["evaluation_status"] == "completed"
    assert b["budget_changed"]
    assert a["edge_hash"] == b["edge_hash"] and a["query_hash"] == b["query_hash"]
    x = torch.load(continuous / "checkpoint.pt", weights_only=False)
    y = torch.load(split / "checkpoint.pt", weights_only=False)
    for key in x["method"]["networks"]:
        torch.testing.assert_close(x["method"]["networks"][key], y["method"]["networks"][key], rtol=0, atol=0)
    torch.set_num_threads(2)
    evaluated = reevaluate(split, split / "recheck.json")
    assert torch.get_num_threads() == 1
    assert evaluated["evaluated_steps"] == 4
    stored = json.loads((split / "evaluation.json").read_text())
    assert evaluated["probes"][0]["bad_probability"] == stored["probes"][0]["bad_probability"]
    write_report(split, plot=False)


def test_budget_exhaustion_is_visible_and_evaluable(tmp_path):
    case = tmp_path / "case"
    prepare_case(case, dict(nodes=128))
    result = train(case, tmp_path / "run", steps=10, wall_seconds=1e-12)
    assert result["status"] == "budget_exhausted"
    assert result["steps"] == 0
    assert result["evaluation_status"] == "completed"


def test_report_does_not_count_absent_baseline_errors_as_correction():
    def row(label, task, bad, reversed_, active=True, feasible=True):
        return dict(label=label, task_id=task, seed=1, sampler_seed=2, evaluation_status="completed", status="completed",
                    reference_mechanism="active" if active else "inactive", strict_distance_reversal=reversed_,
                    risk_within_budget=feasible, corrected=bad == 0, decision_defined=True, proper=True,
                    bad_probability=bad, edge_hash="x", query_hash="y", budget_changed=False)
    rows = [row("qrl", "a", 1, True), row("new", "a", 0, False),
            row("qrl", "b", 0, False), row("new", "b", 0, False),
            row("qrl", "c", 0, False, False), row("new", "c", 1, True, False),
            dict(label="new", task_id="missing", seed=1, status="not_started")]
    result = paired_summary(rows)["new"]
    assert result["planned"] == 4 and result["paired_evaluated"] == 3
    assert result["active_baseline_strict_errors"] == result["active_corrected"] == 1
    assert result["active_baseline_not_reproduced"] == 1
    assert result["missing_or_incomplete"] == 1 and result["newly_wrong"] == 1


def test_policy_only_plugin_needs_no_flow_or_distance(tmp_path):
    from mechanism_suite.methods import register, REGISTRY
    from mechanism_suite.evaluation import normalize_edge_mass

    @register("test_policy_only")
    class PolicyOnly:
        def __init__(self, spec, config, seed):
            self.steps = 0

        def update(self, batch):
            self.steps += 1
            return dict(gradient_evaluations=0)

        def export_policy(self, data, goal_index=0):
            return normalize_edge_mass(data, np.ones(data.e), int(data.goals[goal_index]))

        def capabilities(self):
            return []

        def state_dict(self):
            return dict(steps=self.steps)

        def load_state_dict(self, state):
            self.steps = state["steps"]

    try:
        case = tmp_path / "case"
        prepare_case(case, dict(nodes=128))
        result = train(case, tmp_path / "run", "test_policy_only", {"arbitrary_plugin_option": 3}, steps=1)
        assert result["evaluation_status"] == "completed"
        evaluation = json.loads((tmp_path / "run/evaluation.json").read_text())
        assert evaluation["diagnostics"]["distance"]["available"] is False
        assert evaluation["probes"][0]["bad_probability"] == .5
    finally:
        del REGISTRY["test_policy_only"]
