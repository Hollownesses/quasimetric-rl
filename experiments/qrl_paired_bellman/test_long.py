import copy

import numpy as np
import pytest
import torch

from experiments.qrl_paired_bellman.neural import frozen_loss
from mechanism_suite.data import Sampler
from mechanism_suite.methods import create_method
from mechanism_suite.plugins import paired_bellman
from mechanism_suite.tasks import generate


@pytest.mark.parametrize("mode", ("plain", "separate", "paired"))
def test_iqe_sampled_loss_and_gradients_match_explicit_feature_pairs(mode):
    torch.set_num_threads(1)
    data, _ = generate(12)
    data.goals = np.array([data.goals[0], data.src[0]])
    data.mu = np.vstack([data.mu * .6, np.ones((1, data.n)) * (.4 / (data.n-1))])
    data.mu[1, data.goals[1]] = 0.
    data.goal_mass = data.mu.sum(1)
    data.validate()
    cfg = dict(mode=mode, dtype="float64", refresh=3, hidden_dims=[8], latent_dim=8, component_dim=4)
    method = create_method("paired_bellman", data, cfg, 2001)
    reference = copy.deepcopy(method.networks["distance"])
    batch = Sampler(data, 3001, "stratified").sample(32)
    values = method.columns()
    target = torch.as_tensor(method.support.backup(values.detach().numpy()))
    loss = frozen_loss(mode, values, target, method.batch_weights(batch), method.pairs)
    loss.backward()
    s = method.indices(batch["query_s"])
    g = method.goal_rows[method.indices(batch["query_goal"])]
    prediction = reference(method.tensor(batch["query_s"]), method.tensor(batch["query_goal"]))
    explicit = ((prediction - target[g, s])**2).mean()
    if mode != "plain":
        k, u, v = method.support.pairs.T
        goals = method.features[method.support.goals[k]]
        ea = reference(method.features[u], goals) - target[k, u]
        eb = reference(method.features[v], goals) - target[k, v]
        extra = ea.square() + eb.square() if mode == "separate" else (ea - eb).square()
        explicit = explicit + .2 * extra.mean()
    explicit.backward()
    torch.testing.assert_close(loss, explicit, atol=1e-12, rtol=1e-12)
    for p, q in zip(method.networks["distance"].parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-11, rtol=1e-10)


def test_round_target_and_checkpoint_survive_midround_finalize_and_resume():
    torch.set_num_threads(1)
    data, _ = generate(12)
    cfg = dict(mode="paired", refresh=3, trace_every=3, hidden_dims=[8], latent_dim=8, component_dim=4)
    model = create_method("paired_bellman", data, cfg, 3)
    batches = Sampler(data, 52)
    for i in range(2):
        model.update(batches.sample(16))
    assert model.origin_step == 0
    resume = create_method("paired_bellman", data, cfg, 3)
    resume.load_state_dict(copy.deepcopy(model.state_dict()))
    resume.finalize(data)
    frozen = model.target.clone()
    for i in range(2, 8):
        batch = batches.sample(16)
        model.update(batch)
        resume.update(batch)
        if i == 2:
            torch.testing.assert_close(model.target, frozen, atol=0, rtol=0)
    assert resume.finalize(data) == model.finalize(data)
    assert [row["step"] for row in resume.trace] == [row["step"] for row in model.trace] == [0, 3, 6, 8]
    assert [row["origin_step"] for row in resume.trace] == [0, 0, 3, 6]
    for p, q in zip(model.networks.parameters(), resume.networks.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
