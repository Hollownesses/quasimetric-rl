import numpy as np
import pytest
import torch
from torch import nn

from mechanism_suite.data import Sampler
from mechanism_suite.methods import create_method
from mechanism_suite.runner import train, resume_run, reevaluate
from mechanism_suite.tasks import generate, prepare_case


class ScalarDistance(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value, dtype=torch.float64))

    def forward(self, source, target):
        return self.value.expand(source.shape[0])


@pytest.mark.parametrize('value,budget', [(0.5,.05), (1.5,.05), (1.5,.5)])
def test_qrl_independent_primal_and_dual_gradients(value, budget):
    data, _ = generate(128)
    model = create_method('qrl', data, dict(dtype='float64', risk_budget=budget, initial_lam=2.), 7)
    model.networks['distance'] = ScalarDistance(value)
    model.optimizers = dict(distance=torch.optim.SGD(model.networks['distance'].parameters(), lr=.01),
                            lam=torch.optim.SGD(model.networks['lam'].parameters(), lr=.01))
    before = model.networks['lam'].log_value.item()
    batch = Sampler(data, 6).sample(32)
    model.update(batch)
    # L = -d + lambda ((d-1)_+^2 - budget); lambda ascends, d descends.
    expected_d = value - .01 * (-1 + 4 * max(value-1, 0))
    expected_log = before + .01 * 2 * (max(value-1, 0)**2-budget)
    assert model.networks['distance'].value.item() == pytest.approx(expected_d, abs=1e-9)
    assert model.networks['lam'].log_value.item() == pytest.approx(expected_log, abs=1e-9)


def test_stratified_preserves_marginals_and_resume():
    data, _ = generate(128)
    sampler = Sampler(data, 9, 'stratified')
    sampler.sample(2 * data.e)
    np.testing.assert_array_equal(sampler.edge_counts, np.full(data.e, 2))
    state = sampler.state_dict()
    restored = Sampler(data, 9, 'stratified')
    restored.load_state_dict(state)
    a, b = sampler.sample(79), restored.sample(79)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert sampler.edge_hash == restored.edge_hash and sampler.query_hash == restored.query_hash
    with pytest.raises(ValueError, match='mode'):
        Sampler(data, 9).load_state_dict(state)
    probabilities = np.array([.02,.17,.81])
    rng = np.random.default_rng(8)
    counts = np.bincount(np.concatenate([Sampler.stratified_draw(rng, probabilities, 13) for _ in range(2000)]), minlength=3)
    np.testing.assert_allclose(counts/counts.sum(), probabilities, atol=.002, rtol=0)


@pytest.mark.parametrize('budget', [0., .0001, .05])
def test_feasibility_recovery_preserves_distance_geometry_and_decision(budget):
    torch.set_num_threads(1)
    data, structure = generate(128)
    model = create_method('qrl', data, dict(feasible_output=True, risk_budget=budget), 2001)
    with torch.no_grad():
        model.networks['distance'].encoder[-1].weight.mul_(1000)
        model.networks['distance'].encoder[-1].bias.mul_(1000)
    goal = data.observations[data.goals[0]]
    before = model.distance(data.observations, goal)
    stats = model.finalize(data)
    assert stats['raw_risk'] > budget and stats['final_risk'] <= budget
    assert 0 < stats['scale'] < 1
    np.testing.assert_allclose(model.distance(data.observations, goal), before * stats['scale'], rtol=0, atol=0)
    a,b = structure['probe_edges']
    assert np.sign(before[data.dst[b]]-before[data.dst[a]]) == np.sign((before*stats['scale'])[data.dst[b]]-(before*stats['scale'])[data.dst[a]])
    x,y,z = (data.observations[np.arange(12)+k] for k in (0,1,2))
    assert np.max(model.distance(x,z)-model.distance(x,y)-model.distance(y,z)) < 1e-4
    assert stats['edge_evaluations'] == data.e
    assert model.finalize(data) == stats  # repeated finalization does not shrink again


def test_schedule_and_feasible_output_resume_without_hidden_warm_start(tmp_path):
    case = tmp_path/'case'
    prepare_case(case, dict(nodes=128))
    cfg = dict(hidden_dims=[8], latent_dim=16, component_dim=4, feasible_output=True,
               lr_decay_start=1, lr_decay_end=6, lr_final_ratio=.01, dual_lr_final_ratio=.01)
    train(case, tmp_path/'whole', method_config=cfg, steps=6, batch_size=32, sampling='stratified')
    train(case, tmp_path/'split', method_config=cfg, steps=3, batch_size=32, sampling='stratified')
    result = resume_run(tmp_path/'split', steps=6)
    a = torch.load(tmp_path/'whole/checkpoint.pt', weights_only=False)
    b = torch.load(tmp_path/'split/checkpoint.pt', weights_only=False)
    for key in a['method']['networks']:
        torch.testing.assert_close(a['method']['networks'][key], b['method']['networks'][key], rtol=0, atol=0)
    assert a['method']['postprocess'] == b['method']['postprocess']
    assert b['method']['optimizers']['distance']['param_groups'][0]['lr'] == pytest.approx(3e-6)
    assert b['method']['optimizers']['lam']['param_groups'][0]['lr'] == pytest.approx(3e-5)
    assert result['sampling'] == 'stratified'
    assert reevaluate(tmp_path/'split', tmp_path/'recheck.json')['optimization']['postprocess'] == result['postprocess']


def test_short_training_does_not_qualify_from_reference_labels_alone(tmp_path):
    from mechanism_suite.baseline import qualify
    from mechanism_suite.cli import main
    from mechanism_suite.io import write_json
    case = tmp_path/'case'
    manifest = prepare_case(case, dict(nodes=128))
    slots = []
    for label, budget in [('qrl',.05),('qrl_tight',.0001)]:
        path = 'runs/'+label
        train(case, tmp_path/path, method_config=dict(risk_budget=budget, feasible_output=True),
              label=label, steps=2, batch_size=16, seed=2001)
        slots.append(dict(path=path, label=label, task_id=manifest['task_id'], seed=2001))
    write_json(tmp_path/'matrix.json', dict(runs=slots))
    result = qualify(tmp_path, min_seeds=1)
    assert not result['passed']
    assert any('objective gap' in reason for reason in result['pairs'][0]['reasons'])
    assert main(['qualify-baseline','--root',str(tmp_path),'--min-seeds','1']) == 1


def test_local_schedule_updates_all_three_optimizers_and_resumes(tmp_path):
    case = tmp_path/'case'
    prepare_case(case, dict(nodes=128))
    cfg = dict(hidden_dims=[8], latent_dim=16, component_dim=4,
               lr_decay_start=1, lr_decay_end=6, lr_final_ratio=.01, dual_lr_final_ratio=.01)
    train(case, tmp_path/'whole', method_name='local_complementarity', method_config=cfg,
          steps=6, batch_size=32, sampling='stratified')
    train(case, tmp_path/'split', method_name='local_complementarity', method_config=cfg,
          steps=3, batch_size=32, sampling='stratified')
    resume_run(tmp_path/'split', steps=6)
    a = torch.load(tmp_path/'whole/checkpoint.pt', weights_only=False)['method']
    b = torch.load(tmp_path/'split/checkpoint.pt', weights_only=False)['method']
    for key in a['networks']:
        torch.testing.assert_close(a['networks'][key], b['networks'][key], rtol=0, atol=0)
    assert b['optimizers']['distance']['param_groups'][0]['lr'] == pytest.approx(3e-6)
    assert b['optimizers']['flow']['param_groups'][0]['lr'] == pytest.approx(3e-6)
    assert b['optimizers']['dual']['param_groups'][0]['lr'] == pytest.approx(3e-5)
