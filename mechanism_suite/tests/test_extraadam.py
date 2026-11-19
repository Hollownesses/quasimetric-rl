import numpy as np
import torch
from torch import nn

from mechanism_suite.methods import Method
from mechanism_suite.runner import train, resume_run, reevaluate
from mechanism_suite.tasks import prepare_case


class Scalar(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value, dtype=torch.float64))


def test_extraadam_bilinear_game_matches_independent_numpy_moments():
    model = Method.__new__(Method)
    model.steps = 0
    model.networks = nn.ModuleDict(dict(primal=Scalar(.3), dual=Scalar(.4)))
    rates = np.array([.05,.07])
    model.optimizers = {name:torch.optim.Adam(module.parameters(),lr=rate,betas=(.2,.9),eps=1e-8)
                        for (name,module),rate in zip(model.networks.items(),rates)}
    def objective():
        return model.networks['primal'].value * model.networks['dual'].value, {}
    values, m, v, calls = np.array([.3,.4]),np.zeros(2),np.zeros(2),0
    for outer in range(3):
        original = values.copy()
        for _ in range(2):
            gradient = np.array([values[1],-values[0]])
            calls += 1
            m = .2*m + .8*gradient
            v = .9*v + .1*gradient**2
            direction = (m/(1-.2**calls)) / (np.sqrt(v/(1-.9**calls))+1e-8)
            values = original - rates*direction
        model._extra_step(objective,ascent=('dual',))
        actual = np.array([n.value.item() for n in model.networks.values()])
        np.testing.assert_allclose(actual, values, rtol=0,atol=1e-14)
        assert model.steps == outer+1
        for optimizer in model.optimizers.values():
            assert next(iter(optimizer.state.values()))['step'].item() == calls


def test_extraadam_resume_and_gradient_budget(tmp_path):
    case=tmp_path/'case'
    prepare_case(case,dict(nodes=128))
    cfg=dict(hidden_dims=[8],latent_dim=16,component_dim=4,saddle_optimizer='extraadam',saddle_beta1=0.,
             lr_decay_start=1,lr_decay_end=4,lr_final_ratio=.01,dual_lr_final_ratio=.01)
    a=train(case,tmp_path/'whole','local_complementarity',cfg,steps=4,batch_size=32,sampling='stratified')
    train(case,tmp_path/'split','local_complementarity',cfg,steps=2,batch_size=32,sampling='stratified')
    b=resume_run(tmp_path/'split',steps=4)
    assert a['gradient_evaluations']==b['gradient_evaluations']==8
    assert a['transition_samples']==b['transition_samples']==128
    x=torch.load(tmp_path/'whole/checkpoint.pt',weights_only=False)['method']
    y=torch.load(tmp_path/'split/checkpoint.pt',weights_only=False)['method']
    for key in x['networks']:
        torch.testing.assert_close(x['networks'][key],y['networks'][key],rtol=0,atol=0)
    for opt in y['optimizers'].values():
        assert next(iter(opt['state'].values()))['step'].item()==8
    assert reevaluate(tmp_path/'split',tmp_path/'recheck.json')['evaluated_steps']==4
