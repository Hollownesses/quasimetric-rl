import pytest

from mechanism_suite.cli import run_matrix
from mechanism_suite.io import read_json


def test_equal_gradient_budgets_with_different_optimizer_updates(tmp_path):
    config=dict(tasks=dict(nodes=[128],families=['two_route'],arms=['cheap'],seeds=[0]),
                train_seeds=[4],training=dict(steps=4,batch_size=16,wall_seconds=20,checkpoint_every=2),
                methods=[dict(label='qrl',name='qrl',config={}),
                         dict(label='extra',name='local_complementarity',
                              config=dict(saddle_optimizer='extraadam',saddle_beta1=0.),training=dict(steps=2))])
    result=run_matrix(config,tmp_path/'runs')
    assert result['status']=='completed'
    a,b=[read_json(tmp_path/'runs'/s['path']/'run.json') for s in result['runs']]
    assert a['steps']==a['planned_steps']==4
    assert b['steps']==b['planned_steps']==2
    assert a['gradient_evaluations']==b['gradient_evaluations']==4
    assert a['transition_samples']==64 and b['transition_samples']==32
    config['methods'][1]['training']['unsupported']=1
    with pytest.raises(ValueError,match='method training'):
        run_matrix(config,tmp_path/'invalid')
