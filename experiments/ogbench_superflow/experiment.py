"""Freeze inputs, then train four paired neural arms without environment calls."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.ogbench_superflow.settings import CONFIG,HERE,FROZEN_PROBE,THEORY_COMMIT,ENV
from experiments.native_margin.shared import sha,write,rows


def runtime(raw):
    sys.path.insert(0,str(raw/'experiments/ogbench_critic'))
    import common
    return common


def load_frozen(raw,out,common):
    f=json.loads((out/'frozen.json').read_text())
    assert f['config']==CONFIG
    for name,digest in f['sources'].items():
        assert sha(ROOT/name)==digest,name
    for name,digest in f['inputs'].items():
        assert sha(raw/name)==digest,name
    assert sha(FROZEN_PROBE)==f['historical_probe_sha256']
    return f


def freeze(raw,out,common):
    from experiments.ogbench_diagnostics import core
    from experiments.query_mix_risk.experiment import input_manifest
    out.mkdir(parents=True,exist_ok=False)
    (out/'PROTOCOL.md').write_bytes((HERE/'PROTOCOL.md').read_bytes())
    doc=subprocess.check_output(['git','show',f'{THEORY_COMMIT}:QRL_LOCAL_COMPLEMENTARITY.md'],cwd=ROOT)
    (out/'QRL_LOCAL_COMPLEMENTARITY.md').write_bytes(doc)
    probe=json.loads(FROZEN_PROBE.read_text())
    inputs=input_manifest(raw,common)
    assert inputs==probe['inputs']
    base,cfg=common.load_base()
    assert cfg['quasimetric_type']=='iqe' and cfg['lr']==CONFIG['lr'] and cfg['eps']==.05
    env,train,val=common.load_data(cfg)
    assert env.spec.max_episode_steps==CONFIG['rho']==CONFIG['official_horizon']
    assert env.unwrapped._goal_tol==CONFIG['goal_radius'] and env.unwrapped._success_timing=='post'
    case={k:np.asarray(v) if isinstance(v,list) else v for k,v in probe['case'].items()}
    core.load_case(env,case)
    successors,_=core.candidates(env,np.asarray(probe['actions']))
    np.testing.assert_array_equal(successors,probe['true_successors'])
    cases=[dict(name='probe',cohort='query',horizon=CONFIG['probe_horizon'],**probe['case'])]
    atoms={}
    for group,records in probe['selection']['matched'].items():
        atoms[group]=[probe['case']['observation']]+[r['source'] for r in records]
        np.testing.assert_array_equal(train.dataset['observations'][[r['source_row'] for r in records]],np.asarray(atoms[group][1:]))
        for i,r in enumerate(records):
            env.reset(seed=0,options=dict(task_id=3))
            env.unwrapped.set_goal(goal_xy=np.asarray(probe['case']['goal']))
            env.unwrapped.set_state(np.asarray(r['source']),np.zeros(2))
            cases.append(dict(name=f'background_{group}_{i}',cohort='query',horizon=CONFIG['probe_horizon'],seed=0,task=3,
                        observation=env.unwrapped.get_ob().tolist(),goal=probe['case']['goal'],integration=core.save_integration(env).tolist()))
    np.random.seed(CONFIG['official_seed']);env.action_space.seed(CONFIG['official_seed'])
    for task in range(1,6):
        for episode in range(CONFIG['official_episodes_per_task']):
            ob,info=env.reset(seed=CONFIG['official_seed'],options=dict(task_id=task,render_goal=False))
            cases.append(dict(name=f'task{task}_{episode}',cohort='official',horizon=CONFIG['official_horizon'],seed=CONFIG['official_seed'],task=task,
                         observation=ob.tolist(),goal=info['goal'].tolist(),integration=core.save_integration(env).tolist()))
    assert len(cases)==44
    write(out/'cases.json',cases)
    np.random.seed(CONFIG['validation_seed'])
    ids=val.dataset.get_random_idxs(CONFIG['validation_size'])
    batch=val.sample(len(ids),idxs=ids,evaluation=True)
    selected={key:np.asarray(batch[key]) for key in ('observations','next_observations','actions','value_goals')}
    np.savez_compressed(out/'heldout.npz',indices=ids,**selected)
    sources=list(HERE.glob('*.py'))+[HERE/'PROTOCOL.md',ROOT/'experiments/local_complementarity/superflow.py',
              ROOT/'experiments/query_mix_risk/experiment.py',ROOT/'experiments/ogbench_diagnostics/core.py']
    f=dict(config=CONFIG,agent_config=cfg,inputs=inputs,raw=str(raw),env_spec=env.spec.id,
           probe=probe,atoms=atoms,initial_agent_sha256=common.tree_digest(base),
           sources={str(p.relative_to(ROOT)):sha(p) for p in sources},historical_probe_sha256=sha(FROZEN_PROBE),
           theory_commit=THEORY_COMMIT,theory_sha256=hashlib.sha256(doc).hexdigest(),
           cases_sha256=sha(out/'cases.json'),heldout_sha256=sha(out/'heldout.npz'),
           historical_stream_sha256=json.loads((ROOT/'results/query_mix_risk_20261106/results.json').read_text())['shared_stream_sha256'])
    write(out/'frozen.json',f)
    env.close()
    print('Frozen four arms, 44 paired execution cases, 8192 held-out transitions and original action probes.',flush=True)


def train(raw,out,common):
    import flax
    import jax
    import optax
    import mujoco
    from utils.flax_utils import save_agent,restore_agent
    from experiments.ogbench_superflow.superflow import NeuralSuperflow
    from experiments.ogbench_superflow.audit import check
    f=load_frozen(raw,out,common)
    assert not (out/'training_started.json').exists(),'Do not repeat a started training run.'
    write(out/'training_started.json',dict(config=CONFIG,python=sys.version,executable=sys.executable,
           jax=jax.__version__,flax=flax.__version__,optax=optax.__version__,mujoco=mujoco.__version__,
           numpy=np.__version__,backend=jax.default_backend(),devices=[str(x) for x in jax.devices()]))
    base,cfg=common.load_base()
    assert common.tree_digest(base)==f['initial_agent_sha256']
    env,dataset,_=common.load_data(cfg);env.close()
    model=NeuralSuperflow(base,cfg,CONFIG);initial_aux=model.initial()
    write(out/'preflight.json',check(model,initial_aux))
    agents={f'{method}_{group}':base for method in ('qrl','superflow') for group in ('A','B')}
    auxes={group:initial_aux for group in ('A','B')}
    atoms={group:np.asarray(x,np.float32) for group,x in f['atoms'].items()}
    goal=np.asarray(f['probe']['case']['goal'],np.float32)
    np.random.seed(CONFIG['sampling_seed']); historical=hashlib.sha256(); full=hashlib.sha256()
    logs=[];start=time.monotonic()
    for step in range(1,CONFIG['steps']+1):
        ids=dataset.dataset.get_random_idxs(CONFIG['batch'])
        batch=dataset.sample(CONFIG['batch'],idxs=ids)
        for x in [ids,*[batch[k] for k in ('observations','next_observations','value_goals')]]:
            historical.update(x.tobytes())
        keep={key:np.asarray(batch[key]) for key in ('observations','next_observations','actions','value_goals','actor_goals')}
        for x in [ids,*keep.values()]:full.update(x.tobytes())
        for group in ('A','B'):
            key=f'qrl_{group}'
            agents[key],info=model.qrl_update(agents[key],keep,atoms[group],goal)
            values={k:float(v) for k,v in info.items()};assert np.isfinite(list(values.values())).all()
            logs.append(dict(step=step,arm=key,**values))
            key=f'superflow_{group}'
            agents[key],auxes[group],info=model.update(agents[key],auxes[group],keep,atoms[group],goal)
            values={k:float(v) for k,v in info.items()};assert np.isfinite(list(values.values())).all()
            logs.append(dict(step=step,arm=key,**values))
        if step%32==0:
            rows(out/'training.csv',logs)
            print('Update',step,'seconds',round(time.monotonic()-start,1),
                  'last',json.dumps({r['arm']:{k:r[k] for k in ('R','S','w_mean') if k in r} for r in logs[-4:]}),flush=True)
        if time.monotonic()-start>CONFIG['seconds_limit']:
            raise TimeoutError('Frozen wall-clock budget exceeded')
    assert historical.hexdigest()==f['historical_stream_sha256']
    assert common.tree_digest(base)==f['initial_agent_sha256']
    endpoint=100000+CONFIG['steps'];checkpoints={}
    for key,agent in agents.items():
        assert int(agent.network.opt_state[0].count)==endpoint
        assert int(agent.network.step)==endpoint+1
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(agent))
        path=out/key;path.mkdir()
        save_agent(agent,str(path),endpoint)
        loaded=restore_agent(base,str(path),endpoint)
        assert common.tree_equal(loaded,agent)
        checks=dict(agent_sha256=sha(path/f'params_{endpoint}.pkl'),roundtrip=True,step=endpoint)
        if key.startswith('superflow'):
            auxiliary=auxes[key[-1]]
            for name in ('modules_dynamics','modules_lam'):
                assert common.tree_equal(agent.network.params[name],base.network.params[name])
                for moment in ('mu','nu'):
                    assert common.tree_equal(getattr(agent.network.opt_state[0],moment)[name],getattr(base.network.opt_state[0],moment)[name])
            state=jax.tree_util.tree_map(np.asarray,flax.serialization.to_state_dict(auxiliary))
            with (path/'flow_dual.pkl').open('wb') as file:pickle.dump(state,file)
            with (path/'flow_dual.pkl').open('rb') as file:restored=flax.serialization.from_state_dict(initial_aux,pickle.load(file))
            assert common.tree_equal(restored,auxiliary)
            checks.update(aux_sha256=sha(path/'flow_dual.pkl'),inactive_modules_unchanged=True)
        checkpoints[key]=checks
    load_frozen(raw,out,common)
    write(out/'training_complete.json',dict(completed=True,steps=CONFIG['steps'],arms=4,
            transition_reads_per_arm=CONFIG['steps']*CONFIG['batch'],native_query_reads_per_arm=CONFIG['steps']*CONFIG['batch'],
            fixed_query_evaluations_per_arm=CONFIG['steps']*10,
            historical_stream_sha256=historical.hexdigest(),full_stream_sha256=full.hexdigest(),
            shared_stream_verified=True,checkpoints=checkpoints,seconds=time.monotonic()-start))
    print('Four paired training arms complete; original shared stream verified.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','train','evaluate'))
    parser.add_argument('raw',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();raw=args.raw.resolve();out=args.output.resolve();common=runtime(raw)
    if args.stage=='evaluate':
        from experiments.ogbench_superflow.evaluate import evaluate
        evaluate(raw,out,common)
    else:
        (freeze if args.stage=='freeze' else train)(raw,out,common)
