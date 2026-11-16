"""Train four paired endpoints; reads demand only, never reference flow/paths."""
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.native_margin.shared import sha,write,rows
from experiments.ogbench_superflow.experiment import runtime
from experiments.ogbench_superflow.fixed_goal.settings import CONFIG,OLD


def load_frozen(raw,out):
    f=json.loads((out/'frozen.json').read_text())
    assert f['config']==CONFIG
    for name,digest in {**f['sources'],**f['previous_sources']}.items():
        assert sha(ROOT/name)==digest,name
    for name,digest in f['inputs'].items():
        assert sha(raw/name)==digest,name
    for filename,key in [('query_distribution.npz','query_sha256'),('cases.json','cases_sha256'),('heldout.npz','heldout_sha256')]:
        assert sha(out/filename)==f[key],filename
    assert sha(OLD/'report.md')==f['previous_report_sha256']
    assert json.loads((out/'precheck.json').read_text())['passed']
    return f


def train(raw,out):
    common=runtime(raw)
    import flax
    import jax
    import optax
    import mujoco
    from utils.flax_utils import save_agent,restore_agent
    from experiments.ogbench_superflow.fixed_goal.model import FixedGoalSuperflow
    from experiments.ogbench_superflow.audit import check
    f=load_frozen(raw,out)
    assert not (out/'training_started.json').exists(),'Do not repeat a started run.'
    write(out/'training_started.json',dict(config=CONFIG,python=sys.version,executable=sys.executable,
          jax=jax.__version__,flax=flax.__version__,optax=optax.__version__,mujoco=mujoco.__version__,
          numpy=np.__version__,backend=jax.default_backend(),devices=[str(x) for x in jax.devices()],
          precheck_sha256=sha(out/'precheck.json')))
    base,cfg=common.load_base()
    assert common.tree_digest(base)==f['initial_agent_sha256']
    env,dataset,_=common.load_data(cfg);env.close()
    model=FixedGoalSuperflow(base,cfg,CONFIG);initial=model.initial()
    audit=check(model,initial)
    with np.load(out/'query_distribution.npz') as q:
        source_rows=q['source_rows'];goal=q['goal']
        probs={g:q['mu_'+g] for g in ('A','B')}
    sources=dataset.dataset['observations'][source_rows]
    assert np.all(np.linalg.norm(sources-goal,axis=1)>CONFIG['goal_radius'])
    assert np.all(np.linalg.norm(sources-np.asarray(f['probe']['case']['observation']),axis=1)>CONFIG['probe_exclusion_tolerance'])
    cdf={g:np.cumsum(p) for g,p in probs.items()}
    for g in cdf:cdf[g][-1]=1.
    audit.update(fixed_goal_source_initial=1.,queries_exclude_probe=True,
                 reference_flow_not_loaded=True,source_count=len(sources))
    write(out/'preflight.json',audit)
    agents={m+'_'+g:base for m in ('qrl','superflow') for g in ('A','B')}
    auxes={g:initial for g in ('A','B')}
    np.random.seed(CONFIG['sampling_seed']);query_rng=np.random.default_rng(CONFIG['sampling_seed'])
    historical=hashlib.sha256();full=hashlib.sha256();qh={g:hashlib.sha256() for g in ('A','B')}
    query_uniform=hashlib.sha256();entry_count=0;logs=[];start=time.monotonic()
    for step in range(1,CONFIG['steps']+1):
        ids=dataset.dataset.get_random_idxs(CONFIG['batch'])
        batch=dataset.sample(CONFIG['batch'],idxs=ids)
        for x in [ids,*[batch[k] for k in ('observations','next_observations','value_goals')]]:
            historical.update(x.tobytes())
        keep={k:np.asarray(batch[k]) for k in ('observations','next_observations','actions','value_goals','actor_goals')}
        for x in [ids,*keep.values()]:full.update(x.tobytes())
        entry_count+=int(np.sum((np.linalg.norm(keep['observations']-goal,axis=1)>1)
                               &(np.linalg.norm(keep['next_observations']-goal,axis=1)<=1)))
        uniforms=query_rng.random(CONFIG['batch']);query_uniform.update(uniforms.tobytes())
        for g in ('A','B'):
            positions=np.searchsorted(cdf[g],uniforms,side='right')
            queries=sources[positions]
            qh[g].update(source_rows[positions].tobytes());qh[g].update(queries.tobytes())
            key='qrl_'+g
            agents[key],info=model.qrl_update(agents[key],keep,queries,goal)
            values={k:float(v) for k,v in info.items()};assert np.isfinite(list(values.values())).all()
            logs.append(dict(step=step,arm=key,**values))
            key='superflow_'+g
            agents[key],auxes[g],info=model.update(agents[key],auxes[g],keep,queries,goal)
            values={k:float(v) for k,v in info.items()};assert np.isfinite(list(values.values())).all()
            logs.append(dict(step=step,arm=key,**values))
        if step%32==0:
            rows(out/'training.csv',logs)
            print('Update',step,'seconds',round(time.monotonic()-start,1),
                  'last',json.dumps({r['arm']:{k:r[k] for k in ('R','S','w_mean') if k in r} for r in logs[-4:]}),flush=True)
        if time.monotonic()-start>CONFIG['seconds_limit']:raise TimeoutError('Frozen training budget exceeded')
    assert historical.hexdigest()==f['historical_stream_sha256']
    assert full.hexdigest()=='3157947137af28e346493e5dffc42334857eaa92faa901b7c3ad7426de1aa491'
    assert common.tree_digest(base)==f['initial_agent_sha256']
    endpoint=100000+CONFIG['steps'];checkpoints={}
    for key,agent in agents.items():
        assert int(agent.network.opt_state[0].count)==endpoint
        assert int(agent.network.step)==endpoint+1
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(agent))
        path=out/key;path.mkdir()
        save_agent(agent,str(path),endpoint)
        assert common.tree_equal(restore_agent(base,str(path),endpoint),agent)
        record=dict(agent_sha256=sha(path/f'params_{endpoint}.pkl'),roundtrip=True,step=endpoint)
        if key.startswith('superflow'):
            aux=auxes[key[-1]]
            for name in ('modules_dynamics','modules_lam'):
                assert common.tree_equal(agent.network.params[name],base.network.params[name])
                for moment in ('mu','nu'):
                    assert common.tree_equal(getattr(agent.network.opt_state[0],moment)[name],getattr(base.network.opt_state[0],moment)[name])
            state=jax.tree_util.tree_map(np.asarray,flax.serialization.to_state_dict(aux))
            with (path/'flow_dual.pkl').open('wb') as file:pickle.dump(state,file)
            with (path/'flow_dual.pkl').open('rb') as file:restored=flax.serialization.from_state_dict(initial,pickle.load(file))
            assert common.tree_equal(restored,aux)
            record.update(aux_sha256=sha(path/'flow_dual.pkl'),inactive_modules_unchanged=True,
                          w_adam_steps=int(aux['w_opt'][0].count),u_adam_steps=int(aux['u_opt'][0].count))
        checkpoints[key]=record
    load_frozen(raw,out)
    write(out/'training_complete.json',dict(completed=True,steps=CONFIG['steps'],arms=4,
          transition_reads_per_arm=CONFIG['steps']*CONFIG['batch'],
          source_query_reads_per_arm=CONFIG['steps']*CONFIG['batch'],
          historical_stream_sha256=historical.hexdigest(),full_stream_sha256=full.hexdigest(),
          query_stream_sha256={g:h.hexdigest() for g,h in qh.items()},
          shared_query_uniform_sha256=query_uniform.hexdigest(),
          sampled_goal_entry_transitions=entry_count,shared_stream_verified=True,
          checkpoints=checkpoints,seconds=time.monotonic()-start))
    print('Four fixed-goal endpoints saved; historical edge stream verified.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('precheck','train','evaluate'))
    p.add_argument('raw',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();raw=args.raw.resolve();out=args.output.resolve()
    if args.stage=='precheck':
        from experiments.ogbench_superflow.fixed_goal.precheck import precheck
        precheck(raw,out)
    elif args.stage=='train':train(raw,out)
    else:
        common=runtime(raw)
        from experiments.ogbench_superflow.fixed_goal.evaluate import evaluate
        evaluate(raw,out,common)
