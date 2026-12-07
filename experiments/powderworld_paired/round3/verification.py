"""Reload paired optimizer states, replay the sampler and independently check exact log counts."""
from collections import Counter
from hashlib import sha256
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fixture import digest
from full_data import audit_minibatch, file_hash, hinge_penalty
from round2 import decode, read, read_inputs, save_json
from small import archive, input_dir, methods, run_dir
from training import endpoint,initialize,probabilities,tree_digest


def parameter_check(agent,obs,record,initial_rows):
    rng=np.random.default_rng(250612)
    sample=np.r_[initial_rows,rng.choice(np.flatnonzero(record>=0),size=32,replace=False)]
    _,first,inverse,counts=np.unique(record[sample],return_index=True,return_inverse=True,return_counts=True)
    inv=jnp.asarray(inverse.ravel())
    q=jnp.asarray(counts[inverse.ravel()]/len(sample),jnp.float32)
    src,successor=obs[sample[first]],obs[sample[first]+1]
    def objective(params, weighted):
        d=agent.network.select('value')(src,successor,params=params)
        return hinge_penalty(d[inv],1/q) if weighted else 2*jnp.sum(jax.nn.relu(d-1))
    p=agent.network.params
    v1,g1=jax.value_and_grad(objective)(p,True)
    v2,g2=jax.value_and_grad(objective)(p,False)
    delta=jax.tree_util.tree_map(jnp.subtract,g1,g2)
    norm=float(optax.global_norm(g2))
    error=float(optax.global_norm(delta))
    np.testing.assert_allclose(v1,v2,rtol=2e-6)
    assert norm>0 and error/norm<3e-6
    return dict(actual_record_rows=sample.tolist(),distinct_edges=len(first),small_population_q=q.tolist(),
                weighted_record_penalty=float(v1),unique_edge_sum=float(v2),unique_parameter_gradient_l2=norm,
                difference_l2=error,relative_l2=error/norm)


def check_compact_sampler(sampler,batch_size):
    from utils.datasets import Dataset,GCDataset
    fields=dict(sampler.gc.dataset)
    fields['observations']=sampler.obs
    direct=GCDataset(Dataset.create(**fields),sampler.gc.config)
    saved=np.random.get_state()
    try:
        np.random.seed(90418)
        for _ in range(3):
            before=np.random.get_state()
            indexed,_=sampler.sample(batch_size)
            after=np.random.get_state()
            np.random.set_state(before)
            upstream=direct.sample(batch_size)
            for k in ('observations','next_observations','value_goals','actor_goals','actions'):
                np.testing.assert_array_equal(indexed[k],upstream[k])
            finish=np.random.get_state()
            assert np.array_equal(after[1],finish[1]) and after[2:]==finish[2:]
    finally:
        np.random.set_state(saved)


def check_evaluation_paths(folder,agents,sampler,cfg,cursor):
    """Exercise all five resets and the real aggregation without publishing a trial endpoint."""
    import csv
    import tempfile
    from pathlib import Path
    import gymnasium as gym
    from public_train import evaluate
    if (folder/'evaluation_smoke.json').exists():
        return
    state=np.random.get_state()
    try:
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp)
            save_json(tmp/'edge_audit.json',read(folder/'edge_audit.json'))
            evaluate(tmp,agents,sampler,{**cfg,'eval_episodes':1},0)
            after=np.random.get_state()
            assert np.array_equal(state[1],after[1]) and state[2:]==after[2:]
            with (tmp/'evaluation'/'0'/'episodes.csv').open() as f:
                rows=list(csv.DictReader(f))
            assert len(rows)==10 and {r['method'] for r in rows}=={'B','QRL'}
            tasks=sorted({(int(r['task']),r['task_name']) for r in rows})
            assert len(tasks)==5 and all(1<=int(r['steps'])<=500 for r in rows)
        # Check a positive native terminal using the official plant goal action sequence.
        np.random.seed(9041)
        env=gym.make('powderworld-easy-v0')
        try:
            env.reset(seed=9041,options={'task_id':1})
            steps=0
            done=False
            for sem in env.unwrapped.task_infos[0]['action_seq']:
                for _ in range(3):
                    _,_,term,trunc,info=env.step(env.unwrapped.semantic_action_to_action(*sem))
                    steps+=1
                    if term or trunc:
                        done=True
                        break
                if done:
                    break
            assert done and term and info['success']==1
        finally:
            env.close()
        save_json(folder/'evaluation_smoke.json',dict(supervised_cursor=cursor,matched_rollouts=10,tasks=tasks,
                  training_rng_unchanged=True,native_reference_task=1,native_reference_success=1,
                  native_reference_steps=steps))
    finally:
        np.random.set_state(state)


def public_check(out,cfg):
    from public_report import evaluation_folders
    from public_train import episode_seeds,restore,setup,probe
    folder=out/'public'
    data=folder/'data'
    audit=read(folder/'edge_audit.json')
    archive_path=data/(cfg['public']['dataset']+'.npz')
    if archive_path.exists():
        assert file_hash(archive_path)==audit['archive_sha256']
    assert file_hash(data/'observations.npy')==audit['observation_file_sha256']
    assert file_hash(data/'edge_index.npz')==audit['index_sha256']
    raw=[np.load(data/(k+'.npy'),mmap_mode='r') for k in ('observations','actions','terminals')]
    obs,actions,terminal=raw
    with np.load(data/'edge_index.npz') as idx:
        ids,reps,edges,counts,record=[idx[k] for k in ('state_ids','representatives','edges','counts','record_edge')]
    for lo in range(0,len(obs),512):
        sl=slice(lo,lo+512)
        if not np.array_equal(obs[sl],obs[reps[ids[sl]]]):
            raise ValueError('State IDs disagree with raw pixels')
    valid=np.flatnonzero(terminal==0)
    base=len(reps)
    actions_n=int(actions.max())+1
    def key(s,a,d):
        return (s.astype(np.int64)*actions_n+a)*base+d
    unique,mult=np.unique(key(ids[valid],actions[valid],ids[valid+1]),return_counts=True)
    np.testing.assert_array_equal(unique,key(*edges.T))
    np.testing.assert_array_equal(mult,counts)
    np.testing.assert_array_equal(terminal!=0,record==-1)
    np.testing.assert_array_equal(np.bincount(record[valid]),counts)
    population_inverse_q_mean=float(np.mean(len(valid)/counts[record[valid]]))
    np.testing.assert_allclose(population_inverse_q_mean,len(unique),rtol=1e-12)
    check=audit_minibatch(obs,actions,counts,record)
    if 'exhaustive_check' in audit:
        assert check==audit['exhaustive_check']
    # A hard link captures one complete version even if the trainer publishes the next one concurrently.
    checkpoints=folder/'checkpoints'
    snapshot=checkpoints/f'.verify-{os.getpid()}.msgpack'
    os.link(checkpoints/'latest.msgpack',snapshot)
    try:
        blob=snapshot.read_bytes()
        sampler,templates,ident=setup(folder,cfg['public'])
        init_state=np.random.get_state()
        check_compact_sampler(sampler,cfg['public']['batch_size'])
        parameter_audit=parameter_check(templates['B'],obs,record,check['rows'])
        save_json(folder/'importance_gradient.json',parameter_audit)
        agents,cursor,chain,elapsed=restore(blob,templates,ident)
        restored_rng=np.random.get_state()
        np.random.set_state(init_state)
        rolling='0'*64
        for _ in range(cursor):
            idx=sampler.gc.sample(cfg['public']['batch_size'])
            fields=('observations','next_observations','value_goals','actor_goals')
            sig=digest(*(idx[k] for k in fields),idx['actions'],sampler.record_edge[idx['observations']])
            rolling=sha256(bytes.fromhex(rolling)+bytes.fromhex(sig)).hexdigest()
        assert rolling==chain
        calculated=np.random.get_state()
        assert calculated[0]==restored_rng[0] and np.array_equal(calculated[1],restored_rng[1]) and calculated[2:]==restored_rng[2:]
        batch,sig=sampler.sample(cfg['public']['batch_size'])
        np.random.set_state(restored_rng)
        other,sig2=sampler.sample(cfg['public']['batch_size'])
        assert sig==sig2 and all(np.array_equal(v,other[k]) for k,v in batch.items())
        probes={s:{k:float(v) for k,v in jax.device_get(probe(a,jax.device_put(batch))).items()} for s,a in agents.items()}
        assert all(np.isfinite(list(m.values())).all() for m in probes.values())
        check_evaluation_paths(folder,agents,sampler,cfg['public'],cursor)
        snapname=f'supervised_{cursor:06d}.msgpack'
        snapshot.replace(checkpoints/snapname)
    finally:
        if snapshot.exists():
            snapshot.unlink()
    ev={}
    import csv
    for k,stage in evaluation_folders(out).items():
        with (stage/'episodes.csv').open() as f:
            rows=list(csv.DictReader(f))
        summary=read(stage/'paired.json')
        n=cfg['public']['eval_episodes'] if k!=cfg['public']['future_updates'] else 50
        assert len(rows)==10*n
        keyed={(int(r['task']),int(r['episode']),r['method']):r for r in rows}
        for task in range(1,6):
            for i in range(1,n+1):
                a,b=keyed[task,i,'QRL'],keyed[task,i,'B']
                for field in ('env_seed','policy_seed','initial_sha256','goal_sha256'):
                    assert a[field]==b[field]
                assert tuple(map(int,(a['env_seed'],a['policy_seed'])))==episode_seeds(cfg['public'],task,i)
                for row in (a,b):
                    assert 1<=int(row['steps'])<=500 and int(row['success']) in (0,1)
        rates={m:np.mean([int(r['success']) for r in rows if r['method']==m]) for m in ('QRL','B')}
        for m in rates:
            np.testing.assert_allclose(rates[m],summary[m])
        np.testing.assert_allclose(rates['B']-rates['QRL'],summary['B_minus_QRL'])
        ev[str(k)]=len(rows)
    verified=dict(cursor=cursor,train_seconds=elapsed,batch_size=cfg['public']['batch_size'],chain_sha256=chain,
        next_batch_sha256=sig,checkpoint='checkpoints/'+snapname,checkpoint_sha256=sha256(blob).hexdigest(),
        counts_reconstructed_from_all_valid_rows=len(valid),unique_edges_verified=len(unique),all_pixel_rows_verified=len(obs),
        full_pixel_official_batches_matched=3,population_inverse_q_mean=population_inverse_q_mean,
        model_sha256={s:tree_digest(a.network.params) for s,a in agents.items()},adam_sha256={s:tree_digest(a.network.opt_state) for s,a in agents.items()},
        adam_step={s:int(a.network.opt_state[0].count) for s,a in agents.items()},probes=probes,
        importance_gradient_relative_l2=parameter_audit['relative_l2'],completed_evaluation_episodes=ev)
    save_json(folder/'verification.json',verified)
    print('Reconstructed all edge counts and the public batch stream, both Adam states at',cursor,flush=True)
    return verified


def verify(out,cfg):
    from natural import select
    from round3_report import produce
    from round2 import inputs
    from round2_report import csv_bytes
    select(out,cfg)
    tables=produce(out,cfg)
    public=public_check(out,cfg) if (out/'public'/'checkpoints'/'latest.msgpack').exists() else None
    parent=read(archive(cfg)/'round2_manifest.json')
    regenerated=inputs(archive(cfg),parent['design'],parent['settings'],None,verify=True)
    assert json.loads(json.dumps(regenerated))==parent['cases']
    old=cfg['small']['existing_cases']
    new=read(out/'small'/'selection.json')['cases']
    steps=cfg['small']['readout_steps'][:2]
    expected=sum(len(methods(c,cfg)) for c in [*old,*new])*len(cfg['small']['seeds'])
    bystep=Counter(r['step'] for r in tables['checkpoints'])
    if bystep!={step:expected for step in steps}:
        raise ValueError(f'Missing small paired readouts {dict(bystep)}, expected {expected} at each step')
    count=0
    inits={}
    coverage=[]
    for case in [*old,*new]:
        graph,weights,queries,actor_goals,truth=read_inputs(input_dir(out,cfg,case))
        held=set(map(tuple,truth.get('heldout_pairs',[])))
        sampled=set(map(tuple,np.unique(queries.reshape(-1,2),axis=0)))
        assert not held&sampled
        assert all(graph.reach[s,g] for s,g in sampled)
        assert all((s,g) in sampled or (s,g) in held for s,g,_ in truth['long_pairs'])
        assert graph.reach[graph.edges[:,2],actor_goals].all()
        if case in old:
            assert parent['cases'][case]['tape_sha256']==digest(queries,actor_goals)
        else:
            assert truth['tape_sha256']==digest(queries,actor_goals)
            coverage.append(dict(case=case,heldout=len(held),heldout_in_critic_draws=len(held&sampled),
                            certified_long_pairs=len(truth['long_pairs']),native_edges=len(graph.edges)))
        probes=np.asarray([g['node'] for g in truth['goals'].values()],np.int32)
        for seed in cfg['small']['seeds']:
            settings={**parent['settings'],'network_seed':seed}
            agent=initialize(graph,truth['action_count'],settings)
            ih=tree_digest(agent.network.params)
            assert inits.setdefault(seed,ih)==ih
            saved=parent if case in old and seed==0 else read(out/'small'/f'seed{seed}'/case/'manifest.json')
            signature={k:v for k,v in saved.items() if k!='run_sha256'}
            assert sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()==saved['run_sha256']
            frozen=saved['cases'][case]
            assert frozen['graph_sha256']==digest(graph.pixels,graph.edges,graph.groups,graph.reach)
            assert frozen['tape_sha256']==digest(queries,actor_goals)
            assert frozen['weight_sha256']=={k:digest(v) for k,v in weights.items()}
            assert saved['init_sha256']==ih and saved['initial_adam_sha256']==tree_digest(agent.network.opt_state)
            for m,f in methods(case,cfg):
                identity=digest(np.frombuffer(json.dumps([saved['run_sha256'],case,m,f],separators=(',',':')).encode(),np.uint8))
                path=run_dir(out,cfg,case,seed,m,f)
                p,_=probabilities(graph,weights[f])
                for k in steps:
                    model=decode((path/f'step_{k:04d}.msgpack').read_bytes(),agent,k,identity)
                    actual=endpoint(model,graph.pixels,graph.edges,p,3 if m=='B' else 4,truth['start'],probes)
                    with np.load(path/f'step_{k:04d}.npz') as ep:
                        for key,v in zip(('raw','delivered','denominator','lam','actor_probs'),actual):
                            np.testing.assert_array_equal(v,ep[key])
                        info=json.loads(str(ep['metadata']))
                        assert info['adam_sha256']==tree_digest(model.network.opt_state) and info['params_sha256']==tree_digest(model.network.params)
                    count+=1
    assert len(set(inits.values()))==len(cfg['small']['seeds'])
    assert len(tables['seed_gate'])==len(steps)*len(cfg['small']['seeds'])
    for table,rows in tables.items():
        assert (out/'small'/(table+'.csv')).read_bytes()==csv_bytes(rows)
    max_risk_error=max(abs(r['delivered_risk']-.05) for r in tables['risks'] if r['method']=='budget')
    assert max_risk_error<1e-6
    import csv
    old_metrics={}
    for key,case_field,mae_field,scale_field in [('custom_long_metrics','layout','long_mae','aligned_long_mae'),
                                                ('official_play','layout','mean_abs_error','aligned_mae')]:
        with (archive(cfg)/(key+'.csv')).open() as f:
            for row in csv.DictReader(f):
                old_metrics[row[case_field],row['method'],row['frequency'],int(row['step'])]=[float(row[mae_field]),float(row[scale_field])]
    for r in tables['distances']:
        if r['archive_seed0']:
            ref=old_metrics[r['case'],r['method'],r['frequency'],r['step']]
            np.testing.assert_allclose([r['mae'],r['aligned_mae']],ref,rtol=1e-10,atol=1e-10)
    result=dict(small_checkpoints_reloaded=count,small_checkpoints_per_stage=dict(bystep),
              reused_seed0_readouts=len(steps)*sum(len(methods(c,cfg)) for c in old),
              new_trained_arms=expected-sum(len(methods(c,cfg)) for c in old),distinct_init_hashes=inits,
              round2_inputs_replayed=len(regenerated),max_small_delivered_budget_residual=max_risk_error,
              heldout_audit=coverage)
    if public:
        result.update(public_supervised_cursor=public['cursor'],public_verification='public/verification.json',
                      public_completed_evaluations=public['completed_evaluation_episodes'])
    save_json(out/'verification.json',result)
    print(f'Verified {count} small checkpoints, planted/recorded truths and grouped holdouts.',flush=True)
