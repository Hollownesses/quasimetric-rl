"""Rebuild the small graphs and reload their paired optimizer checkpoints."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from fixture import digest
from round2 import decode, read, read_inputs, save_json
from small import archive, input_dir, methods, run_dir
from training import endpoint,initialize,probabilities,tree_digest


def verify(out,cfg):
    from natural import select
    from round3_report import produce
    from round2 import inputs
    from round2_report import csv_bytes
    select(out,cfg)
    tables=produce(out,cfg)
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
    save_json(out/'verification.json',dict(small_checkpoints_reloaded=count,small_checkpoints_per_stage=dict(bystep),
              reused_seed0_readouts=len(steps)*sum(len(methods(c,cfg)) for c in old),
              new_trained_arms=expected-sum(len(methods(c,cfg)) for c in old),distinct_init_hashes=inits,
              round2_inputs_replayed=len(regenerated),max_small_delivered_budget_residual=max_risk_error,
              heldout_audit=coverage))
    print(f'Verified {count} small checkpoints, planted and recorded truths, and grouped holdouts.',flush=True)
