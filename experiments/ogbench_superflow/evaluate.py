"""Held-out measures, fixed-action probes and paired real environment rollouts."""
import hashlib
import json
import pickle
import time
from pathlib import Path
import numpy as np
import flax
import gymnasium as gym

from experiments.ogbench_superflow.settings import CONFIG
from experiments.ogbench_superflow.experiment import load_frozen
from experiments.ogbench_superflow.superflow import NeuralSuperflow
from experiments.native_margin.shared import sha,write,rows
from experiments.ogbench_diagnostics import core
from utils.flax_utils import restore_agent


def partition_test(batch,w,atoms,goal):
    """Empirical bounded indicator witness on a fixed joint state/goal grid."""
    s,t,g=(np.asarray(batch[k]) for k in ('observations','next_observations','value_goals'))
    n=len(s); residual={}; h=CONFIG['test_cell_width']; radius=CONFIG['goal_radius']
    def add(states,goals,mass,group):
        valid=np.linalg.norm(states-goals,axis=1)>radius
        keys=np.c_[np.full(len(states),group),np.floor(states/h),np.floor(goals/h)].astype(int)
        for key,value,ok in zip(keys,mass,valid):
            if ok:
                key=tuple(key);residual[key]=residual.get(key,0.)+float(value)
    add(s,g,np.full(n,.5/n),0)
    add(atoms,np.broadcast_to(goal,atoms.shape),np.r_[.05,np.full(len(atoms)-1,.45/(len(atoms)-1))],1)
    for k,goals in enumerate((g,np.broadcast_to(goal,g.shape))):
        mass=.5*w[k]/n
        add(s,goals,-mass,k);add(t,goals,mass,k)
    values=np.array(list(residual.values()))
    qmass=.5*np.mean(np.linalg.norm(s-g,axis=1)>radius)+.05*(np.linalg.norm(atoms[0]-goal)>radius)+.45*np.mean(np.linalg.norm(atoms[1:]-goal,axis=1)>radius)
    absorbed=sum(.5*np.mean(w[k]*(np.linalg.norm(t-goals,axis=1)<=radius)) for k,goals in enumerate((g,np.broadcast_to(goal,g.shape))))
    assert abs(values.sum()-(qmass-absorbed))<2e-6
    records=[dict(stratum=key[0],sx=key[1],sy=key[2],gx=key[3],gy=key[4],query_minus_net_outflow=value)
             for key,value in sorted(residual.items())]
    return dict(positive_deficit_sum=float(np.maximum(values,0).sum()),
                maximum_cell_deficit=float(max(0.,values.max())),cells=len(values),
                query_mass=float(qmass),absorbed_flow_mass=float(absorbed),
                total_signed_deficit=float(values.sum()),
                interpretation='Held-out empirical finite-partition test, not complete continuous D(f); positive-part sampling bias remains.'),records


def diagnostics(agent,aux,model,batch,atoms,goal,common):
    parts=[]
    for lo in range(0,len(batch['observations']),CONFIG['scan_batch']):
        sub={k:v[lo:lo+CONFIG['scan_batch']] for k,v in batch.items()}
        if aux is not None:
            parts.append({k:np.asarray(v) for k,v in model.quantities(agent,aux,sub,atoms,goal).items()})
        else:
            edge=np.asarray(common.distances(agent,sub['observations'],sub['next_observations']))
            parts.append(dict(risk=np.maximum(edge-1,0)**2))
    R=float(np.mean(np.concatenate([p['risk'] for p in parts]),dtype=np.float64))
    if aux is None:
        return dict(R=R,S=None,flow=None,one_sided_test=None,lam=float(agent.network.select('lam')())),None
    # Keep native and fixed-goal strata aligned with the original held-out rows.
    arrays={key:np.concatenate([p[key].reshape(2,-1) for p in parts],axis=1)
            for key in ('w','A','us','ut','log_prob')}
    w=arrays['w'].astype(np.float64); A=arrays['A'];u=arrays['us'];ut=arrays['ut']
    source=float(np.mean([p['source'] for p in parts]))
    coupling=float(np.mean(w*(ut-u)))
    test,cells=partition_test(batch,w,atoms,goal)
    flat=w.ravel();mass=float(flat.mean())
    flow=dict(mean=mass,native_mean=float(w[0].mean()),fixed_mean=float(w[1].mean()),
              p50=float(np.quantile(flat,.5)),p90=float(np.quantile(flat,.9)),p99=float(np.quantile(flat,.99)),
              maximum=float(flat.max()),fraction_below_1e_3=float(np.mean(flat<1e-3)),
              effective_sample_fraction=float(flat.sum()**2/(len(flat)*np.sum(flat**2))) if np.any(flat) else 0.)
    S=float(np.mean(w*np.maximum(A,0)))
    return dict(S=S,R=R,H_current_u=S+CONFIG['risk_weight']*R+source+coupling,
                source_u=source,coupling_u=coupling,one_sided_test=test,
                learned_u_deficit_signed=source+coupling,
                learned_u_positive_test_normalized=max(0.,source+coupling)/CONFIG['rho'],
                u_mean=float(u.mean()),u_max=float(u.max()),u_fraction_near_upper=float(np.mean(u>=.99*CONFIG['rho'])),
                unweighted_positive_bellman=float(np.maximum(A,0).mean()),
                actor_weighted_nll=float(-np.mean(w*arrays['log_prob'])),flow=flow),cells


def probe_scores(agent,aux,model,f,batch,common):
    p=f['probe'];g=np.asarray(p['case']['goal'],np.float32)
    points=np.asarray([p['case']['observation'],*p['suffix_anchors'].values(),*p['true_successors']],np.float32)
    d=np.asarray(common.distances(agent,points,np.broadcast_to(g,points.shape)))
    scale=float(np.mean(np.asarray(common.distances(agent,batch['observations'][:2048],batch['value_goals'][:2048]))))
    s=np.broadcast_to(np.asarray(p['case']['observation'],np.float32),(2,2));goals=np.broadcast_to(g,s.shape)
    a=np.asarray(p['actions'],np.float32)
    lp=np.asarray(model.actor_log_prob(agent.network.params['modules_actor'],s,a,goals))
    result=dict(J_s=float(d[0]),J_A=float(d[1]),J_B=float(d[2]),Q_A=float(1+d[3]),Q_B=float(1+d[4]),
                m=float(d[4]-d[3]),scale=scale,scaled_m=float((d[4]-d[3])/scale),
                actor_logprob_A=float(lp[0]),actor_logprob_B=float(lp[1]),actor_logprob_A_minus_B=float(lp[0]-lp[1]))
    if aux is not None:
        w,_=model.aux_values(aux,s,a,goals);w=np.asarray(w)
        result.update(w_A=float(w[0]),w_B=float(w[1]),
                      w_pair_fraction_A=float(w[0]/w.sum()) if w.sum()>0 else None,
                      flow_probe_note='Density ratios only; this pair fraction excludes the unknown behavior action density.')
    return result


def execute(agent,model,cases,envs,out,key):
    goals=np.array([c['goal'] for c in cases],np.float32)
    obs=np.zeros((len(cases),2),np.float64)
    paths=[[] for _ in cases];acts=[[] for _ in cases]
    alive=np.ones(len(cases),bool);success=np.zeros(len(cases),bool)
    for i,(case,env) in enumerate(zip(cases,envs)):
        core.load_case(env,case)
        obs[i]=env.unwrapped.get_ob();paths[i].append(obs[i].copy())
        np.testing.assert_allclose(obs[i],case['observation'],atol=1e-10,rtol=0)
    start=time.monotonic()
    for step in range(1,max(c['horizon'] for c in cases)+1):
        actions=np.asarray(model.actor(agent.network.params['modules_actor'],obs.astype(np.float32),goals))
        assert actions.shape==obs.shape and np.isfinite(actions).all()
        for i in np.flatnonzero(alive):
            state,_,term,trunc,info=envs[i].step(actions[i])
            obs[i]=state;paths[i].append(state.copy());acts[i].append(actions[i].copy())
            success[i]=bool(info.get('success',False))
            if success[i] or term or trunc or step==cases[i]['horizon']:
                alive[i]=False
        if not alive.any():break
    folder=out/key/'rollouts';folder.mkdir(parents=True,exist_ok=False)
    records=[]
    for i,case in enumerate(cases):
        path=np.asarray(paths[i]);action=np.asarray(acts[i]);goal=goals[i]
        assert bool(np.linalg.norm(path[-1]-goal)<=CONFIG['goal_radius'])==bool(success[i])
        cells=np.array([envs[i].unwrapped.xy_to_ij(x) for x in path])
        branches=[]
        for cell in cells:
            name='A' if tuple(cell)==(3,3) else ('B' if tuple(cell)==(4,2) else None)
            if name and (not branches or name!=branches[-1]):branches.append(name)
        row=dict(arm=key,case=case['name'],cohort=case['cohort'],task=case['task'],success=bool(success[i]),
                 steps=len(action),arrival_steps=len(action) if success[i] else None,
                 capped_steps=len(action) if success[i] else case['horizon'],horizon=case['horizon'],
                 first_branch=branches[0] if branches else 'none',branch_sequence=branches,
                 final_distance=float(np.linalg.norm(path[-1]-goal)))
        records.append(row)
        np.savez_compressed(folder/(case['name']+'.npz'),observations=path,actions=action,goal=goal,cells=cells)
    summaries={}
    for cohort in ('query','official'):
        group=[r for r in records if r['cohort']==cohort];hits=[r['steps'] for r in group if r['success']]
        summaries[cohort]=dict(cases=len(group),successes=len(hits),success_rate=len(hits)/len(group),
                       mean_arrival_steps_success_only=float(np.mean(hits)) if hits else None,
                       mean_capped_steps=float(np.mean([r['capped_steps'] for r in group])))
    summaries['probe']=records[0]
    for group in ('A','B'):
        subset=[r for r in records if r['case'].startswith('background_'+group)]
        summaries['fixed_query_'+group]=dict(success_rate=.1*records[0]['success']+.9*np.mean([r['success'] for r in subset]),
                       mean_capped_steps=.1*records[0]['capped_steps']+.9*np.mean([r['capped_steps'] for r in subset]))
    summaries['seconds']=time.monotonic()-start
    return summaries,records


def evaluate(raw,out,common):
    f=load_frozen(raw,out,common)
    assert sha(out/'heldout.npz')==f['heldout_sha256'] and sha(out/'cases.json')==f['cases_sha256']
    trained=json.loads((out/'training_complete.json').read_text());assert trained['completed']
    base,cfg=common.load_base();model=NeuralSuperflow(base,cfg,CONFIG);init=model.initial()
    agents={'parent':base};auxes={'parent':None}
    for key,record in trained['checkpoints'].items():
        path=out/key
        assert sha(path/f'params_{record["step"]}.pkl')==record['agent_sha256']
        agents[key]=restore_agent(base,str(path),record['step']);auxes[key]=None
        if key.startswith('superflow'):
            assert sha(path/'flow_dual.pkl')==record['aux_sha256']
            with (path/'flow_dual.pkl').open('rb') as file:auxes[key]=flax.serialization.from_state_dict(init,pickle.load(file))
    with np.load(out/'heldout.npz') as data:
        batch={key:data[key] for key in ('observations','next_observations','actions','value_goals')}
    cases=json.loads((out/'cases.json').read_text())
    for c in cases:
        for k in ('observation','goal','integration'):c[k]=np.asarray(c[k])
    envs=[gym.make(f['env_spec']) for _ in cases]
    geometry=dict(wall_centers=[list(envs[0].unwrapped.ij_to_xy(tuple(ij))) for ij in np.argwhere(envs[0].unwrapped.maze_map==1)],
                  unit=float(envs[0].unwrapped._maze_unit))
    write(out/'evaluation_geometry.json',geometry)
    results=dict(arms={},rank_contrasts={});episode_rows=[];start=time.monotonic()
    goal=np.asarray(f['probe']['case']['goal'],np.float32)
    for key,agent in agents.items():
        group=key[-1] if key!='parent' else 'A'
        atoms=np.asarray(f['atoms'][group],np.float32)
        diag,cells=diagnostics(agent,auxes[key],model,batch,atoms,goal,common)
        if cells is not None:rows(out/key/'deficit_cells.csv',cells)
        score=probe_scores(agent,auxes[key],model,f,batch,common)
        rollouts,records=execute(agent,model,cases,envs,out,key)
        results['arms'][key]=dict(probe=score,heldout=diag,execution=rollouts)
        episode_rows.extend(records)
        write(out/'evaluation.json',results);rows(out/'episodes.csv',episode_rows)
        print(key,'margin',round(score['m'],5),'R',diag['R'],'S',diag['S'],
              'query success',rollouts['query']['success_rate'],'official success',rollouts['official']['success_rate'],flush=True)
    for method in ('qrl','superflow'):
        a,b=(results['arms'][method+'_'+g]['probe'] for g in ('A','B'))
        tol=CONFIG['ranking_tolerance']
        results['rank_contrasts'][method]=dict(m_A=a['m'],m_B=b['m'],delta_m=a['m']-b['m'],
                     fixed_action_flip=bool(a['m']*b['m']<0 and min(abs(a['m']),abs(b['m']))>tol),
                     actor_logprob_flip=bool(a['actor_logprob_A_minus_B']*b['actor_logprob_A_minus_B']<0))
    paired=[]
    for group in ('A','B'):
        lookup={r['case']:r for r in episode_rows if r['arm']=='qrl_'+group}
        for r in episode_rows:
            if r['arm']!='superflow_'+group:continue
            q=lookup[r['case']]
            paired.append(dict(group=group,case=r['case'],cohort=r['cohort'],qrl_success=q['success'],superflow_success=r['success'],
                        qrl_capped_steps=q['capped_steps'],superflow_capped_steps=r['capped_steps'],
                        capped_steps_change=r['capped_steps']-q['capped_steps']))
    rows(out/'paired_execution.csv',paired)
    results['evaluation_seconds']=time.monotonic()-start
    results['paired_cases']=len(cases)
    write(out/'evaluation.json',results)
    for env in envs:env.close()
    load_frozen(raw,out,common)
    write(out/'verification.json',dict(four_training_arms_completed=True,shared_training_stream=True,
                historical_stream_matched=True,heldout_file_unchanged=True,paired_physical_cases=len(cases),
                endpoint_only=True,trained_steps=512,checkpoints_roundtrip=True,
                no_training_environment_calls=True,input_and_source_hashes_unchanged=True,
                finite_partition_test_is_not_full_deficit_certificate=True))
    from experiments.ogbench_superflow.plot import plot
    plot(out,results,f,geometry)
