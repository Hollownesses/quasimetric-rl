"""Endpoint-only full-log flow audit, held-out diagnostics and physical rollouts."""
import json
import pickle
import time
import flax
import jax
import numpy as np
import gymnasium as gym

from experiments.native_margin.shared import sha,write,rows
from experiments.ogbench_superflow.fixed_goal.settings import CONFIG,OLD
from experiments.ogbench_superflow.fixed_goal.experiment import load_frozen
from experiments.ogbench_superflow.fixed_goal.model import FixedGoalSuperflow
from experiments.ogbench_superflow.fixed_goal.data import read_log,state_index,balance,flow_stats,cell_ids
from experiments.ogbench_superflow.evaluate import probe_scores
from experiments.ogbench_diagnostics import core
from utils.flax_utils import restore_agent


def output_bound(params,kind):
    """Analytic bound at these parameters; LayerNorm is the last hidden operation."""
    k=np.asarray(params['Dense_2']['kernel'],np.float64)[:,0]
    bias=float(np.asarray(params['Dense_2']['bias'])[0])
    gamma=np.asarray(params['LayerNorm_1']['scale'],np.float64)
    beta=np.asarray(params['LayerNorm_1']['bias'],np.float64)
    center=bias+float(k@beta)
    coeff=k*gamma;radius=float(np.sqrt(len(k))*np.linalg.norm(coeff-coeff.mean()))
    lower,upper=center-radius,center+radius
    transform=(lambda v:float(np.logaddexp(0.,v))) if kind=='w' else (lambda v:float(CONFIG['rho']/(1+np.exp(-v))))
    return dict(raw_center=center,raw_radius=radius,raw_lower=lower,raw_upper=upper,
                nonterminal_output_lower=transform(lower),output_upper=transform(upper),
                interpretation='Current-parameter all-input LayerNorm bound, not a bound on the function class.')


def full_flow_audit(model,aux,obs,act,valid,src,mu,goal,index,f,out,key,precheck):
    n=len(valid);weights=np.empty(n,np.float64)
    for lo in range(0,n,CONFIG['flow_scan_batch']):
        ids=valid[lo:lo+CONFIG['flow_scan_batch']]
        w,_=model.aux_values(aux,obs[ids],act[ids],np.broadcast_to(goal,obs[ids].shape))
        weights[lo:lo+len(ids)]=np.asarray(w)
    b,(states,query,net)=balance(obs,valid,weights,src,mu,goal,index)
    assert np.isfinite(weights).all() and weights.min()>=0
    assert abs(b['signed_deficit']-(1-b['absorption_mass']+b['goal_outflow']))<1e-8
    assert b['goal_outflow']==0.
    bound=output_bound(aux['w'],'w')
    assert weights.max()<=bound['output_upper']+1e-4
    bound['maximum_possible_absorption_on_log']=bound['output_upper']*precheck['goal_entry_probability']
    cells=cell_ids(states);routes=f['probe']['routes'];regions={}
    positive=np.maximum(query-net,0.)
    covered=np.zeros(len(states),bool)
    for g in ('A','B'):
        exclusive=set(map(tuple,routes[g]))-set(map(tuple,routes['B' if g=='A' else 'A']))
        mask=np.array([tuple(c) in exclusive for c in cells]) & (query>0)
        covered|=mask
        regions[g]=dict(demand=float(query[mask].sum()),source_deficit=float(positive[mask].sum()),
                        source_net_outflow=float(net[mask].sum()))
    mask=(query>0)&~covered
    regions['other']=dict(demand=float(query[mask].sum()),source_deficit=float(positive[mask].sum()),
                          source_net_outflow=float(net[mask].sum()))
    b.update(flow=flow_stats(weights),source_regions=regions,network_bound=bound)
    np.savez_compressed(out/key/'full_log_flow.npz',valid_rows=valid,w=weights.astype(np.float32),
                        states=states,query=query,net=net)
    b['audit_arrays_sha256']=sha(out/key/'full_log_flow.npz')
    return b


def partition_test(batch,w,sources,mu,goal):
    h=CONFIG['test_cell_width'];residual={}
    def add(points,mass):
        live=np.linalg.norm(points-goal,axis=1)>CONFIG['goal_radius']
        cells=np.floor(points/h).astype(int)
        for cell,value in zip(cells[live],mass[live]):
            key=tuple(cell);residual[key]=residual.get(key,0.)+float(value)
    add(sources,mu)
    add(batch['observations'],-w/len(w));add(batch['next_observations'],w/len(w))
    values=np.array(list(residual.values()))
    absorbed=float(np.mean(w*(np.linalg.norm(batch['next_observations']-goal,axis=1)<=CONFIG['goal_radius'])))
    assert abs(values.sum()-(mu.sum()-absorbed))<1e-8
    cells=[dict(x=k[0],y=k[1],query_minus_net_outflow=v) for k,v in sorted(residual.items())]
    return dict(positive_deficit_sum=float(np.maximum(values,0).sum()),
                maximum_cell_deficit=float(np.maximum(values,0).max()),
                signed_deficit=float(values.sum()),absorption_mass=absorbed,
                goal_entry_sample_count=int(np.sum((np.linalg.norm(batch['observations']-goal,axis=1)>1)
                                &(np.linalg.norm(batch['next_observations']-goal,axis=1)<=1))),
                interpretation='Held-out finite grid test; positive-part sampling bias; not complete continuous D.'),cells


def heldout(agent,aux,model,batch,sources,mu,goal,common,base):
    parts=[]
    for lo in range(0,len(batch['observations']),CONFIG['scan_batch']):
        sub={k:v[lo:lo+CONFIG['scan_batch']] for k,v in batch.items()}
        if aux is None:
            d=np.asarray(common.distances(agent,sub['observations'],sub['next_observations']))
            parts.append(dict(risk=np.maximum(d-1,0)**2))
        else:
            p={k:np.asarray(v) for k,v in model.quantities(agent,aux,sub,sources[:CONFIG['batch']],goal).items()}
            p['parent_log_prob']=np.asarray(model.actor_log_prob(base.network.params['modules_actor'],
                    sub['observations'],sub['actions'],sub['value_goals']))
            parts.append(p)
    R=float(np.mean(np.concatenate([p['risk'] for p in parts]),dtype=np.float64))
    if aux is None:return dict(R=R,S=None,lam=float(agent.network.select('lam')())),None
    arrays={k:np.concatenate([p[k] for p in parts]).astype(np.float64)
            for k in ('w','A','us','ut','log_prob','parent_log_prob')}
    w,A,us,ut=(arrays[k] for k in ('w','A','us','ut'))
    source=0.
    for lo in range(0,len(sources),CONFIG['flow_scan_batch']):
        s=sources[lo:lo+CONFIG['flow_scan_batch']]
        _,u=model.aux_values(aux,s,np.zeros_like(s),np.broadcast_to(goal,s.shape))
        source+=float(np.asarray(u,np.float64)@mu[lo:lo+len(s)])
    live=np.linalg.norm(batch['observations']-goal,axis=1)>1
    internal=live&(np.linalg.norm(batch['next_observations']-goal,axis=1)>1)
    coeff=np.maximum(A,0)+ut-us
    test,cells=partition_test(batch,w,sources,mu,goal)
    S=float(np.mean(w*np.maximum(A,0)));coupling=float(np.mean(w*(ut-us)))
    return dict(R=R,S=S,H_current_u=S+R+source+coupling,source_u=source,coupling_u=coupling,
                normalized_learned_dual_test=(source+coupling)/CONFIG['rho'],flow=flow_stats(w),
                u_mean_nonterminal=float(us[live].mean()),u_std_nonterminal=float(us[live].std()),
                u_fraction_near_upper=float(np.mean(us[live]>=.99*CONFIG['rho'])),
                u_min_nonterminal=float(us[live].min()),u_max=float(us.max()),
                internal_abs_dual_difference=float(np.mean(np.abs((ut-us)[internal]))),
                internal_flow_gradient_coefficient_mean=float(coeff[internal].mean()),
                internal_positive_coefficient_fraction=float(np.mean(coeff[internal]>0)),
                internal_abs_dual_difference_max=float(np.max(np.abs((ut-us)[internal]))),
                actor_weighted_nll=float(-np.mean(w*arrays['log_prob'])),
                parent_actor_weighted_nll=float(-np.mean(w*arrays['parent_log_prob'])),
                one_sided_test=test,dual_network_bound=output_bound(aux['u'],'u')),cells


def execute(agent,model,cases,envs,out,key):
    goal=np.array([c['goal'] for c in cases],np.float32)
    obs=np.empty_like(goal,dtype=np.float64);paths=[[] for _ in cases];acts=[[] for _ in cases]
    alive=np.ones(len(cases),bool);success=np.zeros(len(cases),bool)
    for i,(case,env) in enumerate(zip(cases,envs)):
        core.load_case(env,case);obs[i]=env.unwrapped.get_ob();paths[i].append(obs[i].copy())
        np.testing.assert_allclose(obs[i],case['observation'],atol=1e-10,rtol=0)
    for step in range(1,CONFIG['probe_horizon']+1):
        actions=np.asarray(model.actor(agent.network.params['modules_actor'],obs.astype(np.float32),goal))
        assert np.isfinite(actions).all()
        for i in np.flatnonzero(alive):
            state,_,term,trunc,info=envs[i].step(actions[i]);obs[i]=state
            paths[i].append(state.copy());acts[i].append(actions[i].copy())
            success[i]=bool(info.get('success',False))
            if success[i] or term or trunc or step==CONFIG['probe_horizon']:alive[i]=False
        if not alive.any():break
    folder=out/key/'rollouts';folder.mkdir()
    records=[]
    for i,case in enumerate(cases):
        path=np.asarray(paths[i]);action=np.asarray(acts[i])
        assert bool(np.linalg.norm(path[-1]-goal[i])<=1)==bool(success[i])
        cells=np.array([envs[i].unwrapped.xy_to_ij(x) for x in path]);branches=[]
        for cell in cells:
            name='A' if tuple(cell)==(3,3) else ('B' if tuple(cell)==(4,2) else None)
            if name and (not branches or name!=branches[-1]):branches.append(name)
        r=dict(arm=key,case=case['name'],success=bool(success[i]),steps=len(action),
               arrival_steps=len(action) if success[i] else None,
               capped_steps=len(action) if success[i] else CONFIG['probe_horizon'],
               first_branch=branches[0] if branches else 'none',branch_sequence=branches,
               final_distance=float(np.linalg.norm(path[-1]-goal[i])))
        records.append(r)
        np.savez_compressed(folder/(case['name']+'.npz'),observations=path,actions=action,goal=goal[i],cells=cells)
    hits=[r['steps'] for r in records if r['success']]
    summary=dict(cases=len(cases),successes=len(hits),success_rate=len(hits)/len(cases),
                 mean_arrival_steps_success_only=float(np.mean(hits)) if hits else None,
                 mean_capped_steps=float(np.mean([r['capped_steps'] for r in records])),probe=records[0])
    for g in ('A','B'):
        subset=[r for r in records if r['case'].startswith('background_'+g)]
        summary['background_'+g]=dict(successes=sum(r['success'] for r in subset),cases=len(subset),
                        mean_capped_steps=float(np.mean([r['capped_steps'] for r in subset])))
    return summary,records


def plot(out,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Circle
    geom=json.loads((OLD/'evaluation_geometry.json').read_text())
    fig,axes=plt.subplots(1,4,figsize=(12,5),constrained_layout=True)
    for ax,(key,r) in zip(axes,results['arms'].items()):
        for xy in geom['wall_centers']:
            ax.add_patch(Rectangle(np.asarray(xy)-2,4,4,color='#dddddd',linewidth=0))
        for p in sorted((out/key/'rollouts').glob('*.npz')):
            with np.load(p) as d:xy=d['observations']
            probe=p.stem=='probe'
            ax.plot(xy[:,0],xy[:,1],color='#c24037' if probe else '#176dad',lw=2 if probe else .65,alpha=1 if probe else .6)
        ax.add_patch(Circle((8,20),1,color='#38934c',alpha=.6));ax.scatter([4],[8],marker='x',color='#c24037',s=45)
        e=r['execution'];ax.set_title(f"{key}\n{e['successes']}/19; capped={e['mean_capped_steps']:.1f}",fontsize=10)
        ax.set_aspect('equal');ax.set_xlabel('x');ax.set_xlim(-6,18);ax.set_ylim(-6,26)
    axes[0].set_ylabel('y');fig.savefig(out/'routes.png',dpi=170);fig.savefig(out/'routes.pdf');plt.close(fig)


def evaluate(raw,out,common):
    start=time.monotonic();f=load_frozen(raw,out)
    trained=json.loads((out/'training_complete.json').read_text());assert trained['completed']
    assert not (out/'evaluation.json').exists(),'Endpoint evaluation is run once.'
    precheck=json.loads((out/'precheck.json').read_text())
    assert sha(out/'reference_flow.npz')==f['reference_sha256']
    base,cfg=common.load_base();model=FixedGoalSuperflow(base,cfg,CONFIG);initial=model.initial()
    obs,act,terminal,valid=read_log(raw);index=state_index(obs)
    with np.load(out/'query_distribution.npz') as q:
        src=q['source_rows'];goal=q['goal'];mu={g:q['mu_'+g] for g in ('A','B')}
    sources=obs[src]
    with np.load(out/'heldout.npz') as d:
        batch={k:d[k] for k in ('observations','actions','next_observations','value_goals')}
    cases=json.loads((out/'cases.json').read_text())
    for c in cases:
        for k in ('observation','goal','integration'):c[k]=np.asarray(c[k])
    envs=[gym.make(f['env_spec']) for _ in cases]
    assert envs[0].unwrapped._maze_unit==4 and envs[0].unwrapped._offset_x==4 and envs[0].unwrapped._offset_y==4
    results=dict(arms={},rank_contrasts={},precheck_passed=True);episodes=[];summary=[]
    for key,record in trained['checkpoints'].items():
        path=out/key;g=key[-1]
        assert sha(path/f'params_{record["step"]}.pkl')==record['agent_sha256']
        agent=restore_agent(base,str(path),record['step']);aux=None
        if key.startswith('superflow'):
            assert sha(path/'flow_dual.pkl')==record['aux_sha256']
            with (path/'flow_dual.pkl').open('rb') as file:aux=flax.serialization.from_state_dict(initial,pickle.load(file))
        diag,cells=heldout(agent,aux,model,batch,sources,mu[g],goal,common,base)
        if cells is not None:rows(path/'heldout_deficit_cells.csv',cells)
        score=probe_scores(agent,aux,model,f,batch,common)
        flow=None
        if aux is not None:
            flow=full_flow_audit(model,aux,obs,act,valid,src,mu[g],goal,index,f,out,key,precheck)
            diag['optimizer_audit']={name:dict(adam_steps=int(aux[name+'_opt'][0].count),
                   parameter_change_l2=float(np.sqrt(sum(np.sum((np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))**2)
                          for a,b in zip(jax.tree_util.tree_leaves(aux[name]),jax.tree_util.tree_leaves(initial[name])))))) for name in ('w','u')}
        execution,records=execute(agent,model,cases,envs,out,key);episodes.extend(records)
        acceptance=dict(execution=execution['successes']>=CONFIG['minimum_successes'] and execution['probe']['success'])
        if flow is not None:
            acceptance.update(source_deficit=flow['source_deficit']<=CONFIG['source_deficit_limit'],
                total_deficit=flow['total_deficit']<=CONFIG['total_deficit_limit'],
                absorption=flow['absorption_over_demand']>=CONFIG['minimum_absorption'])
        acceptance['passed']=all(acceptance.values()) if flow is not None else None
        results['arms'][key]=dict(probe=score,heldout=diag,full_log=flow,execution=execution,acceptance=acceptance)
        summary.append(dict(arm=key,margin=score['m'],successes=execution['successes'],cases=19,
           mean_arrival_steps=execution['mean_arrival_steps_success_only'],mean_capped_steps=execution['mean_capped_steps'],
           probe_success=execution['probe']['success'],probe_steps=execution['probe']['capped_steps'],
           probe_branch=execution['probe']['first_branch'],R=diag['R'],S=diag['S'],
           source_deficit=flow['source_deficit'] if flow else None,total_deficit=flow['total_deficit'] if flow else None,
           absorption_ratio=flow['absorption_over_demand'] if flow else None,passed=acceptance['passed']))
        write(out/'evaluation.json',results);rows(out/'episodes.csv',episodes);rows(out/'summary.csv',summary)
        print(key,json.dumps(summary[-1]),flush=True)
    for method in ('qrl','superflow'):
        a,b=(results['arms'][method+'_'+g]['probe'] for g in ('A','B'))
        results['rank_contrasts'][method]=dict(m_A=a['m'],m_B=b['m'],delta_m=a['m']-b['m'],
            fixed_action_flip=bool(a['m']*b['m']<0 and min(abs(a['m']),abs(b['m']))>CONFIG['ranking_tolerance']))
    paired=[]
    for g in ('A','B'):
        lookup={r['case']:r for r in episodes if r['arm']=='qrl_'+g}
        for r in episodes:
            if r['arm']!='superflow_'+g:continue
            q=lookup[r['case']]
            paired.append(dict(group=g,case=r['case'],qrl_success=q['success'],superflow_success=r['success'],
                qrl_capped_steps=q['capped_steps'],superflow_capped_steps=r['capped_steps'],
                capped_steps_change=r['capped_steps']-q['capped_steps']))
    rows(out/'paired_execution.csv',paired)
    for env in envs:env.close()
    plot(out,results)
    results.update(evaluation_seconds=time.monotonic()-start,paired_cases=19,trajectories=len(episodes))
    write(out/'evaluation.json',results);load_frozen(raw,out)
    write(out/'verification.json',dict(precheck_passed=True,four_training_arms_completed=True,
       source_queries_paired=True,historical_offline_stream_verified=True,endpoint_only=True,
       reference_excluded_from_training=True,original_fixed_goal_cases_preserved=True,
       trajectories=len(episodes),trained_steps=512,checkpoints_roundtrip=True,
       old_implementation_and_report_unchanged=True,full_log_balance_scanned=True,
       empirical_balance_is_not_continuous_certificate=True))
