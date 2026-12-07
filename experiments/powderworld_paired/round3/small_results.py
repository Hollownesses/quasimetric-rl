"""Read actual models' delivered distances on planted, recorded, and held-out forks."""
from collections import defaultdict

import numpy as np

from round2 import read, read_inputs
from round2_report import pref, stats_at
from small import archive, input_dir, is_old, methods, run_dir
from training import probabilities


def coverage(out,cfg):
    path=out/'public'/'data'
    with np.load(path/'edge_index.npz') as data:
        ids=data['state_ids']
    actions=np.load(path/'actions.npy',mmap_mode='r')
    terminal=np.load(path/'terminals.npy',mmap_mode='r')
    ends=np.flatnonzero(terminal)
    result={}
    for case,selected in read(out/'small'/'selection.json')['cases'].items():
        truth=read(input_dir(out,cfg,case)/'replay.json')
        to_full=np.asarray(truth['local_to_official'])
        found={}
        for name in ('a','b'):
            trace=truth['traces'][name]
            phase=selected['phase']
            stop=3*selected['merge_strokes']
            nodes=to_full[np.asarray(trace['nodes'][phase:stop+1])]
            seq=np.asarray(trace['actions'][phase:stop])
            records=[]
            for i in np.flatnonzero(ids==nodes[0]):
                if (np.array_equal(ids[i:i+len(nodes)],nodes) and np.array_equal(actions[i:i+len(seq)],seq)
                        and not np.any(terminal[i:i+len(seq)])):
                    records.append(dict(record=int(i),episode=int(np.searchsorted(ends,i))+1))
            found[name]=records
        with np.load(input_dir(out,cfg,case)/'inputs.npz') as inputs:
            edges=inputs['edges']
        result[case]=dict(contiguous_orders_to_merge=found,first_action_counts=[
            len(truth['observed_records'][i]) for s in truth['successors'] for i,e in enumerate(edges)
            if e[0]==truth['start'] and e[2]==s],logged_extension=truth['logged_extension'])
    return result


def natural_edges(out,cfg):
    n=read(out/'public'/'edge_audit.json')['valid_records']
    rows=[]
    for case in read(out/'small'/'selection.json')['cases']:
        graph,weights,_,_,truth=read_inputs(input_dir(out,cfg,case))
        counts=weights['natural']
        p,ap=probabilities(graph,counts)
        for i,(s,a,t) in enumerate(graph.edges):
            assert len(truth['observed_records'][i])==counts[i]
            rows.append(dict(case=case,local_edge=i,source=s,action=a,successor=t,
                             full_log_edge=truth['official_edge_ids'][i],full_log_records=counts[i],
                             full_log_q=counts[i]/n,small_graph_p=p[i],conditional_awr_weight=ap[i]))
    return rows


def collect(out,cfg):
    parent=read(archive(cfg)/'round2_manifest.json')
    settings=parent['settings']
    selection=read(out/'small'/'selection.json')['cases']
    cases=[*cfg['small']['existing_cases'],*selection]
    tables={name:[] for name in ('distances','distance_pairs','forks','ranking','risks','flips','seed_gate','natural_comparison','checkpoints')}
    checkpoints=tables['checkpoints']
    tol=settings['tie_tolerance_steps']
    for case in cases:
        graph,weights,_,_,truth=read_inputs(input_dir(out,cfg,case))
        held=set(map(tuple,truth.get('heldout_pairs',[])))
        for seed in cfg['small']['seeds']:
            borrowed=seed==0 and is_old(case,cfg)
            for method,freq in methods(case,cfg):
                path=run_dir(out,cfg,case,seed,method,freq)
                p,_=probabilities(graph,weights[freq])
                arm=dict(case=case,seed=seed,method=method,frequency=freq,archive_seed0=borrowed)
                history=read(path/'curve.json') if (path/'curve.json').exists() else {}
                for k,val in sorted(history.items(),key=lambda x:int(x[0])):
                    if int(k)<=cfg['small']['main_step']:
                        tables['risks'].append(dict(**arm,step=int(k),**val))
                for step in cfg['small']['readout_steps'][:2]:
                    ep=path/f'step_{step:04d}.npz'
                    ck=ep.with_suffix('.msgpack')
                    if not ep.is_file() or not ck.is_file():
                        continue
                    d,stats,info=stats_at(ep,method,graph,p,settings)
                    mean=stats['delivered_edge_mean']
                    base=dict(**arm,step=step)
                    # Keep the official split labels at the individual-query level.
                    errors=defaultdict(list)
                    for s,g,cost in truth['long_pairs']:
                        split='heldout' if (s,g) in held else 'train'
                        pred=float(d[s,g])
                        ae,aae=abs(pred-cost),abs(pred/mean-cost)
                        errors[split].append((ae,aae))
                        tables['distance_pairs'].append(dict(**base,split=split,source=s,goal=g,true_steps=cost,
                            delivered=pred,error=pred-cost,abs_error=ae,aligned=pred/mean,aligned_abs_error=aae))
                    for split,v in errors.items():
                        mae,aligned=np.mean(v,axis=0)
                        tables['distances'].append(dict(**base,split=split,queries=len(v),mae=float(mae),aligned_mae=float(aligned),
                            residual_risk=stats['delivered_risk'],edge_mean=mean,delivery_scale=stats['delivery_multiplier']))
                    successors=truth['successors']
                    for horizon,goal in truth['goals'].items():
                        g=goal['node']
                        ta,tb=goal['remaining'][:2]
                        assert ta==tb and ((successors[0],g) in held)==((successors[1],g) in held)
                        da,db=d[successors[:2],g]
                        gap=float(db-da)
                        row=dict(**base,horizon=horizon,goal=g,split='heldout' if (successors[0],g) in held else 'train',
                                 true_a=ta,true_b=tb,d_a=da,d_b=db,error_a=da-ta,error_b=db-tb,b_minus_a=gap,abs_gap=abs(gap),
                                 preference=pref(gap,tol),aligned_error_a=da/mean-ta,aligned_error_b=db/mean-tb,
                                 aligned_b_minus_a=gap/mean,aligned_abs_gap=abs(gap/mean),correct_equal_order=abs(gap)<=tol,
                                 true_redraw='',redraw_minus_a='',redraw_minus_b='',error_plus3_a='',error_plus3_b='',
                                 correct_redraw='',strict_redraw='')
                        if len(successors)==3:
                            tr=goal['remaining'][2]
                            ra,rb=d[successors[2],g]-d[successors[:2],g]
                            row.update(true_redraw=tr,redraw_minus_a=ra,redraw_minus_b=rb,error_plus3_a=ra-(tr-ta),
                                       error_plus3_b=rb-(tr-tb),correct_redraw=bool(min(ra,rb)>0),strict_redraw=bool(min(ra,rb)>tol))
                        tables['forks'].append(row)
                    for s,a,b,sa,sb,g,ta,tb in truth.get('ranking',[]):
                        h1,h2=(sa,g) in held,(sb,g) in held
                        split=('heldout' if h1 else 'train') if h1==h2 else 'mixed'
                        gap=float(d[sb,g]-d[sa,g])
                        tables['ranking'].append(dict(**base,split=split,source=s,action_a=a,action_b=b,goal=g,true_a=ta,true_b=tb,
                            long_query_pair=min(ta,tb)>=cfg['small']['long_min_steps'],
                            true_gap=tb-ta,gap=gap,abs_gap=abs(gap),correct=pref(gap,tol)==pref(tb-ta,tol)))
                    ckpath=str(ck.relative_to(archive(cfg))) if borrowed else str(ck.relative_to(out))
                    checkpoints.append(dict(**base,path=ckpath,params_sha256=info['params_sha256'],adam_sha256=info['adam_sha256'],
                                            cursor=info['cursor'],init_sha256=info['init_sha256']))
    dlookup={(r['case'],r['seed'],r['method'],r['frequency'],r['step'],r['split']):r for r in tables['distances']}
    forks={(r['case'],r['seed'],r['method'],r['frequency'],r['step'],r['horizon']):r for r in tables['forks']}
    for step in cfg['small']['readout_steps'][:2]:
        for seed in cfg['small']['seeds']:
            gate=[]
            for case in (k for k in cfg['small']['existing_cases'] if k!='play'):
                square=[dlookup.get((case,seed,'budget',f,step,'train')) for f in ('a','b')]
                bd=dlookup.get((case,seed,'B','a',step,'train'))
                if not (all(square) and bd):
                    continue
                br=forks[case,seed,'B','a',step,'long']
                ga,gb=[r['mae']-bd['mae'] for r in square]
                gate.append((float((ga+gb)/2),min(ga,gb)>0,br['correct_redraw'],br['strict_redraw'],br['correct_equal_order']))
                for h in ('short','middle','long'):
                    x,y=[forks[case,seed,'budget',f,step,h] for f in ('a','b')]
                    tables['flips'].append(dict(case=case,seed=seed,step=step,horizon=h,a_frequent_gap=x['b_minus_a'],
                        b_frequent_gap=y['b_minus_a'],a_preference=x['preference'],b_preference=y['preference'],
                        strict_flip={x['preference'],y['preference']}=={'A','B'},
                        tie_transition=(x['preference']=='tie')!=(y['preference']=='tie')))
            if len(gate)==4:
                wins,both,order,strict,tie=[sum(int(v) for v in vs) for vs in zip(*[(g>0,b,r,s,t) for g,b,r,s,t in gate])]
                tables['seed_gate'].append(dict(seed=seed,step=step,lower_mae=wins,lower_than_both=both,correct_redraw=order,
                    strict_redraw=strict,equal_fork_ties=tie,promote=wins>=3 and order==4,mean_mae_advantage=np.mean([x[0] for x in gate])))
            for case in ['play',*selection]:
                for split in ('train','heldout'):
                    q=[dlookup.get((case,seed,m,'natural',step,split)) for m in ('B','budget')]
                    if not all(q):
                        continue
                    bb,sq=q
                    keys=[h for c,e,m,f,k,h in forks if (c,e,m,k)==(case,seed,'B',step) and
                          forks[c,e,m,f,k,h]['split']==split]
                    all_b=[forks[case,seed,'B','natural',step,h] for h in keys]
                    all_s=[forks[case,seed,'budget','natural',step,h] for h in keys]
                    rb=[r for r in all_b if r['true_a']>=cfg['small']['long_min_steps']]
                    rs=[r for r in all_s if r['true_a']>=cfg['small']['long_min_steps']]
                    tables['natural_comparison'].append(dict(case=case,seed=seed,step=step,split=split,queries=bb['queries'],
                        b_mae=bb['mae'],square_mae=sq['mae'],advantage=sq['mae']-bb['mae'],
                        b_aligned_mae=bb['aligned_mae'],square_aligned_mae=sq['aligned_mae'],
                        aligned_advantage=sq['aligned_mae']-bb['aligned_mae'],fork_goals=len(rb),
                        b_mean_gap=np.mean([r['b_minus_a'] for r in rb]) if rb else '',
                        square_mean_gap=np.mean([r['b_minus_a'] for r in rs]) if rs else '',
                        b_mean_abs_gap=np.mean([r['abs_gap'] for r in rb]) if rb else '',
                        square_mean_abs_gap=np.mean([r['abs_gap'] for r in rs]) if rs else '',
                        b_correct_ties=sum(r['correct_equal_order'] for r in rb),square_correct_ties=sum(r['correct_equal_order'] for r in rs),
                        all_horizon_fork_goals=len(keys),
                        b_all_horizon_mean_gap=np.mean([r['b_minus_a'] for r in all_b]) if all_b else '',
                        square_all_horizon_mean_gap=np.mean([r['b_minus_a'] for r in all_s]) if all_s else '',
                        b_all_horizon_mean_abs_gap=np.mean([r['abs_gap'] for r in all_b]) if all_b else '',
                        square_all_horizon_mean_abs_gap=np.mean([r['abs_gap'] for r in all_s]) if all_s else ''))
    return tables
