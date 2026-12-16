"""Check archived QRL and new checkpoints, path decisions and temporal stability."""
import csv
import numpy as np
import torch
from experiments.qrl_power_paths.compare import measure,old,OLD256
from .train import OUT,ROOT,ARCHIVE,SIX,LONG,case,shared,read,digest,save,Lift,QRL,MATCH
from .theory import objective,square_reference
from scipy.optimize import brentq

MATRIX={'u_heavy':['qrl','lift_qrl','cap32','lift32'],
        'v_heavy':['qrl','lift_qrl','cap32','lift32'],
        'uniform':['qrl','lift32'],'rare':['qrl','lift32','guard32'],
        'long':['qrl','qrl_tight','lift_qrl','cap32','lift32','lift256','lift_ramp','lift_sq32','lift_sq256',
                'lift192','lift_sq192']}


@torch.no_grad()
def reload_model(name,m,seed,d,st,ref,base):
    archived=name=='long' and m in ('qrl','qrl_tight')
    path=(OLD256/f'{m}_s{seed}' if archived else OUT/'graphs'/name/m/str(seed))
    file=path/('checkpoint.pt' if archived else 'model.pt')
    ck=torch.load(file,map_location='cpu',weights_only=False)
    info=dict(case=name,method=m,seed=seed,sha256=digest(file),path=str(file.relative_to(ROOT)))
    lifted=m.startswith('lift') or m=='guard32'
    if name=='long':
        state=ck['method'] if archived else ck
        model=QRL(state['spec'],state['config'],seed)
        raw=shared.state_hash(model.networks.state_dict())
        if lifted:
            encoder=model.networks['distance'].encoder
            encoder[0]=Lift(encoder[0],d)
        init=shared.state_hash(model.networks.state_dict())
        model.load_state_dict(state)
        assert model.output_scale==1 and model.steps==15000
        if m in MATCH:
            assert state['config']['risk_budget']==MATCH[m]
        trained=shared.state_hash(model.networks.state_dict())
        e=model.distance(d.observations[d.src],d.observations[d.dst])
        v=model.distance(d.observations,d.observations[d.goals[0]])
        info.update(steps=model.steps,raw=raw,initial=init)
        sampler=ck['sampler'] if archived else read(path/'end.json')
        assert base['initial']==raw
        for k in ('samples','edge_hash','query_hash'):
            assert base[k]==sampler[k]
            info[k]=base[k]
    else:
        model=shared.make_model()
        if lifted:
            model[0]=Lift(model[0],d)
        model.load_state_dict(ck['network'])
        trained=shared.state_hash(model.state_dict())
        f=shared.distance_matrix(model(torch.tensor(d.observations,dtype=torch.float32))).numpy()
        e,v=f[d.src,d.dst],f[:,5]
        info['steps']=ck['steps']
    v,e=v.astype(float),e.astype(float)
    info.update(measure(d,st,ref,v,e))
    info['truth']=ref['truth']
    info['risk']=d.p_risk@np.maximum(e-d.costs,0.)**2
    if archived:
        ev=read(path/'evaluation.json')['diagnostics']['distance']
        np.testing.assert_allclose(v,ev['goal_values'],atol=1e-5)
        np.testing.assert_allclose(e,ev['edge_distances'],atol=1e-5)
        info['opt_gap']=ev['method_reference']['margin']
    else:
        r=read(path/'end.json')
        for k in ('name','method','seed','trained','steps','sha256'):
            assert r[k]==dict(info,name=name,trained=trained)[k]
        if name=='long':
            assert r['initial']==init and r['raw']==raw
        info.update(raw=r['raw'],initial=r['initial'])
        np.testing.assert_allclose(info['gap'],r['margin'],atol=1e-6)
        np.testing.assert_allclose(v,r['values'],atol=1e-6)
        np.testing.assert_allclose(e,r['edges'],atol=1e-6)
        with np.load(path/'trace.npz') as z:
            vpath=z['series'][:,d.e:] if name=='long' else z['fields'][:,:,5].astype(float)
        assert len(vpath)*100==info['steps']
        np.testing.assert_allclose(v,vpath[-1],atol=1e-6)
        a,b=st['probe_edges']
        gaps=d.costs[b]+vpath[:,d.dst[b]]-d.costs[a]-vpath[:,d.dst[a]]
        info.update(last11_correct=int((gaps[-11:]>1e-6).sum()),last11_min=gaps[-11:].min(),
                    last11_max=gaps[-11:].max())
        if m.endswith('qrl'):
            info['opt_gap']=ref['qrl']['margin']
        elif m in MATCH:
            info['opt_gap']=read(OUT/'theory.json')[name]['controls'][m]['margin']
        else:
            tag={'cap32':'lift32','lift_ramp':'lift256'}.get(m,m)
            sol=read(OUT/'theory.json')[name][tag]
            score=objective(d,v,e,sol['p'],sol['guarded'])
            assert sol['upper']-score>=-1e-5
            info.update(opt_gap=sol['margin'],objective_shortfall=sol['upper']-score)
    # Identity on every critic, not just a shortest-path realization.
    distortion,slack=[],[]
    for r in st['branch_edges']:
        suffix=r[1:]
        distortion.append((e[suffix]-d.costs[suffix]).sum())
        slack.append(e[suffix].sum()-v[d.dst[r[0]]])
    info.update(distortion_B_minus_A=distortion[1]-distortion[0],
                slack_A_minus_B=slack[0]-slack[1])
    np.testing.assert_allclose(info['gap'],info['truth']+info['distortion_B_minus_A']+
                               info['slack_A_minus_B'],atol=1e-7)
    return info


def write_csv(file,rows):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def match_192(rows):
    """Evaluation-only scale check on paired models with equal first costs."""
    d,st,_=case('long')
    a,b=st['probe_edges']
    assert d.costs[a]==d.costs[b]
    result=[]
    for seed in LONG:
        group={r['method']:r for r in rows if r['case']=='long' and r['seed']==seed}
        p,s=group['lift192'],group['lift_sq192']
        data=read((ROOT/p['path']).parent/'end.json')
        edge=np.asarray(data['edges'])
        risk=lambda alpha:d.p_risk@np.maximum(alpha*edge-d.costs,0.)**2
        scale=brentq(lambda x:risk(x)-s['risk'],0.,2.,xtol=1e-14)
        assert abs(risk(scale)-s['risk'])<1e-12
        result.append(dict(seed=seed,power_risk=p['risk'],square_risk=s['risk'],
            multiplier=scale,scaled_risk=risk(scale),power_gap=p['gap'],
            scaled_power_gap=scale*p['gap'],square_gap=s['gap'],
            unrestricted_square_at_power_risk=square_reference('long',p['risk'])['margin'],
            unrestricted_square_at_square_risk=square_reference('long',s['risk'])['margin']))
    write_csv(OUT/'matched192.csv',result)


def main():
    torch.set_num_threads(1)
    refs=read(ARCHIVE/'theory.json')
    rows,groups=[],[]
    for name,methods in MATRIX.items():
        d,st,_=case(name)
        for seed in LONG if name=='long' else SIX:
            base=old(name,seed,d,st,refs[name]) if name=='long' or (name.endswith('heavy') and seed==0) else None
            batch=[reload_model(name,m,seed,d,st,refs[name],base) for m in methods]
            if base is not None:
                np.testing.assert_allclose(batch[0]['gap'],base['gap'],atol=1e-5)
                assert batch[0]['raw']==base['initial']
            assert len({r['raw'] for r in batch})==1
            assert len({r['initial'] for r in batch if r['method'].startswith('lift') or r['method']=='guard32'})==1
            rows.extend(batch)
        for m in methods:
            group=[r for r in rows if r['case']==name and r['method']==m]
            assert len(group)==5
            g=np.array([r['gap'] for r in group])
            row=dict(case=name,method=m,n=len(group),correct=sum(r['right'] for r in group),
                     wrong=sum(r['wrong'] for r in group),gap_min=g.min(),gap_max=g.max(),gap_sd=g.std(ddof=1))
            for key in ('truth','gap','opt_gap','gap_error','choice_cost','mean_mae','query_mae','risk',
                        'distortion_B_minus_A','slack_A_minus_B','objective_shortfall'):
                if key in group[0]:
                    row[key]=np.mean([r[key] for r in group])
            if 'last11_correct' in group[0]:
                row['last11_total_correct']=sum(r['last11_correct'] for r in group)
                row['last11_worst']=min(r['last11_min'] for r in group)
            print(name,m,row['correct'],*[round(row[k],7) for k in ('gap','mean_mae','risk')])
            groups.append(row)
    write_csv(OUT/'endpoints.csv',rows)
    write_csv(OUT/'summary.csv',groups)
    save(OUT/'summary.json',groups)
    match_192(rows)


if __name__=='__main__':
    main()
