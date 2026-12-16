"""Read-only validation. This is the only adaptive module importing graph references."""
import csv
import numpy as np
import torch
from .train import ROOT,OUT,Lift,case,QRL,shared,digest,read,save,NAMES
from .controller import utility,price_energy
from experiments.lift32_graph_audit.theory import certificate
from experiments.qrl_power_paths.compare import measure

PRIOR=ROOT/'results/lift32_graph_audit_20261214'
REFERENCE=ROOT/'results/qrl_power_paths_20261213/graphs/theory.json'
LONG=[2001,2004,2005,2006,2007]


def dump(name,records):
    with (OUT/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,list(dict.fromkeys(x for r in records for x in r)))
        wr.writeheader()
        wr.writerows(records)


@torch.no_grad()
def validate(folder,name,seed):
    d,st,_=case(name)
    metadata=read(folder/'end.json')
    ref=read(PRIOR/'graphs'/name/'lift32'/str(seed)/'end.json')
    assert metadata['initial']==ref['initial'] and metadata['steps']==ref['steps']
    assert metadata['sha256']==digest(folder/'model.pt')
    ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
    hist=read(folder/'controller.json')
    assert ck['ctl']['history']==hist
    trace=np.load(folder/'trace.npz')['series']
    assert len(trace)==len(hist)==metadata['steps']//100
    if name=='long':
        cfg=read(ROOT/'configs/mechanism_suite/local_comparison.json')
        conf=dict(cfg['methods'][0]['config'],feasible_output=False)
        method=QRL({'observation_dim':2},conf,seed)
        net=method.networks['distance']
        net.encoder[0]=Lift(net.encoder[0],d)
        for key in ('raw','samples','edge_hash','query_hash'):
            assert metadata[key]==ref[key]
        net.load_state_dict(ck['net'])
        e=method.distance(d.observations[d.src],d.observations[d.dst])
        v=method.distance(d.observations,d.observations[d.goals[0]])
    else:
        net=shared.make_model()
        net[0]=Lift(net[0],d)
        net.load_state_dict(ck['net'])
        x=shared.distance_matrix(net(torch.tensor(d.observations,dtype=torch.float32))).numpy().astype(float)
        e,v=x[d.src,d.dst],x[:,5]
    np.testing.assert_allclose(np.r_[e,v],trace[-1],atol=1e-6)
    assert all(torch.isfinite(z).all() for s in ck['opt']['state'].values() for z in s.values() if torch.is_tensor(z))
    a,b=st['probe_edges']
    gaps=trace[:,d.e+d.dst[b]].astype(float)-trace[:,d.e+d.dst[a]].astype(float)+d.costs[b]-d.costs[a]
    refs=read(REFERENCE)[name]
    row=measure(d,st,refs,v,e)
    row.update(name=name,seed=seed,p=hist[-1]['p'],K=hist[-1]['K'],
               late_correct=int((gaps[-11:]>1.e-6).sum()),late_min=gaps[-11:].min(),
               last_wrong=int(100*max([0]+(np.flatnonzero(gaps<=1.e-6)+1).tolist())),
               risk=d.p_risk@np.maximum(e-d.costs,0.)**2,peak=max(e/d.costs))
    np.testing.assert_allclose(gaps[-1],row['gap'],atol=1e-5)
    return d,v,e,hist,gaps,row


def error_terms(d,truth,v,e,p,k,sol):
    assert sol['max_price']<=k
    m=p-1
    mu,nu,c=d.mu[0],d.p_risk,d.costs
    z=e/c
    r=k**(1/m)
    s=max(r,z.max())
    penalty=(nu*c)@price_energy(z,m,k)[1]
    eps=sol['upper']-mu@utility(v)+penalty
    target=mu@abs(utility(v)-utility(np.asarray(truth)))
    geo=nu@c/p+2*mu@(utility(v)-utility(v/r))
    tail=(nu*c)@np.maximum(z-r,0.)
    residual=max(0.,2*mu@(utility(v/r)-utility(v/s))-k*tail)
    assert eps>=-1.e-5 and target<=eps+geo+residual+1.e-5
    # Roundoff in the float32 network metric may produce tiny negative gaps.
    eps=max(0.,eps)
    return dict(error_U=target,optimality_gap=eps,geometry_bound=geo,cap_bound=residual,
                U_bound=eps+geo+residual,optimal_margin=sol['margin'])


def main():
    torch.set_num_threads(1)
    rows,summary,windows=[],[],[]
    refs=read(REFERENCE)
    for kind in ('main','fast','coupled','damped','iid','price','rms','fresh'):
        sample=kind in ('iid','price','rms','fresh')
        for name in (('rare',) if sample else NAMES):
            group=[]
            for seed in (LONG if name=='long' else range(5)):
                fd=(OUT/'sampling'/kind if sample else OUT/kind/name)/str(seed)
                d,v,e,h,g,row=validate(fd,name,seed)
                row['method']=kind
                if sample:
                    r=read(fd/'end.json')
                    row.update({key:r[key] for key in ('rare_batches','rare_draws','mass','second','rare_edge')})
                if kind in ('coupled','damped'):
                    sol=certificate(name,row['p'],guarded=name=='rare')
                    row.update(error_terms(d,refs[name]['qrl']['truth'],v,e,row['p'],row['K'],sol))
                    row['margin_shortfall']=sol['margin']-row['gap']
                    for t,gap in zip(h,g):
                        assert t['K']**(1/(t['p']-1))<=2.+1.e-10
                        assert abs(t['linear']-t['realised']-t['edge_b']-t['value_b'])<1e-7
                        assert t['edge_b']<=t['ceiling']+1e-7
                        windows.append(dict(t,name=name,seed=seed,gap=gap,method=kind))
                    if name=='long':
                        y=np.log(np.array([t['p']-1 for t in h[20:80]]))
                        dy=np.diff(y)
                        row['oscillation']=np.abs(dy).mean()
                        row['turns']=int(np.count_nonzero(dy[1:]*dy[:-1]<0))
                        row['mean_edge_b']=np.mean([t['edge_b'] for t in h])
                        row['mean_linear']=np.mean([t['linear'] for t in h])
                rows.append(row)
                group.append(row)
            avg=dict(method=kind,name=name,correct=sum(r['right'] for r in group),
                     last11=sum(r['late_correct'] for r in group))
            for key in ('gap','choice_cost','mean_mae','risk','p','K','peak','late_min','rare_batches',
                        'mass','error_U','optimality_gap','geometry_bound','cap_bound','U_bound','optimal_margin',
                        'oscillation','turns','mean_edge_b','mean_linear'):
                if key in group[0]:
                    avg[key]=np.mean([r[key] for r in group])
            for key in ('p','K','gap','last_wrong'):
                avg[key+'_min']=min(r[key] for r in group)
                avg[key+'_max']=max(r[key] for r in group)
            summary.append(avg)
            print(kind,name,avg['correct'],avg['last11'],round(avg['gap'],5),
                  round(avg['mean_mae'],4),round(avg['p']),int(avg['K']))
    dump('endpoints.csv',rows)
    dump('summary.csv',summary)
    dump('windows.csv',windows)
    save(OUT/'summary.json',summary)


if __name__=='__main__':
    main()
