"""Post hoc evidence. No helper here is imported by the neural training code."""
from .shared import *
from experiments.path_regret.train import Logs,VAL
from experiments.feasible_readout_audit.decisions import STARTS

def root(i,name):
    if i<3 and name.endswith('_iid'):return PRE/f'seed{i}'/name
    return folder(i)/name
def paired(now,old):
    assert now['bank']==old['bank']
    a,b=now['rows'],old['rows']
    assert [v['case'] for v in a]==[v['case'] for v in b]
    x,y=(np.array([r['success'] for r in rows]) for rows in (a,b))
    return np.array([(x&~y).sum(),(~x&y).sum()])
def read_run(i,name,val):
    path=root(i,name)
    meta=read(path/'summary.json')
    metrics=read(path/'metrics.json')
    rollout=read(path/'rollout.json')
    assert sha(path/'critic.npz')==metrics['model']==meta['model']
    assert meta['steps']==3000 and meta['batch']==1024 and meta['lr']==.001
    assert meta['seed']==i and meta['horizon']==1
    base_meta=read(root(i,'qrl_iid')/'summary.json')
    base_scores=read(root(i,'qrl_iid')/'metrics.json')
    for k in ('log','samples','seed','steps','batch','horizon','lr'):assert base_meta[k]==meta[k]
    for k in ('dynamics','reference'):assert base_scores[k]==metrics[k]
    assert metrics['dynamics']==sha(PRE/'dynamics.npz') and metrics['reference']==sha(STARTS)
    assert meta['log']==sha(TRAIN)
    p,m=load(path/'critic.npz')
    z=lambda a:(a.astype('f')-m['mu'])/m['sd']
    x,y,g,src,goals,D=val
    def rate(x,g):
        return np.asarray(critic(p['distance'],z(x),z(g)),dtype=float)
    e,d=rate(x,y),rate(x,g)
    n=rate(src,goals)
    ab=abs(n-D)
    ref=metrics['true']
    risk=np.mean(np.maximum(0.,e-1.)**2)
    np.testing.assert_allclose(risk,metrics['validation']['risk'],rtol=.001,atol=1.e-6)
    result=dict(seed=i,method=name,digest=meta['samples'],success=rollout['successes'],tasks=rollout['tasks'],
        vs_qrl=paired(rollout,read(root(i,'qrl_iid')/'rollout.json')),
        vs_fast=paired(rollout,read(root(i,'qrlfast_iid')/'rollout.json')),
        stuck=sum(not row['success'] and row['max_last100_displacement']<.01 for row in rollout['rows']),
        wall=ref['wall']['rev'],reverse=ref['all']['rev'],best=ref['best'],tie=ref['all']['ties'],
        edge_risk=risk,start_mean=n.mean(),mae=ab.mean(),calibrated_mae=abs(n*D.mean()/n.mean()-D).mean(),
        time=meta['history'][-1]['seconds'])
    if not name.endswith('_iid'):
        power=int(name[3:])
        w=e**power
        radial=d/(1.+d) if name.startswith('log') else d/100.
        result.update(force=radial.mean(),resistance=w.mean(),radial_diff=w.mean()-radial.mean(),
                      largest_1pct=np.sort(w)[-round(len(w)*.01):].sum()/w.sum(),
                      history_force=meta['history'][-1]['lambda'],history_resistance=meta['history'][-1]['regret'])
    return result

def summary(runs):
    result={k:np.sum([a[k] for a in runs],axis=0) if k in ('success','tasks','vs_qrl','vs_fast','stuck')
           else np.mean([a[k] for a in runs],axis=0)
           for k in runs[0] if k not in ('method','digest','seed')}
    result.update(seeds=[a['seed'] for a in runs],by_seed=[a['success'] for a in runs])
    return result

def main():
    log=Logs(VAL)
    rng=np.random.default_rng(9)
    ix=rng.choice(log.ids,size=16384)
    with np.load(STARTS) as a:
        val=(log.obs[ix],log.obs[ix+1],log.obs[rng.choice(log.ids,len(ix))],a['source'],a['goals'],a['references'][:,1,60])
    output={}
    for method in ['qrl_iid','qrlfast_iid','log8','lin8','log4','tail_iid']:
        cases=[read_run(i,method,val) for i in range(3 if method in ('log4','tail_iid') else 6)]
        record={'cases':cases,'all':summary(cases),'first':summary(cases[:3])}
        if len(cases)>3:record.update(extra=summary(cases[3:]))
        output[method]=record
        v=record['all']
        print(method,v['by_seed'],v['success'],v['tasks'],v['vs_qrl'],v['vs_fast'],
          *[round(v[k],5) for k in ['wall','reverse','best','edge_risk','mae','calibrated_mae']])
    write(OUT/'comparisons.json',output)

def official():
    p=ROOT/'results/qrl_budget_transfer_20261213/pointmaze/seed0/qrl'
    folder=OUT/'official'
    ref=read(p/'result.json')
    model=read(folder/'log8/model.json')
    for k in ('initial','data_sha','upstream','steps','batches','pin','config'):assert ref[k]==model[k]
    q=read(p/'evaluation.json')
    assert q['model']==ref['final']
    a=read(folder/'log8/evaluation.json')
    assert a['model']==model['final']
    q['rows']=q['records']
    result=dict(paired=paired(a,q),initial=ref['initial'],batches=ref['batches'],config=model['config'],
                qrl=dict(success=q['successes'],ranking=q['ranking'],tasks=np.array([r['success'] for r in q['rows']]).reshape(5,10).sum(1)),
                log8=dict(success=a['successes'],ranking=a['ranking'],tasks=a['tasks']))
    write(folder/'matched.json',result)
    print('official',result['qrl'],result['log8'])
if __name__=='__main__':
    import sys
    if 'official' in sys.argv:official()
    else:main()
