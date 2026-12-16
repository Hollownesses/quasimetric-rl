"""Read-only reanalysis of the user's fixed-start trials. No policy rollout or update."""
import csv
import numpy as np
from experiments.qrl_budget_transfer.common import ROOT,read,save

OUT=ROOT/'results/lift32_graph_audit_20261214'
BASE=ROOT/'results/qrl_power_repair_20261213'
LONG=BASE/'lift32/long100k'


def load(folder,step,protocol,official,ref):
    dest=folder/f's{step:05d}'
    roll,model,audit=[read(dest/f'{f}.json') for f in ('all250','model','audit')]
    assert roll['bank']==protocol['bank']
    assert roll['model']==model['final']==audit['model']
    assert model['steps']==audit['step']==step and model['seed']==protocol['seed']
    if official:
        assert model['sha256']==protocol['official_checkpoints'][str(step)]
        bs=model['batch_size']
    else:
        bs=model['config']['batch_size']
    rows=roll['rows']
    names=[r['case'] for r in rows]
    assert len(set(names))==len(names)==250
    task=np.array([r['task'] for r in rows])
    np.testing.assert_array_equal(task,np.repeat(np.arange(1,6),50))
    ok=np.array([bool(r['success']) for r in rows])
    steps=np.array([r['steps'] for r in rows])
    stopped=(~ok)&(np.array([r['max_last100_displacement'] for r in rows])<.01)
    assert ok.sum()==roll['successes'] and stopped.sum()==roll['stuck']
    np.testing.assert_allclose(steps.mean(),roll['steps'])
    np.testing.assert_array_equal(ok.reshape(5,50).sum(1),roll['tasks'])
    metrics=dict(successes=int(ok.sum()),task_successes=roll['tasks'],stopped=int(stopped.sum()),
                 mean_steps=steps.mean(),successful_steps=steps[ok].mean(),task_steps=steps.reshape(5,50).mean(1),
                 reversal=audit['real']['all']['reverse'],wall_reversal=audit['real']['wall']['reverse'],
                 edge_risk=audit['log']['risk'],distance=audit['log']['mean_D'],batch=bs,step=step,draws=bs*step)
    with np.load(dest/'actions.npz') as a:
        for kind in ('real','latent','actor'):
            choose=a['chosen'] if kind=='actor' else a[kind].argmin(1)
            extra=ref[np.arange(len(ref)),choose]-ref.min(1)
            hits=extra==0
            np.testing.assert_allclose(hits.mean(),audit[kind]['hit'])
            np.testing.assert_allclose(extra.reshape(5,50).mean(1),audit[kind]['by_task'])
            metrics[kind]=dict(hit=hits.mean(),task_hits=hits.reshape(5,50).sum(1),task_excess=audit[kind]['by_task'])
    return names,ok,steps,metrics


def pair(a,b):
    assert a[0]==b[0]
    x,y=a[1],b[1]
    common=x&y
    t=(a[2]-b[2])[common]
    return dict(lift=a[3],qrl=b[3],gained=int(sum(x&~y)),lost=int(sum(y&~x)),
                successful_step_diff=t.mean(),faster=int((t<0).sum()),slower=int((t>0).sum()))


def main():
    protocol=read(LONG/'protocol.json')
    with np.load(ROOT/'results/ogbench_max_path_preference_20261127/starts.npz') as b:
        ref=b['references'][:,1,:121]
    lift={t:load(LONG.parent,t,protocol,False,ref) for t in protocol['steps']}
    qrl={int(t):load(LONG/'official',int(t),protocol,True,ref) for t in protocol['official_checkpoints']}
    matches={t:pair(lift[t],qrl[t]) for t in qrl}
    draws={x[3]['draws']:pair(x,y) for x in lift.values() for y in qrl.values() if x[3]['draws']==y[3]['draws']}
    with (LONG/'comparison.csv').open() as f:
        for row in csv.DictReader(f):
            t=int(row['step'])
            for tag,series in (('lift32',lift),('qrl',qrl)):
                if t not in series:
                    continue
                d=series[t][3]
                for k in ('successes','reversal','wall_reversal','edge_risk','stuck','batch'):
                    np.testing.assert_allclose(float(row[tag+'_'+k]), d['stopped' if k=='stuck' else k])
    with (BASE/'full_episodes.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert [r['case'] for r in rows]==lift[10000][0]
    small={tag:np.array([int(r[tag]) for r in rows],bool) for tag in ('qrl','cap32','lift32')}
    np.testing.assert_array_equal(small['lift32'],lift[10000][1])
    small_pairs={}
    for left,right in (('lift32','qrl'),('cap32','qrl'),('lift32','cap32')):
        x,y=small[left],small[right]
        small_pairs[left+' vs '+right]=dict(success=[int(x.sum()),int(y.sum())],gains=int((x&~y).sum()),losses=int((~x&y).sum()))
    wins={}
    for k in ('reversal','wall_reversal','mean_steps','edge_risk','real','actor'):
        def score(m):
            return m[k] if k not in ('real','actor') else -m[k]['hit']
        wins[k]=sum(score(z['lift'])<score(z['qrl']) for z in matches.values())
    print('matched step wins',wins,'small batch',small_pairs)
    print('same draws',[(n,z['lift']['step'],z['qrl']['step'],z['gained'],z['lost']) for n,z in draws.items()])
    for name in ('lift','qrl'):
        last=matches[100000][name]
        print(name,last['task_steps'],last['successful_steps'],
              [last[k]['task_hits'].tolist() for k in ('real','latent','actor')])
    assert all(np.array_equal(v[1],lift[10000][1]) for v in [*lift.values(),*qrl.values()])
    save(OUT/'pointmaze.json',dict(bank=protocol['bank'],seed=protocol['seed'],same_updates=matches,
        same_draws=draws,small_batch_10k=small_pairs,matched_wins=wins,
        all_19_lift_10_qrl_masks_identical=True))


if __name__=='__main__':
    main()
