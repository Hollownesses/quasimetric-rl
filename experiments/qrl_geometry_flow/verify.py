"""Read existing records and verify all paired comparisons and the empirical identities."""
import ast,re
from .shared import *
from .score import root
from .fresh import NAMES,FILE
from .robust import replicas

def main():
    here=Path(__file__).parent
    for p in here.glob('*.py'):ast.parse(p.read_text())
    for f in [here/'README.md',OUT/'report.md',OUT/'method.md',OUT/'task4.md']:
        if not f.exists():continue
        doc=f.read_text()
        assert doc.count('$$')%2==0
        for target in re.findall(r'\]\(([^)]*)\)',doc):
            if not target.startswith('https://'):assert (f.parent/target).exists(),target
    replicas()
    training=sha(TRAIN)
    new=read(FILE)
    actual=read(OUT/'comparisons.json')
    groups=read(OUT/'fresh.json')
    replay=0
    checksums=set()
    for i in range(6):
        reference=read(root(i,'qrl_iid')/'summary.json')
        old=read(root(i,'qrl_iid')/'rollout.json')
        checksums.add(reference['samples'])
        for name in NAMES:
            path=root(i,name)
            m=read(path/'summary.json')
            assert m['log']==reference['log']==training
            assert m['samples']==reference['samples'] and m['steps']==3000 and m['batch']==1024 and m['lr']==.001
            assert m['model']==sha(path/'critic.npz')==new['models'][f'{i}_{name}']
            s=read(path/'rollout.json')
            t=read(folder(i)/'fresh'/(name+'.json'))
            assert s['bank']==old['bank'] and t['bank']==sha(FILE)
            assert t['model']==m['model'] and t['dynamics']==read(path/'metrics.json')['dynamics']==sha(PRE/'dynamics.npz')
            for r,b in [(s,old['rows']),(t,new['cases'])]:
                assert [v['case'] for v in r['rows']]==[v.get('case',v.get('name')) for v in b]
                assert len(r['rows'])==50 and sum(v['success'] for v in r['rows'])==r['successes']
            assert s['successes']==actual[name]['all']['by_seed'][i]
            assert t['successes']==groups['fresh'][name]['by_seed'][i]
            assert s['successes']+t['successes']==groups['combined'][name]['by_seed'][i]
            replay+=100
    assert len(checksums)==6
    for name in NAMES:
        for key in groups:
            row=groups[key][name]
            assert sum(row['by_seed'])==sum(row['tasks'])==row['total']
            for basekey in ('qrl_iid','qrlfast_iid'):
                assert row[basekey]['wins']-row[basekey]['losses']==row['total']-groups[key][basekey]['total']
    path=OUT/'official/log8'
    ref=ROOT/'results/qrl_budget_transfer_20261213/pointmaze/seed0/qrl'
    q=read(ref/'result.json')
    v=read(path/'model.json')
    assert q['sha256']==sha(ref/'state.msgpack') and v['sha256']==sha(path/'state.msgpack')
    assert all(q[k]==v[k] for k in ('initial','steps','batches','data_sha','upstream','pin','config'))
    assert read(path/'evaluation.json')['bank']==read(ref/'evaluation.json')['bank']
    a=np.load(OUT/'decomposition.npz')
    use=(a['ids']//50==3)&(a['origin']<-.01)
    assert use.sum()==51 and len(np.unique(a['ids'][use]))==18
    assert a['active'][use].all() and a['stable'][use].all()
    assert (a['teacher3'][use]<-.01).all() and ((a['wide3_checked']-a['origin'])[use]>.01).all()
    np.testing.assert_allclose(a['teacher3'],a['tail_logs']+a['recursive3']+a['threshold3']+a['valuefit3'],atol=1.e-7)
    gap=sum(a['effect_'+k] for k in ('absolute','edge','pair','projection','recompute'))
    np.testing.assert_allclose(gap,a['wide3_checked']-a['origin'],atol=1.e-4)
    for i in range(3):
        e=read(folder(i)/'effects.json')
        assert e['replicated'] and e['closing_error']<1.e-9
        assert e['model']==sha(directory(i)/'wide3_checked'/'critic.npz')
    assert read(OUT/'theory_tests.json')['n']==64
    out=dict(matched_seed_streams=len(checksums),matched_rollouts=replay,baseline_reproductions=6,
             official_paired=True,wide_replays=3,teacher_identity=True,shapley_identity=True,
             files={p.name:sha(p) for p in sorted(here.glob('*.py'))})
    write(OUT/'verification.json',out)
    print({k:v for k,v in out.items() if k!='files'})
if __name__=='__main__':main()
