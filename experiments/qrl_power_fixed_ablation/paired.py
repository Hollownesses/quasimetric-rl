"""Read only the 20 original runs. Seeds are the paired experimental units."""
import json
from pathlib import Path
import itertools
from statistics import mean, stdev, median

OLD = Path.home()/'qrl_paired_256_20261216/runs'
EXTRA = Path.home()/'qrl_paired_256_extra_20261216/runs'
NEW = (13,15,16,17,18,19)
METHODS = ('qrl','damped')


def read(path):
    return json.loads(path.read_text())


def exact(d):
    # Descriptive paired randomization check under exchangeable method labels.
    observed = abs(sum(d))
    count = sum(abs(sum(x*y for x,y in zip(seq,d))) >= observed
                for seq in itertools.product((-1,1),repeat=len(d)))
    return count/(2**len(d))


def collect():
    rows = {}
    bank = read(Path(__file__).parent/'bundle/paired_cases.json')['cases']
    ref = read(EXTRA/'qrl/seed13/config.json')
    for seed in range(10,20):
        group = EXTRA if seed in NEW else OLD
        roots = [group/m/f'seed{seed}' for m in METHODS]
        cfg = [read(p/'config.json') for p in roots]
        assert all(c['config']==ref['config'] and c['config']['batch_size']==256
                   and c['bank']==ref['bank'] and c['seed']==seed
                   and c['milestones']==ref['milestones'] for c in cfg)
        for key in ('device','raw','batch','data','manifest','seed'):
            assert cfg[0]['identity'][key]==cfg[1]['identity'][key]
        for root in roots:
            assert read(root/'status.json')['phase']=='completed'
            assert (root/'worker.exit').read_text().strip()=='0'
        log = []
        for n in ref['milestones']:
            key = f'step_{n:07d}'
            items = []
            for m,path in zip(METHODS,roots):
                fold=path/'evaluations'/key
                ev=read(fold/'summary.json')
                actual=read(fold/'all250.json')
                meta=read(path/'checkpoints'/key/'model.json')
                assert ev['signature']==dict(bank=ref['bank'],model=meta['final'],step=n,
                                             temperature=0,smoke=False)
                assert ev['batches']==meta['batches'] and ev['method']==m and ev['step']==n
                assert actual['model']==meta['final'] and actual['bank']==ref['bank']
                a=actual['rows']
                assert len(a)==ev['episodes']==len(bank)==250
                assert all((r['case'],r['task'])==(c['name'],c['task']) for r,c in zip(a,bank))
                assert ev['tasks']==[sum(r['success'] for r in a if r['task']==j) for j in range(1,6)]
                assert sum(ev['tasks'])==ev['successes']==actual['successes']
                items.append(ev)
            assert items[0]['batches']==items[1]['batches']
            log.append(items)
        last=[[x[i]['successes'] for x in log] for i in (0,1)]
        late=[sum(a[-3:]) for a in last]
        for i,path in enumerate(roots):
            old=read(path/'late_mean.json')
            assert old['steps']==[800000,900000,1000000] and abs(old['mean']-late[i]/750)<1e-9
        rows[seed]=dict(device=cfg[0]['identity']['device'],curve=last,late_count=late,
                        tasks=[x['tasks'] for x in log[-1]],stuck=[x['stuck'] for x in log[-1]],
                        task_curve=[[x[i]['tasks'] for x in log] for i in range(2)],
                        wall_reversal=[x['wall_reversal'] for x in log[-1]])
    def summarize(seeds):
        items=[rows[i] for i in seeds]
        z={}
        for key,count in [('endpoint',250),('late',750)]:
            a,b=zip(*([s[-1] for s in r['curve']] if key=='endpoint' else r['late_count']
                      for r in items))
            gap=[y-x for x,y in zip(a,b)]
            z[key]=dict(means=[100*mean(x)/count for x in (a,b)],
                        sd=[100*stdev(x)/count for x in (a,b)],
                        mean_gap=100*mean(gap)/count,median_gap=100*median(gap)/count,
                        wins=sum(i>0 for i in gap),ties=gap.count(0),paired_p=exact(gap))
        z['by_task']=[[2*mean(r['tasks'][m][t] for r in items) for t in range(5)] for m in (0,1)]
        z['stuck']=[mean(r['stuck'][m] for r in items) for m in (0,1)]
        z['curve']=[[mean(r['curve'][m][i] for r in items)*.4
                     for i in range(len(ref['milestones']))] for m in (0,1)]
        z['task_curve']=[[[mean(r['task_curve'][m][j][t] for r in items)*2 for t in range(5)]
                          for j in range(len(ref['milestones']))] for m in (0,1)]
        return z
    return dict(order=list(METHODS),milestones=ref['milestones'],rows=rows,
                extra=summarize(NEW),full=summarize(range(10,20)))


if __name__=='__main__':
    print(json.dumps(collect(),allow_nan=False))
