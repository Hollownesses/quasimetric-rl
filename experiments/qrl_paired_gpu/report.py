"""Inspect only committed metrics. Each independent training seed has equal weight."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--batch-size',type=int,choices=(256,1024),default=1024)
cli.add_argument('--runs',type=Path,nargs='+',help="One or more runs directories, with disjoint seeds")
args=cli.parse_args()
HERE=Path(__file__).resolve().parent
SEEDS=range(10,20) if args.batch_size==256 else (10,11,12,14)
ROOTS=args.runs or [(HERE/'batch256' if args.batch_size==256 else HERE)/'runs']
METHODS=('qrl','damped')
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}

final=[]
late=[]
for seed in SEEDS:
    matches=[root for root in ROOTS if any((root/m/f'seed{seed}').is_dir() for m in METHODS)]
    if len(matches)>1:
        cli.error(f'seed {seed} exists in multiple runs directories')
    root=matches[0] if matches else ROOTS[0]
    dirs=[root/m/f'seed{seed}' for m in METHODS]
    cfgs=[read(d/'config.json') for d in dirs]
    print(f'\nseed {seed}')
    if all(cfgs):
        a,b=cfgs
        for c in cfgs:
            assert c['seed']==seed and c['config']['batch_size']==args.batch_size
        assert a['config']==b['config'] and a['bank']==b['bank']
        for k in ('raw','seed','data','manifest','ogbench','device'):
            assert a['identity'][k]==b['identity'][k],k
    summaries=[]
    for d,m in zip(dirs,METHODS):
        s=read(d/'status.json')
        ck=read(d/'latest.json')
        bench=read(d/'benchmark.json')
        print(f"  {m:<7} {s.get('phase','waiting'):<14} step={s.get('step',0):>7}  ckpt={ck.get('step',0):>7}  replay={bench.get('resume',{}).get('exact','-')}  steps/s={s.get('steps_per_second') or 0:.1f}")
        if s.get('error'): print(s['error'][-500:])
        summaries.append({r['step']:r for p in sorted(d.glob('evaluations/step_*/summary.json')) if (r:=read(p))})
    common=sorted(set(summaries[0]) & set(summaries[1]))
    for step in common:
        x,y=[a[step] for a in summaries]
        assert x['signature']['bank']==y['signature']['bank']==cfgs[0]['bank']
        assert x['episodes']==y['episodes']==250 and x['batches']==y['batches']
        delta=y['rate']-x['rate']
        print(f"  {step:7}  QRL {x['rate']:6.1%} {x['tasks']}  damped {y['rate']:6.1%} {y['tasks']}  delta {100*delta:+.1f} pp")
    if 1000000 in common:
        final.append([r[1000000]['rate'] for r in summaries])
    end=(800000,900000,1000000)
    if set(end)<=set(common):
        late.append([mean(r[t]['rate'] for t in end) for r in summaries])
        print('  late mean (80/90/100w):',*[f'{v:.2%}' for v in late[-1]])
for name,rows in [('1M',final),('late',late)]:
    if rows:
        print(f'\n{name} paired n={len(rows)}')
        for label,scores in [('QRL',[a for a,b in rows]),('damped',[b for a,b in rows]),('gap (pp)',[b-a for a,b in rows])]:
            print(f'  {label:<9} mean={mean(scores)*100:+.2f}',f'seed sd={stdev(scores)*100:.2f}' if len(rows)>1 else '')
