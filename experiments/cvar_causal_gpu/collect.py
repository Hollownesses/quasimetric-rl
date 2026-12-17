"""Join immutable measurements, check pairing, and export only small numerical records."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'qrl_batch_gpu_20261215'
SRC=PREV/'runs/cvar1024/seed1'
CELLS=('I0S0','I0S1','I1S0','I1S1')
OUT=HERE/'export'


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def csvwrite(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)


def episodes(p,s):
    return read(p/'evaluations'/f'step_{s:07d}'/'joint/episodes.json')


def state(p,s):
    return read(p/'snapshots'/f'step_{s:07d}'/'state.json')


def t3win(rows):
    return [row['case'] for row in rows if row['success']]


def stats(job,s,rows):
    return dict(job=job, step=s, hits=sum(bool(z['success']) for z in rows),
                **{'task%d'%i:sum(r['success'] and r['task']==i for r in rows) for i in range(1,6)})


def main():
    OUT.mkdir(exist_ok=True)
    bank=digest(PREV/'base/bundle/paired_cases.json')
    start=episodes(SRC,100000)
    cases=[x['case'] for x in start['rows']]
    old=set(t3win(start['rows'][100:150]))
    assert len(old)==23 and start['identity']['bank']==bank
    report=dict(bank=bank,source=state(SRC,100000)['tree'],cases=cases,
                original_task3=sorted(old),history={},runs={},files={})
    for step in (100000,200000):
        orig=episodes(SRC,step)
        report['history'][str(step)]=dict(**stats('original',step,orig['rows']),
            t3=t3win(orig['rows'][100:150]),tree=state(SRC,step)['tree'])
    curves=[];aggregates=[];cross=[];pairs=[];first={};keys={};branches={}
    for family,jobs in [('fork','ABCD'),('separate',CELLS),('shared',CELLS)]:
        for j in jobs:
            p=(HERE/'shared' if family=='shared' else HERE)/'runs'/j
            label=family+'_'+j
            cfg=read(p/'config.json')
            e=cfg['end']
            assert (p/'start.exit').read_text().strip()=='0'
            assert read(p/'status.json')['phase']=='complete'
            assert cfg['identity']['bank']==bank and cfg['identity']['device']=='NVIDIA RTX 6000D'
            last=read(p/'endpoint.json')
            allcases=episodes(p,e)
            assert last['bank']==bank==allcases['identity']['bank']
            assert [z['case'] for z in allcases['rows']]==cases
            assert last['tree']==state(p,e)['tree']
            assert len(allcases['rows'])==250 and last['joint']['total']==sum(r['success'] for r in allcases['rows'])
            first[label]=read(p/'audit'/f"first_{cfg['start']+1:07d}.json")
            if family=='shared':
                assert read(p/'calculation.json')==read(HERE/'shared/canonical.json')
            runs=report['runs'][label]=dict(identity=cfg['identity'],start_tree=cfg['init_tree'],
                endpoint=last,initial_step=first[label],cpu={},checks=[],wins=t3win(allcases['rows']))
            audits={}
            for i in range(cfg['start']+5000,e+1,5000):
                a=read(p/'audit'/f'{i:07d}.json')
                rec=state(p,i)
                assert a['tree']==rec['tree'] and a['step']==i
                assert a['batches_match'] and a['panel_match'] and a['sampler_match']
                assert abs(a['risk']-.05)<1.e-7
                common=(rec['batches'],rec['panel_hashes']['chain'],a['jax_key'],rec['files']['numpy.json'])
                group=(cfg['config']['batch_size'],cfg['identity']['sample_seed'],i)
                assert keys.setdefault(group,common)==common
                if j=='A':
                    assert a['tree_matches_history'] and a['weights_match_history']
                if j=='B':
                    assert a['selector_unchanged'] and a['current_tail_risk']>=a['risk']-1.e-7
                if j=='D':
                    assert a['nonactor_params_and_moments_frozen']
                runs['checks'].append(dict(a,batches=rec['batches'],chain=rec['panel_hashes']['chain']))
                audits[i]=a
            if family=='fork':
                assert cfg['init_tree']==report['source']
                assert (p/'cpu.exit').read_text().strip()=='0'
                branches[j]=runs
                steps=range(100000,200001,5000)
                for f in sorted((p/'metrics').glob('*.json')):
                    m=read(f)
                    aggregates.append(dict(job=j,step=m['step'],updates=m['updates'],
                                           max_risk_error=m['max_risk_err'] if j!='D' else None,**m['metrics']))
            else:
                steps=(10000,30000,50000)
                assert cfg['identity']['initial']==state(HERE/'runs'/('I'+j[1]+'S'+j[1]),50000)['identity']['initial']
                assert cfg['identity']['init_seed']==int(j[1]) and cfg['identity']['sample_seed']==int(j[3])
            for i in steps:
                r=read(p/'probe_cpu'/f'{i:07d}.json')
                assert r['bank']==bank and r['tree']==state(SRC if i==100000 else p,i)['tree']
                assert [x['case'] for x in r['rows']]==cases[100:150]
                wins=t3win(r['rows'])
                assert r['t3']==len(wins) and r['kept']==len(old.intersection(wins))
                thin={k:v for k,v in r.items() if k not in ('rows','bank')}
                if family!='fork':
                    for k in ('kept','lost','gained'):
                        thin.pop(k)
                runs['cpu'][str(i)]=dict(thin,wins=wins)
                if family=='fork':
                    a=audits.get(i,{})
                    curves.append(dict(job=j,step=i,t3=r['t3'],kept=r['kept'],gained=r['gained'],lost=r['lost'],
                        right=r['actor_right'],critic_right=r['critic_right'],median_margin=r['median_margin'],
                        fitted_panel_risk=a.get('risk',.05),live_panel_cvar=a.get('current_tail_risk',.05),
                        uniform_panel_risk=a.get('uniform_risk'),panel_overlap_B=a.get('current_overlap'),
                        common_push=r['common_push'],common_tail=r['tail'],common_anchor=r['anchor_risk'],
                        common_overlap=r['overlap']))
                else:
                    cross.append(dict(compilation=family,init=int(j[1]),sampling=int(j[3]),step=i,
                                      device='cpu',hits=sum(r['hits']),**{'task%d'%(k+1):v for k,v in enumerate(r['hits'])}))
            gpu=allcases['rows'][100:150]
            runs['matched_cpu_gpu_t3']=sum(x['success']==y['success'] for x,y in zip(gpu,r['rows']))
            if family!='fork':
                cross.append(dict(compilation=family,init=int(j[1]),sampling=int(j[3]),step=e,
                                  device='gpu',**{k:v for k,v in stats(j,e,allcases['rows']).items() if k not in ('job','step')}))
                control=read(p/'probe_cpu/evaluations/step_0050000/episodes.json')['rows']
                runs['matched_cpu_gpu_250']=sum(x['success']==y['success'] for x,y in zip(allcases['rows'],control))
            else:
                for x,y in zip(start['rows'],allcases['rows']):
                    pairs.append(dict(job=j,task=x['task'],case=x['case'],before=int(x['success']),
                                      after=int(y['success']),steps_before=x['steps'],steps_after=y['steps']))
                if j=='A':
                    assert last['history']['tree'] and last['history']['identical_outcomes']==250
    assert first['fork_A']['tree']==first['fork_B']['tree']
    for key in ('actor','batches','chain','jax_key'):
        assert all(first['fork_'+j][key]==first['fork_A'][key] for j in 'BCD')
    assert len({x['critic'] for x in branches['D']['checks']})==1
    assert len({x['dynamics'] for x in branches['D']['checks']})==1
    for j in 'ABCD':
        assert sum(x['updates'] for x in aggregates if x['job']==j)==100000
    report['replication_check']=read(HERE/'shared/canonical.json')
    report['landscape']=read(HERE/'landscape.json')
    report['independent']=read(HERE/'independent.json')
    report['files']={p.name:digest(p) for p in list(HERE.glob('*.py'))+list(HERE.glob('*.sh'))}
    (OUT/'results.json').write_text(json.dumps(report,sort_keys=True,indent=1,allow_nan=False)+'\n')
    csvwrite('fork.csv',curves)
    csvwrite('metrics.csv',aggregates)
    csvwrite('cross.csv',cross)
    csvwrite('paired.csv',pairs)
    for k,v in report['runs'].items():
        print(k,v['endpoint']['joint']['by_task'],v['endpoint']['task3'],v['matched_cpu_gpu_t3'])
    print('all checks passed',digest(OUT/'results.json'))


if __name__=='__main__':
    main()
