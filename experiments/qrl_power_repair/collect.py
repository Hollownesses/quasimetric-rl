"""Validate case and data matching before exporting the fixed checkpoint comparisons."""
import csv
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[2]/'results'
OUT=BASE/'qrl_power_repair_20261213'
LOG8=BASE/'qrl_power_paths_20261213/pointmaze/log8'
METHODS=['qrl','log8','log32','logcap32','cap32','lift32','loglift32']


def read(f):
    return json.loads(f.read_text())


def writecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def collect():
    ref=read(LOG8/'evaluation.json')
    original=read(LOG8/'model.json')
    names=[r['case'] for r in ref['rows']]
    hashes={}
    results=[]
    per_case=[]
    for method in METHODS:
        for f in sorted((OUT/method).glob('s*/evaluation.json')):
            d=read(f)
            step=int(f.parent.name[1:])
            folder=f.parent
            if method=='log8':
                folder=LOG8 if step==10000 else BASE/'qrl_geometry_flow_20261213/official/log8'
            meta=read(folder/'model.json')
            assert meta['data_sha']==original['data_sha'] and meta['config']==original['config']
            assert d['model']==meta['final'] and d['initial']==meta['initial']
            assert meta.get('raw_initial',meta['initial'])==ref['initial']
            assert d['bank']==ref['bank'] and [r['case'] for r in d['rows']]==names
            assert d['batches']==meta['batches']==hashes.setdefault(step,d['batches'])
            assert step==meta['steps'] and sum(d['tasks'])==d['successes']==sum(int(r['success']) for r in d['rows'])
            assert len(names)==50
            score=d['ranking']
            assert score['source']==ref['ranking']['source']
            basic=dict(method=method,step=step)
            row=dict(**basic,success=d['successes'],total=len(names),rate=d['successes']/len(names),
                     **{f'task{i+1}':x for i,x in enumerate(d['tasks'])},
                     stuck=d['stuck'],steps=d['steps'],best=score['best'],
                     all_reverse=score['all']['reverse'],wall_reverse=score['wall']['reverse'],
                     other_reverse=score['other']['reverse'],excess=score['mean_excess'])
            if (folder/'adam.json').exists():
                row['adam_nonfinite']=read(folder/'adam.json')['total']
            if (folder/'audit.json').exists() or (f.parent/'audit.json').exists():
                a=read(f.parent/'audit.json')
                assert d['model']==a['model']
                if 'adam_nonfinite' in row:
                    assert a['adam']['inf']==row['adam_nonfinite']
                row.update(adam_nonfinite=a['adam']['inf'],latent_hit=a['latent']['hit'],actor_hit=a['actor']['hit'],
                           action_cosine=a['alignment']['cos'],saturated=a['actor']['sat'],
                           mean_distance=a['log']['mean_D'],risk=a['log']['risk'])
            results.append(row)
            for r in d['rows']:
                per_case.append(dict(**basic,case=r['case'],task=r['task'],success=r['success'],steps=r['steps'],
                         displacement=r['max_last100_displacement'],sat=r['fraction_saturated']))
    paired=[]
    for step in sorted(hashes):
        def successes(k):
            return {r['case'] for r in per_case if r['method']==k and r['step']==step and r['success']}
        if not any(r['method']=='qrl' and r['step']==step for r in results):
            continue
        refset=successes('qrl')
        for row in results:
            if row['step']!=step or row['method']=='qrl':
                continue
            new=successes(row['method'])
            paired.append(dict(method=row['method'],step=step,won=len(new-refset),lost=len(refset-new),
                               both_success=len(new&refset),both_fail=len(names)-len(new|refset),
                               delta=(len(new)-len(refset))/len(names)))
    writecsv(OUT/'summary.csv',results)
    writecsv(OUT/'paired.csv',paired)
    writecsv(OUT/'episodes.csv',per_case)
    (OUT/'matching.json').write_text(json.dumps(dict(batches=hashes,bank=ref['bank'],data=original['data_sha'],
        raw_initial=original['initial'],reparameterized_initialization=['lift32','loglift32'],config=original['config']),
        indent=2)+'\n')
    for m in METHODS:
        print(m,' '.join(str(r['step'])+'='+str(r['success']) for r in results if r['method']==m))
    return results


if __name__=='__main__':
    collect()
