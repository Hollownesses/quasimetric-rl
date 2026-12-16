from pathlib import Path
import json
from datetime import datetime,timezone

root=Path(__file__).resolve().parent/'runs'
def read(path):
    return json.loads(path.read_text())

print(datetime.now(timezone.utc).isoformat(timespec='seconds'))
runs=['damped','schedule']
rows={}
for name in runs:
    run=root/name
    print('\n',name)
    for key in ['status','latest','benchmark']:
        path=run/(key+'.json')
        if not path.is_file():
            continue
        state=read(path)
        if key=='benchmark':
            print('3k median steps/s',state['median_steps_per_second'],'resume passed',state['resume']['exact'])
        else:
            print(key,state)
    for path in sorted((run/'evaluations').glob('step_*/summary.json')):
        x=read(path)
        rows.setdefault(x['step'],{})[name]=x
        print(x['step'],x['successes'],'/',x['episodes'],x['tasks'],'stuck',x['stuck'])
for n,group in rows.items():
    if len(group)<2:
        continue
    a,b=[group[k] for k in runs]
    assert a['batches']==b['batches'] and a['signature']['bank']==b['signature']['bank']
    pairs=[read(root/k/'evaluations'/f'step_{n:07d}'/'all250.json')['rows'] for k in runs]
    assert len(pairs[0])==len(pairs[1])==250
    assert [r['case'] for r in pairs[0]]==[r['case'] for r in pairs[1]]
    gain=sum(r['success'] and not s['success'] for r,s in zip(*pairs))
    loss=sum(s['success'] and not r['success'] for r,s in zip(*pairs))
    print(n,'damped vs schedule',gain,'gained',loss,'lost')
