"""Run the remaining 40 saved resets per task. Same frozen deployed actor as the 50-episode comparison."""
import argparse
import time

from .assess import BANK, OUT, restore, episodes, cases, actor, read, save, np, jax, digest


def extended(name,step,wait):
    root=OUT/name/f's{step:05d}'
    file=root/'extended.json'
    if file.exists():
        return read(file)
    deadline=time.monotonic()+wait
    while not (root/'evaluation.json').exists():
        if time.monotonic()>=deadline:
            raise FileNotFoundError(root/'evaluation.json')
        time.sleep(12)
    original=read(root/'evaluation.json')
    agent,meta,_=restore(name,step)
    assert original['model']==meta['final'] and original['bank']==digest(BANK)
    bank=read(BANK)['cases']
    held={r['case'] for r in original['rows']}
    assert held=={r['name'] for r in cases()}
    more=[c for c in bank if c['name'] not in held]
    assert len(more)==200 and len(held)==50
    act=actor(agent)
    # Temperature zero, single-state inference. Restrict to the same 1,000-step environment.
    result=episodes(act,more)
    result.update(model=original['model'],name=name,step=step)
    save(file,result)
    rows={r['case']:r for r in original['rows']+result['rows']}
    assert len(rows)==250 and all(k['name'] in rows for k in bank)
    counts=np.asarray(result['tasks'])+np.asarray(original['tasks'])
    save(root/'all250.json',dict(bank=result['bank'],model=result['model'],tasks=counts,
         successes=counts.sum(),steps=np.mean([r['steps'] for r in rows.values()]),
         stuck=result['stuck']+original['stuck'],rows=[rows[k['name']] for k in bank]))
    print(name,step,'extra',result['successes'],result['tasks'],'all',int(counts.sum()),counts,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--step',default=10000,type=int)
    p.add_argument('--wait',type=int,default=0)
    a=p.parse_args()
    extended(a.name,a.step,a.wait)
