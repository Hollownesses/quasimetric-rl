"""Paired, deterministic evaluation of saved policies. Never modifies earlier artifacts."""
import argparse
from .pointmaze import OUT,PRIOR,Log,read,save,tree_hash,fs,jax,np,digest
from experiments.qrl_power_repair.assess import episodes,actor,BANK

NAMES=('qrl','cap32','lift32','adaptive')


def source(name):
    return (OUT if name=='adaptive' else PRIOR/name)/'s01000'


def replay(name):
    dest=OUT/(name+'_250.json')
    if dest.exists():
        return
    folder=source(name)
    meta=read(folder/'model.json')
    pilot=read(folder/'evaluation.json')
    assert digest(folder/'state.msgpack')==meta['sha256'] and digest(BANK)==pilot['bank']
    assert meta['final']==pilot['model']
    log=Log('pointmaze')
    agent=fs.from_bytes(log.initial('qrl',0),(folder/'state.msgpack').read_bytes())
    assert tree_hash(agent.network.params)==meta['final']
    rows={r['case']:r for r in pilot['rows']}
    assert len(rows)==50
    bank=read(BANK)['cases']
    more=[x for x in bank if x['name'] not in rows]
    assert len(more)==200
    result=episodes(actor(jax.device_put(agent)),more)
    rows.update({r['case']:r for r in result['rows']})
    trial=[rows[x['name']] for x in bank]
    tasks=[sum(x['success'] for x in trial if x['task']==i) for i in range(1,6)]
    save(dest,dict(name=name,model=meta['final'],bank=pilot['bank'],batches=meta['batches'],
                   first50=pilot['successes'],extra200=result['successes'],tasks=tasks,
                   successes=sum(tasks),steps=np.mean([x['steps'] for x in trial]),
                   stuck=result['stuck']+pilot['stuck'],rows=trial))
    print(name,tasks,sum(tasks))


def compare():
    trials=[read(OUT/(n+'_250.json')) for n in NAMES]
    assert len({t['bank'] for t in trials})==len({t['batches'] for t in trials})==1
    base=trials[-1]['rows']
    ref=read(source('adaptive')/'model.json')
    brief=[]
    for n,t in zip(NAMES,trials):
        a=read(source(n)/'audit.json')
        meta=read(source(n)/'model.json')
        assert meta['initial']==(ref['initial'] if n in ('lift32','adaptive') else ref['raw_initial'])
        assert meta['config']==ref['config'] and a['model']==t['model']==meta['final']
        assert [r['case'] for r in t['rows']]==[r['case'] for r in base]
        gain=sum(x['success'] and not y['success'] for x,y in zip(base,t['rows']))
        loss=sum(y['success'] and not x['success'] for x,y in zip(base,t['rows']))
        brief.append(dict({k:v for k,v in t.items() if k!='rows'},adaptive_gain=gain,
            adaptive_loss=loss,real_hit=a['real']['hit'],real_reversal=a['real']['all']['reverse'],
            wall_reversal=a['real']['wall']['reverse'],actor_hit=a['actor']['hit'],risk=a['log']['risk']))
        print(n,t['tasks'],t['successes'],gain,loss,a['real']['all']['reverse'],a['log']['risk'])
    save(OUT/'summary.json',brief)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('models',nargs='*',default=NAMES)
    arg=parser.parse_args()
    for m in arg.models:
        if m=='compare':
            compare()
        else:
            replay(m)
