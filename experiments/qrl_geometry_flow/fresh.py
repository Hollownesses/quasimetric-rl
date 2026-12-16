"""Independent native starts for a frozen comparison, no grid references or planning."""
import sys,time
from .shared import *
from .score import root
from experiments.path_regret.train import Dynamics
from experiments.path_regret.eval import ACTIONS,BANK
from experiments.tail_diagnosis.roll import env_create

FILE=OUT/'fresh_bank.json'
NAMES=['qrl_iid','log8','lin8','qrlfast_iid']
def generate():
    env,pin=env_create()
    from experiments.ogbench_diagnostics.core import save_integration,load_case
    old=read(BANK)['cases']
    cases=[]
    try:
        for i in range(50):
            seed=92531+i
            task=i//10+1
            np.random.seed(seed)
            ob,meta=env.reset(seed=seed,options=dict(task_id=task))
            case=dict(name=f'new_{i}',task=task,seed=seed,goal=np.array(meta['goal']),
                      observation=ob.copy(),integration=save_integration(env))
            assert np.max(abs(meta['goal']-np.array(env.unwrapped.cur_goal_xy)))<1.e-8
            assert all(np.linalg.norm(case['observation']-c['observation'])>1.e-8 for c in old+cases)
            load_case(env,case)
            cases.append(case)
    finally:env.close()
    write(FILE,dict(pin=pin,cases=cases,models={f'{i}_{n}':sha(root(i,n)/'critic.npz') for i in range(6) for n in NAMES}))
def run(i):
    data=read(FILE)
    env,pin=env_create()
    from experiments.ogbench_diagnostics.core import rollout
    assert pin==data['pin']
    model,other=load(PRE/'dynamics.npz')
    try:
        for name in NAMES:
            path=root(i,name)/'critic.npz'
            assert sha(path)==data['models'][f'{i}_{name}']
            p,m=load(path)
            def z(s):return (s-m['mu'])/m['sd']
            @jax.jit
            def actor(x,g):
                b=jnp.broadcast_to(x,(121,2))
                y=b+other['scale']*Dynamics().apply({'params':model},z(b),ACTIONS)
                return jnp.argmin(critic(p['distance'],z(y),z(g)))
            def act(x,g,step):
                return ACTIONS[int(actor(np.asarray(x,'f'),np.asarray(g,'f')))]
            rows=[]
            tic=time.monotonic()
            for case in data['cases']:
                row,_=rollout(env,case,actor=act)
                rows.append(dict(**row,case=case['name'],task=case['task']))
            ok=np.array([r['success'] for r in rows])
            write(folder(i)/'fresh'/(name+'.json'),dict(seed=i,model=sha(path),bank=sha(FILE),dynamics=sha(PRE/'dynamics.npz'),
                  rows=rows,tasks=ok.reshape(5,10).sum(1),successes=ok.sum()))
            print(i,name,ok.sum(),round(time.monotonic()-tic,2),flush=True)
    finally:env.close()

def aggregate():
    def classify(n):
        result=[]
        for i in range(6):
            a=read(folder(i)/'fresh'/(n+'.json'))
            assert a['model']==sha(root(i,n)/'critic.npz') and a['bank']==sha(FILE)
            assert [r['case'] for r in a['rows']]==[c['name'] for c in read(FILE)['cases']]
            old=read(root(i,n)/'rollout.json')
            result.append([[r['success'] for r in x['rows']] for x in (old,a)])
        return np.asarray(result,dtype=int).reshape(6,2,5,10)
    all_scores={n:classify(n) for n in NAMES}
    rng=np.random.default_rng(98035)
    results={}
    for label,idx in [('fresh',[1]),('combined',[0,1])]:
        scores={n:v[:,idx].reshape(6,-1) for n,v in all_scores.items()}
        seeds=rng.integers(0,6,size=(20000,6))
        groups=len(idx)*5
        columns=(10*np.arange(groups)[None,:,None]+rng.integers(0,10,size=(20000,groups,10))).reshape(20000,-1)
        results[label]={}
        for name,v in scores.items():
            record=dict(total=v.sum(),by_seed=v.sum(1),tasks=v.reshape(6,-1,5,10).sum((0,1,3)))
            for ref in ('qrl_iid','qrlfast_iid'):
                change=v-scores[ref]
                sampled=change[seeds[:,:,None],columns[:,None,:]].mean((1,2))
                record[ref]=dict(change=change.mean(),wins=(change>0).sum(),losses=(change<0).sum(),
                    interval=np.quantile(sampled,[.025,.975]))
            print(label,name,record)
            results[label][name]=record
    write(OUT/'fresh.json',results)
if __name__=='__main__':
    k=sys.argv[1]
    if k=='generate':generate()
    elif k=='aggregate':aggregate()
    else:run(int(k))
