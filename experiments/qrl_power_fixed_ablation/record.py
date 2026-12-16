"""Freeze seed 13's damped baseline. Preserve every within-window cap change."""
import json
import sys
from pathlib import Path
from hashlib import sha256
HERE = Path(__file__).resolve().parent
BUNDLE = HERE/'bundle'
sys.path.insert(0,str(BUNDLE))
from kernel import Adaptive, jax, jnp, Log, np, Damped, functions, digest, read, tree_hash
from state import put, write, finite
REF = Path.home()/'qrl_paired_256_extra_20261216/runs/damped/seed13'
SEED = 13
TARGET = 100000
TABLE = HERE/'schedule.f32'
SOURCE = read(REF/'config.json')


def initialize(log,seed):
    np.random.seed(seed)
    agent=Adaptive.create(seed,log.obs[:1],log.actions[:1].copy(),log.h)
    raw=agent.network.params
    x=log.obs[log.ids].astype(np.float64)
    center=jnp.asarray(x.mean(0),dtype='f')
    scale=float(np.sqrt(((x-x.mean(0))**2).mean()))
    layer=raw['modules_value']['phi']['Dense_0']
    shift=jax.random.normal(jax.random.PRNGKey(4267),layer['bias'].shape)*jnp.sqrt((layer['kernel']**2).mean()*2)

    return agent,center,scale,shift

def start(cpu=False):
    assert __debug__ and jax.default_backend() == ('cpu' if cpu else 'gpu')
    assert cpu or len(jax.devices()) == 1
    for name,h in read(BUNDLE/'manifest.json').items():
        assert digest(BUNDLE/name) == h,name
    log = Log('pointmaze')
    ref = SOURCE['identity']
    assert log.data_sha == ref['data']
    assert ref['manifest'] == digest(BUNDLE/'manifest.json')
    assert SOURCE['bank'] == digest(BUNDLE/'paired_cases.json')
    assert json.loads(json.dumps(log.h)) == SOURCE['config']
    assert log.h['batch_size']==256 and SOURCE['seed']==SEED
    with jax.default_device(jax.devices('cpu')[0]):
        a,c,s,t = initialize(log,SEED)
    device=jax.devices()[0]
    assert tree_hash(a.network.params)==ref['raw']
    return log,jax.device_put(a,device),(jax.device_put(c,device),s,jax.device_put(t,device))


def model(n):
    return REF/'checkpoints'/f'step_{n:07d}'/'model.json'


def schedule():
    info = read(HERE/'schedule.json')
    assert info['digest']==digest(TABLE) and info['seed']==SEED
    z = np.fromfile(TABLE,dtype='<f4').reshape(TARGET,2)
    assert np.isfinite(z).all() and np.min(z[:,0])>=1 and np.min(z[:,1])>=2
    z.flags.writeable=False
    return z,info


def record():
    assert not TABLE.exists()
    log,a,args = start()
    eff,step = functions(*args)
    assert tree_hash(eff(a).network.params)==SOURCE['identity']['initial']
    src = model(TARGET).with_name('controller.json')
    assert digest(src)==read(model(TARGET))['files'][src.name]
    history = read(src)['history']
    assert len(history)==1000 and history[-1]['step']==TARGET
    changed = [h['step'] for h in history if h['window_K0']!=h['K']]
    assert max(changed)<=10000
    table=np.zeros((TARGET,2),dtype='<f4')
    ctl=Damped(local=True,coupled=True)
    stream=sha256()
    original=[]
    for i in range(1,10001):
        b=log.gather(log.draw(stream))
        table[i-1]=[ctl.p-1,ctl.k]
        b['controller']=table[i-1].copy()
        a,pair,_=step(a,b)
        ctl.observe(*np.asarray(pair))
        if i in (3000,5000,10000):
            finite(a,i)
            meta=read(model(i))
            assert stream.hexdigest()==meta['batches']
            same=(tree_hash((a.network.params,a.network.opt_state,a.rng))==meta['raw_tree'])
            print('source',i,'bitwise',same,flush=True)
            original.append(same)
    assert all(original), 'Unable to reproduce original source, need full live recording'
    assert ctl.history==history[:100]
    # With no cap change within a window p and K are constant over its 100 draws.
    for j in range(100,len(history)):
        last,h=history[j-1:j+1]
        assert h['step']==(j+1)*100 and h['K']==h['window_K0']==last['next_K']
        assert h['p']==last['next_p']
        table[j*100:(j+1)*100,:]=[last['next_p']-1,last['next_K']]
    verify=0
    for line in (REF/'trace.jsonl').read_text().splitlines():
        z=json.loads(line)
        if z['step']>TARGET:break
        assert np.array_equal(table[z['step']-1],np.array([z['p']-1,z['K']],dtype='f'))
        verify+=1
    write(TABLE,table.tobytes())
    info=dict(seed=SEED,steps=TARGET,columns=['p-1','K'],dtype='<f4',digest=digest(TABLE),
              source=digest(src),early_matches=original,log_checks=verify,
              cap_changes=[i+2 for i,v in enumerate(np.diff(table[:,1])) if v],
              mean_p=float(np.mean(table[:,0].astype(float)+1)))
    print(info,flush=True)
    put(HERE/'schedule.json',info)


if __name__=='__main__':
    record()
