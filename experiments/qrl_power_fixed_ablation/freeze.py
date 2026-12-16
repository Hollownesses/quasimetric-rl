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
    table=np.zeros((TARGET,2),dtype='<f4')
    ctl=Damped(local=True,coupled=True)
    stream=sha256()
    audits=[]
    for i in range(1,TARGET+1):
        b=log.gather(log.draw(stream))
        table[i-1]=[ctl.p-1,ctl.k]
        b['controller']=table[i-1].copy()
        a,pair,grad=step(a,b)
        pair=np.asarray(pair)
        assert np.isfinite(pair).all() and np.isfinite(float(grad))
        ctl.observe(*pair)
        if i==3000 or i%5000==0:
            finite(a,i)
            meta=read(model(i))
            assert stream.hexdigest()==meta['batches']
            h=tree_hash((a.network.params,a.network.opt_state,a.rng))
            audits.append(dict(step=i,raw_tree=h,previous_exact=h==meta['raw_tree'],
                               batches=stream.hexdigest(),p=ctl.p,K=ctl.k))
            print('record',i,'previous_exact',h==meta['raw_tree'],'p',ctl.p,'K',ctl.k,flush=True)
        if i>=10000 and i%100==0:
            stream=sha256(stream.digest())
    assert len(ctl.history)==1000 and np.isfinite(table).all()
    write(TABLE,table.tobytes())
    info=dict(seed=SEED,steps=TARGET,columns=['p-1','K'],dtype='<f4',digest=digest(TABLE),
              source='fresh native damped, recorded before ablation',audits=audits,
              code=digest(Path(__file__)),data=SOURCE['identity']['data'],
              cap_changes=[i+2 for i,v in enumerate(np.diff(table[:,1])) if v],
              mean_p=float(np.mean(table[:,0].astype(float)+1)))
    print(info['digest'],info['cap_changes'],flush=True)
    put(HERE/'schedule.json',info)


if __name__=='__main__':
    record()
