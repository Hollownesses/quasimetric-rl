"""Run all arms through a single JIT executable with one fixed data draw per step."""
from hashlib import sha256
import fcntl
import os
import time
import traceback
import freeze as f
from checkpoint import ROOT, POINTS, latest, save, load, identity
from state import put, sampler, restore, encode, read, finite
from kernel import jax, jnp, tree_hash, np
from variants import ARMS, METRICS, functions

FLAGS={k:jnp.asarray(x,dtype=bool) for k,x in ARMS.items()}


def update(log,agents,t,step,stream,table):
    batch=log.gather(log.draw(stream))
    assert batch['observations'].shape[0]==256
    batch['controller']=table[t-1].copy()
    b=jax.device_put(batch)
    result={}
    stats=[]
    for k in ARMS:
        result[k],r=step(agents[k],b,FLAGS[k])
        stats.append(r)
    a=np.asarray(jnp.stack(stats))
    assert np.isfinite(a).all(),t
    d={k:a[:,i] for i,k in enumerate(METRICS)}
    assert (d['guard'][:2]==0).all() and (d['attenuation'][[0,2]]==1).all()
    assert d['step_change_ratio'][0]<1.e-6,(t,d['step_change_ratio'][0])
    assert np.all(d['slope_final'][2:]>=.0999*d['quadratic'][2:]),t
    assert (d['quadratic']>0).all()
    return result,a


def report(stats,t,stream,table):
    a=np.asarray(stats,dtype=float)
    assert len(a)==100
    data={}
    for i,name in enumerate(ARMS):
        m={k:a[:,i,j] for j,k in enumerate(METRICS)}
        r={k:float(x.mean()) for k,x in m.items()}
        for key in ('actual_slope','distance_gain','joint_gain','slope_adam'):
            r[key+'_nonpositive']=int((m[key]<=0.).sum())
        data[name]=r
    return dict(step=t,mean_p=float(np.mean(table[t-100:t,0].astype(float))+1),
                K=float(table[t-1,1]),batches=stream.hexdigest(),arms=data)


def run():
    table,info=f.schedule()
    assert (f.HERE/'parity.exit').read_text().strip()=='0'
    log,proto,args=f.start()
    eff,step=functions(*args)
    ident=identity(info)
    assert tree_hash(eff(proto).network.params)==ident['initial']
    savefile=ROOT/'config.json'
    if savefile.exists():
        assert read(savefile)==ident
    else:
        put(savefile,ident)
    n=latest()
    if n:
        agents,h,trace=load(log,proto,eff,n,ident)
    else:
        agents,h,trace={k:proto for k in ARMS},sha256(),[]
    print('starting',n,'schedule',info['digest'],flush=True)
    begin=time.monotonic()
    stats=[]
    for t in range(n+1,f.TARGET+1):
        agents,r=update(log,agents,t,step,h,table)
        if t==1:
            assert len({tree_hash(a.network.opt_state) for a in agents.values()})==1
            assert len({tree_hash({k:v for k,v in a.network.params.items()
                                   if k!='modules_value'}) for a in agents.values()})==1
            print('initial Adam moments and noncritic weights all identical',flush=True)
        stats.append(r)
        if t%100==0:
            trace.append(report(stats,t,h,table))
            stats.clear()
        if t in POINTS:
            saved=save(agents,eff,t,h,ident,trace)
            if t==3000:
                # Compare one continuation with a disk re-load, discard both draws.
                old=sampler()
                aa,x=update(log,agents,t+1,step,sha256(),table)
                bb,_,_=load(log,proto,eff,t,ident)
                bb,y=update(log,bb,t+1,step,sha256(),table)
                assert np.array_equal(x,y)
                for k in ARMS:
                    assert tree_hash((aa[k].network,aa[k].rng))==tree_hash((bb[k].network,bb[k].rng))
                restore(old)
                del aa,bb
                put(ROOT/'replay.json',dict(exact=True,step=t+1,arms=list(ARMS)))
                print('replay verified',t+1,flush=True)
        if t%1000==0:
            elapsed=time.monotonic()-begin
            status=dict(step=t,steps_per_second=(t-n)/elapsed,seconds=elapsed,
                        elapsed_arms=4*(t-n),checkpoint=latest())
            print(t,round(status['steps_per_second'],1),'paired steps/s',flush=True)
            put(ROOT/'status.json',status)
        if t>=10000 and t%100==0:
            h=sha256(h.digest())
    assert len(trace)==1000 and read(ROOT/'replay.json')['exact']
    verified=load(log,proto,eff,f.TARGET,ident)
    assert len(verified[2])==1000
    put(ROOT/'trained.json',dict(steps=f.TARGET,arms=list(ARMS),count=len(POINTS),
                              schedule=info['digest'],final_state_checked=True))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except Exception:
            traceback.print_exc()
            raise
