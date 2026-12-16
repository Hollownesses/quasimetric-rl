"""PointMaze pilot. Same data, batch, step count and held-out cases as the first 100k of the paired experiment."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
BUNDLE=HERE/'bundle'
sys.path.insert(0,str(BUNDLE))
from kernel import Adaptive, jnp, Log, Damped, PIN, read, np, jax, tree_hash, digest
from state import MILESTONES, commit, load, latest, stream_at, put, sampler, restore, encode, finite
from evaluate import evaluate
from preconditioner import DIAGS, FLOOR, functions

BASELINE=Path(os.environ.get("QRL_PC_REFERENCE",str(Path.home()/'qrl_paired_256_extra_20261216'/'runs')))
METHOD='power_pc'
SEED=13
TARGET=100000

REF=read(BUNDLE/'reference.json')
STOP=False


def request_stop(signum,frame):
    global STOP
    STOP=True


def status(folder,phase,step,**extra):
    msg=dict(phase=phase,step=step,utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
             pid=os.getpid(),**extra)
    put(folder/'status.json',msg)
    print(phase,step,extra,flush=True)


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


def stack(test):
    if not __debug__:
        raise RuntimeError('Assertions required')
    for name,h in read(BUNDLE/'manifest.json').items():
        assert digest(BUNDLE/name)==h,name
    device=jax.devices()[0]
    if device.platform!=('cpu' if test else 'gpu') or (not test and len(jax.devices())!=1):
        raise RuntimeError(f'Unexpected devices {jax.devices()}')
    log=Log('pointmaze')
    assert log.data_sha==REF['data'] and json.loads(json.dumps(log.h))==REF['config']
    assert log.h['batch_size']==256
    with jax.default_device(jax.devices('cpu')[0]):
        a,center,scale,shift=initialize(log,SEED)
    effective,step=functions(jax.device_put(center,device),scale,jax.device_put(shift,device))
    template=jax.device_put(a,device)
    identity=dict(name=METHOD,seed=SEED,batch=256,initial=tree_hash(effective(template).network.params),
        raw=tree_hash(a.network.params),device=device.device_kind,backend=device.platform,
        ogbench=PIN,jax=jax.__version__,numpy=np.__version__,data=log.data_sha,
        manifest=digest(BUNDLE/'manifest.json'),
        scripts={k:digest(HERE/k) for k in ('train.py','preconditioner.py','state.py','evaluate.py')})
    for name in ('damped','qrl'):
        ref=read(BASELINE/name/f'seed{SEED}'/'config.json')
        assert ref['bank']==REF['bank'] and ref['config']==REF['config']
        assert ref['milestones'][:len(MILESTONES)]==list(MILESTONES)
        for key in ('seed','batch','raw','ogbench','manifest','data','jax','numpy'):
            assert identity[key]==ref['identity'][key], key
        if not test:
            assert identity['device']==ref['identity']['device']
            if name=='damped':
                assert identity['initial']==ref['identity']['initial']
    print('device',device,identity,flush=True)
    return log,template,effective,step,identity


def update(log,a,ctl,t,step,stream):
    p,k=ctl.p,ctl.k
    b=log.gather(log.draw(stream))
    assert b['observations'].shape[0]==256
    b['controller']=np.asarray([p-1.,k],np.float32)
    a,paired,metrics=step(a,b)
    paired,metrics=np.asarray(paired),np.asarray(metrics)
    if not np.isfinite(paired).all() or not np.isfinite(metrics).all():
        raise FloatingPointError(t)
    values=dict(zip(DIAGS,map(float,metrics)))
    if values['grad_norm']>0:
        if not (values['quadratic']>0 and values['slope_final']>=(FLOOR-.0001)*values['quadratic']):
            raise ArithmeticError((t,'direction check',values))
    values['realized_nonpositive']=int(values['actual_slope']<=0)
    values['adam_nonpositive']=int(values['slope_adam']<=0)
    ctl.observe(*paired)
    return a,paired,values,p,k


def restart_test(log,a,ctl,path,template,identity,effective,step,n):
    # Discard both independent continuations, including their random draws.
    before=sampler()
    def test(g,c):
        stream=sha256()
        g,w,grad,p,k=update(log,g,c,n+1,step,stream)
        finite(g,n+1)
        return dict(batch=stream.hexdigest(),params_and_adam=tree_hash((g.network.params,g.network.opt_state,g.rng)),
                    p=p,K=k,grad=grad,predictions=tree_hash(w),numpy=sha256(encode(sampler())).hexdigest(),
                    controller=sha256(encode(vars(c) if c else {})).hexdigest())
    try:
        x=test(a,copy.deepcopy(ctl))
        g,c,_=load(path,identity,template,effective)
        y=test(g,c)
        if x!=y:
            raise ValueError('Non-equivalent resumed next update: '+str([key for key in x if x[key]!=y[key]]))
        return dict(step=n+1,exact=True,**x)
    finally:
        restore(before)


def fit(run,stage):
    method,seed=METHOD,SEED
    test=stage=='test'
    bench=stage=='bench'
    target={'test':100,'bench':3000,'train':TARGET}[stage]
    log,template,effective,step,identity=stack(test)
    marker=run/'benchmark.json'
    if stage=='train':
        check=read(marker)
        assert check['identity']==identity and check['step']==3000
        assert check['resume']['exact'] and check['finite'] and check['smoke_episodes']==5
    if bench and marker.exists():
        check=read(marker)
        assert check['identity']==identity and check['resume']['exact']
        print('already benchmarked',method)
        return
    config=dict(identity=identity,steps=TARGET,config=REF['config'],
                milestones=list(MILESTONES),bank=REF['bank'],period=5000,env=REF['environment'],
                score='joint',per_task=50,seed=seed,controller='Damped(local=True,coupled=True)',
                preconditioner='centered price rank-one',slope_floor=FLOOR)
    assert config['config']['batch_size']==identity['batch']==log.h['batch_size']==256
    if (run/'config.json').exists():
        assert read(run/'config.json')==config
    else:
        put(run/'config.json',config)
    path=latest(run)
    if path:
        a,ctl,record=load(path,identity,template,effective)
        start=record['steps']
    else:
        if stage=='train':
            raise FileNotFoundError('Missing verified benchmark state')
        a=template
        ctl=Damped(local=True,coupled=True)
        start=0
        record=None
    if start>target:
        raise ValueError('Already past requested step')
    stream=stream_at(log,start,record)
    def assess(n,r,smoke=False):
        status(run,'evaluating',n,smoke=smoke)
        return evaluate(effective(a),log,r,run,lambda:STOP,smoke=smoke)
    if start in MILESTONES:
        assess(start,record)
    status(run,'compiling' if start<target else 'rechecking',start,target=target)
    t0=time.monotonic()
    window=t0
    rates=[]
    n=start
    stats=[]
    for t in range(start+1,target+1):
        a,paired,values,p,k=update(log,a,ctl,t,step,stream)
        stats.append(values)
        n=t
        if t==start+1 or t%100==0:
            now=time.monotonic()
            if t%100==0:
                if t>start+100:
                    rates.append(100/(now-window))
                window=now
            msg=dict(step=t,p=p,K=k,grad=values['grad_norm'],mean_D=float(paired[2].mean()),
                     risk=float((np.maximum(paired[0]-1.,0.)**2).mean()),
                     updates=len(stats),diagnostics={key:float(np.mean([r[key] for r in stats])) for key in values},
                     batches=stream.hexdigest(),elapsed=now-t0,
                     steps_per_second=rates[-1] if rates else None)
            stats.clear()
            if t%100==0:
                msg.update(next_p=ctl.p,next_K=ctl.k,alpha=ctl.history[-1]['alpha'],
                           realized_gain=ctl.history[-1]['realised'])
            with (run/'trace.jsonl').open('ab') as f:
                f.write(encode(msg)+b'\n')
            if t==start+1 or t%(500 if stage=='train' else 100)==0:
                status(run,'training',**msg)
        if t==target or t%5000==0 or (STOP and t%100==0):
            path,record=commit(run,identity,t,a,ctl,effective,stream)
            if t==3000 or t%5000==0:
                for ref in ('qrl','damped'):
                    other=BASELINE/ref/f'seed{SEED}'/'checkpoints'/path.name/'model.json'
                    assert read(other)['batches']==record['batches'],(ref,t,'sampler mismatch')
            if STOP:
                raise InterruptedError('Safe checkpoint written')
            if t in MILESTONES:
                assess(t,record)
        if t>=10000 and t%100==0:
            stream=sha256(stream.digest())
    if test or bench:
        secs=time.monotonic()-t0
        proof=restart_test(log,a,ctl,path,template,identity,effective,step,n)
        smoke=assess(n,record,True)
        rate=float(np.median(rates)) if rates else None
        report=dict(identity=identity,resume=proof,step=n,finite=True,smoke_episodes=smoke['episodes'],
                    batches=record['batches'],segment_start=start,training_seconds=secs,
                    median_steps_per_second=rate,hours_per_million_without_evals=1e6/(3600*rate) if rate else None)
        print('verified',report,flush=True)
        put(marker if bench else run/'test.json',report)
    else:
        points=[read(run/'evaluations'/f'step_{s:07d}'/'summary.json') for s in MILESTONES]
        assert [p['step'] for p in points]==list(MILESTONES) and all(p['episodes']==250 for p in points)
        put(run/'results.json',points)
    status(run,{'test':'tested','bench':'benchmarked','train':'completed'}[stage],n)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=('test','bench','train'))
    args=cli.parse_args()
    run=HERE/('tests' if args.stage=='test' else 'runs')/METHOD/f'seed{SEED}'
    run.mkdir(parents=True,exist_ok=True)
    with (run/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for s in (signal.SIGINT,signal.SIGTERM):
            signal.signal(s,request_stop)
        try:
            fit(run,args.stage)
        except BaseException as exc:
            checkpoint=latest(run)
            status(run,'paused' if isinstance(exc,InterruptedError) else 'failed',
                   int(checkpoint.name[5:]) if checkpoint else 0,error=traceback.format_exc())
            raise


if __name__=='__main__':
    main()
