"""Standalone PointMaze pair. CUDA is mandatory except for the local smoke test."""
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
from kernel import initialize, Log, functions, Damped, control, PIN, read, np, jax, tree_hash, digest
from state import MILESTONES, commit, load, latest, stream_at, put, sampler, restore, encode, finite
from evaluate import evaluate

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


def stack(method,test):
    if not __debug__:
        raise RuntimeError('Must run without python -O')
    for name,h in read(BUNDLE/'manifest.json').items():
        assert digest(BUNDLE/name)==h,name
    device=jax.devices()[0]
    if device.platform!=('cpu' if test else 'gpu') or (not test and len(jax.devices())!=1):
        raise RuntimeError(f'Unexpected devices {jax.devices()}')
    log=Log('pointmaze')
    assert log.data_sha==REF['data'] and json.loads(json.dumps(log.h))==REF['config']
    assert log.h['batch_size']==256 and REF['seed']==0
    with jax.default_device(jax.devices('cpu')[0]):
        a,center,scale,shift=initialize(log)
        assert tree_hash(a.network.params)==REF['raw_initial']
    effective,step=functions(jax.device_put(center,device),scale,jax.device_put(shift,device))
    # A GPU matmul in the physical bias can differ from the archived CPU result by rounding.
    template=jax.device_put(a,device)
    initial=tree_hash(effective(template).network.params)
    print('exact effective initial match with Mac:',initial==REF['effective_initial'],flush=True)
    identity=dict(name=method,seed=0,batch=256,initial=initial,raw=REF['raw_initial'],
                  device=device.device_kind,backend=device.platform,ogbench=PIN,jax=jax.__version__,
                  numpy=np.__version__,data=log.data_sha,manifest=digest(BUNDLE/'manifest.json'),
                  scripts={k:digest(HERE/k) for k in ('train.py','state.py','evaluate.py')})
    print('device',device,identity,flush=True)
    return log,template,effective,step,identity


def update(log,a,ctl,method,t,step,stream):
    p,k=control(method,t,ctl)
    b=log.gather(log.draw(stream))
    b['controller']=np.asarray([p-1.,k],np.float32)
    a,paired,grad=step(a,b)
    paired=np.asarray(paired)
    grad=float(grad)
    if not np.isfinite(paired).all() or not np.isfinite(grad):
        raise FloatingPointError((method,t))
    if ctl is not None:
        ctl.observe(*paired)
    return a,paired,grad,p,k


def restart_test(log,a,ctl,path,template,identity,effective,step,n):
    # Discard both independent continuations, including their random draws.
    before=sampler()
    def test(g,c):
        stream=sha256()
        g,w,grad,p,k=update(log,g,c,identity['name'],n+1,step,stream)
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


def fit(run,method,stage):
    test=stage=='test'
    bench=stage=='bench'
    target={'test':100,'bench':3000,'train':1000000}[stage]
    log,template,effective,step,identity=stack(method,test)
    marker=run/'benchmark.json'
    if stage=='train':
        for name in ('damped','schedule'):
            check=read(run.parent/name/'benchmark.json')
            assert check['identity']==dict(identity,name=name) and check['step']==3000
            assert check['resume']['exact'] and check['finite'] and check['smoke_episodes']==5
    if bench and marker.exists():
        check=read(marker)
        assert check['identity']==identity and check['resume']['exact']
        print('already benchmarked',method)
        return
    config=dict(identity=identity,steps=1000000,config=REF['config'],milestones=list(MILESTONES),
                schedule=REF['preset'],bank=REF['bank'],period=10000)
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
        ctl=Damped(local=True,coupled=True) if method=='damped' else None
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
    for t in range(start+1,target+1):
        a,paired,grad,p,k=update(log,a,ctl,method,t,step,stream)
        n=t
        if t in (1000,3000,5000,7500,10000):
            assert stream.hexdigest()==REF['hashes'][str(t)]['batches'],t
        if t==start+1 or t%100==0:
            now=time.monotonic()
            if t%100==0:
                if t>start+100:
                    rates.append(100/(now-window))
                window=now
            msg=dict(step=t,p=p,K=k,grad=grad,mean_D=float(paired[3].mean()),
                     risk=float((np.maximum(paired[1]-1.,0.)**2).mean()),
                     batches=stream.hexdigest(),elapsed=now-t0,
                     steps_per_second=rates[-1] if rates else None)
            if ctl is not None and t%100==0:
                msg.update(next_p=ctl.p,next_K=ctl.k,alpha=ctl.history[-1]['alpha'])
            with (run/'trace.jsonl').open('ab') as f:
                f.write(encode(msg)+b'\n')
            if t==start+1 or t%(500 if stage=='train' else 100)==0:
                status(run,'training',**msg)
        if t==target or t%10000==0 or (STOP and t%100==0):
            path,record=commit(run,identity,t,a,ctl,effective,stream)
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
    cli.add_argument('method',choices=('damped','schedule'))
    cli.add_argument('stage',choices=('test','bench','train'))
    args=cli.parse_args()
    run=HERE/('tests' if args.stage=='test' else 'runs')/args.method
    run.mkdir(parents=True,exist_ok=True)
    with (run/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for s in (signal.SIGINT,signal.SIGTERM):
            signal.signal(s,request_stop)
        try:
            fit(run,args.method,args.stage)
        except BaseException as exc:
            checkpoint=latest(run)
            status(run,'paused' if isinstance(exc,InterruptedError) else 'failed',
                   int(checkpoint.name[5:]) if checkpoint else 0,error=traceback.format_exc())
            raise


if __name__=='__main__':
    main()
