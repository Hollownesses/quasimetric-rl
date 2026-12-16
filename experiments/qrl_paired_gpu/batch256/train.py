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
SHARED=HERE.parent
BUNDLE=SHARED/'bundle'
sys.path.insert(0,str(SHARED))
sys.path.insert(0,str(BUNDLE))
from kernel import Adaptive, QRLAgent, jnp, Log, functions, Damped, control, PIN, read, np, jax, tree_hash, digest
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


def stack(method,test,seed):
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
    log.h['batch_size']=256
    np.random.seed(seed)
    with jax.default_device(jax.devices('cpu')[0]):
        if method=='damped':
            a,center,scale,shift=initialize(log,seed)
        else:
            assert method=='qrl'
            a=QRLAgent.create(seed,log.obs[:1],log.actions[:1].copy(),log.h)
            assert type(a) is QRLAgent
    assert json.loads(json.dumps(dict(a.config)))==dict(REF['config'],batch_size=256)
    if method=='damped':
        effective,step=functions(jax.device_put(center,device),scale,jax.device_put(shift,device))
    else:
        effective,step=(lambda agent: agent),None
    template=jax.device_put(a,device)
    raw=tree_hash(a.network.params)
    initial=tree_hash(effective(template).network.params)
    if method=='qrl':
        assert raw==initial
    identity=dict(name=method,seed=seed,batch=256,initial=initial,raw=raw,
                  device=device.device_kind,backend=device.platform,ogbench=PIN,jax=jax.__version__,
                  numpy=np.__version__,data=log.data_sha,manifest=digest(BUNDLE/'manifest.json'),
                  scripts={'train.py':digest(HERE/'train.py'),
                           'state.py':digest(SHARED/'state.py'),
                           'evaluate.py':digest(SHARED/'evaluate.py')})
    print('device',device,identity,flush=True)
    return log,template,effective,step,identity


def update(log,a,ctl,method,t,step,stream):
    b=log.gather(log.draw(stream))
    assert b['observations'].shape[0]==256
    if method=='qrl':
        assert ctl is None and step is None
        a,info=a.update(b)
        stats=np.asarray([float(info[key]) for key in (
            'value/d_pos_loss','value/d_neg_mean','value/lam','actor/actor_loss',
            'dynamics/dynamics_loss','grad/norm')])
        if not np.isfinite(stats).all():
            raise FloatingPointError((method,t))
        return a,stats,float(stats[-1]),None,None
    p,k=control(method,t,ctl)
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


def fit(run,method,stage,seed):
    test=stage=='test'
    bench=stage=='bench'
    target={'test':100,'bench':3000,'train':1000000}[stage]
    log,template,effective,step,identity=stack(method,test,seed)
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
    config=dict(identity=identity,steps=1000000,config=dict(REF['config'],batch_size=256),
                milestones=list(MILESTONES),bank=REF['bank'],period=5000,env=REF['environment'],
                score='joint',per_task=50,seed=seed,controller='Damped(local=True,coupled=True)' if method=='damped' else None)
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
        if t==start+1 or t%100==0:
            now=time.monotonic()
            if t%100==0:
                if t>start+100:
                    rates.append(100/(now-window))
                window=now
            msg=dict(step=t,p=p,K=k,grad=grad,mean_D=float(paired[1] if method=='qrl' else paired[2].mean()),
                     risk=float(paired[0] if method=='qrl' else (np.maximum(paired[0]-1.,0.)**2).mean()),
                     batches=stream.hexdigest(),elapsed=now-t0,
                     steps_per_second=rates[-1] if rates else None)
            if ctl is not None and t%100==0:
                msg.update(next_p=ctl.p,next_K=ctl.k,alpha=ctl.history[-1]['alpha'])
            with (run/'trace.jsonl').open('ab') as f:
                f.write(encode(msg)+b'\n')
            if t==start+1 or t%(500 if stage=='train' else 100)==0:
                status(run,'training',**msg)
        if t==target or t%5000==0 or (STOP and t%100==0):
            path,record=commit(run,identity,t,a,ctl,effective,stream)
            sibling='qrl' if method=='damped' else 'damped'
            other=run.parent.parent/sibling/run.name/'checkpoints'/path.name/'model.json'
            if other.exists():
                partner=read(other)
                for key in ('raw','seed','batch','data','manifest','ogbench','scripts'):
                    assert identity[key]==partner['identity'][key],key
                assert record['batches']==partner['batches'],('unpaired batches',t)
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
        put(run/'late_mean.json',dict(steps=list(MILESTONES[-3:]),
            mean=float(np.mean([row['rate'] for row in points[-3:]])),
            by_task=np.mean([row['tasks'] for row in points[-3:]],axis=0)/50.))
    status(run,{'test':'tested','bench':'benchmarked','train':'completed'}[stage],n)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('method',choices=('damped','qrl'))
    cli.add_argument('--seed',type=int,required=True,choices=range(10,20))
    cli.add_argument('stage',choices=('test','bench','train'))
    args=cli.parse_args()
    run=HERE/('tests' if args.stage=='test' else 'runs')/args.method/f'seed{args.seed}'
    run.mkdir(parents=True,exist_ok=True)
    with (run/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for s in (signal.SIGINT,signal.SIGTERM):
            signal.signal(s,request_stop)
        try:
            fit(run,args.method,args.stage,args.seed)
        except BaseException as exc:
            checkpoint=latest(run)
            status(run,'paused' if isinstance(exc,InterruptedError) else 'failed',
                   int(checkpoint.name[5:]) if checkpoint else 0,error=traceback.format_exc())
            raise


if __name__=='__main__':
    main()
