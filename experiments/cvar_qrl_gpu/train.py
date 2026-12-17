"""Train only PointMaze CVaR, using the exact local implementation in bundle/."""
import argparse
import datetime as dt
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BUNDLE = HERE/'bundle'
sys.path.insert(0,str(BUNDLE))
from experiments.ar_qrl_cvar.train import (CurrentTail, create, tree_hash, jax, Log,
                                             np, read, digest, PIN, CAP)
from experiments.ar_qrl_cvar import test as risk_test
from checkpoint import (commit, latest, load_ckpt, check_resume, put, state_of_sampler,
                        restore_sampler)
from assessment import evaluate

POINTS = (10000,30000,50000,100000,200000,300000,500000,800000,900000,1000000)
REF = read(BUNDLE/'reference.json')
stop = False


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def interrupt(sig, frame):
    global stop
    stop = True


def status(run, phase, step, **info):
    obj = dict(phase=phase,step=step,utc=timestamp(),pid=os.getpid(),**info)
    put(run/'status.json',obj)
    print(json.dumps(obj,allow_nan=False),flush=True)


def stack(seed, local):
    if not __debug__:
        raise RuntimeError('Assertions required. Do not use python -O.')
    for name, h in read(BUNDLE/'manifest.json').items():
        if digest(BUNDLE/name) != h:
            raise ValueError('Bundle changed: '+name)
    device = jax.devices()[0]
    if device.platform != ('cpu' if local else 'gpu') or (not local and len(jax.devices())!=1):
        raise RuntimeError(f'Unexpected JAX devices {jax.devices()}')
    log = Log('pointmaze')
    assert REF['data_sha']==log.data_sha and REF['pin']==PIN and REF['cap']==CAP
    assert REF['config']==json.loads(json.dumps(log.h))
    np.random.seed(seed)
    # The original initializer runs once on CPU for exactly the same seed-0 tensors.
    with jax.default_device(jax.devices('cpu')[0]):
        template = create(log, seed, 'ar')
    initial = tree_hash(template.network.params)
    if seed==0 and initial!=REF['initial']:
        raise ValueError('Seed-0 initialization mismatch '+initial)
    identity = dict(seed=seed,initial=initial,manifest=digest(BUNDLE/'manifest.json'),
                    backend=device.platform,device=device.device_kind,ogbench=PIN,
                    jax=jax.__version__,numpy=np.__version__,data_sha=log.data_sha,algorithm='CVaR-QRL')
    print('training device',device,identity,flush=True)
    return log,jax.device_put(template,device),identity


def prefix_stream(log,start,seed,record):
    # The first 10k use the original uninterrupted SHA-256 for paired audits.
    # After that, chain 5k block digests, with O(1) restart time.
    if start>=10000:
        return sha256(bytes.fromhex(record['batches']))
    saved=state_of_sampler()
    np.random.seed(seed)
    h=sha256()
    for _ in range(start):
        log.draw(h)
    if start:
        assert h.hexdigest()==record['batches'] and saved==state_of_sampler()
    restore_sampler(saved)
    return h


def evaluate_point(run,log,agent,record):
    step=record['step']
    status(run,'evaluating',step)
    dest=run/'evaluations'/f'step_{step:07d}'
    summary=evaluate(log,agent,record,dest)
    print('evaluation complete',summary,flush=True)
    # Equal weighting of the three late checkpoints, each with five x 50 episodes.
    if step==POINTS[-1]:
        rows=[read(run/'evaluations'/f'step_{n:07d}'/'summary.json') for n in POINTS[-3:]]
        result={}
        for mode in ['joint','actor_only']:
            rates=np.array([r[mode]['by_task'] for r in rows])/50.
            result[mode]=dict(by_task=rates.mean(axis=0).tolist(),mean=float(rates.mean()))
        put(run/'late_mean.json',dict(steps=list(POINTS[-3:]),scores=result))


def fit(run,stage,seed):
    local = stage=='test'
    target = dict(test=100,bench=3000,train=POINTS[-1])[stage]
    if stage=='train' and not (run/'benchmark.json').exists():
        raise RuntimeError('Run the 3000-step benchmark first.')
    log,template,identity=stack(seed,local)
    if stage!='train':
        risk_test.OUT=run
        risk_test.test()
    else:
        passed=read(run/'benchmark.json')
        assert passed['resume']['exact'] and passed['identity']==identity
    runfile=run/'config.json'
    cfg=dict(identity=identity,config=REF['config'],points=list(POINTS),panel=1024,cap=CAP,
             checkpoint_interval=5000,actor_extra=1000,seed=seed,per_task=50)
    if runfile.exists():
        assert read(runfile)==cfg
    else:
        put(runfile,cfg)
    start=0
    seconds=0.
    path=latest(run)
    agent=template
    panel=CurrentTail(log,seed)
    record=None
    if path:
        agent,panel,record=load_ckpt(path,template,log,identity)
        start,seconds=record['step'],record['seconds']
        print('loaded',path,'Adam step',int(agent.network.opt_state[0].count),flush=True)
    if stage=='train' and start<3000:
        raise RuntimeError('Cannot train without a verified 3000-step snapshot')
    if start>target:
        raise RuntimeError('Stage already passed')
    if stage=='train' and start in POINTS:
        evaluate_point(run,log,agent,record)
    if stage=='train' and start==3000 and record['tree']!=passed['tree']:
        raise ValueError('Benchmark state mismatch')
    stream=prefix_stream(log,start,seed,record)
    status(run,'running',start,target=target)
    buf=[]
    segment=time.perf_counter()
    for i in range(start+1,target+1):
        raw=log.draw(stream)
        agent,info,aux=panel.step(agent,raw,i)
        metrics={key:float(info[key]) for key in
                 ('value/scale','value/d_neg_mean','actor/actor_loss','grad/norm')}
        metrics.update(aux)
        if not np.isfinite(list(metrics.values())).all() or abs(metrics.get('risk',.05)-.05)>1.e-5:
            raise FloatingPointError((i,metrics))
        if local and seed==0:
            if i==50:
                assert tree_hash((agent.network.params,agent.network.opt_state,agent.rng))==REF['warmup_hash']
            if str(i) in REF['first100']:
                assert panel.hashes()==REF['first100'][str(i)]
        buf.append(metrics)
        save_now=i==target or (stage=='train' and (i%5000==0 or stop))
        if i in (1,50,51,100) or i%(250 if i<=3000 else 1000)==0 or save_now:
            end=time.perf_counter()
            span=end-segment
            seconds+=span
            keyset=buf[-1].keys()
            avg={k:float(np.mean([x[k] for x in buf if k in x])) for k in keyset}
            line=dict(utc=timestamp(),step=i,updates=len(buf),seconds=seconds,window_seconds=span,
                      max_risk_error=max(abs(x.get('risk',.05)-.05) for x in buf),
                      metrics=avg,**panel.hashes())
            with (run/'progress.jsonl').open('a') as f:
                f.write(json.dumps(line,allow_nan=False)+'\n')
            status(run,'running',i,steps_s=round(len(buf)/span,2),seconds=round(seconds,3),
                   risk=avg.get('risk'),value=round(avg['value/d_neg_mean'],4),target=target)
            buf.clear()
            if i in (3000,10000) and seed==0:
                old=REF['check'][str(i)]
                assert stream.hexdigest()==old['batches'], 'Offline stream mismatch'
                assert panel.hashes()['chain']==old['panel'], 'Panel indices mismatch'
            if save_now:
                path,record=commit(run,identity,agent,panel,i,seconds,stream)
                print('committed',path,record['tree'],flush=True)
                if i>=10000:
                    stream=sha256(bytes.fromhex(record['batches']))
                if stage=='train' and stop and i<target:
                    status(run,'paused',i)
                    return
                if i in POINTS:
                    evaluate_point(run,log,agent,record)
            segment=time.perf_counter()
    if stage!='train':
        resume=check_resume(path,log,template,agent,panel,identity)
        smoke=evaluate(log,agent,record,run/'smoke',smoke=True,field=not local)
        out=dict(identity=identity,step=target,seconds=seconds,resume=resume,tree=record['tree'],
                 endpoint_risk=record['risk'],smoke=smoke)
        if not local:
            logs=[json.loads(t) for t in (run/'progress.jsonl').read_text().splitlines()]
            warm=next(t for t in reversed(logs) if t['step']==500)
            speed=2500/(seconds-warm['seconds'])
            out.update(steady_steps_s=speed,hours_1m_updates=1e6/speed/3600,
                       max_risk_error=max(row['max_risk_error'] for row in logs))
        put(run/('test_pass.json' if local else 'benchmark.json'),out)
        print('verification passed',out,flush=True)
    status(run,'complete',target,seconds=seconds)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=('test','bench','train'))
    cli.add_argument('--seed',type=int,default=0)
    args=cli.parse_args()
    run=HERE/'runs'/('cpu_test' if args.stage=='test' else f'seed{args.seed}')
    run.mkdir(exist_ok=True,parents=True)
    with (run/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='train':
            signal.signal(signal.SIGTERM,interrupt)
            signal.signal(signal.SIGINT,interrupt)
        try:
            fit(run,args.stage,args.seed)
        except Exception as exc:
            put(run/'failure.json',dict(utc=timestamp(),reason=str(exc),trace=traceback.format_exc()))
            raise


if __name__=='__main__':
    main()
