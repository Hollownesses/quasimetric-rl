"""Check sensitivity of the seed crossing to independently compiled GPU programs."""
import sys
from pathlib import Path
import fcntl
import traceback
from hashlib import sha256
from train_causal import (HERE,setup,model_hash,put,read,train,base,digest,np,tree_hash)

ROOT=HERE/'shared'
CELLS=('I0S0','I0S1','I1S0','I1S1')


def check():
    # Identical disposable input, optimizer and 51 updates in every process.
    # Step 51 includes the actual panel forward pass and the profiled backward pass.
    log,agent,panel,_,_,_,_,_=setup('I1S1')
    h=sha256()
    checks={}
    for i in range(1,52):
        agent,_,_=panel.step(agent,log.draw(h),i)
        if i in (1,50,51):
            checks[str(i)]=dict(tree=model_hash(agent),batches=h.hexdigest(),**panel.hashes())
    return checks


def run(mode,job):
    assert job in CELLS
    dest=ROOT/'runs'/job
    dest.mkdir(exist_ok=True,parents=True)
    if mode=='eval':
        import measure
        measure.HERE=ROOT
        measure.main(job)
        return
    if mode=='cpu':
        import trajectory
        trajectory.HERE=ROOT
        trajectory.main(job)
        return
    assert mode=='train'
    with (dest/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            ref=ROOT/'canonical.json'
            checks=check()
            put(dest/'calculation.json',checks)
            if job=='I0S0' and not ref.exists():
                put(ref,checks)
            assert read(ref)==checks,'Inconsistent numerical replay'
            # setup() reinitializes every parameter, RNG stream and replay state.
            train(job,dest)
            if job=='I1S1':
                assert read(dest/'audit/first_0000001.json')['tree']==checks['1']['tree']
        except Exception:
            put(dest/'failure.json',dict(utc=base.timestamp(),trace=traceback.format_exc()))
            raise


if __name__=='__main__':
    run(*sys.argv[1:])
