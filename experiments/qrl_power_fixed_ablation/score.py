"""Independent evaluation processes. No evaluation enters the training RNG."""
import sys
import subprocess
import time
import traceback
from pathlib import Path

GROUPS=(('adam','both'),('pc','guard'))
ROOT=Path(__file__).resolve().parent/'run'


def loop(index):
    import freeze as f
    from kernel import digest, read
    from checkpoint import checkpoint, identity, evaluation_agent, MILESTONES
    from evaluate import evaluate
    from state import put
    log,proto,_=f.start()
    _,info=f.schedule()
    config=identity(info)
    assert read(ROOT/'config.json')==config
    assert read(ROOT/'replay.json')['exact']
    for n in MILESTONES:
        while not (checkpoint(n)/'model.json').exists():
            if (ROOT/'train.exit').exists() and (ROOT/'train.exit').read_text().strip()!='0':
                raise RuntimeError('Trainer exited before checkpoint')
            time.sleep(5)
        rec=read(checkpoint(n)/'model.json')
        assert rec['identity']==config and rec['batches']==read(f.model(n))['batches']
        for name in GROUPS[index]:
            print('evaluating',n,name,flush=True)
            p=ROOT/name
            a,m=evaluation_agent(proto,n,name)
            z=evaluate(a,log,m,p,lambda:False)
            assert z['episodes']==250 and z['method']==name
            print('result',name,n,z['successes'],z['tasks'],z['stuck'],flush=True)
    for name in GROUPS[index]:
        p=ROOT/name
        put(p/'results.json',[read(p/'evaluations'/f'step_{n:07d}'/'summary.json')
                              for n in MILESTONES])


if __name__=='__main__':
    if len(sys.argv)==1:
        children=[]
        for i in range(len(GROUPS)):
            with (ROOT/f'score{i}.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-B','-u',__file__,str(i)],
                                    stdout=log,stderr=subprocess.STDOUT)
                children.append(p)
        results=[p.wait() for p in children]
        print('evaluation exits',results)
        if any(results):
            raise SystemExit(1)
    else:
        loop(int(sys.argv[1]))
