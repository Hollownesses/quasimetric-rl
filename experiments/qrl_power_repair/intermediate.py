"""Score saved milestones without sending any evaluation signals to the trainer."""
import argparse
import time
from .assess import OUT, read, evaluate
from .probe import probe


def main(pairs, wait):
    deadline=time.monotonic()+wait
    todo=[(k,int(s)) for k,s in [t.split('/') for t in pairs]]
    while todo:
        ready=[(k,s) for k,s in todo if (OUT/k/f's{s:05d}'/'model.json').is_file()]
        if ready:
            k,s=ready[0]
            folder=OUT/k/f's{s:05d}'
            evaluate(k,s)
            if not (folder/'audit.json').exists():
                probe(k,s)
            todo.remove((k,s))
        elif time.monotonic()>=deadline:
            raise RuntimeError(f'Checkpoints not available {todo}')
        else:
            time.sleep(12)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',nargs='+')
    p.add_argument('--wait',type=int,default=0)
    a=p.parse_args()
    main(a.pairs,a.wait)
