"""Wait for completed native 3000-step endpoints, without evaluating training snapshots."""
from . import OUT,OLD
from experiments.ar_qrl.train import Log,directory
from experiments.ar_qrl.evaluate import evaluate
from experiments.ar_qrl.common import read
import argparse
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wait",action="store_true")
    p.add_argument("--env",choices=("pointmaze","powderworld"))
    p.add_argument("--steps",type=int,default=3000)
    args = p.parse_args()
    logs = {}
    while True:
        pending = [(env,mode,directory(env,0,mode,args.steps)) for mode in ("ar","fixed")
            for env in ("pointmaze","powderworld") if args.env in (None,env) and
            not (directory(env,0,mode,args.steps)/"evaluation.json").exists()]
        available = [(e,m,d) for e,m,d in pending if (d/"result.json").exists()]
        if not available:
            if not args.wait or not pending:
                break
            time.sleep(10)
            continue
        env,mode,d = available[0]
        assert OUT in d.parents and read(d/"result.json")["rows"]==1024
        if env not in logs:
            logs[env] = Log(env)
        print("eval",env,mode,flush=True)
        evaluate(logs[env],0,mode,args.steps)


if __name__=="__main__":
    main()
