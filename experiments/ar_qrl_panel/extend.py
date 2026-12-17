"""Resume only a qualifying task. The 3k models remain untouched."""
from . import OUT
from .audit import audit
from experiments.ar_qrl.common import read,save,digest
import argparse


def extend(env):
    decision = audit(env,3000)
    if not decision["extend"]:
        print("Screen not passed. Leaving both models at 3000.",flush=True)
        return
    from .train import train
    from experiments.ar_qrl.evaluate import evaluate, Log
    path = OUT/env/"extension.json"
    info = dict(env=env,source=digest(OUT/env/"audit_3000.json"),start=3000,target=10000,completed=[])
    for mode in ("ar","fixed"):
        info.update(current=mode,phase="training")
        save(path,info)
        train(env,mode,10000)
        info.update(phase="evaluation")
        save(path,info)
        evaluate(Log(env),0,mode,10000)
        info["completed"].append(mode)
    audit(env,10000)
    info.update(current=None,phase="complete")
    save(path,info)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("env",choices=("pointmaze","powderworld"))
    extend(p.parse_args().env)
