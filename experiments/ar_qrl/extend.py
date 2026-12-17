"""Start an eligible 10k continuation only after the full paired 3k audit."""
import argparse
from .audit import audit
from .common import OUT, save, digest


def extend(env):
    evidence = audit(env)
    if not evidence["continue_10k"]:
        print("No extension under the registered screening rule.",flush=True)
        return
    from .train import Log,train
    from .evaluate import evaluate
    log = Log(env)
    record = dict(environment=env,source=digest(OUT/env/"audit_3000.json"),
                  target=10000,base=3000,completed=[])
    path = OUT/env/"extension.json"
    for mode in ("ar","qrl","fixed"):
        record.update(current=mode,phase="training")
        save(path,record)
        train(log,0,mode,10000)
        record.update(phase="evaluation")
        save(path,record)
        evaluate(log,0,mode,10000)
        record["completed"].append(mode)
    record.update(phase="complete",current=None)
    save(path,record)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("env",choices=("pointmaze","powderworld"))
    extend(parser.parse_args().env)
