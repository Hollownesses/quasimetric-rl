"""One exploratory setting motivated by graph results, never substituted for kappa=4."""
from .common import OUT,read
from .bench import train
from .evaluate import run
import argparse

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("env", choices=("pointmaze","powderworld"))
    env=p.parse_args().env
    checks=read(OUT/"graphs/verification.json")
    assert "bt16" in checks["graphs"]["long"]["margins"]
    if not (OUT/env/"seed0/bt16/result.json").exists():
        train(env,0,"bt16")
    run(env,"bt16",0)
