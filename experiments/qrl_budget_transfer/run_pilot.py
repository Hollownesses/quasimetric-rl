"""Sequential method jobs per environment. Resume a saved checkpoint without retraining peers."""
import argparse
import subprocess
import sys
from .common import OUT,ROOT,METHODS,read


def invoke(file,*args):
    subprocess.run([sys.executable,"-B","-u","-m","experiments.qrl_budget_transfer."+file,*args],
                   cwd=ROOT,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("env",choices=("pointmaze","powderworld"))
    p.add_argument("--only",choices=METHODS)
    args=p.parse_args()
    if not (OUT/"graphs/verification.json").exists():
        invoke("verify","graphs")
    if not (OUT/args.env/"unit.json").exists():
        invoke("bench",args.env,"test")
    order=[args.only] if args.only else METHODS
    for mode in order:
        dest=OUT/args.env/"seed0"/mode
        if not (dest/"result.json").exists():
            invoke("bench",args.env,mode)
    for mode in order:
        dest=OUT/args.env/"seed0"/mode
        if not (dest/"evaluation.json").exists():
            invoke("evaluate",args.env,mode)
