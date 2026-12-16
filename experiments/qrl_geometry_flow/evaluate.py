"""Post-training, using the same frozen dynamics MLP, action bank and real rollouts."""
import argparse
from experiments.path_regret.eval import check
from .shared import folder
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('names',nargs='+')
    args=p.parse_args()
    for name in args.names:
        check(folder(args.seed)/name,50)
