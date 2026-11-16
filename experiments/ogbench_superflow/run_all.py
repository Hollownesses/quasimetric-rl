"""Single bounded execution of freeze, training and endpoint evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.ogbench_superflow.settings import CONFIG,DEFAULT_RAW,HERE


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path);parser.add_argument('--raw',type=Path,default=DEFAULT_RAW)
    args=parser.parse_args();out=args.output.resolve();raw=args.raw.resolve()
    if out.exists():raise FileExistsError('Choose a new output directory; completed runs are never overwritten.')
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',WANDB_MODE='offline')
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='qrl-neural-superflow-') as temp:
        env['MPLCONFIGDIR']=str(Path(temp)/'matplotlib')
        for stage in ('freeze','train','evaluate'):
            budget=CONFIG['seconds_limit']-(time.monotonic()-start)
            if budget<=0:raise TimeoutError('Frozen total budget reached')
            subprocess.run([sys.executable,str(HERE/'experiment.py'),stage,str(raw),str(out)],cwd=ROOT,env=env,check=True,timeout=budget)
    (out/'pipeline.json').write_text(json.dumps(dict(completed=True,seconds=time.monotonic()-start,training_arms=4),indent=2)+'\n')


if __name__=='__main__':main()
