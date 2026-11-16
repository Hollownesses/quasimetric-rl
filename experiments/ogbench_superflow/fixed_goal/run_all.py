"""Precheck gates a single bounded four-arm run; never overwrite prior results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.ogbench_superflow.fixed_goal.settings import CONFIG,DEFAULT_RAW,HERE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path);p.add_argument('--raw',type=Path,default=DEFAULT_RAW)
    args=p.parse_args();out=args.output.resolve();raw=args.raw.resolve()
    if out.exists():raise FileExistsError('Use a new output directory.')
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',WANDB_MODE='offline')
    start=time.monotonic();passed=False
    with tempfile.TemporaryDirectory(prefix='qrl-fixed-goal-') as temp:
        env['MPLCONFIGDIR']=str(Path(temp)/'matplotlib')
        for stage in ('precheck','train','evaluate'):
            budget=CONFIG['seconds_limit']-(time.monotonic()-start)
            if budget<=0:raise TimeoutError('Frozen total execution budget reached')
            subprocess.run([sys.executable,str(HERE/'experiment.py'),stage,str(raw),str(out)],
                           cwd=ROOT,env=env,check=True,timeout=budget)
            if stage=='precheck':
                passed=json.loads((out/'precheck.json').read_text())['passed']
                if not passed:
                    print('Precheck failed; no training authorized by protocol.',flush=True)
                    break
    (out/'pipeline.json').write_text(json.dumps(dict(completed=passed,precheck_passed=passed,
            training_arms=4 if passed else 0,seconds=time.monotonic()-start),indent=2)+'\n')


if __name__=='__main__':main()
