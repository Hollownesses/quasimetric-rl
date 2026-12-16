"""Freeze the exact seed-0 PointMaze training kernel and its offline inputs in this folder."""
from pathlib import Path
from hashlib import sha256
import ast
import json
import shutil
import subprocess
import tempfile
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OFFICIAL=ROOT.parent/'quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl'
VENDOR=OFFICIAL/'vendor/ogbench'
EXP=ROOT/'experiments'
SRC=EXP/'qrl_power_adaptive'
RUN=ROOT/'results/qrl_power_adaptive_20261214/pointmaze10k'
BANK=ROOT/'results/ogbench_calibrated_max_v3_20261124/paired_cases.json'
STARTS=ROOT/'results/ogbench_max_path_preference_20261127/starts.npz'
PM='pointmaze-medium-navigate-v0.npz'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git','-C',str(VENDOR),*args],text=True).strip()


def load(path):
    return json.loads(path.read_text())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def copy(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dst)


def extract(path,*names):
    src=path.read_text()
    lines=src.splitlines(keepends=True)
    nodes={n.name:n for n in ast.parse(src).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    pieces=[]
    for name in names:
        n=nodes[name]
        a=min([n.lineno]+[d.lineno for d in n.decorator_list])
        pieces.append(''.join(lines[a-1:n.end_lineno]))
    return '\n\n'.join(pieces)+'\n\n'


def build(out):
    ref=load(RUN/'protocol.json')
    old=load(RUN/'damped/s10000/model.json')
    for filename,key in [('controller','controller_sha'),('damped','damped_sha'),('pointmaze','pilot_sha'),('pointmaze10k','source')]:
        assert digest(SRC/(filename+'.py'))==old[key],filename
    pin=(EXP/'ogbench_official_qrl/OFFICIAL_COMMIT').read_text().strip()
    assert git('rev-parse','HEAD')==pin
    assert not git('diff','--name-only','HEAD','--','impls','ogbench','LICENSE')
    (out/'OFFICIAL_COMMIT').write_text(pin+'\n')
    for name in git('ls-files','impls/agents','impls/utils','ogbench','LICENSE').splitlines():
        if name.endswith('.py') or name.startswith('ogbench/locomaze/assets/') or name=='LICENSE':
            copy(VENDOR/name,out/'vendor'/name)
    assert digest(out/'vendor/impls/agents/qrl.py')==load(ROOT/'results/qrl_power_paths_20261213/pointmaze/log8/model.json')['upstream']
    for folder,names in [('qrl_power_adaptive',['controller','damped']),('qrl_budget_transfer',['agent','bench','common']),('ogbench_diagnostics',['__init__','core'])]:
        for n in names:
            rel=Path('experiments')/folder/(n+'.py')
            copy(ROOT/rel,out/rel)
    copy(HERE/'runtime.py',out/'experiments/neural_feasible_readout/runtime.py')
    copy(ROOT/'LICENSE',out/'LICENSE')
    data=out/'experiments/ogbench_official_qrl/data'/PM
    copy(OFFICIAL/'data'/PM,data)
    copy(BANK,out/'paired_cases.json')
    copy(STARTS,out/'starts.npz')
    assert digest(data)==ref['data'] and digest(BANK)==ref['bank']
    assert ref['seed']==0 and ref['batch_size']==256
    ref['hashes']={}
    for t in ref['milestones']:
        name=f's{t:05d}'
        d,s=[load(RUN/m/name/'model.json') for m in ('damped','schedule')]
        assert d['batches']==s['batches']
        ref['hashes'][str(t)]=dict(batches=d['batches'],damped=d['final'],schedule=s['final'])
    ref['hashes']['100000']=dict(batches=load(ROOT/'results/qrl_power_repair_20261213/lift32/s100000/model.json')['batches'])
    write(out/'reference.json',ref)
    # Reuse the actual loss, model transform, control and JAX step verbatim.
    run=(SRC/'pointmaze10k.py').read_text()
    setup=run[run.index('    def transform(params):'):run.index('    meta=dict(seed=0')]
    code="""from pathlib import Path
from experiments.qrl_budget_transfer.bench import Log, tree_hash, PIN, np, jax, jnp, fs
from experiments.qrl_budget_transfer.common import read, save, digest
from experiments.qrl_power_adaptive.damped import Damped
from agents.qrl import QRLAgent
from experiments.ogbench_diagnostics.core import ACTIONS, rollout
import ogbench
BANK=Path(__file__).resolve().parent/'paired_cases.json'
STARTS=BANK.with_name('starts.npz')

"""
    code+=extract(SRC/'pointmaze.py','Adaptive')
    code+=extract(EXP/'qrl_power_repair/lift.py','physical')
    code+=extract(SRC/'pointmaze10k.py','control')
    code+='def functions(center,scale,shift):\n'+setup+'    return effective,step\n\n'
    code+=extract(EXP/'qrl_power_repair/assess.py','actor')
    code+=extract(EXP/'feasible_readout_audit/decisions.py','references')
    code+=extract(EXP/'qrl_power_repair/probe.py','matrix','opt_audit','candidate_scores','raw_actions','audit_agent')
    (out/'kernel.py').write_text(code)
    # Reuse initialization literally, on the server's CPU before GPU placement.
    init=run[run.index('    np.random.seed(0)'):run.index('    def transform(params):')]
    with (out/'kernel.py').open('a') as f:
        f.write('\ndef initialize(log):\n'+init+'    return agent,center,scale,shift\n')
    ast.parse((out/'kernel.py').read_text())
    write(out/'manifest.json',{f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob('*')) if f.is_file()})


if __name__=='__main__':
    target=HERE/'bundle'
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=HERE,prefix='.pack-') as tmp:
            build(Path(tmp))
            Path(tmp).rename(target)
    files=load(target/'manifest.json')
    assert all(digest(target/f)==v for f,v in files.items())
    with tarfile.open(HERE/'inputs.tar.gz','w:gz',compresslevel=2) as t:
        for name in [*files,'manifest.json']:
            t.add(target/name,arcname='bundle/'+name)
    print('verified inputs',len(files),digest(target/'manifest.json'))
