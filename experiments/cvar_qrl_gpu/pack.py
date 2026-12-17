"""Make the isolated server input bundle from the verified local PointMaze run."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OFFICIAL = ROOT.parent / 'quasimetric-rl-topology-improvements/experiments/ogbench_official_qrl'
VENDOR = OFFICIAL / 'vendor/ogbench'
RUN = ROOT / 'results/ar_qrl_cvar_20261214/pointmaze/seed0/cvar'
BANK = ROOT / 'results/ogbench_calibrated_max_v3_20261124/paired_cases.json'
PM = 'pointmaze-medium-navigate-v0.npz'
FILES = {
    'ar_qrl_cvar': ['__init__', 'train', 'risk', 'test'],
    'ar_qrl_panel': ['__init__', 'train', 'model'],
    'ar_qrl': ['agent', 'common', 'panel', 'train'],
    'qrl_budget_transfer': ['agent', 'bench', 'common'],
    'ogbench_diagnostics': ['__init__', 'core'],
}


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def copy(src, dst):
    dst.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dst)


def git(*args):
    return subprocess.check_output(['git', '-C', str(VENDOR), *args], text=True).strip()


def build(out):
    meta = json.loads((RUN / 'step_03000/result.json').read_text())
    pin = meta['pin']
    assert git('rev-parse', 'HEAD') == pin == (ROOT/'experiments/ogbench_official_qrl/OFFICIAL_COMMIT').read_text().strip()
    assert not git('diff', '--name-only', 'HEAD', '--', 'impls', 'ogbench', 'LICENSE')
    (out/'OFFICIAL_COMMIT').write_text(pin+'\n')
    for rel in git('ls-files', 'impls/agents', 'impls/utils', 'ogbench', 'LICENSE').splitlines():
        if rel.endswith('.py') or rel.startswith('ogbench/locomaze/assets/') or rel=='LICENSE':
            copy(VENDOR/rel, out/'vendor'/rel)
    assert digest(out/'vendor/impls/agents/qrl.py') == meta['upstream']
    for name, modules in FILES.items():
        for module in modules:
            rel = Path('experiments')/name/(module+'.py')
            copy(ROOT/rel, out/rel)
    for rel, expected in meta['sources'].items():
        assert digest(out/'experiments'/rel) == expected, rel
    copy(ROOT/'LICENSE', out/'LICENSE')
    copy(HERE/'runtime.py', out/'experiments/neural_feasible_readout/runtime.py')
    copy(OFFICIAL/'data'/PM, out/'experiments/ogbench_official_qrl/data'/PM)
    assert digest(out/'experiments/ogbench_official_qrl/data'/PM) == meta['data_sha']
    copy(BANK, out/'paired_cases.json')
    original = json.loads((ROOT/'results/ar_qrl_cvar_20261214/evaluation/seed0/s10000/cvar/evaluation.json').read_text())
    assert digest(BANK) == original['signature']['bank']
    # Keep the actor-only functions verbatim, leaving the local experiment's CLI behind.
    src = (ROOT/'experiments/ar_qrl_cvar/actor_only.py').read_text()
    body = src[src.index('EXTRA='):src.index('def run(')]
    defs = [n.name for n in ast.parse(body).body if isinstance(n, ast.FunctionDef)]
    assert defs == ['step', 'frozen_digest']
    (out/'actor_kernel.py').write_text('import jax\nfrom experiments.ar_qrl.train import tree_hash\n'+body)
    ref = {k: meta[k] for k in ('initial','config','pin','data_sha','warmup_hash','cap')}
    ref['check'] = {}
    for n in (3000,10000):
        path = RUN/f'step_{n:05d}'
        old = json.loads((path/'result.json').read_text())
        ref['check'][str(n)] = dict(batches=old['batches'], panel=old['hashes']['chain'])
    history = json.loads((RUN/'step_03000/progress.json').read_text())
    ref['first100'] = {r['step']: {k:r[k] for k in ['chain','back_chain','weight_chain']} for r in history if r['step'] in (51,100)}
    (out/'reference.json').write_text(json.dumps(ref, sort_keys=True, indent=2))
    files = {str(f.relative_to(out)): digest(f) for f in sorted(out.rglob('*')) if f.is_file()}
    (out/'manifest.json').write_text(json.dumps(files, sort_keys=True, indent=2))


if __name__ == '__main__':
    dest = HERE/'bundle'
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix='bundle.', suffix='.tmp', dir=HERE) as tmp:
            build(Path(tmp))
            Path(tmp).rename(dest)
    manifest = json.loads((dest/'manifest.json').read_text())
    assert all(digest(dest/p) == h for p,h in manifest.items())
    archive = HERE/'inputs.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=2) as tar:
        for rel in [*manifest,'manifest.json']:
            tar.add(dest/rel,arcname='bundle/'+rel)
    print('manifest',digest(dest/'manifest.json'),len(manifest),'files')
    print('archive',digest(archive),archive.stat().st_size)
