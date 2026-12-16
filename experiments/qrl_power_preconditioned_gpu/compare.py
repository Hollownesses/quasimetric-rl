"""Read-only check of paired evaluations and critic direction logs (standard library)."""
from pathlib import Path
import argparse
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("QRL_PC_REFERENCE",
                           Path.home() / 'qrl_paired_256_extra_20261216/runs'))
RUNS = {m: BASE / m / 'seed13' for m in ('qrl', 'damped')}
RUNS['power_pc'] = HERE / 'runs/power_pc/seed13'
OURS = RUNS['power_pc']
POINTS = (10000, 30000, 50000, 100000)


def read(path):
    return json.loads(path.read_text())


def check_inputs():
    bank = HERE / 'bundle/paired_cases.json'
    expected = hashlib.sha256(bank.read_bytes()).hexdigest()
    cfg = read(OURS / 'config.json')
    assert cfg['identity']['batch'] == cfg['config']['batch_size'] == 256
    assert cfg['seed'] == 13 and cfg['bank'] == expected
    for m, path in RUNS.items():
        data = read(path / 'config.json')
        for key in ('bank', 'seed', 'config', 'env', 'score', 'per_task'):
            assert data[key] == cfg[key], (key, m)
        for key in ('seed', 'batch', 'data', 'raw', 'device', 'manifest', 'jax', 'ogbench'):
            assert data['identity'][key] == cfg['identity'][key], (m, key)
        if m != 'qrl':
            assert data['identity']['initial'] == cfg['identity']['initial']
    test = read(OURS / 'benchmark.json')
    assert test['step'] == 3000 and test['finite'] and test['resume']['exact']
    info = dict(seed=13, batch=256, environment=cfg['env'], bank=expected,
                device=cfg['identity']['device'], benchmark_sps=test['median_steps_per_second'],
                replay_step=test['resume']['step'], replay_exact=test['resume']['exact'])
    return info, [(c['name'], c['task']) for c in read(bank)['cases']]


def eval_step(n, bank, cases):
    key = f'step_{n:07d}'
    result, rows, digests = {}, {}, set()
    for m, path in RUNS.items():
        folder = path / 'evaluations' / key
        meta = read(path / 'checkpoints' / key / 'model.json')
        s = read(folder / 'summary.json')
        ev = read(folder / 'all250.json')
        assert s['method'] == m and s['step'] == n and s['episodes'] == 250
        assert s['signature'] == dict(bank=bank, model=meta['final'], smoke=False,
                                      step=n, temperature=0)
        assert ev['model'] == meta['final'] and ev['bank'] == bank
        assert s['batches'] == meta['batches']
        digests.add(s['batches'])
        r = ev['rows']
        assert [(x['case'],x['task']) for x in r] == cases
        rows[m] = [bool(x['success']) for x in r]
        assert sum(rows[m]) == s['successes'] and s['successes']/250 == s['rate']
        result[m] = {k:s[k] for k in ('rate','successes','tasks','stuck','reversal',
                                       'wall_reversal','actor_hit','risk','mean_steps')}
        sub = [[x for x in r if x['task']==t] for t in range(1,6)]
        assert [sum(x['success'] for x in part) for part in sub] == s['tasks']
        stuck = [sum(not x['success'] and x['max_last100_displacement'] < .01
                     for x in part) for part in sub]
        assert sum(stuck) == s['stuck']
        result[m]['stuck_by_task'] = stuck
    assert len(digests) == 1
    pairs = {}
    for m in ('qrl','damped'):
        z = list(zip(rows['power_pc'], rows[m]))
        pairs[m] = dict(gained=sum(a and not b for a,b in z),
                        lost=sum(b and not a for a,b in z))
    return dict(step=n, batch_stream=digests.pop(), methods=result, pc_vs=pairs)


def diagnostics(n):
    # Drop an abandoned suffix if a checkpoint was reloaded after interruption.
    data = {}
    for line in (OURS / 'trace.jsonl').read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n'):
            continue
        row = json.loads(line)
        j = row['step']
        if j > n:
            continue
        if j in data:
            data = {i:v for i,v in data.items() if i < j}
        data[j] = row
    end = 0
    for k, v in data.items():
        end += v['updates']
        assert k == end
    assert end == n
    keys = ('guard','adam_nonpositive','realized_nonpositive','ess_fraction',
            'attenuation','step_change_ratio','step_norm_ratio')
    means = {k:sum(v['updates']*v['diagnostics'][k] for v in data.values()) / n for k in keys}
    return dict(updates=n, last_p=data[n]['p'], last_K=data[n]['K'], **means)


def report():
    assert __debug__
    info, cases = check_inputs()
    points = []
    for n in POINTS:
        if not (OURS / 'evaluations' / f'step_{n:07d}' / 'summary.json').exists():
            break
        points.append(eval_step(n, info['bank'], cases))
    d = diagnostics(points[-1]['step']) if points else {}
    done = (OURS / 'results.json').exists()
    if done:
        assert [x['step'] for x in read(OURS / 'results.json')] == list(POINTS)
        assert len(points) == len(POINTS)
    return dict(setup=info, complete=done, points=points, diagnostics=d)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--json', action='store_true')
    args = cli.parse_args()
    out = report()
    if args.json:
        print(json.dumps(out, allow_nan=False))
    else:
        print('step    method       success    tasks                stuck   wall-reversal')
        for p in out['points']:
            for m, s in p['methods'].items():
                print(f"{p['step']:6}  {m:10} {s['rate']:9.1%}    {str(s['tasks']):21}"
                      f"{s['stuck']:5}   {s['wall_reversal']:.2%}")
        print('complete =',out['complete'], out['diagnostics'])
