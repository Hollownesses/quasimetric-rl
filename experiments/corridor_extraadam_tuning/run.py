"""Frozen, staged learning-rate search followed by new-seed validation."""
import argparse
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from experiments.corridor_extraadam_tuning.model import CONFIG, NeuralSolver, spec, rank_groups, tail_metrics
from experiments.corridor_extraadam_tuning.optimizer import adam_normalizer, extraadam_step, rate_factor
from experiments.corridor_saddle_solvers.model import NeuralSolver as PreviousSolver
from experiments.neural_corridor_transport.model import problem, metrics, CONFIG as PROBLEM_CONFIG

HERE = Path(__file__).resolve().parent
CORE = [HERE / n for n in ('optimizer.py', 'model.py', 'run.py', 'PROTOCOL.md')] + [
    ROOT / 'experiments/neural_corridor_transport/model.py',
    ROOT / 'experiments/corridor_saddle_solvers/model.py',
    ROOT / 'experiments/ogbench_superflow/superflow.py']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def preflight():
    tx = adam_normalizer()
    params = dict(w=jnp.array([.7]), u=jnp.array([-1.1]))
    state = tx.init(params)
    rates = dict(w=.0003, u=.003)
    def operator(p):
        return dict(w=p['u'], u=-p['w'])
    def numpy_moment(g, v, count):
        v = .999 * v + .001 * g * g
        return g / (np.sqrt(v / (1 - .999 ** count)) + 1e-8), v
    p = np.array([.7, -1.1]); v = np.zeros(2); lr = np.array([.0003, .003])
    errors = []
    for iteration in range(3):
        g = np.array([p[1], -p[0]])
        d1, v = numpy_moment(g, v, 2 * iteration + 1)
        predicted = p - lr * d1
        d2, v = numpy_moment(np.array([predicted[1], -predicted[0]]), v, 2 * iteration + 2)
        p = p - lr * d2
        params, state = extraadam_step(params, state, operator, tx, rates)
        actual = np.array([float(params['w'][0]), float(params['u'][0])])
        error = float(np.max(abs(actual - p)))
        assert error < 2e-6 and int(state.count) == 2 * (iteration + 1)
        errors.append(error)
    schedule_values = {str(g): float(rate_factor(g, CONFIG['schedules'][1]))
                       for g in (0, 40000, 70000, 100000, 120000)}
    for g, expected in ((0, 1), (40000, 1), (70000, .505), (100000, .01), (120000, .01)):
        assert abs(schedule_values[str(g)] - expected) < 1e-7
    old = PreviousSolver(dict(algorithm='extraadam', beta1=0.0, lr=.0003))
    new = NeuralSolver(spec(.0003, 'constant', 2001, 40000))
    a, b = old.initial(2001), new.initial(2001)
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(a['p']),
                                                  jax.tree_util.tree_leaves(b['p'])))
    for _ in range(3):
        a, b = old.update(a), new.update(b)
    error = max(float(np.max(abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(
        jax.tree_util.tree_leaves(a['p']), jax.tree_util.tree_leaves(b['p'])))
    assert error < 2e-6
    return dict(passed=True, independent_extraadam_errors=errors, two_moment_updates=True,
                different_group_rates_checked=True, correction_from_base=True,
                original_equal_rate_three_step_error=error, schedule_values=schedule_values)


def run_case(model, s, out, phase, deadline):
    dest = out / phase / s['id']
    dest.mkdir(parents=True, exist_ok=False)
    state = model.initial(s['seed']); template = state
    start = time.monotonic(); budget = s['gradient_budget']
    records = []; steps = []; ws = []; us = []; tw = []; tu = []; ts = []
    def record(state, w, u):
        iteration = int(state['step'])
        row = dict(iteration=iteration, gradient_calls=2 * iteration,
                   elapsed_seconds=time.monotonic() - start, **metrics(w, u))
        records.append(row); steps.append(iteration); ws.append(w); us.append(u)
        return row
    w, u = map(np.asarray, model.outputs(state)); record(state, w, u)
    block_length = CONFIG['log_every'] // 2
    for used in range(CONFIG['log_every'], budget + 1, CONFIG['log_every']):
        state, outputs = model.block(state, length=block_length)
        all_w, all_u = map(np.asarray, outputs)
        if not (np.isfinite(all_w).all() and np.isfinite(all_u).all()):
            (dest / 'nonfinite.msgpack').write_bytes(flax.serialization.to_bytes(state))
            raise FloatingPointError(str(dest))
        row = record(state, all_w[-1], all_u[-1])
        assert row['gradient_calls'] == used
        if used > budget * .9:
            tw.append(all_w); tu.append(all_u)
            ts.extend(range(int(state['step']) - block_length + 1, int(state['step']) + 1))
        if used % 40000 == 0:
            print(json.dumps(dict(phase=phase, case=s['id'], gradient_calls=used,
                                  P=row['P'], D=row['D'], dual=row['dual_violation'],
                                  joint=row['joint_pass'])), flush=True)
        if time.monotonic() > deadline:
            (dest / 'incomplete.msgpack').write_bytes(flax.serialization.to_bytes(state))
            write(dest / 'history_incomplete.json', records)
            raise TimeoutError('Total frozen training budget exceeded')
    tw, tu = np.concatenate(tw), np.concatenate(tu)
    assert len(tw) == budget // 20
    tail = tail_metrics(tw, tu)
    np.savez_compressed(dest / 'profiles.npz', iterations=steps, gradient_calls=np.array(steps) * 2,
                        w=np.stack(ws), u=np.stack(us))
    np.savez_compressed(dest / 'dense_tail.npz', iterations=ts, gradient_calls=np.array(ts) * 2, w=tw, u=tu)
    write(dest / 'history.json', records)
    blob = flax.serialization.to_bytes(state)
    (dest / 'checkpoint.msgpack').write_bytes(blob)
    restored = flax.serialization.from_bytes(template, blob)
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(state),
                                                  jax.tree_util.tree_leaves(restored)))
    rw, ru = map(np.asarray, model.outputs(restored))
    assert np.array_equal(rw, ws[-1]) and np.array_equal(ru, us[-1])
    assert int(state['opt'].count) == budget and int(state['step']) * 2 == budget
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(state))
    result = dict(spec=s, phase=phase, final=records[-1], tail=tail, gradient_calls=budget,
                  iterations=budget // 2, gradient_edge_exposures=32 * budget,
                  gradient_goal_entry_exposures=budget, runtime_seconds=time.monotonic() - start,
                  checkpoint_roundtrip=True,
                  hashes={n: sha(dest / n) for n in ('profiles.npz', 'dense_tail.npz', 'history.json', 'checkpoint.msgpack')})
    write(dest / 'result.json', result)
    print('FINISHED', phase, s['id'], 'stable', tail['stable_pass'],
          'joint_fraction', tail['joint_pass_fraction'], 'score', tail['normalized_worst_violation'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    args = parser.parse_args(); out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    manifest = dict(config=CONFIG, problem_config=PROBLEM_CONFIG,
                    started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    executable=sys.executable, platform=platform.platform(),
                    jax_devices=str(jax.devices()), jax_x64=bool(jax.config.jax_enable_x64),
                    sources={str(p.relative_to(ROOT)): sha(p) for p in CORE},
                    versions={k: importlib.metadata.version(k) for k in ('jax', 'jaxlib', 'flax', 'optax', 'numpy', 'scipy', 'matplotlib')})
    write(out / 'manifest.json', manifest)
    for p in CORE:
        dest = out / 'source' / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    shutil.copyfile(HERE / 'PROTOCOL.md', out / 'PROTOCOL.md')
    np.savez_compressed(out / 'input.npz', **problem())
    write(out / 'input_identity.json', dict(sha256=sha(out / 'input.npz')))
    write(out / 'preflight.json', preflight())
    runs = []; cache = {}
    def phase(name, specs):
        completed = []
        write(out / (name + '_plan.json'), specs)
        for s in specs:
            key = (s['lr_w'], s['lr_u'], s['schedule'])
            if key not in cache:
                cache[key] = NeuralSolver(s)
            result = run_case(cache[key], s, out, name, start + CONFIG['wall_seconds'])
            completed.append(result); runs.append(result)
            write(out / 'progress.json', runs)
            for p in CORE:
                assert sha(p) == manifest['sources'][str(p.relative_to(ROOT))]
        write(out / (name + '_results.json'), completed)
        return completed
    try:
        screen = phase('screen', [spec(lr, 'constant', seed, CONFIG['screen_budget'])
                                 for lr in CONFIG['lr_us'] for seed in CONFIG['train_seeds']])
        ranking = rank_groups(screen)
        selected_rates = sorted(set([r['lr_u'] for r in ranking[:2]] + [CONFIG['lr_w']]))
        write(out / 'screen_selection.json', dict(ranking=ranking, selected_rates=selected_rates,
                                                  rule='Top two ranked ratios plus equal-rate baseline.'))
        print('SELECTED_RATES', selected_rates, flush=True)
        refine = phase('refine', [spec(lr, schedule, seed, CONFIG['refine_budget'])
                                 for lr in selected_rates for schedule in CONFIG['schedules']
                                 for seed in CONFIG['train_seeds']])
        ranking = rank_groups(refine); selected = ranking[0]
        selection = dict(ranking=ranking, chosen=selected, validation_seed_results_seen=False,
                         chosen_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
        write(out / 'selection.json', selection)
        selection_hash = sha(out / 'selection.json')
        print('VALIDATION_CONFIG', json.dumps(selected), flush=True)
        validation = phase('validation', [spec(selected['lr_u'], selected['schedule'], seed, CONFIG['refine_budget'])
                                          for seed in CONFIG['validation_seeds']])
        assert sha(out / 'selection.json') == selection_hash
        ready = selected['stable_seeds'] == 3 and all(r['tail']['stable_pass'] for r in validation)
        result = dict(completed=True, runtime_seconds=time.monotonic() - start,
                      selected=selected, selection_sha256=selection_hash,
                      corridor_candidate_passed=ready, validation_stable_seeds=sum(r['tail']['stable_pass'] for r in validation),
                      total_gradient_calls=sum(r['gradient_calls'] for r in runs), runs=runs)
        write(out / 'results.json', result)
        write(out / 'candidate.json', dict(lr_w=CONFIG['lr_w'], lr_u=selected['lr_u'],
                                          schedule=selected['schedule'], beta1=0, beta2=.999, eps=1e-8,
                                          gradient_budget=CONFIG['refine_budget'],
                                          corridor_candidate_passed=ready, two_route_tested=False,
                                          source_selection_sha256=selection_hash))
        fields = ['phase', 'case', 'lr_w', 'lr_u', 'schedule', 'seed', 'gradient_calls', 'P', 'D',
                  'absorption', 'dual_violation', 'joint_pass', 'stable_pass', 'tail_joint_fraction',
                  'tail_D_max', 'tail_dual_max', 'tail_P_range', 'score', 'runtime_seconds']
        with (out / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for r in runs:
                row = dict(**r['spec'], **r['final']); row.update(phase=r['phase'], case=r['spec']['id'],
                    stable_pass=r['tail']['stable_pass'], tail_joint_fraction=r['tail']['joint_pass_fraction'],
                    tail_D_max=r['tail']['D_max'], tail_dual_max=r['tail']['dual_violation_max'],
                    tail_P_range=r['tail']['P_range'], score=r['tail']['normalized_worst_violation'],
                    runtime_seconds=r['runtime_seconds'])
                writer.writerow({k: row.get(k, '') for k in fields})
        print('COMPLETE', 'corridor_candidate_passed', ready, 'validation_stable', result['validation_stable_seeds'], flush=True)
    except Exception as error:
        write(out / 'failure.json', dict(completed=False, error=repr(error), completed_runs=len(runs)))
        raise


if __name__ == '__main__':
    main()
