"""Frozen paired full-neural / d=0 two-route experiments."""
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
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from experiments.neural_two_route.model import CONFIG, UPSTREAM, NeuralGame, cases
from experiments.neural_two_route.data import CASE_NAMES, problem, incidence
from experiments.neural_two_route.evaluate import reference, single_metrics, summarize_tail

HERE = Path(__file__).resolve().parent
CANDIDATE = ROOT / 'results/corridor_extraadam_tuning_20261116/candidate.json'
CORE = {str(p.relative_to(ROOT)): p for p in [
    *[HERE / n for n in ('data.py', 'model.py', 'evaluate.py', 'run.py', 'PROTOCOL.md')],
    ROOT / 'experiments/corridor_extraadam_tuning/optimizer.py',
    ROOT / 'experiments/ogbench_superflow/superflow.py', CANDIDATE]}
CORE['upstream/impls/utils/networks.py'] = UPSTREAM / 'impls/utils/networks.py'
CORE['upstream/LICENSE'] = UPSTREAM / 'LICENSE'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jsonable(value):
    if isinstance(value, dict): return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


def write(path, value):
    Path(path).write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def geometry(matrix):
    d = np.asarray(matrix, dtype='float64')
    violation = max(float(np.max(d - d[:, k, None] - d[None, k, :])) for k in range(len(d)))
    return dict(minimum=float(d.min()), diagonal_max=float(abs(np.diag(d)).max()),
                triangle_violation=max(0., violation))


def coordinate_check(data, ref):
    rng = np.random.default_rng(706)
    e, n = len(data['src']), len(data['states'])
    w = rng.uniform(.5, 2., e); u = rng.uniform(.4, 1.7, n)
    dg = .35 * ref['goal_distance'] + rng.normal(0, .003, n)
    de = 1.2 * data['costs'] + .01
    packed = np.r_[w, u, dg, de]; active = data['active'].astype(float)
    src, dst, p, c, mu = [data[k] for k in ('src', 'dst', 'p', 'costs', 'mu')]
    B = incidence(data)
    def numpy_loss(x):
        w, u, v, de = np.split(x, [e, e + n, e + 2 * n])
        f = p * w * active
        u = u.copy(); u[-1] = 0; v = v.copy(); v[-1] = 0
        return float(f @ np.maximum(c - B.T @ v, 0) + p @ np.maximum(de - c, 0) ** 2 + u @ (mu - B @ f))
    def jax_loss(x):
        w, u, v, de = jnp.split(x, [e, e + n, e + 2 * n])
        w = w * jnp.asarray(active); u = u.at[-1].set(0); v = v.at[-1].set(0)
        return (jnp.asarray(p) * w * (jax.nn.relu(jnp.asarray(c) + v[dst] - v[src]) + u[dst] - u[src])).sum() + jnp.asarray(mu) @ u + (jnp.asarray(p) * jax.nn.relu(de - jnp.asarray(c)) ** 2).sum()
    with jax.experimental.enable_x64():
        grad = np.asarray(jax.grad(jax_loss)(jnp.asarray(packed)))
        errors = []
        for _ in range(12):
            direction = rng.normal(size=len(packed)); direction /= np.linalg.norm(direction)
            fd = (numpy_loss(packed + 1e-5 * direction) - numpy_loss(packed - 1e-5 * direction)) / 2e-5
            errors.append(abs(fd - grad @ direction))
    assert max(errors) < 1e-7
    return max(errors)


def preflight():
    from experiments.gap_stochastic import core
    checks = {}
    for name in CASE_NAMES:
        data = problem(name); ref = reference(data)
        assert abs(data['mu'].sum() - 1) < 1e-12
        if name.startswith('six'):
            for key, old in [('src', core.SRC), ('dst', core.DST), ('costs', core.COST), ('p', core.P)]:
                np.testing.assert_array_equal(data[key], old)
            q = 'cheap_suffix_queries' if name == 'six_cheap_background' else 'expensive_suffix_queries'
            np.testing.assert_array_equal(data['mu'][:-1], core.QUERIES[q])
        full = NeuralGame(dict(problem=name, arm='full'))
        zero = NeuralGame(dict(problem=name, arm='fixed_zero'))
        a, b = full.initial(2001), zero.initial(2001)
        for key in ('w', 'u'):
            assert all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(a['p'][key]), jax.tree_util.tree_leaves(b['p'][key])))
        w, u, dg, de = map(np.asarray, full.outputs(a))
        np.testing.assert_allclose(w[data['active']], 1., atol=1e-6)
        assert w[-1] == u[-1] == dg[-1] == 0
        standard = full.dnet.apply({'params': a['p']['d']}, full.s, jnp.broadcast_to(full.s[-1], full.s.shape))
        standard_edge = full.dnet.apply({'params': a['p']['d']}, full.s[full.src], full.s[full.dst])
        error = max(float(abs(np.asarray(standard) - dg).max()), float(abs(np.asarray(standard_edge) - de).max()))
        assert error < 3e-6
        g = geometry(full.distance_matrix(a)); assert g['diagonal_max'] < 1e-6 and g['triangle_violation'] < 1e-4 and g['minimum'] >= -1e-6
        grad = full.operator(a['p'])
        norms = {k: float(np.sqrt(sum(np.sum(np.asarray(v, dtype='float64') ** 2) for v in jax.tree_util.tree_leaves(grad[k])))) for k in grad}
        assert all(np.isfinite(v) and v > 1e-10 for v in norms.values())
        updated = jax.jit(full.update)(a)
        movements = {k: max(float(np.max(abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(jax.tree_util.tree_leaves(a['p'][k]), jax.tree_util.tree_leaves(updated['p'][k]))) for k in a['p']}
        assert all(v > 0 for v in movements.values()) and int(updated['opt'].count) == 2
        f = np.zeros(len(data['src'])); f[data['active']] = ref['optimal_flow']
        values = ref['goal_distance']
        edges = np.maximum(values[data['src']] - values[data['dst']], 0)
        ideal = single_metrics(data, f / data['p'], np.zeros(len(values)), values, edges, ref, 'full')
        assert ideal['full_pass'] and ideal['certificate_pass'] and ideal['P'] < 1e-9
        fixed = single_metrics(data, f / data['p'], np.zeros(len(values)), np.zeros_like(values), np.zeros(len(f)), ref, 'fixed_zero')
        assert fixed['full_pass'] and abs(fixed['P'] - ref['optimal_query_cost']) < 1e-8
        checks[name] = dict(finite_difference_error=coordinate_check(data, ref), paired_initial_states=True,
                            official_IQE_forward_error=error, initial_geometry=g, neural_gradient_norms=norms,
                            one_step_parameter_changes=movements, oracle_zero_objective=ideal['P'],
                            LP_optimal_query_cost=ref['optimal_query_cost'], goal_outflow_zero=True)
    return dict(passed=True, checks=checks, oracle_used_for_evaluation_only=True)


def run_case(model, spec, out, deadline):
    dest = out / spec['id']; dest.mkdir()
    state = model.initial(spec['seed']); template = state; ref = reference(model.data)
    start = time.monotonic(); records = []; steps = []; profiles = [[] for _ in range(4)]
    tails = [[] for _ in range(4)]; tail_steps = []
    def record(values):
        iteration = int(state['step'])
        row = dict(iteration=iteration, gradient_calls=2 * iteration, elapsed_seconds=time.monotonic() - start,
                   **single_metrics(model.data, *values, ref, spec['arm']))
        records.append(row); steps.append(iteration)
        for collection, value in zip(profiles, values): collection.append(value)
        return row
    record(tuple(map(np.asarray, model.outputs(state))))
    length = CONFIG['log_every'] // 2
    for used in range(CONFIG['log_every'], CONFIG['gradient_budget'] + 1, CONFIG['log_every']):
        state, emitted = model.block(state, length=length)
        emitted = tuple(map(np.asarray, emitted))
        if not all(np.isfinite(x).all() for x in emitted):
            (dest / 'nonfinite.msgpack').write_bytes(flax.serialization.to_bytes(state))
            raise FloatingPointError(spec['id'])
        row = record(tuple(x[-1] for x in emitted)); assert row['gradient_calls'] == used
        if used > CONFIG['gradient_budget'] * .9:
            for collection, value in zip(tails, emitted): collection.append(value)
            tail_steps.extend(range(int(state['step']) - length + 1, int(state['step']) + 1))
        if used % 40000 == 0:
            print(json.dumps(dict(case=spec['id'], gradient_calls=used, P=row['P'], D=row['D'],
                                  cheap=row['cheap_probability'], d_source=row['d_source'],
                                  operational=row['operational_pass'], full=row['full_pass'])), flush=True)
        if time.monotonic() > deadline:
            (dest / 'incomplete.msgpack').write_bytes(flax.serialization.to_bytes(state))
            write(dest / 'history_incomplete.json', records)
            raise TimeoutError('Frozen total wall budget exceeded')
    tails = tuple(np.concatenate(x) for x in tails); assert len(tails[0]) == 6000
    tail = summarize_tail(model.data, tails, ref, spec['arm'])
    names = ('w', 'u', 'dg', 'de')
    np.savez_compressed(dest / 'profiles.npz', iterations=steps, gradient_calls=np.array(steps) * 2,
                        **{k: np.stack(v) for k, v in zip(names, profiles)})
    np.savez_compressed(dest / 'dense_tail.npz', iterations=tail_steps, gradient_calls=np.array(tail_steps) * 2,
                        **dict(zip(names, tails)))
    matrix = np.asarray(model.distance_matrix(state)); geo = geometry(matrix)
    np.save(dest / 'distance_matrix.npy', matrix)
    assert geo['diagonal_max'] <= 1e-4 and geo['minimum'] >= -1e-4 and geo['triangle_violation'] <= 1e-4
    write(dest / 'history.json', records)
    blob = flax.serialization.to_bytes(state); (dest / 'checkpoint.msgpack').write_bytes(blob)
    restored = flax.serialization.from_bytes(template, blob)
    assert all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(restored)))
    assert int(state['opt'].count) == 120000 and int(state['step']) == 60000
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(state))
    assert all(np.array_equal(x, values[-1]) for x, values in zip(map(np.asarray, model.outputs(restored)), profiles))
    changes = {k: float(np.sqrt(sum(np.sum((np.asarray(a, dtype='float64') - np.asarray(b, dtype='float64')) ** 2)
                                   for a, b in zip(jax.tree_util.tree_leaves(state['p'][k]), jax.tree_util.tree_leaves(template['p'][k]))))) for k in state['p']}
    assert all(x > 0 for x in changes.values())
    result = dict(spec=spec, final=records[-1], tail=tail, geometry=geo, parameter_change_l2=changes,
                  gradient_calls=120000, iterations=60000, gradient_edge_exposures=120000 * len(model.data['src']),
                  goal_entry_gradient_exposures=240000, runtime_seconds=time.monotonic() - start,
                  hashes={n: sha(dest / n) for n in ('profiles.npz', 'dense_tail.npz', 'history.json', 'checkpoint.msgpack', 'distance_matrix.npy')})
    write(dest / 'result.json', result)
    print('FINISHED', spec['id'], 'stable_operational', tail['stable_operational'],
          'stable_full', tail['stable_full'], 'min_cheap', tail['cheap_probability_min'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only:
        print(json.dumps(jsonable(preflight()), indent=2)); return
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False); start = time.monotonic()
    candidate = json.loads(CANDIDATE.read_text())
    for key in ('lr_w', 'lr_u', 'schedule', 'beta1', 'beta2', 'eps', 'gradient_budget'):
        assert candidate[key] == CONFIG[key]
    commit = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = dict(config=CONFIG, cases=cases(), locked_candidate=candidate,
                    started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    executable=sys.executable, platform=platform.platform(), jax_devices=str(jax.devices()),
                    jax_x64=bool(jax.config.jax_enable_x64), upstream_commit=commit,
                    sources={tag: dict(path=str(p), sha256=sha(p)) for tag, p in CORE.items()},
                    versions={k: importlib.metadata.version(k) for k in ('jax', 'jaxlib', 'flax', 'optax', 'numpy', 'scipy', 'matplotlib')})
    write(out / 'manifest.json', manifest)
    for tag, p in CORE.items():
        dest = out / 'source' / tag; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    shutil.copyfile(HERE / 'PROTOCOL.md', out / 'PROTOCOL.md')
    inputs = {}
    for name in CASE_NAMES:
        data = problem(name); np.savez_compressed(out / (name + '_input.npz'), **data)
        inputs[name] = sha(out / (name + '_input.npz')); write(out / (name + '_reference.json'), reference(data))
    write(out / 'input_identity.json', inputs)
    runs = []; cache = {}
    try:
        write(out / 'preflight.json', preflight())
        for spec in cases():
            key = (spec['problem'], spec['arm'])
            if key not in cache: cache[key] = NeuralGame(spec)
            runs.append(run_case(cache[key], spec, out, start + CONFIG['wall_seconds']))
            write(out / 'progress.json', runs)
            for tag, p in CORE.items(): assert sha(p) == manifest['sources'][tag]['sha256']
        result = dict(completed=True, runtime_seconds=time.monotonic() - start,
                      total_gradient_calls=sum(r['gradient_calls'] for r in runs), runs=runs)
        write(out / 'results.json', result)
        fields = ['problem', 'arm', 'seed', 'gradient_calls', 'cheap_probability', 'source_cost', 'P', 'S', 'R', 'D',
                  'absorption', 'occupancy_coverage_min', 'd_source', 'weighted_distance_error', 'dual_violation',
                  'operational_pass', 'full_pass', 'certificate_pass', 'stable_operational', 'stable_full',
                  'tail_min_cheap', 'tail_max_D', 'tail_P_range', 'runtime_seconds']
        with (out / 'summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for r in runs:
                row = {**r['spec'], **r['final'], 'runtime_seconds': r['runtime_seconds'],
                       'stable_operational': r['tail']['stable_operational'], 'stable_full': r['tail']['stable_full'],
                       'tail_min_cheap': r['tail']['cheap_probability_min'], 'tail_max_D': r['tail']['D_max'], 'tail_P_range': r['tail']['P_range']}
                writer.writerow({k: row[k] for k in fields})
        print('ALL TWO-ROUTE RUNS COMPLETE', flush=True)
    except Exception as error:
        write(out / 'failure.json', dict(completed=False, error=repr(error), completed_runs=len(runs)))
        raise


if __name__ == '__main__': main()
