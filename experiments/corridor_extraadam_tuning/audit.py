"""Read-only checkpoint, independent incidence-matrix and selection audit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import flax.serialization
import jax
import numpy as np

from experiments.corridor_extraadam_tuning.model import CONFIG, NeuralSolver, spec
from experiments.corridor_saddle_solvers.audit import measure
from experiments.neural_corridor_transport.model import problem


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_domain(w, u):
    assert np.isfinite(w).all() and np.isfinite(u).all()
    assert np.all(w >= 0) and np.all(u >= 0) and np.all(u <= 64) and np.all(u[:, -1] == 0)


def audit_tail(w, u):
    m = measure(w, u)
    t = dict(iterates=len(w), joint_pass_count=int(m['joint_pass'].sum()),
             joint_pass_fraction=float(m['joint_pass'].mean()), all_joint_pass=bool(m['joint_pass'].all()),
             P_range=float(np.ptp(m['P'])), D_max=float(m['D'].max()),
             P_min=float(m['P'].min()), P_max=float(m['P'].max()),
             absorption_min=float(m['absorption'].min()), absorption_max=float(m['absorption'].max()),
             min_flow_min=float(m['min_flow'].min()), dual_violation_max=float(m['dual_violation'].max()),
             C_max=float(m['C'].max()), inner_gap_max=float(m['inner_gap'].max()),
             dual_bound_min=float(m['repaired_dual_bound'].min()),
             transport_pass_fraction=float(m['transport_pass'].mean()), dual_pass_fraction=float(m['dual_pass'].mean()))
    t['stable_pass'] = bool(t['all_joint_pass'] and t['P_range'] <= .32)
    t['normalized_worst_violation'] = max(
        t['D_max'] / .01, max(0, 1 - t['absorption_min']) / .01,
        max(0, 1 - t['min_flow_min']) / .01, max(0, t['C_max'] - 32) / 1.6,
        t['dual_violation_max'] / .05, t['inner_gap_max'] / 1.6,
        max(0, 32 - t['dual_bound_min']) / 1.6, t['P_range'] / .32)
    return t


def independent_rank(runs):
    pairs = sorted(set((r['spec']['lr_u'], r['spec']['schedule']) for r in runs))
    rank = []
    for lr, schedule in pairs:
        group = [r for r in runs if (r['spec']['lr_u'], r['spec']['schedule']) == (lr, schedule)]
        assert sorted(r['spec']['seed'] for r in group) == CONFIG['train_seeds']
        rank.append(dict(lr_u=lr, schedule=schedule,
                         stable_seeds=sum(r['tail']['stable_pass'] for r in group),
                         mean_joint_fraction=sum(r['tail']['joint_pass_fraction'] for r in group) / len(group),
                         worst_violation=max(r['tail']['normalized_worst_violation'] for r in group),
                         worst_P=max(r['tail']['P_max'] for r in group)))
    return sorted(rank, key=lambda g: (-g['stable_seeds'], -g['mean_joint_fraction'],
                                       g['worst_violation'], g['worst_P'], g['lr_u'], g['schedule']))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['config'] == CONFIG
    for rel, digest in manifest['sources'].items():
        assert sha(ROOT / rel) == digest and sha(out / 'source' / rel) == digest
    assert sha(out / 'PROTOCOL.md') == manifest['sources']['experiments/corridor_extraadam_tuning/PROTOCOL.md']
    assert sha(out / 'input.npz') == json.loads((out / 'input_identity.json').read_text())['sha256']
    with np.load(out / 'input.npz') as inputs:
        for name, value in problem().items():
            assert np.array_equal(inputs[name], value)
    result = json.loads((out / 'results.json').read_text()); assert result['completed']
    selection = json.loads((out / 'selection.json').read_text())
    assert sha(out / 'selection.json') == result['selection_sha256']
    assert selection['validation_seed_results_seen'] is False
    screen = [r for r in result['runs'] if r['phase'] == 'screen']
    refine = [r for r in result['runs'] if r['phase'] == 'refine']
    validation = [r for r in result['runs'] if r['phase'] == 'validation']
    expected = [spec(lr, 'constant', seed, 40000) for lr in CONFIG['lr_us'] for seed in CONFIG['train_seeds']]
    assert [r['spec'] for r in screen] == expected
    selected_rates = sorted(set([g['lr_u'] for g in independent_rank(screen)[:2]] + [CONFIG['lr_w']]))
    assert selected_rates == json.loads((out / 'screen_selection.json').read_text())['selected_rates']
    expected = [spec(lr, schedule, seed, 120000) for lr in selected_rates for schedule in CONFIG['schedules'] for seed in CONFIG['train_seeds']]
    assert [r['spec'] for r in refine] == expected
    ranked = independent_rank(refine)
    assert [(g['lr_u'], g['schedule']) for g in ranked] == [(g['lr_u'], g['schedule']) for g in selection['ranking']]
    chosen = ranked[0]
    assert chosen['lr_u'] == selection['chosen']['lr_u'] and chosen['schedule'] == selection['chosen']['schedule']
    expected = [spec(chosen['lr_u'], chosen['schedule'], seed, 120000) for seed in CONFIG['validation_seeds']]
    assert [r['spec'] for r in validation] == expected
    assert not set(CONFIG['train_seeds']) & set(CONFIG['validation_seeds'])
    assert result['total_gradient_calls'] == sum(r['spec']['gradient_budget'] for r in result['runs'])
    max_error = 0.; profiles = 0; tails = 0; checks = []; cache = {}
    for r in result['runs']:
        s = r['spec']; dest = out / r['phase'] / s['id']; budget = s['gradient_budget']
        for n, digest in r['hashes'].items():
            assert sha(dest / n) == digest
        key = (s['lr_u'], s['schedule'])
        if key not in cache:
            cache[key] = NeuralSolver(s)
        model = cache[key]
        state = flax.serialization.from_bytes(model.initial(s['seed']), (dest / 'checkpoint.msgpack').read_bytes())
        assert int(state['opt'].count) == budget == 2 * int(state['step'])
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(state))
        w, u = map(np.asarray, model.outputs(state))
        history = json.loads((dest / 'history.json').read_text())
        assert history[-1] == r['final']
        with np.load(dest / 'profiles.npz') as z:
            check_domain(z['w'], z['u'])
            assert np.array_equal(z['w'][-1], w) and np.array_equal(z['u'][-1], u)
            assert np.array_equal(z['gradient_calls'], np.arange(0, budget + 1, 200))
            assert np.array_equal(z['iterations'] * 2, z['gradient_calls'])
            m = measure(z['w'], z['u'])
            for name, values in m.items():
                saved = np.array([h[name] for h in history])
                if values.dtype == bool:
                    assert np.array_equal(values, saved)
                else:
                    error = float(np.max(abs(values - saved))); max_error = max(max_error, error)
                    assert error < 1e-7, (r['phase'], s['id'], name, error)
            profiles += len(z['w'])
        with np.load(dest / 'dense_tail.npz') as z:
            check_domain(z['w'], z['u'])
            assert np.array_equal(z['gradient_calls'], np.arange(budget * 9 // 10 + 2, budget + 1, 2))
            assert np.array_equal(z['iterations'] * 2, z['gradient_calls'])
            assert np.array_equal(z['w'][-1], w) and np.array_equal(z['u'][-1], u)
            tail = audit_tail(z['w'], z['u'])
            for name, value in tail.items():
                saved = r['tail'][name]
                if isinstance(value, (bool, int)):
                    assert saved == value
                else:
                    error = abs(value - saved); max_error = max(max_error, error)
                    assert error < 1e-7, (s['id'], name, error)
            movement = max(float(np.max(abs(np.diff(z['w'] / 32, axis=0)))),
                           float(np.max(abs(np.diff(z['u'], axis=0)))))
            tails += len(z['w'])
        checks.append(dict(phase=r['phase'], case=s['id'], stable_pass=tail['stable_pass'],
                           dense_tail_iterates=tail['iterates'], tail_output_max_one_step_change=movement,
                           f_reference_max_error=float(np.max(abs(w / 32 - 1))),
                           u_reference_max_error=float(np.max(abs(u - np.arange(32, -1, -1))))))
    ready = chosen['stable_seeds'] == 3 and all(r['tail']['stable_pass'] for r in validation)
    assert result['corridor_candidate_passed'] == ready
    candidate = json.loads((out / 'candidate.json').read_text())
    assert candidate['corridor_candidate_passed'] == ready and candidate['two_route_tested'] is False
    assert candidate['source_selection_sha256'] == result['selection_sha256']
    baseline_comparison = []
    previous = ROOT / 'results/corridor_saddle_solvers_20261116'
    for seed in CONFIG['train_seeds']:
        old = previous / f'extraadam_b0_lr0.0003_seed{seed}' / 'profiles.npz'
        current = out / 'screen' / f'u0.0003_constant_seed{seed}' / 'profiles.npz'
        if old.exists():
            with np.load(old) as a, np.load(current) as b:
                exact = np.array_equal(a['w'], b['w']) and np.array_equal(a['u'], b['u'])
                error = max(float(np.max(abs(a['w'] - b['w']))), float(np.max(abs(a['u'] - b['u']))))
            baseline_comparison.append(dict(seed=seed, profiles_exact=exact, maximum_output_difference=error,
                                             previous_profiles_sha256=sha(old)))
    audit = dict(passed=True, checkpoint_count=len(checks), profile_count=profiles,
                 dense_tail_iterates_verified=tails, max_independent_metric_error=max_error,
                 selection_reproduced=True, disjoint_validation_seeds=True,
                 corridor_candidate_passed=ready, additional_training_updates=0,
                 previous_baseline_comparison=baseline_comparison,
                 independent_measure_source_sha256=sha(ROOT / 'experiments/corridor_saddle_solvers/audit.py'),
                 audit_source_sha256=sha(Path(__file__)), cases=checks)
    (out / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'cases'}, indent=2))


if __name__ == '__main__':
    main()
