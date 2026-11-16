"""Post-hoc analytic counterexample for the long two-route objective.

This is an output-space construction, not an additional neural training run.
No parameters, acceptance gates, or experiment selection are changed.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from experiments.neural_two_route.data import problem
from experiments.neural_two_route.evaluate import reference, single_metrics


def analytic_penalty(V, b):
    # V is the source distance; both routes have potential drop V/32 per edge.
    S = (1 - b) * np.maximum(32 - V, 0) + b * np.maximum(40 - V, 0)
    R = (np.maximum(V - 32, 0) ** 2 + np.maximum(V - 40, 0) ** 2) / 2080
    return S + R


def outputs(data, V, b):
    potential = V * (1 - np.asarray(data['states'][:, 0], dtype='float64'))
    # x=i/32 is exactly representable in the logged FP32 observations.
    distances = np.maximum(potential[:, None] - potential[None, :], 0)
    f = np.r_[np.full(32, 1 - b), np.full(32, b), 0.]
    return (f / data['p'], np.zeros(64), potential,
            distances[data['src'], data['dst']]), distances


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve(); data = problem('long_source'); ref = reference(data)
    sample, distances = outputs(data, 40., .5)
    example = single_metrics(data, *sample, ref, 'full')
    np.testing.assert_allclose([example['P'], example['R'], example['S'], example['D'], example['source_cost']],
                               [2/65, 2/65, 0, 0, 36], atol=1e-12)
    assert example['transport_pass'] and not example['decision_pass'] and not example['full_pass']
    slack = distances[:, :, None] + distances[None, :, :] - distances[:, None, :]
    assert np.min(slack) >= -1e-12 and np.max(abs(np.diag(distances))) == 0
    rng = np.random.default_rng(20261116); errors = []
    for V, b in zip(rng.uniform(30, 42, 100), rng.uniform(0, 1, 100)):
        values, _ = outputs(data, V, b)
        measured = single_metrics(data, *values, ref, 'full')
        errors.append(abs(measured['P'] - analytic_penalty(V, b)))
    assert max(errors) < 1e-10
    learned = []
    # This analysis can run while the remaining seeds are training. Only finished
    # cases are inspected; rerun after training for the complete comparison.
    for seed in (2001, 2002, 2003):
        dest = out / f'long_source__full__seed{seed}'
        if not (dest / 'result.json').exists(): continue
        r = json.loads((dest / 'result.json').read_text())
        with np.load(dest / 'profiles.npz') as z:
            f = z['w'][-1].astype('float64') * data['p']
        V = r['final']['d_source']; bmin = float(f[32:64].min())
        lower = bmin * max(40 - V, 0) + max(V - 32, 0) ** 2 / 2080
        assert r['final']['P'] >= lower - 1e-4
        learned.append(dict(seed=seed, source_distance=V, expensive_min_flow=bmin,
                            objective_lower_bound=lower, measured_P=r['final']['P'],
                            measured_R=r['final']['R'], measured_S=r['final']['S']))
    result = dict(posthoc=True, neural_training_runs_added=0, objective_space_construction=True,
                  source_distance=40, branch_probability=.5, expensive_flow_threshold=1/130,
                  exact_bad_point=example, maximum_formula_check_error=max(errors), learned_runs=learned)
    (out / 'landscape.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')

    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), layout='constrained')
    V = np.linspace(31, 41, 2001)
    for b, color in [(.5, '#dd851b'), (.02, '#2674d9'), (.005, '#a44d9d'), (0, '#16877a')]:
        axes[0].plot(V, np.maximum(analytic_penalty(V, b), 1e-7), c=color, label=f'Expensive probability b={b:g}')
    axes[0].scatter([40], [2/65], c='#dd851b', s=65, zorder=4)
    axes[0].axvline(32, c='gray', ls=':', lw=1); axes[0].axvline(40, c='gray', ls=':', lw=1)
    axes[0].set_yscale('log'); axes[0].set_ylim(1e-5, 10); axes[0].set_xlim(31, 41)
    axes[0].set_xlabel('Source distance V'); axes[0].set_ylabel('Complete penalty P (D=0)')
    axes[0].set_title('Exact objective on a feasible potential/flow family')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    vx = np.linspace(31, 41, 801); by = np.r_[0, np.geomspace(1e-5, 1, 499)]
    Z = analytic_penalty(vx[None, :], by[:, None])
    mesh = axes[1].pcolormesh(vx, by, np.maximum(Z, 1e-5), norm=LogNorm(1e-5, 10), cmap='viridis', shading='auto', rasterized=True)
    axes[1].plot([40, 40], [1/130, 1], color='white', lw=2, label='Nonglobal local-minimum family')
    axes[1].scatter([32], [0], color='#ff6677', marker='*', s=140, zorder=4, label='Global zero-loss point')
    axes[1].set_yscale('symlog', linthresh=.001); axes[1].set_ylim(-.0001, 1)
    axes[1].set_xlabel('Source distance V'); axes[1].set_ylabel('Expensive-route probability b')
    axes[1].set_title('Flat direction at V=40 until b falls below 1/130')
    axes[1].legend(fontsize=8, loc='upper left'); fig.colorbar(mesh, ax=axes[1], label='P')
    fig.suptitle('Post-hoc objective analysis; no extra neural training and no gate changes', fontsize=13)
    fig.savefig(out / 'landscape.png', dpi=165, bbox_inches='tight')
    fig.savefig(out / 'landscape.pdf', bbox_inches='tight'); plt.close(fig)
    print(json.dumps(dict(example_P=example['P'], example_source_cost=example['source_cost'],
                         flow_threshold=1/130, formula_error=max(errors), learned_runs=learned), indent=2))


if __name__ == '__main__': main()
