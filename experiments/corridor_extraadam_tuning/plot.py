"""Show the full search and the locked candidate on fresh initializations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save(fig, out, name):
    for suffix in ('png', 'svg'):
        fig.savefig(out / (name + '.' + suffix))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    result = json.loads((out / 'results.json').read_text())
    runs = result['runs']; selected = result['selected']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 170, 'figure.facecolor': 'white'})
    colors = ['#2563eb', '#d97706', '#0f766e', '#9333ea', '#dc2626']

    screen = [r for r in runs if r['phase'] == 'screen']
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    keys = ['normalized_worst_violation', 'D_max', 'dual_violation_max']
    titles = ['Worst normalized acceptance ratio', 'Tail maximum deficit D', 'Tail maximum dual violation']
    for seed, color in zip((2001, 2002, 2003), colors):
        group = sorted([r for r in screen if r['spec']['seed'] == seed], key=lambda r: r['spec']['lr_u'])
        for ax, key in zip(axs, keys):
            ax.plot([r['spec']['lr_u'] for r in group], [max(r['tail'][key], 1e-9) for r in group],
                    marker='o', color=color, label=f'Seed {seed}')
    for ax, title, limit in zip(axs, titles, (1, .01, .05)):
        ax.set_xscale('log'); ax.set_yscale('log'); ax.axhline(limit, color='black', ls='--', lw=1)
        ax.axvline(3e-4, color='#64748b', ls=':', lw=1); ax.grid(alpha=.2)
        ax.set_xlabel('Dual learning rate'); ax.set_title(title, loc='left', fontsize=11); ax.legend(fontsize=8)
    fig.suptitle('Rate screening: flow lr = 3e-4, 40k gradient calls, every seed shown', fontweight='bold')
    save(fig, out, 'screening')

    refine = [r for r in runs if r['phase'] == 'refine']
    pairs = sorted(set((r['spec']['lr_u'], r['spec']['schedule']) for r in refine))
    fig, ax = plt.subplots(figsize=(11, 4.3), layout='constrained')
    for offset, seed, color in zip((-.2, 0, .2), (2001, 2002, 2003), colors):
        values = []
        for lr, schedule in pairs:
            r = next(r for r in refine if r['spec']['lr_u'] == lr and r['spec']['schedule'] == schedule and r['spec']['seed'] == seed)
            values.append(r['tail']['normalized_worst_violation'])
        ax.bar(np.arange(len(pairs)) + offset, values, width=.19, color=color, label=f'Seed {seed}')
    labels = [f"u lr={lr:g}\n{'Constant' if sch == 'constant' else 'Cosine to 1%'}" for lr, sch in pairs]
    ax.set_xticks(range(len(pairs)), labels); ax.set_yscale('log')
    ax.axhline(1, c='black', ls='--', lw=1, label='Stable acceptance boundary')
    ax.set_ylabel('Worst normalized acceptance ratio (lower is better)')
    ax.grid(axis='y', alpha=.2); ax.legend(fontsize=9)
    ax.set_title('Refinement: identical 120k gradient budgets, all configurations and seeds', fontweight='bold')
    save(fig, out, 'refinement')

    wanted = list(dict.fromkeys([(3e-4, 'constant'), (selected['lr_u'], 'constant'),
                                (selected['lr_u'], 'cosine_40k_100k_floor01')]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for (lr, schedule), color in zip(wanted, colors):
        group = [r for r in refine if r['spec']['lr_u'] == lr and r['spec']['schedule'] == schedule]
        assert len(group) == 3
        histories = [json.loads((out / 'refine' / r['spec']['id'] / 'history.json').read_text()) for r in group]
        x = np.array([h['gradient_calls'] for h in histories[0]])
        label = f"u lr={lr:g}, {'constant' if schedule == 'constant' else 'decay'}"
        for ax, key in zip(axes.ravel(), ('P', 'D', 'dual_violation', 'repaired_dual_bound')):
            values = np.array([[h[key] for h in history] for history in histories])
            if key == 'P':
                values = values - 32
            if key != 'repaired_dual_bound':
                values = np.maximum(values, 1e-9)
            ax.plot(x, np.median(values, axis=0), c=color, label=label)
            ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=.13)
    titles = ['Full penalty P minus 32', 'All-node deficit D', 'Maximum dual violation', 'Repaired feasible dual lower bound']
    for i, (ax, title) in enumerate(zip(axes.ravel(), titles)):
        ax.set_title(title, loc='left', fontweight='bold'); ax.set_xlabel('Full-batch gradient calls')
        ax.axvspan(108000, 120000, color='#94a3b8', alpha=.15); ax.grid(alpha=.2); ax.legend(fontsize=8)
        if i < 3:
            ax.set_yscale('log')
        if i > 0:
            ax.axhline((.01, .05, 30.4)[i - 1], color='black', ls='--', lw=1)
    fig.suptitle('Matched-budget comparison: median and full range of 3 tuning seeds', fontweight='bold')
    save(fig, out, 'comparison')

    validation = [r for r in runs if r['phase'] == 'validation']
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout='constrained')
    axs = axes.ravel()
    for r, color in zip(validation, colors):
        s = r['spec']; label = f"Seed {s['seed']}"
        history = json.loads((out / 'validation' / s['id'] / 'history.json').read_text())
        x = [h['gradient_calls'] for h in history]
        for ax, key in zip(axs[:3], ('P', 'D', 'dual_violation')):
            v = np.array([h[key] for h in history])
            if key == 'P':
                v = v - 32
            ax.plot(x, np.maximum(v, 1e-9), c=color, label=label, lw=1.1)
        with np.load(out / 'validation' / s['id'] / 'profiles.npz') as z:
            axs[3].plot(range(32), z['w'][-1] / 32, c=color, label=label)
            axs[4].plot(range(32), -np.diff(z['u'][-1]), c=color, label=label)
        with np.load(out / 'validation' / s['id'] / 'dense_tail.npz') as z:
            f = z['w'].astype('float64') / 32
            residual = -f + np.c_[np.ones(len(f)), f[:, :-1]]
            penalty = f.sum(axis=1) + 64 * np.maximum(residual, 0).sum(axis=1)
            axs[5].plot(z['gradient_calls'], penalty, c=color, label=label, lw=.7)
    titles = ['Full penalty P minus 32', 'All-node deficit D', 'Maximum dual violation',
              'Final flow on each edge', 'Final potential drop on each edge', 'Every actual iterate in final 10%: P']
    for i, (ax, title) in enumerate(zip(axs, titles)):
        ax.set_title(title, loc='left', fontweight='bold', fontsize=11); ax.grid(alpha=.2); ax.legend(fontsize=7)
        if i < 3:
            ax.set_yscale('log'); ax.axvspan(108000, 120000, color='#94a3b8', alpha=.15)
            ax.set_xlabel('Full-batch gradient calls')
        elif i < 5:
            ax.set_xlabel('Edge index')
        else:
            ax.set_xlabel('Full-batch gradient calls')
    axs[1].axhline(.01, c='black', ls='--', lw=1); axs[2].axhline(.05, c='black', ls='--', lw=1)
    axs[3].axhline(1, c='black', ls='--', lw=1); axs[4].axhline(1, c='black', ls='--', lw=1)
    axs[4].axhline(1.05, c='#b91c1c', ls=':', lw=1); axs[5].axhline(32, c='black', ls='--', lw=1)
    flow_stable = sum(r['tail']['transport_pass_fraction'] == 1 and r['tail']['P_range'] <= .32 for r in validation)
    fig.suptitle(f"Locked candidate: w lr=3e-4, u lr={selected['lr_u']:g}, {selected['schedule']}\n"
                 f"Fresh initializations: stable flow {flow_stable}/5; stable flow + dual {result['validation_stable_seeds']}/5", fontweight='bold')
    save(fig, out, 'validation')
    print('Saved screening, refinement, comparison, validation (PNG/SVG).')


if __name__ == '__main__':
    main()
