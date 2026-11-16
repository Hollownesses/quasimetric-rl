"""Scientific figures from all frozen runs, with no checkpoint selection."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from experiments.neural_two_route.data import CASE_NAMES, problem
from experiments.neural_two_route.evaluate import reference

NAMES = dict(six_cheap_background='6 nodes: cheap-side queries',
             six_expensive_background='6 nodes: expensive-side queries',
             long_source='64 nodes: source-only query')
COLORS = {2001: '#2674d9', 2002: '#dd851b', 2003: '#16877a'}


def save(fig, out, name):
    fig.savefig(out / (name + '.png'), dpi=165, bbox_inches='tight')
    fig.savefig(out / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def style(ax):
    ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    results = json.loads((out / 'results.json').read_text()); assert results['completed']
    rows = results['runs']; full = [r for r in rows if r['spec']['arm'] == 'full']
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 3.7), layout='constrained')
    for ax, name in zip(axes, CASE_NAMES):
        data = problem(name); xy = data['states']; ref = reference(data)
        for branch, color in zip((data['upper'], data['lower']), ('#16877a', '#dd851b')):
            ax.plot(xy[branch, 0], xy[branch, 1], c=color, lw=2)
            for a, b in zip(branch[:-1], branch[1:]):
                if len(xy) == 6:
                    ax.annotate('', xy[b], xy[a], arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
        ax.scatter(xy[:, 0], xy[:, 1], s=20 + 330 * data['mu'], c='#2674d9', zorder=3)
        ax.scatter([1], [0], marker='*', s=200, c='#323e4b', zorder=4)
        if len(xy) == 6:
            for node, (x, y) in enumerate(xy):
                label = f'{node}: mu={data["mu"][node]:.2f}' if node != int(data['goal']) else 'goal'
                ax.text(x, y + (.045 if y >= 0 else -.065), label, ha='center', fontsize=9)
        else:
            ax.text(0, .04, 'source: mu=1', ha='left'); ax.text(1, .04, 'goal', ha='right')
            ax.text(.5, .24, '32 steps / cost 32', ha='center', color='#16877a')
            ax.text(.5, -.27, '32 steps / cost 40', ha='center', color='#dd851b')
        ax.set_title(NAMES[name]); ax.set_xlim(-.12, 1.12); ax.set_ylim(-.36, .36)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f'Route costs {ref["cheap_cost"]:g} / {ref["expensive_cost"]:g}; C*={ref["optimal_query_cost"]:g}')
        ax.spines[:].set_visible(False)
    fig.suptitle('Logged two-route problems; goal resets are logged but not executed', fontsize=14)
    save(fig, out, 'design')

    fig, axes = plt.subplots(3, 4, figsize=(17, 10.2), layout='constrained')
    metrics = [('cheap_probability', 'Cheap-route probability', .9, False),
               ('D', 'All-node deficit D', .01, True),
               ('P', 'Complete penalty P / C*', .01, True),
               ('weighted_distance_error', 'Query distance error / C*', .05, True)]
    for i, name in enumerate(CASE_NAMES):
        ref = reference(problem(name)); cstar = ref['optimal_query_cost']
        for r in full:
            if r['spec']['problem'] != name: continue
            h = json.loads((out / r['spec']['id'] / 'history.json').read_text())
            x = np.array([v['gradient_calls'] for v in h]) / 1000
            for j, (metric, _, _, log) in enumerate(metrics):
                y = np.array([v[metric] for v in h]); y /= cstar if j in (2, 3) else 1.
                if log: y = np.maximum(y, 1e-8)
                axes[i, j].plot(x, y, c=COLORS[r['spec']['seed']], lw=1.35, label=f'Seed {r["spec"]["seed"]}')
        for j, (_, title, limit, log) in enumerate(metrics):
            ax = axes[i, j]; ax.axhline(limit, c='black', lw=1, ls='--')
            ax.axvspan(108, 120, color='#687991', alpha=.1)
            if log: ax.set_yscale('log')
            else: ax.set_ylim(-.03, 1.03)
            ax.set_xlim(0, 120); style(ax)
            if i == 0: ax.set_title(title)
            if j == 0: ax.set_ylabel(NAMES[name])
            if i == 2: ax.set_xlabel('Joint gradient calls (thousands)')
    axes[0, 0].legend(loc='lower right', fontsize=8)
    fig.suptitle('Full neural d / w / u training: every seed, fixed 120k-call endpoint', fontsize=15)
    save(fig, out, 'full_learning')

    fig, axes = plt.subplots(3, 2, figsize=(10.5, 9.5), layout='constrained')
    for i, name in enumerate(CASE_NAMES):
        for r in rows:
            if r['spec']['problem'] != name: continue
            x = (0 if r['spec']['arm'] == 'fixed_zero' else 1) + .09 * (r['spec']['seed'] - 2002)
            for j, key in enumerate(('cheap_probability', 'D')):
                value = r['final'][key]
                axes[i, j].scatter(x, max(value, 1e-8) if j else value, color=COLORS[r['spec']['seed']], s=65, zorder=3)
        for j, ax in enumerate(axes[i]):
            ax.set_xticks([0, 1], ['Fixed d=0', 'Full neural d/w/u']); ax.set_xlim(-.4, 1.4); style(ax)
            if i == 0: ax.set_title('Cheap-route probability' if j == 0 else 'All-node deficit D')
            ax.axhline(.9 if j == 0 else .01, c='black', lw=1, ls='--')
            if j == 0: ax.set_ylim(-.03, 1.05); ax.set_ylabel(NAMES[name])
            else: ax.set_yscale('log'); ax.set_ylim(5e-9, max(2, ax.get_ylim()[1]))
    handles = [Line2D([], [], color=c, marker='o', ls='', label=f'Seed {s}') for s, c in COLORS.items()]
    axes[0, 0].legend(handles=handles, fontsize=8, loc='lower left')
    fig.suptitle('Paired endpoints: route choice and flow feasibility are separate readouts', fontsize=14)
    save(fig, out, 'paired_endpoints')

    fig, axes = plt.subplots(3, 2, figsize=(12.5, 9.5), layout='constrained')
    for i, name in enumerate(CASE_NAMES):
        for r in full:
            if r['spec']['problem'] != name: continue
            dest = out / r['spec']['id']; color = COLORS[r['spec']['seed']]
            h = json.loads((dest / 'history.json').read_text()); x = np.array([v['gradient_calls'] for v in h]) / 1000
            axes[i, 0].plot(x, [v['P'] for v in h], color=color, lw=1.4)
            axes[i, 0].plot(x, [v['H'] for v in h], color=color, lw=1.1, ls='--', alpha=.7)
            with np.load(dest / 'profiles.npz') as z:
                axes[i, 1].plot(x, np.maximum(z['u'][:, :-1].max(axis=1), 1e-12), color=color, lw=1.4)
        for j, ax in enumerate(axes[i]):
            ax.axvspan(108, 120, color='#687991', alpha=.1); ax.set_xlim(0, 120); style(ax)
            if i == 2: ax.set_xlabel('Joint gradient calls (thousands)')
            if j == 0: ax.set_yscale('symlog', linthresh=1e-5); ax.set_ylabel(NAMES[name])
            else: ax.set_yscale('log')
    axes[0, 0].set_title('P (solid) and current saddle value H (dashed)')
    axes[0, 1].set_title('Maximum nonterminal multiplier u')
    axes[0, 1].legend(handles=handles, fontsize=8)
    fig.suptitle('Full neural optimization diagnostics; endpoint inference, not a causal ablation', fontsize=14)
    save(fig, out, 'inner_gap')

    fig, axes = plt.subplots(3, 3, figsize=(14.5, 10), layout='constrained')
    for i, name in enumerate(CASE_NAMES):
        data = problem(name); L = int(data['branch_length'])
        for j, seed in enumerate(COLORS):
            r = next(r for r in full if r['spec']['problem'] == name and r['spec']['seed'] == seed)
            with np.load(out / r['spec']['id'] / 'profiles.npz') as z: f = z['w'][-1].astype('float64') * data['p']
            outgoing = np.bincount(data['src'], weights=f, minlength=len(data['mu']))
            pi = np.divide(f, outgoing[data['src']], out=np.zeros_like(f), where=outgoing[data['src']] > 0)
            visits = data['mu'].copy(); F = np.zeros_like(f)
            for s in range(int(data['goal'])):
                for e in np.flatnonzero(data['src'] == s):
                    F[e] = visits[s] * pi[e]; visits[data['dst'][e]] += F[e]
            ax = axes[i, j]
            for indices, color, label in [(slice(0, L), '#16877a', 'Cheap'), (slice(L, 2 * L), '#dd851b', 'Expensive')]:
                ax.plot(np.arange(1, L + 1), np.maximum(f[indices], 1e-9), c=color, label=label + ' candidate')
                ax.plot(np.arange(1, L + 1), np.maximum(F[indices], 1e-9), c=color, ls='--', label=label + ' executed')
            ax.set_yscale('log'); style(ax)
            ax.set_title(f'Seed {seed}: D={r["final"]["D"]:.3g}')
            if j == 0: ax.set_ylabel(NAMES[name] + '\nEdge flow')
            if i == 2: ax.set_xlabel('Position along route')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('Final full-model candidate flow and exact executed occupancy', fontsize=14)
    save(fig, out, 'final_flow_profiles')
    print('Wrote five PNG/PDF figures from all 18 runs.')


if __name__ == '__main__': main()
