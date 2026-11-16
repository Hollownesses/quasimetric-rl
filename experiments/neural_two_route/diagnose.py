"""Post-hoc endpoint diagnostics; does not change parameters or selection gates."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import flax.serialization
import jax
import numpy as np
from experiments.neural_two_route.data import incidence
from experiments.neural_two_route.model import NeuralGame
from experiments.neural_two_route.evaluate import reference


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    out = parser.parse_args().output.resolve()
    results = json.loads((out / 'results.json').read_text()); assert results['completed']
    summaries = []; nodes = []; edges = []; cache = {}
    for r in results['runs']:
        spec = r['spec']; dest = out / spec['id']; key = (spec['problem'], spec['arm'])
        if key not in cache: cache[key] = NeuralGame(spec)
        model = cache[key]; data = model.data; ref = reference(data)
        state = flax.serialization.from_bytes(model.initial(spec['seed']), (dest / 'checkpoint.msgpack').read_bytes())
        w, u, dg, de = [np.asarray(x, dtype='float64') for x in model.outputs(state)]
        f = w * data['p']; balance = incidence(data) @ f
        residual = data['mu'] - balance; residual[-1] = 0
        src, dst = data['src'], data['dst']; n = len(data['states'])
        outgoing = np.bincount(src, weights=f, minlength=n)
        incoming = np.bincount(dst, weights=f, minlength=n)
        pi = np.divide(f, outgoing[src], out=np.zeros_like(f), where=outgoing[src] > 0)
        visits = data['mu'].copy(); F = np.zeros_like(f)
        for s in range(n - 1):
            for e in np.flatnonzero((src == s) & data['active']):
                F[e] = visits[s] * pi[e]; visits[dst[e]] += F[e]
        A = data['costs'] + dg[dst] - dg[src]
        flow_coefficient = np.maximum(A, 0) + u[dst] - u[src]
        # Derivatives with respect to scalar raw network outputs, not parameters.
        raw_w_gradient = data['p'] * flow_coefficient * (-np.expm1(-w)) * data['active']
        raw_u_gradient = residual * u * (1 - u / 64)
        grad = model.operator(state['p'])
        norms = {k: float(np.sqrt(sum(np.sum(np.asarray(v, dtype='float64') ** 2)
                                      for v in jax.tree_util.tree_leaves(g)))) for k, g in grad.items()}
        deficit_nodes = np.flatnonzero(residual > 1e-8)
        end = r['final']; pos = residual > 0
        L = int(data['branch_length']); violation = np.maximum(de - data['costs'], 0)
        risk_by_route = {label: float(np.sum(data['p'][part] * violation[part] ** 2))
                         for label, part in [('cheap', slice(0, L)), ('expensive', slice(L, 2 * L)), ('reset', slice(2 * L, None))]}
        history = json.loads((dest / 'history.json').read_text())
        with np.load(dest / 'profiles.npz') as profile:
            low_u = np.flatnonzero(profile['u'][:, :-1].max(axis=1) < 1e-5)
        first_low_u = None
        if len(low_u):
            first_low_u = {k: history[int(low_u[0])][k]
                           for k in ('gradient_calls', 'D', 'P', 'cheap_probability')}
        summaries.append(dict(case=spec['id'], parameter_gradient_norms=norms,
                              nonterminal_u_min=float(u[:-1].min()), nonterminal_u_max=float(u[:-1].max()),
                              deficit_nodes=deficit_nodes.tolist(), source_out_over_mu=float(outgoing[0] / data['mu'][0]),
                              deficit_penalty_fraction=float(64 * end['D'] / end['P']) if end['P'] > 0 else 0.,
                              remainder_penalty_fraction=float(end['S'] / end['P']) if end['P'] > 0 else 0.,
                              risk_penalty_fraction=float(end['R'] / end['P']) if end['P'] > 0 else 0.,
                              risk_by_route=risk_by_route,
                              cheap_path_positive_distance_violation_sum=float(violation[:L].sum()),
                              source_distance_overestimate=float(max(dg[0] - ref['cheap_cost'], 0)),
                              u_weighted_positive_deficit=float(u[pos] @ residual[pos]),
                              raw_u_gradient_abs_max=float(abs(raw_u_gradient).max()),
                              raw_w_gradient_abs_max=float(abs(raw_w_gradient).max()),
                              first_logged_all_u_below_1e_minus_5=first_low_u,
                              occupancy_coverage_min=end['occupancy_coverage_min'], inner_gap=end['inner_gap']))
        for s in range(n):
            nodes.append(dict(case=spec['id'], node=s, query_mass=float(data['mu'][s]),
                              outgoing=float(outgoing[s]), incoming=float(incoming[s]),
                              residual=float(residual[s]), positive_deficit=float(max(0, residual[s])),
                              u=float(u[s]), raw_u_gradient=float(raw_u_gradient[s]),
                              distance=float(dg[s]), reference_distance=float(ref['goal_distance'][s])))
        for e in range(len(src)):
            edges.append(dict(case=spec['id'], edge=e, source=int(src[e]), target=int(dst[e]),
                              cost=float(data['costs'][e]), candidate_flow=float(f[e]), executed_flow=float(F[e]),
                              probability=float(pi[e]), bellman_remainder=float(A[e]),
                              edge_distance=float(de[e]), positive_distance_violation=float(max(0, de[e] - data['costs'][e])),
                              flow_coefficient=float(flow_coefficient[e]), raw_w_gradient=float(raw_w_gradient[e])))
    for name, rows in [('node_diagnostics.csv', nodes), ('edge_diagnostics.csv', edges)]:
        with (out / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / 'diagnostics.json').write_text(json.dumps(dict(posthoc=True, additional_training_updates=0,
          raw_gradients_are_output_derivatives=True, cases=summaries), indent=2, allow_nan=False) + '\n')
    for row in summaries:
        if '__full__' in row['case']:
            print(row['case'], 'u_max', row['nonterminal_u_max'], 'deficits', row['deficit_nodes'],
                  'grad_u', row['parameter_gradient_norms']['u'], 'coverage', row['occupancy_coverage_min'])


if __name__ == '__main__': main()
