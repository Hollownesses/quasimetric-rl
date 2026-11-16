"""Read-only audit using explicit query trajectories and interval-union IQE."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import flax.serialization
import jax
import numpy as np
from experiments.neural_two_route.data import CASE_NAMES, problem
from experiments.neural_two_route.model import CONFIG, NeuralGame, cases


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def truth_from_routes(data):
    n = len(data['states']); distances = np.zeros(n); route_edges = []
    for route in (data['upper'], data['lower']):
        edges = [int(np.flatnonzero((data['src'] == s) & (data['dst'] == t))[0]) for s, t in zip(route[:-1], route[1:])]
        remaining = np.cumsum(data['costs'][edges][::-1])[::-1]
        for s, value in zip(route[1:-1], remaining[1:]): distances[s] = value
        route_edges.append(edges)
    route_costs = [float(data['costs'][r].sum()) for r in route_edges]
    distances[0] = min(route_costs)
    return dict(goal_distance=distances, optimal_query_cost=float(distances @ data['mu']),
                cheap_cost=route_costs[0], expensive_cost=route_costs[1], source_gap=route_costs[1] - route_costs[0],
                source_K=float(np.sqrt((1 / data['p'][route_edges[0]]).sum())), route_edges=route_edges)


def independent_metrics(data, outputs, arm):
    w, u, v, edge_distance = [np.atleast_2d(np.asarray(x, dtype='float64')) for x in outputs]
    ref = truth_from_routes(data); src, dst, mu, costs = (data[k] for k in ('src', 'dst', 'mu', 'costs'))
    n, e = len(mu), len(src); t = len(w)
    outgoing_map = np.zeros((n, e)); incoming_map = np.zeros((n, e))
    outgoing_map[src, np.arange(e)] = 1; incoming_map[dst, np.arange(e)] = 1
    f = w * data['p']; outgoing = f @ outgoing_map.T; incoming = f @ incoming_map.T
    residual = mu[None, :-1] - outgoing[:, :-1] + incoming[:, :-1]
    deficit = np.clip(residual, 0, None); D = deficit.sum(axis=1)
    A = costs + v[:, dst] - v[:, src]; positive_A = np.clip(A, 0, None)
    S = np.einsum('ij,ij->i', f, positive_A)
    R = np.maximum(edge_distance - costs, 0) ** 2 @ data['p']; C = f @ costs
    P = S + R + 64 * D
    H = S + R + u @ mu + np.sum(f * (u[:, dst] - u[:, src]), axis=1)
    pi = np.divide(f, outgoing[:, src], out=np.zeros_like(f), where=outgoing[:, src] > 0)
    pi[:, ~data['active']] = 0
    executed = np.zeros_like(f); query_cost = np.zeros(t); source_cost = np.zeros(t)
    proper = np.ones(t, dtype=bool)
    # Independently enumerate each queried state's complete routes. Training
    # diagnostics instead use backward dynamic programming and forward balance.
    for q in np.flatnonzero(mu > 0):
        routes = []
        for edges in ref['route_edges']:
            starts = src[edges]
            if q in starts:
                routes.append(edges[int(np.flatnonzero(starts == q)[0]):])
        hit = np.zeros(t); total_cost = np.zeros(t)
        for route in routes:
            mass = np.ones(t)
            for edge in route:
                mass = mass * pi[:, edge]
                executed[:, edge] += mu[q] * mass
                total_cost += costs[edge] * mass
            hit += mass
        proper &= hit >= 1 - 1e-8
        query_cost += mu[q] * total_cost
        if q == 0: source_cost = total_cost
    cover = np.divide(f, executed, out=np.full_like(f, np.inf), where=executed > 0).min(axis=1)
    cover = np.where(np.isfinite(cover), cover, 0.)
    cheap = pi[:, ref['route_edges'][0][0]]
    absorption = incoming[:, -1]; source_out = outgoing[:, 0]
    decision = proper & (cheap >= .9)
    transport = proper & (D <= .01) & (absorption >= .99) & (source_out >= .99 * mu[0])
    err = np.abs(v - ref['goal_distance']); weighted_error = err @ mu
    tri = np.maximum(v[:, src] - v[:, dst] - edge_distance, 0).max(axis=1)
    if arm == 'full':
        fit = (P <= .01 * ref['optimal_query_cost']) & (weighted_error <= .05 * ref['optimal_query_cost']) & (tri <= 1e-4)
        optimum = 0
    else:
        fit = P <= 1.05 * ref['optimal_query_cost']; optimum = ref['optimal_query_cost']
    bound = S / (np.maximum(np.minimum(cover, 1.), 1e-300) * mu[0]) + ref['source_K'] * np.sqrt(R)
    bound = np.where((cover > 0) & proper, bound, 1e300)
    certificate = proper & (bound <= .1 * ref['source_gap'])
    first_a, first_b = [edges[0] for edges in ref['route_edges']]
    margin = costs[first_b] + v[:, dst[first_b]] - costs[first_a] - v[:, dst[first_a]]
    positive = mu[:-1] > 0
    active = data['active']
    return dict(P=P, H=H, S=S, R=R, D=D, C=C, penalty_excess=P - optimum,
                inner_gap=P - H, absorption=absorption, source_out=source_out, proper=proper,
                cheap_probability=cheap, source_cost=source_cost, source_regret=source_cost - ref['cheap_cost'],
                query_cost=query_cost, query_regret=query_cost - ref['optimal_query_cost'],
                candidate_flow_mass=f.sum(axis=1), executed_flow_mass=executed.sum(axis=1), occupancy_coverage_min=cover,
                positive_source_relative_deficit=(deficit[:, positive] / mu[:-1][positive]).max(axis=1),
                zero_source_deficit=deficit[:, ~positive].sum(axis=1), d_source=v[:, 0], source_distance_error=err[:, 0],
                weighted_distance_error=weighted_error, maximum_distance_error=err.max(axis=1),
                distance_edge_violation=np.maximum(edge_distance - costs, 0).max(axis=1), edge_triangle_violation=tri,
                greedy_cheap_probability=np.where(margin > 1e-6, 1., np.where(margin < -1e-6, 0., .5)), greedy_margin=margin,
                dual_violation=np.maximum(u[:, src[active]] - u[:, dst[active]] - positive_A[:, active], 0).max(axis=1),
                source_regret_bound=bound, decision_pass=decision, transport_pass=transport,
                operational_pass=decision & transport, fit_pass=fit, full_pass=decision & transport & fit,
                certificate_pass=certificate)


def union_distance(z, alpha):
    groups = z.reshape(len(z), -1, CONFIG['dim_per_component']).astype('float64')
    result = np.zeros((len(z), len(z)))
    for s in range(len(z)):
        for t in range(len(z)):
            lengths = []
            for x, y in zip(groups[s], groups[t]):
                intervals = sorted((a, b) for a, b in zip(x, y) if a < b)
                total = 0.; left = right = None
                for a, b in intervals:
                    if left is None: left, right = a, b
                    elif a <= right: right = max(right, b)
                    else: total += right - left; left, right = a, b
                if left is not None: total += right - left
                lengths.append(total)
            result[s, t] = alpha * np.mean(lengths) + (1 - alpha) * np.max(lengths)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('output', type=Path)
    parser.add_argument('--completed-prefix', action='store_true', help='Audit completed runs while training is still in progress.')
    args = parser.parse_args(); out = args.output.resolve()
    manifest = json.loads((out / 'manifest.json').read_text()); assert manifest['config'] == CONFIG
    assert manifest['cases'] == cases()
    for tag, info in manifest['sources'].items():
        assert sha(info['path']) == info['sha256'] == sha(out / 'source' / tag)
    assert sha(out / 'PROTOCOL.md') == manifest['sources']['experiments/neural_two_route/PROTOCOL.md']['sha256']
    identities = json.loads((out / 'input_identity.json').read_text())
    for name in CASE_NAMES:
        assert sha(out / (name + '_input.npz')) == identities[name]
        with np.load(out / (name + '_input.npz')) as z:
            for k, v in problem(name).items(): assert np.array_equal(z[k], v)
        truth = truth_from_routes(problem(name)); saved = json.loads((out / (name + '_reference.json')).read_text())
        for k in ('goal_distance', 'optimal_query_cost', 'cheap_cost', 'expensive_cost', 'source_gap', 'source_K'):
            np.testing.assert_allclose(truth[k], saved[k], atol=1e-10)
    if args.completed_prefix:
        results = dict(completed=False, runs=json.loads((out / 'progress.json').read_text()))
        assert 0 < len(results['runs']) <= len(cases())
        assert [r['spec'] for r in results['runs']] == cases()[:len(results['runs'])]
    else:
        results = json.loads((out / 'results.json').read_text()); assert results['completed']
        assert [r['spec'] for r in results['runs']] == cases()
    cache = {}; verified = []; profile_count = tail_count = 0; max_error = max_iqe_error = 0.
    for r in results['runs']:
        spec = r['spec']; dest = out / spec['id']; key = (spec['problem'], spec['arm'])
        assert json.loads((dest / 'result.json').read_text()) == r
        for name, digest in r['hashes'].items(): assert sha(dest / name) == digest
        if key not in cache: cache[key] = NeuralGame(spec)
        model = cache[key]; data = model.data; template = model.initial(spec['seed'])
        state = flax.serialization.from_bytes(template, (dest / 'checkpoint.msgpack').read_bytes())
        assert int(state['step']) == 60000 and int(state['opt'].count) == 120000
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(state))
        final_outputs = tuple(map(np.asarray, model.outputs(state)))
        history = json.loads((dest / 'history.json').read_text()); assert history[-1] == r['final']
        for name, expected_calls in [('profiles.npz', np.arange(0, 120001, 400)), ('dense_tail.npz', np.arange(108002, 120001, 2))]:
            with np.load(dest / name) as z:
                assert np.array_equal(z['gradient_calls'], expected_calls)
                assert np.array_equal(z['iterations'] * 2, expected_calls)
                arrays = tuple(z[k] for k in ('w', 'u', 'dg', 'de'))
                assert all(np.array_equal(v[-1], f) for v, f in zip(arrays, final_outputs))
                assert all(np.isfinite(v).all() for v in arrays)
                w, u, dg, de = arrays
                assert w.min() >= 0 and u.min() >= 0 and u.max() <= 64
                assert np.all(w[:, ~data['active']] == 0) and np.all(u[:, -1] == 0) and np.all(dg[:, -1] == 0)
                m = independent_metrics(data, arrays, spec['arm'])
                if name == 'profiles.npz':
                    profile_count += len(w)
                    for k, values in m.items():
                        recorded = np.array([h[k] for h in history])
                        if values.dtype == bool: assert np.array_equal(values, recorded), (spec['id'], k)
                        else:
                            err = float(np.max(abs(values - recorded))); max_error = max(max_error, err)
                            np.testing.assert_allclose(values, recorded, atol=1e-7, rtol=1e-10, err_msg=spec['id'] + ':' + k)
                else:
                    tail_count += len(w); t = r['tail']; prange = float(np.ptp(m['P']))
                    assert abs(t['P_range'] - prange) < 1e-7
                    limit = .01 * truth_from_routes(data)['optimal_query_cost']; assert abs(t['P_range_limit'] - limit) < 1e-12
                    for gate in ('decision', 'transport', 'operational', 'fit', 'full', 'certificate'):
                        values = m[gate + '_pass']
                        assert abs(t[gate + '_pass_fraction'] - values.mean()) < 1e-12
                        assert t['stable_' + gate] == bool(values.all() and prange <= limit)
                    for k, field, op in [('P_min', 'P', np.min), ('P_max', 'P', np.max), ('D_max', 'D', np.max),
                                         ('R_max', 'R', np.max), ('S_max', 'S', np.max), ('cheap_probability_min', 'cheap_probability', np.min),
                                         ('source_cost_max', 'source_cost', np.max), ('absorption_min', 'absorption', np.min),
                                         ('coverage_min', 'occupancy_coverage_min', np.min),
                                         ('query_regret_max', 'query_regret', np.max),
                                         ('relative_deficit_max', 'positive_source_relative_deficit', np.max),
                                         ('dual_violation_max', 'dual_violation', np.max),
                                         ('weighted_distance_error_max', 'weighted_distance_error', np.max),
                                         ('source_regret_bound_max', 'source_regret_bound', np.max)]:
                        np.testing.assert_allclose(t[k], op(m[field]), atol=1e-7, rtol=1e-10)
        # A third evaluation route: solve the stopped Markov chain at the endpoint.
        f = np.asarray(final_outputs[0], dtype='float64') * data['p']
        src, dst = data['src'], data['dst']; goal = int(data['goal'])
        outgoing = np.bincount(src, weights=f, minlength=goal + 1)
        pi = np.divide(f, outgoing[src], out=np.zeros_like(f), where=outgoing[src] > 0)
        pi[~data['active']] = 0
        Q = np.zeros((goal, goal)); one_step = np.zeros(goal); to_goal = np.zeros(goal)
        for e in np.flatnonzero(data['active']):
            one_step[src[e]] += pi[e] * data['costs'][e]
            if dst[e] == goal: to_goal[src[e]] += pi[e]
            else: Q[src[e], dst[e]] += pi[e]
        fundamental = np.eye(goal) - Q
        J = np.linalg.solve(fundamental, one_step)
        hitting = np.linalg.solve(fundamental, to_goal)
        visits = np.linalg.solve(fundamental.T, data['mu'][:-1])
        F = np.zeros_like(f); F[data['active']] = visits[src[data['active']]] * pi[data['active']]
        np.testing.assert_allclose(J[0], r['final']['source_cost'], atol=1e-10)
        np.testing.assert_allclose(J @ data['mu'][:-1], r['final']['query_cost'], atol=1e-10)
        np.testing.assert_allclose(F.sum(), r['final']['executed_flow_mass'], atol=1e-10)
        cover = min(f[F > 0] / F[F > 0]) if np.any(F > 0) else 0.
        np.testing.assert_allclose(cover, r['final']['occupancy_coverage_min'], atol=1e-10)
        assert bool(np.all(hitting[data['mu'][:-1] > 0] >= 1 - 1e-8)) == r['final']['proper']
        matrix = np.load(dest / 'distance_matrix.npy')
        assert np.array_equal(matrix, np.asarray(model.distance_matrix(state)))
        md = matrix.astype('float64'); slack = md[:, :, None] + md[None, :, :] - md[:, None, :]
        assert md.min() >= -1e-4 and abs(np.diag(md)).max() <= 1e-4 and slack.min() >= -1e-4
        iqe_error = 0.
        if spec['arm'] == 'full':
            encoded = np.asarray(model.encode(state['p']['d']))
            alpha = 1 / (1 + math.exp(-float(state['p']['d']['alpha']['value'])))
            independent_distance = union_distance(encoded, alpha)
            iqe_error = float(np.max(abs(independent_distance - matrix))); max_iqe_error = max(max_iqe_error, iqe_error)
            np.testing.assert_allclose(independent_distance, matrix, atol=1e-4, rtol=1e-5)
            assert r['parameter_change_l2']['d'] > 0
        verified.append(dict(case=spec['id'], stable_operational=r['tail']['stable_operational'],
                             stable_full=r['tail']['stable_full'], independent_IQE_error=iqe_error))
    audit = dict(passed=True, checkpoint_count=len(verified), profile_count=profile_count,
                 full_experiment_complete=not args.completed_prefix,
                 dense_tail_iterates_verified=tail_count, maximum_metric_difference=max_error,
                 maximum_independent_IQE_difference=max_iqe_error, additional_training_updates=0,
                 final_Markov_linear_solves_verified=len(verified),
                 audit_source_sha256=sha(Path(__file__)), cases=verified)
    (out / ('audit_partial.json' if args.completed_prefix else 'audit.json')).write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'cases'}, indent=2))


if __name__ == '__main__': main()
