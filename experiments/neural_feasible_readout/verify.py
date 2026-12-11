"""Numerical checks of the readout/envelope design; no environment training.

Includes one fixed-initialization, nine-state neural/Adam illustration. Shortest
paths are computed only after fitting, for independent evaluation. The loss and
LP never receive those paths, path lengths, or action preferences.
"""
import argparse
import json
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from experiments.neural_feasible_readout.core import solve_readout, price_sampling


EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 6), (2, 6), (3, 4),
                  (4, 5), (5, 1), (6, 7), (7, 8), (8, 0)])
QUERIES = np.column_stack((np.arange(8), np.full(8, 8)))
N, K, P, H = 9, 8, 4, 8.
MU = np.full(len(QUERIES), 1 / len(QUERIES))


def potentials(params):
    hidden, head, bias = params
    return jax.nn.sigmoid(jnp.tanh(hidden) @ head + bias).reshape(N, K, P)


def features(params, pairs):
    z = potentials(params)
    return jax.nn.relu(jnp.max(z[pairs[:, 0]] - z[pairs[:, 1]], axis=-1))


def matrices(params):
    return np.asarray(features(params, EDGES)), np.asarray(features(params, QUERIES))


def master(params, rows=None):
    a, q = matrices(params)
    return solve_readout(a, q, np.ones(len(a)), MU, H, rows)


def loss(params, weights, prices):
    d_query = features(params, QUERIES) @ weights
    d_edge = features(params, EDGES) @ weights
    return (jnp.dot(prices, d_edge) - jnp.dot(jnp.asarray(MU), d_query)) / (H * (1 + prices.sum()))


def main():
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    params = (jax.random.normal(keys[0], (N, 16)) * .4,
              jax.random.normal(keys[1], (16, K*P)) * .3,
              jax.random.normal(keys[2], (K*P,)) * .05)
    start = master(params)

    # Envelope derivative of the *re-solved* LP versus its price formula.
    grad = jax.grad(loss)(params, jnp.asarray(start.weights), jnp.asarray(start.prices))
    direction = jax.tree_util.tree_map(lambda x: np.ones_like(x), params)
    norm = np.sqrt(sum(np.sum(x*x) for x in jax.tree_util.tree_leaves(direction)))
    direction = jax.tree_util.tree_map(lambda x: x/norm, direction)
    predicted = -H*(1+start.prices.sum()) * sum(float(jnp.sum(x*y)) for x, y in zip(grad, direction))
    finite = []
    for step in (1e-4, 1e-5, 1e-6):
        plus = jax.tree_util.tree_map(lambda x, v: x+step*v, params, direction)
        minus = jax.tree_util.tree_map(lambda x, v: x-step*v, params, direction)
        observed = (master(plus).objective-master(minus).objective)/(2*step)
        finite.append(dict(step=step, derivative=observed, error=abs(observed-predicted)))
    assert min(x['error'] for x in finite) < 1e-6

    # Importance sampling identity, exact enumeration (not a Monte Carlo claim).
    a, q = matrices(params)
    sampling = []
    for mix in (0., .1, .5):
        r, ratio = price_sampling(start.prices, mix)
        expected = (r*ratio) @ a
        error = float(np.max(np.abs(expected - start.prices @ a)))
        slope = ratio.max()*start.weights.sum()/(H*(1+start.prices.sum())*256)
        bound = 1/((1-mix)*256)
        assert error < 1e-12 and slope <= bound+1e-12
        sampling.append(dict(exploration=mix, identity_error=error,
                             normalized_per_draw_l1_slope=slope, bound=bound))
    # Reweighting or duplicating logged records does not enter the master problem.
    duplicated = solve_readout(np.repeat(a, [1, 7, 1, 2, 1, 3, 1, 1, 1, 1, 1], axis=0),
                               q, np.ones(20), MU, H)
    assert abs(start.objective-duplicated.objective) < 1e-8

    optimizer = optax.adam(.02)
    state = optimizer.init(params)

    @jax.jit
    def propose(p, opt_state, w, lam):
        def update(_, carry):
            pp, ss = carry
            gg = jax.grad(loss)(pp, w, lam)
            uu, ss = optimizer.update(gg, ss, pp)
            return optax.apply_updates(pp, uu), ss
        return jax.lax.fori_loop(0, 4, update, (p, opt_state))

    readout = start
    trace = []
    accepted = 0
    for iteration in range(64):
        proposal, proposed_state = propose(params, state, jnp.asarray(readout.weights), jnp.asarray(readout.prices))
        chosen = None
        # A small line search controls network/LP changes. Full readout and
        # all-edge checks precede every publication. Adam states roll back on
        # complete rejection; the old model remains the deployed model.
        for fraction in (1., .5, .25, .125):
            candidate = jax.tree_util.tree_map(lambda old, new: old+fraction*(new-old), params, proposal)
            candidate_readout = master(candidate, readout.active_rows)
            if candidate_readout.objective > readout.objective + 1e-9:
                chosen = candidate, candidate_readout, fraction
                break
        if chosen is not None:
            params, readout, fraction = chosen
            state = proposed_state
            accepted += 1
        else:
            fraction = 0.
        trace.append(dict(iteration=iteration, objective=readout.objective,
                          accepted_fraction=fraction, max_edge_ratio=readout.max_edge_ratio,
                          readout_gap=readout.dual_objective-readout.objective))
    assert accepted > 0 and readout.objective > start.objective
    assert np.min(np.diff([start.objective]+[x['objective'] for x in trace])) >= -1e-12

    # Feature weights equal to zero suppress their envelope gradients. Train a
    # new feature on *reduced cost*, without multiplying by its current weight.
    # This checks the representation-expansion part of the proposed algorithm.
    base_readout = readout
    all_pairs = np.array([(s, g) for s in range(N) for g in range(N)])
    atoms = np.asarray(features(params, all_pairs)).reshape(N, N, K)
    base_d = atoms @ readout.weights
    pricing_optimizer = optax.adam(.03)

    def candidate_values(pp):
        hidden, head, bias = pp
        z = jax.nn.sigmoid(jnp.tanh(hidden) @ head + bias)
        return jax.nn.relu(jnp.max(z[:, None]-z[None, :], axis=-1))

    @jax.jit
    def train_candidate(key, prices):
        k1, k2 = jax.random.split(key)
        pp = (jax.random.normal(k1, (N, 16))*.3,
              jax.random.normal(k2, (16, P))*.25, jnp.zeros(P))
        def pricing_loss(pp):
            hh = candidate_values(pp)
            return (jnp.dot(prices, hh[EDGES[:, 0], EDGES[:, 1]])
                    -jnp.dot(jnp.asarray(MU), hh[QUERIES[:, 0], QUERIES[:, 1]]))/(1+prices.sum())
        def update(_, carry):
            pp, ss = carry
            uu, ss = pricing_optimizer.update(jax.grad(pricing_loss)(pp), ss, pp)
            return optax.apply_updates(pp, uu), ss
        pp, _ = jax.lax.fori_loop(0, 128, update, (pp, pricing_optimizer.init(pp)))
        return candidate_values(pp)

    price_trace = []
    for iteration in range(24):
        proposals = [np.asarray(train_candidate(jax.random.fold_in(jax.random.PRNGKey(1), 3*iteration+j),
                                                jnp.asarray(readout.prices))) for j in range(3)]
        gains = [float(MU@h[QUERIES[:, 0], QUERIES[:, 1]]
                       -readout.prices@h[EDGES[:, 0], EDGES[:, 1]]-readout.budget_price) for h in proposals]
        best = int(np.argmax(gains))
        row = dict(iteration=iteration, best_reduced_cost=gains[best], before=readout.objective)
        if gains[best] <= 1e-7:
            row.update(after=readout.objective, stop="no positive neural proposal found, not a global certificate")
            price_trace.append(row)
            break
        atoms = np.concatenate((atoms, proposals[best][..., None]), axis=-1)
        readout = solve_readout(atoms[EDGES[:, 0], EDGES[:, 1]], atoms[QUERIES[:, 0], QUERIES[:, 1]],
                               np.ones(len(EDGES)), MU, H, readout.active_rows)
        assert readout.objective >= row['before']-1e-9
        row.update(after=readout.objective, max_edge_ratio=readout.max_edge_ratio)
        price_trace.append(row)

    # All reference shortest-path computation begins here, after model fitting.
    graph = csr_matrix((np.ones(len(EDGES)), (EDGES[:, 0], EDGES[:, 1])), shape=(N, N))
    reference = shortest_path(graph, directed=True)
    d = atoms @ readout.weights
    triangle = max(float(d[i, k]-d[i, j]-d[j, k]) for i in range(N) for j in range(N) for k in range(N))
    target = reference[QUERIES[:, 0], QUERIES[:, 1]]
    predictions = d[QUERIES[:, 0], QUERIES[:, 1]]
    mae = float(MU @ np.abs(predictions-target))
    gap = float(MU @ target-readout.objective)
    assert triangle < 1e-10 and np.max(d-reference) < 1e-9 and abs(gap-mae) < 1e-9

    # Ideal representability check, separate from the neural optimization run.
    ideal = np.minimum(reference, H)/H
    def ideal_features(pairs):
        return np.maximum(0, (ideal[pairs[:, 0]]-ideal[pairs[:, 1]]).max(axis=1))[:, None]
    certified = solve_readout(ideal_features(EDGES), ideal_features(QUERIES),
                             np.ones(len(EDGES)), MU, H)
    assert abs(certified.objective - MU@target) < 1e-9

    # A perfect critic does not make fixed-temperature, behavior-weighted AWR
    # greedy. Costs differ by one but the optimal logged action has mass .01.
    behavior = np.array([.01, .99])
    optimal_costs = np.array([2., 3.])
    awr = behavior * np.exp(-3*(optimal_costs-optimal_costs.min()))
    awr /= awr.sum()
    assert awr.argmax() != optimal_costs.argmin()
    edge_advantage = d[EDGES[:, 0], 8]-d[EDGES[:, 1], 8]
    assert edge_advantage.max() <= 1 + 1e-9
    output = dict(
        scope="one nine-state neural illustration and algebra checks; no OGBench training/evaluation",
        envelope=dict(predicted_derivative=predicted, differences=finite),
        sampling=sampling, duplication_objective_error=abs(start.objective-duplicated.objective),
        neural=dict(seed=0, adam_proposed_updates=64*4, accepted_blocks=accepted,
                    initial_objective=start.objective, readout_only_objective=base_readout.objective,
                    readout_only_weighted_mae=float(MU@np.abs(base_d[QUERIES[:, 0], QUERIES[:, 1]]-target)),
                    readout_only_successor_distances=base_d[[1, 2, 3], 8].tolist(),
                    final_objective=readout.objective,
                    true_query_mean=float(MU@target), weighted_mae=mae, objective_gap=gap,
                    triangle_max=triangle, max_edge_ratio=readout.max_edge_ratio,
                    successor_distances=d[[1, 2, 3], 8].tolist(),
                    true_successor_distances=reference[[1, 2, 3], 8].tolist(), history=trace),
        pricing=dict(adam_proposed_updates=128*3*len(price_trace), final_feature_count=atoms.shape[-1],
                     history=price_trace, scope="candidate initializations within one run, not independent benchmark seeds"),
        ideal_dictionary=dict(objective=certified.objective, max_error=float(abs(certified.objective-MU@target))),
        actor=dict(exact_critic_awr_probabilities=awr.tolist(),
                   max_logged_advantage=float(edge_advantage.max()),
                   theoretical_unit_cost_weight_cap=float(np.exp(3.))))
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    output['neural'].pop('history')
    output['pricing'].pop('history')
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
