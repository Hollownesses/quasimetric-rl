"""Read-only empirical log operators, shared by precheck and endpoint audit."""
import numpy as np
from experiments.ogbench_superflow.fixed_goal.settings import CONFIG, TRAIN_REL


def read_log(raw):
    with np.load(raw/TRAIN_REL) as d:
        obs, act, terminal = (d[k] for k in ('observations', 'actions', 'terminals'))
    valid = np.flatnonzero(~terminal)
    assert terminal[-1] and len(valid) == 1000000
    assert np.isfinite(obs).all() and np.isfinite(act).all()
    return obs, act, terminal, valid


def cell_ids(obs):
    # Original PointMaze medium: unit=4, x/y offset=4, row=y/column=x.
    return np.floor((obs[:, ::-1]+6.)/4.).astype(np.int32)


def state_index(obs):
    return np.unique(obs, axis=0, return_inverse=True)


def balance(obs, valid, weights, sources, mu, goal, index=None):
    """Exact full-log empirical divergence with duplicate physical states merged."""
    states, inverse = state_index(obs) if index is None else index
    f = np.asarray(weights, np.float64)/len(valid)
    query = np.bincount(inverse[sources], weights=mu, minlength=len(states))
    net = (np.bincount(inverse[valid], weights=f, minlength=len(states))
           - np.bincount(inverse[valid+1], weights=f, minlength=len(states)))
    live = np.linalg.norm(states-goal, axis=1)>CONFIG['goal_radius']
    residual = np.where(live, query-net, 0.)
    positive = np.maximum(residual, 0.)
    absorbed = float(np.sum(f[np.linalg.norm(obs[valid+1]-goal, axis=1)<=CONFIG['goal_radius']]))
    emitted = float(np.sum(f[np.linalg.norm(obs[valid]-goal, axis=1)<=CONFIG['goal_radius']]))
    return dict(source_deficit=float(positive[query>0].sum()),
                nonsource_deficit=float(positive[query==0].sum()),
                total_deficit=float(positive.sum()), signed_deficit=float(residual.sum()),
                balance_max_error=float(np.abs(residual).max()),
                balance_l1_error=float(np.abs(residual).sum()),
                absorption_mass=absorbed, absorption_over_demand=absorbed/float(mu.sum()),
                goal_outflow=emitted, query_mass=float(mu.sum()),
                unique_states=len(states), source_states=int(np.sum(query>0))), (states, query, net)


def flow_stats(w):
    w = np.asarray(w, np.float64)
    second = float(np.mean(w*w))
    return dict(mean=float(w.mean()), maximum=float(w.max()), minimum=float(w.min()),
                p50=float(np.quantile(w,.5)), p90=float(np.quantile(w,.9)),
                p99=float(np.quantile(w,.99)), p999=float(np.quantile(w,.999)),
                second_moment=second, positive_fraction=float(np.mean(w>0)),
                effective_sample_fraction=float(w.mean()**2/second) if second else 0.)
