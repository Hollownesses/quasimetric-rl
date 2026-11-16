"""Finite logged two-route problems; no optimization oracle or policy labels."""
import numpy as np


CASE_NAMES = ('six_cheap_background', 'six_expensive_background', 'long_source')


def problem(name):
    if name not in CASE_NAMES:
        raise ValueError(name)
    length = 32 if name == 'long_source' else 3
    n = 2 * length
    goal = n - 1
    upper = [0, *range(1, length), goal]
    lower = [0, *range(length, goal), goal]
    states = np.zeros((n, 2), dtype='float32')
    for branch, sign in ((upper, 1), (lower, -1)):
        for i, node in enumerate(branch):
            states[node] = (i / length, sign * .2 * np.sin(np.pi * i / length))
    states[goal] = (1., 0.)
    src = np.array(upper[:-1] + lower[:-1] + [goal])
    dst = np.array(upper[1:] + lower[1:] + [0])
    costs = np.ones(2 * length + 1)
    if length == 3:
        costs[2 * length - 1] = 1.25
    else:
        costs[length:2 * length] = 1.25
    # The logged reset edge constrains d but carries zero stopped-goal flow.
    active = src != goal
    p = np.full(len(src), 1 / len(src))
    mu = np.zeros(n)
    if length == 3:
        mu[:-1] = .01; mu[0] = .05
        mu[upper[-2] if name == 'six_cheap_background' else lower[-2]] = .92
    else:
        mu[0] = 1.
    actions = length * (states[dst] - states[src])
    return dict(states=states, actions=actions.astype('float32'), src=src, dst=dst,
                costs=costs, p=p, mu=mu, active=active, goal=np.array(goal),
                upper=np.array(upper), lower=np.array(lower),
                branch_length=np.array(length))


def incidence(data):
    n = len(data['states']); e = len(data['src'])
    matrix = np.zeros((n, e))
    matrix[data['src'], np.arange(e)] += 1
    matrix[data['dst'], np.arange(e)] -= 1
    return matrix
