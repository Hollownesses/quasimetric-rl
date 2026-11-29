"""Log-only construction of the single-goal fork-successor query distribution."""
from dataclasses import replace

import numpy as np


def successor_queries(data, tau=.5):
    goal, = data.goals
    if not 0. <= tau <= 1.:
        raise ValueError("tau must be in [0, 1]")
    forks = {}
    for state in np.unique(data.src):
        if state != goal:
            children = np.unique(data.dst[data.src == state])
            if len(children) >= 2:
                forks[int(state)] = children
    if not forks:
        raise ValueError("no nonterminal state has two distinct logged successors")
    r = np.zeros_like(data.mu)
    for children in forks.values():
        r[0, children] += 1. / (len(forks) * len(children))
    return replace(data, mu=(1. - tau) * data.mu + tau * r), r, forks
