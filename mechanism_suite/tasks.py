"""Unit-cost, fully supported long-route generators and immutable case artifacts."""
from pathlib import Path

import numpy as np

from .data import LoggedGraph
from .io import file_hash, object_hash, write_json


ARMS = ("cheap", "balanced", "expensive")
FAMILIES = ("two_route", "shared_suffix")


def generate(nodes=256, family="two_route", arm="cheap", seed=0, gap=2,
             source_mass=0.05, uniform_mass=0.10, risk_frequency_ratio=1.0):
    if family not in FAMILIES or arm not in ARMS:
        raise ValueError("unknown family or query intervention")
    if not 0 < source_mass < 1 or not 0 < uniform_mass < 1 - source_mass:
        raise ValueError("positive source, uniform and background query masses required")
    if nodes < 8 or gap < 1 or risk_frequency_ratio <= 0:
        raise ValueError("invalid task size, gap or risk frequency")
    tail = 0 if family == "two_route" else 2 * (nodes // 8)
    if (nodes - tail - gap) % 2:
        raise ValueError("nodes - shared_tail - gap must be even")
    la = (nodes - tail - gap) // 2
    lb = la + gap
    if la < 2:
        raise ValueError("both branches need an interior state")
    join = la + lb - 1
    upper = [0, *range(1, la), join]
    lower = [0, *range(la, join), join]
    trunk = [join, *range(join + 1, nodes)]
    goal = nodes - 1
    src = np.array(upper[:-1] + lower[:-1] + trunk[:-1] + [goal], dtype=np.int64)
    dst = np.array(upper[1:] + lower[1:] + trunk[1:] + [0], dtype=np.int64)
    states = np.zeros((nodes, 2), dtype=np.float64)
    end_x = 0.75 if tail else 1.0
    for branch, sign in ((upper, 1), (lower, -1)):
        t = np.linspace(0, 1, len(branch))
        states[branch] = np.column_stack((end_x * t, sign * 0.4 * np.sin(np.pi * t)))
    if tail:
        states[trunk, 0] = np.linspace(end_x, 1.0, len(trunk))
        states[trunk, 1] = 0
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    states = (states - [0.5, 0]) @ rotation
    actions = states[dst] - states[src]
    actions /= np.linalg.norm(actions, axis=1, keepdims=True)
    # Randomize state IDs without changing observations, routes or intervention matching.
    permutation = rng.permutation(nodes)
    observations = np.empty_like(states)
    observations[permutation] = states
    anchor_fraction = rng.uniform(0.4, 0.6)
    anchors = [branch[max(1, min(len(branch) - 2, int(anchor_fraction * (len(branch) - 1))))]
               for branch in (upper, lower)]
    mu = np.zeros(nodes)
    mu[1:goal] = uniform_mass / (nodes - 2)
    mu[0] = source_mass
    background = 1 - source_mass - uniform_mass
    share = {"cheap": 1., "balanced": .5, "expensive": 0.}[arm]
    mu[anchors[0]] += background * share
    mu[anchors[1]] += background * (1 - share)
    permuted_mu = np.empty_like(mu)
    permuted_mu[permutation] = mu
    edges = len(src)
    p_risk = np.ones(edges)
    p_risk[1:la] *= risk_frequency_ratio
    p_risk /= p_risk.sum()
    graph = LoggedGraph(observations, permutation[src], permutation[dst], actions,
                        np.ones(edges), np.full(edges, 1 / edges), p_risk,
                        np.array([permutation[goal]]), permuted_mu[None, :], np.ones(1)).validate()
    structure = dict(family=family, arm=arm, seed=seed, nodes=nodes, goal=int(permutation[goal]),
                     source=int(permutation[0]), branch_edges=[list(range(la)), list(range(la, la + lb))],
                     trunk_edges=list(range(la + lb, edges - 1)), return_edge=edges - 1,
                     branch_lengths=[la, lb], shared_tail=tail, true_cost_gap=gap,
                     probe_edges=[0, la], anchors=permutation[anchors].tolist(),
                     source_mass=source_mass, uniform_mass=uniform_mass,
                     risk_frequency_ratio=risk_frequency_ratio)
    return graph, structure


def prepare_case(output, task_config, risk_budgets=(0.05, 0.0001)):
    graph, structure = generate(**task_config)
    return write_case(output, task_config, graph, structure, risk_budgets)


def write_case(output, task_config, graph, structure, risk_budgets=(0.05, 0.0001)):
    """Write a generated graph or a logged-query intervention with its own references."""
    from .references import reference
    risk_budgets = list(risk_budgets)
    if not risk_budgets or any(not np.isfinite(b) or b < 0 for b in risk_budgets):
        raise ValueError("at least one finite nonnegative reference budget is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "train").mkdir()
    (output / "evaluation").mkdir()
    graph.save(output / "train/log.npz")
    # Exact finite-log known-measure protocol: logs are weighted records, not iid unique samples.
    references = {str(float(budget)): reference(graph, structure, float(budget)) for budget in risk_budgets}
    write_json(output / "evaluation/structure.json", structure)
    write_json(output / "evaluation/references.json", references)
    evaluation = dict(goal_index=0, probes=[dict(state=structure["source"], weight=1.0)],
                      horizon=4 * graph.n, tie_tolerance=1e-7,
                      corrected_bad_probability=0.1,
                      evaluation_distribution="fixed probe source; uniform nonterminal secondary")
    write_json(output / "evaluation/protocol.json", evaluation)
    artifacts = {str(p.relative_to(output)): file_hash(p) for p in sorted(output.rglob("*")) if p.is_file()}
    manifest = dict(schema_version=1, protocol="finite_log_known_measures_v1", task_config=task_config,
                    task_id=object_hash(task_config)[:16], train_file="train/log.npz", artifacts=artifacts,
                    oracle_training_labels=False, support="all environment edges; data optimum equals environment optimum",
                    policy_information="enumerated logged one-step successors", push="linear",
                    observations="shared continuous features; randomly rotated layout and permuted IDs",
                    pair_note="same seed shares topology and edge draws; query draws change with intervention")
    write_json(output / "manifest.json", manifest)
    return manifest
