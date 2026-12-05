"""Build the native-step graph from replays, then independently score its exact plant goals."""
from collections import deque
from dataclasses import dataclass
import hashlib

import gymnasium as gym
import numpy as np
import ogbench  # Registers the pinned environment.


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(f"{a.dtype.str} {a.shape} ".encode())
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass
class Graph:
    pixels: np.ndarray
    edges: np.ndarray  # source, native action, successor
    groups: np.ndarray
    reach: np.ndarray  # Includes the zero-step path.
    final_goal: int


def replay(cfg, seed):
    """Restart each route at reset. Deduplicate only identical board + cursor states."""
    a, b, redraw = [tuple(cfg[key]) for key in ("fill_a", "fill_b", "redraw")]
    if not (a[0] == b[0] == redraw[0] and len({a, b, redraw}) == 3):
        raise ValueError("The three native y actions require a single column and three distinct rows")
    suffix = list(map(tuple, cfg["suffix"]))
    painted = list(map(tuple, cfg["painted"]))
    between = list(map(tuple, cfg.get("between", [])))
    new_cells = [a, b, *between, *suffix]
    if redraw not in painted or set(painted) & set(new_cells) or len(set(new_cells)) != len(new_cells):
        raise ValueError("Expected two new fills, distinct suffix cells and a previously painted redraw")
    first = [a, *between, b, *suffix]
    second = [b, *between, a, *suffix]
    routes = dict(a=first, b=second, redraw_a=[redraw, *first], redraw_b=[redraw, *second])
    if cfg.get("redraw_switch_column"):
        routes["switch_column"] = [redraw, suffix[0], a, b, *suffix[1:]]
    return collect_routes(cfg, seed, routes, "a")


def collect_routes(cfg, seed, routes, goal_route):
    painted = list(map(tuple, cfg["painted"]))
    ids, pixels, worlds, cursors, cell_sets = {}, [], [], [], []
    traces, edge_set = {}, set()

    def record(env, ob):
        state = env.unwrapped
        cursor = (state._action_step, state._action_elem_id, state._action_x, state._action_y)
        world_id = digest(state._world)
        key = ob.tobytes()
        if key in ids:
            idx = ids[key]
            if world_id != worlds[idx] or cursor != cursors[idx]:
                raise ValueError("Aliased simulator states for the same network observation")
            return idx
        idx = ids[key] = len(pixels)
        pixels.append(ob.copy())
        worlds.append(world_id)
        cursors.append(cursor)
        # Boundary brush cells include immutable wall pixels.
        plant = state.pw.get_bool(state._world, "plant")[0, 0]
        blocks = plant.reshape(8, 4, 8, 4).sum(axis=(1, 3))
        wall = state.pw.get_bool(state._world, "wall")[0, 0]
        capacity = (~wall).reshape(8, 4, 8, 4).sum(axis=(1, 3))
        if np.any((blocks != 0) & (blocks != capacity)):
            raise ValueError("Partial plant block in diagnostic world")
        cell_sets.append(frozenset((int(x), int(y)) for y, x in np.argwhere(blocks)))
        return idx

    for name, route in routes.items():
        np.random.seed(seed)  # Official PWSim draws from NumPy's global RNG.
        env = gym.make(cfg["env_id"], mode="data_collection")
        try:
            ob, _ = env.reset(seed=seed)
            action_count = int(env.action_space.n)

            def stroke(xy):
                for phase in range(3):
                    if env.unwrapped._action_step != phase:
                        raise ValueError("Unexpected native action phase")
                    action = int(env.unwrapped.semantic_action_to_action("plant", *xy))
                    ob, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        raise ValueError("Incomplete diagnostic replay")
                    yield action, ob

            for xy in painted:
                for _, ob in stroke(xy):
                    pass
            nodes, actions = [record(env, ob)], []
            for xy in route:
                for action, ob in stroke(xy):
                    nxt = record(env, ob)
                    actions.append(action)
                    edge_set.add((nodes[-1], action, nxt))
                    nodes.append(nxt)
                if cell_sets[nodes[-1]] != cell_sets[nodes[-4]] | {xy}:
                    raise ValueError("A brush did not add exactly the chosen plant cell")
            traces[name] = dict(nodes=nodes, actions=actions)
        finally:
            env.close()

    def triples(path):
        return set(zip(path["nodes"][:-1], path["actions"], path["nodes"][1:]))

    path_a, path_b = triples(traces["a"]), triples(traces["b"])
    unique_a, unique_b = path_a - path_b, path_b - path_a
    if len(unique_a) != len(unique_b) or not unique_a:
        raise ValueError("Mirror routes must have equally many exclusive edges")
    edges = sorted(edge_set)
    if len({(s, act) for s, act, _ in edges}) != len(edges):
        raise ValueError("Nondeterministic native transition on the replay support")
    groups = np.array(["a" if e in unique_a else "b" if e in unique_b else "common" for e in edges])
    edges = np.asarray(edges, np.int32)
    reach = np.eye(len(pixels), dtype=bool)
    reach[edges[:, 0], edges[:, 2]] = True
    for k in range(len(reach)):
        reach |= reach[:, k, None] & reach[None, k, :]
    final = traces[goal_route]["nodes"][-1]
    graph = Graph(np.stack(pixels), edges, groups, reach, final)
    meta = dict(traces=traces, action_count=action_count, worlds=worlds, cursors=cursors, cells=cell_sets)
    return graph, meta


def edge_weights(graph, cfg, mirror):
    p = cfg["route_weights"]
    return np.where(graph.groups == "common", p["common"],
                    np.where(graph.groups == mirror, p["frequent"], p["rare"])).astype(np.float32)


def shortest_paths(edges, n):
    out = [[] for _ in range(n)]
    for s, _, t in edges:
        out[s].append(t)
    lengths = np.full((n, n), -1, dtype=int)
    for start in range(n):
        lengths[start, start] = 0
        todo = deque([start])
        while todo:
            s = todo.popleft()
            for t in out[s]:
                if lengths[start, t] < 0:
                    lengths[start, t] = lengths[start, s] + 1
                    todo.append(t)
    return lengths


def verify_fixture(graph, meta, cfg):
    """Cross-seed replay, common native fork, replay upper bounds and missing-cell lower bounds."""
    other, replay_meta = replay(cfg, cfg["verification_seed"])
    if (digest(other.pixels, other.edges, other.groups, other.reach) !=
            digest(graph.pixels, graph.edges, graph.groups, graph.reach) or meta != replay_meta):
        raise ValueError("Independent simulator replay changed the fixture")
    paths = meta["traces"]
    nodes = {key: path["nodes"] for key, path in paths.items()}
    start = nodes["a"][2]
    actions = [paths[k]["actions"][2] for k in ("a", "b", "redraw_a")]
    successors = [nodes[k][3] for k in ("a", "b", "redraw_a")]
    r = successors[2]
    merge = 3 * (2 + len(cfg.get("between", [])))
    if not (all(p[:3] == nodes["a"][:3] for p in nodes.values()) and len(set(actions)) == 3
            and len(set(successors)) == 3 and r == nodes["a"][0] and nodes["redraw_b"][3] == r
            and nodes["a"][merge:] == nodes["b"][merge:] and nodes["redraw_a"][3:] == nodes["a"]
            and nodes["redraw_b"][3:] == nodes["b"]):
        raise ValueError("Native successors, redraw loop or merged path disagree")
    if (set(nodes["a"][3:merge]) & set(nodes["b"][3:merge]) or
            ("switch_column" in nodes and (start in nodes["switch_column"][3:]
             or nodes["switch_column"][-1] != graph.final_goal or nodes["switch_column"][3] != r))):
        raise ValueError("Early route merge or invalid alternate redraw continuation")
    for act, t in zip(actions, successors):
        if [start, act, t] not in graph.edges.tolist():
            raise ValueError("Candidate is missing its native action edge")
    lengths = shortest_paths(graph.edges, len(graph.pixels))
    if not np.array_equal(lengths >= 0, graph.reach):
        raise ValueError("Reachability and independent BFS disagree")
    cells = meta["cells"]
    ready = [i for i, c in enumerate(meta["cursors"]) if c[0] == 0]
    # A new plant pixel requires a brush in easy. With a 4x4 grid-aligned
    # brush, k missing interior cells need at least k complete strokes.
    long_pairs = []
    for s in ready:
        for g in ready:
            if not graph.reach[s, g]:
                continue
            ref = 3 * len(cells[g] - cells[s])
            if not cells[s] <= cells[g] or lengths[s, g] != ref:
                raise ValueError("Replay shortest path disagrees with the environment lower bound")
            if ref >= cfg["long_min_native_steps"]:
                long_pairs.append([s, g, ref])
    goals = {}
    for name, k in cfg["goal_suffix_strokes"].items():
        goal_index = merge + 3 * k
        g = nodes["a"][goal_index]
        costs = lengths[successors, g].tolist()
        missing = [len(cells[g] - cells[s]) for s in successors]
        expected = [3 * k_missing for k_missing in missing]
        witness = [goal_index - 3, goal_index - 3, goal_index]
        if costs != expected or costs != witness:
            raise ValueError("The three successor costs failed the exact replay and lower-bound check")
        if name == "long" and costs != cfg.get("expected_long", [21, 21, 24]):
            raise ValueError(f"Long fork remaining times are {costs}")
        goals[name] = dict(node=g, remaining=costs, missing_plant_cells=missing,
                           replay_suffix_steps=witness, graph_shortest_steps=costs)
    weights = {m: edge_weights(graph, cfg, m) for m in ("a", "b")}
    if (min(w.min() for w in weights.values()) <= 0 or weights["a"].sum() != weights["b"].sum()
            or not np.array_equal(weights["a"][graph.groups == "common"], weights["b"][graph.groups == "common"])):
        raise ValueError("Invalid mirror weights")
    return dict(start=start, actions=actions, successors=successors, goals=goals, long_pairs=long_pairs,
                replay_seeds=[cfg["replay_seed"], cfg["verification_seed"]], traces=paths,
                state_world_sha256=meta["worlds"], state_pixel_sha256=[digest(ob) for ob in graph.pixels],
                cursors=meta["cursors"], plant_cells=[sorted(x) for x in cells], action_count=meta["action_count"],
                graph_sha256=digest(graph.pixels, graph.edges, graph.groups, graph.reach),
                counts=dict(states=len(graph.pixels), edges=len(graph.edges), queries=int(graph.reach.sum()-len(graph.reach)),
                            long_pairs=len(long_pairs)), weight_total=int(weights["a"].sum()))
