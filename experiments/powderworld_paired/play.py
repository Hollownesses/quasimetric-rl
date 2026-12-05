"""Reconstruct the official fork and count native edges in all logged plant prefixes."""
import hashlib
import io
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile

import gymnasium as gym
import numpy as np

from fixture import collect_routes, digest, shortest_paths


def read_log(spec, out, given=None):
    local = out / "source/play-tail.bin"
    dst = Path(given) if given else local
    if dst.is_file():
        with dst.open("rb") as f:
            if dst.stat().st_size not in (spec["archive_bytes"], spec["tail_bytes"]):
                raise ValueError("Unexpected training archive or tail size")
            f.seek(-spec["tail_bytes"], 2)
            data = f.read()
    else:
        if given:
            raise FileNotFoundError(dst)
        request = Request(spec["url"], headers={"Range": f"bytes=-{spec['tail_bytes']}"})
        with urlopen(request, timeout=60) as response:
            n, size = spec["tail_bytes"], spec["archive_bytes"]
            if response.status != 206 or response.headers["Content-Range"] != f"bytes {size-n}-{size-1}/{size}":
                raise ValueError("Official server did not return the requested byte range")
            data = response.read(n+1)
    if hashlib.sha256(data).hexdigest() != spec["tail_sha256"]:
        raise ValueError("Incorrect official archive suffix")
    if not local.is_file():
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(local)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        # zipfile checks both members' original CRCs and adjusts the header offsets to the suffix.
        arrays = [np.load(io.BytesIO(archive.read(k+".npy")), allow_pickle=False) for k in ("actions", "terminals")]
        crcs = {k: f"{archive.getinfo(k+'.npy').CRC:08x}" for k in ("actions", "terminals")}
    actions, terminals = arrays
    if actions.shape != terminals.shape or actions.ndim != 1 or not terminals[-1] or not np.isin(terminals, (0, 1)).all():
        raise ValueError("Malformed action or terminal member")
    ends = np.flatnonzero(terminals) + 1
    return actions, ends, dict(member_crc32=crcs, episode_count=len(ends), action_count=len(actions),
                               actions_sha256=digest(actions), terminals_sha256=digest(terminals), **spec)


def logged_routes(actions, ends, spec):
    routes = {}
    for name, episode in spec["episodes"].items():
        start = int(ends[episode-2]) if episode > 1 else 0
        length = 30 if name == "logged" else 6
        triples = actions[start:int(ends[episode-1])][:length].reshape(-1, 3)
        if len(triples)*3 != length or np.any(triples[:, 0] != 0):
            raise ValueError(f"Invalid logged plant prefix in episode {episode}")
        routes[name] = [tuple(map(int, xy)) for xy in triples[:, 1:]]
    ref = list(map(tuple, spec["logged_coordinates"]))
    if routes["logged"] != ref or routes["b"] != ref[:2] or routes["a"] != ref[:2][::-1]:
        raise ValueError("Logged coordinates or fork ordering differ")
    return routes


def count_prefixes(cfg, graph, actions, ends, routes):
    ids = {ob.tobytes(): i for i, ob in enumerate(graph.pixels)}
    edge_id = {tuple(e): i for i, e in enumerate(graph.edges.tolist())}
    counts = np.zeros(len(edge_id), dtype=np.int32)
    hits = {key: [] for key in ("first_a", "first_b", "order_a", "order_b")}
    total = 0
    env = gym.make(cfg["env_id"], mode="data_collection", max_episode_steps=int(np.diff(np.r_[0, ends]).max()))
    np.random.seed(cfg["replay_seed"])
    try:
        for ep, (lo, hi) in enumerate(zip(np.r_[0, ends[:-1]], ends), 1):
            ob, _ = env.reset(seed=cfg["replay_seed"])
            prev = ids.get(ob.tobytes())
            prefix = []
            for i, value in enumerate(actions[lo:hi]):
                act = int(value)
                if i % 3 == 0 and act != 0:
                    break
                ob, _, _, _, _ = env.step(act)
                nxt = ids.get(ob.tobytes())
                index = edge_id.get((prev, act, nxt))
                if index is not None:
                    counts[index] += 1
                total += 1
                prev = nxt
                if i < 6:
                    prefix.append(act)
            for name in ("a", "b"):
                native = [v for x, y in routes[name] for v in (0, x, y)]
                if prefix[:3] == native[:3]:
                    hits["first_"+name].append(ep)
                if prefix[:6] == native:
                    hits["order_"+name].append(ep)
    finally:
        env.close()
    if [len(hits[k]) for k in ("first_a", "first_b", "order_a", "order_b")] != [6,4,1,2] or np.any(counts < 1):
        raise ValueError(f"Unexpected prefix counts or unsupported edge: {hits}")
    return counts, dict(episode_hits=hits, plant_prefix_native_actions=total, support_hits=int(counts.sum()))


def verify_prefix_counts(actions, ends, graph, truth, expected):
    """Independent recount from logged brush phases and sets of painted cells."""
    state_ids = {}
    for i, (cells, cursor) in enumerate(zip(truth["plant_cells"], truth["cursors"])):
        state_ids[(frozenset(map(tuple, cells)), cursor[0], cursor[2])] = i
    if len(state_ids) != len(graph.pixels):
        raise ValueError("Plant cells and cursor do not identify the official replay states")
    indices = {tuple(edge): i for i, edge in enumerate(graph.edges)}
    counts = np.zeros_like(expected)
    for start, end in zip(np.r_[0, ends[:-1]], ends):
        log = actions[start:end]
        cells = frozenset()
        for j in range(0, len(log), 3):
            stroke = log[j:j+3].tolist()
            if stroke[0] != 0:
                break
            states = [(cells, 0, None), (cells, 1, None)]
            if len(stroke) >= 2:
                states.append((cells, 2, stroke[1]))
            if len(stroke) == 3:
                cells = cells | {(stroke[1], stroke[2])}
                states.append((cells, 0, None))
            for before, action, after in zip(states, stroke, states[1:]):
                index = indices.get((state_ids.get(before), action, state_ids.get(after)))
                if index is not None:
                    counts[index] += 1
    np.testing.assert_array_equal(counts, expected)


def play_fixture(cfg, actions, ends, spec):
    routes = logged_routes(actions, ends, spec)
    cfg = {**cfg, "painted": []}
    graph, meta = collect_routes(cfg, cfg["replay_seed"], routes, "logged")
    g2, m2 = collect_routes(cfg, cfg["verification_seed"], routes, "logged")
    identity = digest(graph.pixels, graph.edges, graph.groups, graph.reach)
    if identity != digest(g2.pixels, g2.edges, g2.groups, g2.reach) or meta != m2:
        raise ValueError("Official replay state differed across simulator seeds")
    nodes = {k: v["nodes"] for k, v in meta["traces"].items()}
    fork = nodes["a"][2]
    succ = [nodes["a"][3], nodes["b"][3]]
    goal = graph.final_goal
    if not (nodes["a"][:3] == nodes["b"][:3] == nodes["logged"][:3] and not meta["cells"][fork]
            and nodes["a"][6] == nodes["b"][6] == nodes["logged"][6]
            and nodes["logged"][15] == nodes["logged"][18] and meta["cursors"][goal][0] == 0):
        raise ValueError("Official fork, merge, redraw or goal phase mismatch")
    # Independently execute both stitched witnesses without adding their edges to the training support.
    suffix = routes["logged"][2:5] + routes["logged"][6:]
    witnesses = {k: routes[k] + suffix for k in ("a", "b")}
    wg, wm = collect_routes(cfg, cfg["verification_seed"], witnesses, "a")
    idx = {ob.tobytes(): i for i, ob in enumerate(graph.pixels)}
    support = set(map(tuple, graph.edges.tolist()))
    verified = {}
    for key, trace in wm["traces"].items():
        ids = [idx[wg.pixels[i].tobytes()] for i in trace["nodes"]]
        route_edges = set(zip(ids[:-1], trace["actions"], ids[1:]))
        if (ids[-1] != goal or ids[3] != succ[("a","b").index(key)] or not route_edges <= support
                or len(ids[3:])-1 != 24 or wm["worlds"][trace["nodes"][-1]] != meta["worlds"][goal]):
            raise ValueError("Shortest stitched witness failed")
        verified[key] = dict(nodes=ids, actions=trace["actions"], steps_after_first=len(ids)-4)
    lengths = shortest_paths(graph.edges, len(graph.pixels))
    missing = [len(meta["cells"][goal] - meta["cells"][s]) for s in succ]
    if lengths[succ, goal].tolist() != [24,24] or missing != [8,8]:
        raise ValueError("Official missing-cell lower bound and shortest witnesses disagree")
    counts, count_info = count_prefixes(cfg, graph, actions, ends, routes)
    fork_actions = [meta["traces"][k]["actions"][2] for k in ("a", "b")]
    first_counts = [int(counts[np.flatnonzero((graph.edges == [fork,a,s]).all(axis=1)).item()]) for a,s in zip(fork_actions,succ)]
    if first_counts != [6,4]:
        raise ValueError(f"Unexpected native first-edge counts {first_counts}")
    truth = dict(start=fork, actions=fork_actions, successors=succ, goals={"long": dict(node=goal, remaining=[24,24])},
                 long_pairs=[[s,goal,24] for s in succ], missing_plant_cells=missing, native_first_counts=first_counts,
                 witnesses=verified, replay_seeds=[cfg["replay_seed"],cfg["verification_seed"]],
                 graph_sha256=identity, traces=meta["traces"], state_world_sha256=meta["worlds"],
                 state_pixel_sha256=[digest(ob) for ob in graph.pixels], cursors=meta["cursors"],
                 plant_cells=[sorted(c) for c in meta["cells"]], action_count=meta["action_count"],
                 logged_redraw_nodes=nodes["logged"][15:19], **count_info)
    return graph, truth, {"natural": counts}
