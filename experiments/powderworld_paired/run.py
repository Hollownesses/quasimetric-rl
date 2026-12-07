"""Run from the repository root with the pinned OGBench Python environment."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

from runtime import HERE, prepare


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    import sys
    if sys.argv[1:2] == ["round3"]:
        import runpy
        third = HERE / "round3"
        sys.argv.pop(1)
        sys.path.insert(0, str(third))
        runpy.run_path(str(third / "run.py"), run_name="__main__")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "run", "report", "verify"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="Common update budget for a new main run")
    parser.add_argument("--phase", choices=("all","initial","continuation"), default="all",
                        help="Round 2 training stage")
    parser.add_argument("--play-data", type=Path, help="Official full NPZ or its exact 800 KiB suffix")
    parser.add_argument("--workers", type=int, default=2, help="Independent round 2 training processes")
    parser.add_argument("--case", action="append", help="Run a selected round 2 layout from the frozen manifest")
    args = parser.parse_args()
    round2_directory = (args.out / "round2_manifest.json").is_file()
    if args.config is None:
        args.config = HERE / ("round2.json" if round2_directory else "config.json")
    commit = prepare()
    requested = json.loads(args.config.read_text())
    if requested.get("design", requested).get("round") == 2:
        from round2 import run_round2
        run_round2(args, commit)
        return
    if round2_directory:
        parser.error("This directory belongs to the second round. Use its configuration or a fresh output directory.")
    import jax
    import numpy as np
    from fixture import digest, edge_weights, replay, verify_fixture
    from training import METHODS, endpoint, initialize, schedule, training_weights, tree_digest, update

    out = args.out
    if args.command in ("report", "verify"):
        from evaluate import verify_results
        verify_results(out, write_report=args.command == "report")
        return
    out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(args.config.read_text())
    smoke = args.command == "smoke"
    warmup = cfg["smoke_warmup_updates"] if smoke else 1
    steps = warmup + cfg["smoke_timed_updates"] if smoke else (
        args.steps if args.steps is not None else cfg.get("updates"))
    if steps is None or steps < 1:
        parser.error("Set a positive common --steps budget after the timing smoke test")
    graph, meta = replay(cfg, cfg["replay_seed"])
    truth = verify_fixture(graph, meta, cfg)
    queries, actor_goals = schedule(graph, cfg, steps)
    template = initialize(graph, meta["action_count"], cfg)
    init_sha = tree_digest(template.network.params)
    optim_sha = tree_digest(template.network.opt_state)
    batches_sha = digest(queries, actor_goals)
    print(f"{len(graph.edges)} edges, {len(graph.pixels)} pixel states, batch tape {batches_sha[:12]}", flush=True)
    pixels, edges = jax.device_put((graph.pixels, graph.edges))
    provenance = dict(ogbench_commit=commit, python=platform.python_version(), device=str(jax.devices()[0]),
                      packages={p: version(p) for p in ("gymnasium", "numpy", "jax", "jaxlib", "flax", "optax", "distrax")})
    signature = dict(steps=steps, init_sha256=init_sha, optimizer_init_sha256=optim_sha,
                     batches_sha256=batches_sha, graph_sha256=truth["graph_sha256"])
    config = dict(settings=cfg, methods=list(METHODS), mirrors=["a", "b"], **signature, **provenance)
    if not smoke:
        config_path = out / "run_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("This directory contains a different run. Use a fresh --out directory.")
        write_json(config_path, config)
        write_json(out / "fixture.json", truth)
        np.savez_compressed(out / "graph.npz", pixels=graph.pixels, edges=graph.edges, groups=graph.groups,
                            reach=graph.reach, final_goal=graph.final_goal,
                            weights_a=edge_weights(graph, cfg, "a"), weights_b=edge_weights(graph, cfg, "b"))
        np.savez_compressed(out / "schedule.npz", queries=queries, actor_goals=actor_goals)
        (out / "endpoints").mkdir(exist_ok=True)
    timings = {}
    for idx, method in enumerate(METHODS):
        for mirror in (("a",) if smoke else ("a", "b")):
            tag = f"{method}_{mirror}"
            dest = out / "endpoints" / f"{tag}.npz"
            if not smoke and dest.exists():
                with np.load(dest) as f:
                    if json.loads(str(f["metadata"]))["signature"] != signature:
                        raise ValueError(f"Endpoint {tag} belongs to a different run")
                print(f"{tag} already completed", flush=True)
                continue
            p, actor_p = jax.device_put(training_weights(graph, cfg, mirror))
            agent = template
            start = perf_counter()
            for i, (q, ag) in enumerate(zip(queries, actor_goals)):
                agent, loss = update(agent, pixels, edges, p, actor_p, idx, q, ag)
                if i+1 == warmup or (i + 1) % 64 == 0 or i == steps - 1:
                    jax.block_until_ready((agent.network.params, loss))
                    if not np.isfinite(float(loss)):
                        raise FloatingPointError(f"Nonfinite loss in {tag} at update {i+1}")
                    if i+1 == warmup:
                        after_warmup = perf_counter()
                    if not smoke and (i + 1) % 128 == 0:
                        print(f"{tag} {i+1}/{steps}", flush=True)
            end = perf_counter()
            timing = dict(warmup_updates=warmup, warmup_s=after_warmup-start, subsequent_updates=steps-warmup,
                          subsequent_seconds=end-after_warmup, total_s=end-start)
            timings[tag] = timing
            print(f"{tag} {steps} updates, {end-start:.2f}s, timed {(end-after_warmup)/max(steps-warmup,1):.4f}s/update", flush=True)
            if smoke:
                continue
            # Evaluation reads the oracle only after the final parameter update.
            goal_ids = np.array([g["node"] for g in truth["goals"].values()], dtype=np.int32)
            raw, delivered, scale, lam, probs = jax.device_get(endpoint(
                agent, pixels, edges, p, idx, truth["start"], goal_ids))
            count = int(agent.network.opt_state[0].count)
            if count != steps or int(agent.network.step) != steps+1:
                raise ValueError("Unexpected Adam update count")
            record = dict(signature=signature, method=method, mirror=mirror, adam_steps=count, timing=timing,
                          critic_sha256=tree_digest(agent.network.params["modules_value"]),
                          actor_sha256=tree_digest(agent.network.params["modules_actor"]))
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, metadata=json.dumps(record), raw=raw, delivered=delivered,
                                    scale=scale, lam=lam, actor_probs=probs)
            os.replace(tmp, dest)
    if smoke:
        write_json(out / "smoke.json", dict(**config, timings=timings))
    else:
        from evaluate import verify_results
        verify_results(out, write_report=True)


if __name__ == "__main__":
    main()
