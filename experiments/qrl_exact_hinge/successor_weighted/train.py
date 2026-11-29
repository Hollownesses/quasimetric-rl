"""Run five fixed-schedule exact-hinge jobs using the archived IQE and sampler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.data import LoggedGraph, Sampler
from mechanism_suite.io import file_hash, read_json, write_json


REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "results/qrl_exact_hinge_20261129/long_path_256"
DEFAULT = BASE.parent / "long_path_256_successor_weighted"
SEEDS = (2001, 2004, 2005, 2006, 2007)
METHOD = "exact_hinge"
MODULE = "experiments.qrl_exact_hinge.successor_weighted.train"


def worker(root, seed):
    import torch
    from experiments.suite_calibrated_max.audit import network_hash
    from mechanism_suite.methods import create_method
    from mechanism_suite.plugins import exact_hinge
    from mechanism_suite.runner import _checkpoint, source_manifest

    # The subprocess loads the same suite files as the five archived controls.
    if (BASE / "source") not in Path(exact_hinge.__file__).resolve().parents:
        raise RuntimeError("worker must use the archived B training package")
    plan = read_json(root / "plan.json")
    settings = plan["training"]
    torch.set_num_threads(settings["threads"])
    torch.use_deterministic_algorithms(True)
    data = LoggedGraph.load(BASE / "case/train/log.npz")
    weighted, _, _ = successor_queries(data, plan["tau"])
    method = create_method(METHOD, data, plan["method_config"], seed)
    sampler = Sampler(weighted, plan["sampler_seed"], settings["sampling"])
    path = root / "runs" / f"nu_s{seed}"
    path.mkdir(parents=True, exist_ok=False)
    metadata = dict(method=METHOD, seed=seed, sampler_seed=plan["sampler_seed"], method_config=plan["method_config"],
                    settings=settings, plan_sha256=file_hash(root / "plan.json"), source=source_manifest(METHOD),
                    initial_sha256=network_hash(method), training_query="nu", tau=plan["tau"])
    started = time.monotonic()
    with (path / "history.jsonl").open("w") as log:
        for step in range(1, settings["steps"] + 1):
            metrics = method.update(sampler.sample(settings["batch_size"]))
            if step == 1 or step % settings["checkpoint_every"] == 0:
                elapsed = time.monotonic() - started
                log.write(json.dumps(dict(step=step, elapsed_seconds=elapsed, **metrics), allow_nan=False) + "\n")
                log.flush()
                _checkpoint(path / "checkpoint.pt", method, sampler, metadata, elapsed, step)
    method.finalize(data)
    elapsed = time.monotonic() - started
    _checkpoint(path / "checkpoint.pt", method, sampler, metadata, elapsed, method.steps)
    write_json(path / "run.json", dict(**metadata, status="completed", steps=method.steps, seconds=elapsed,
               edge_hash=sampler.edge_hash, query_hash=sampler.query_hash, samples=sampler.samples,
               data_access=method.data_access(), checkpoint_sha256=file_hash(path / "checkpoint.pt")))
    print(f"Completed seed {seed}: {method.steps} updates", flush=True)


def run(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "plan.json").exists():
        raise FileExistsError("training plan already exists at " + str(root))
    if root != DEFAULT:
        shutil.copy2(DEFAULT / "PROTOCOL.md", root / "PROTOCOL.md")
    previous = read_json(BASE / "plan.json")
    selected = read_json(BASE / "selection.json")["selected"]
    assert selected["candidate"] == "fast_hold" and tuple(previous["seeds"]) == SEEDS
    assert (selected["config"]["gamma"], selected["config"]["rho"]) == (1., 0.)
    log = BASE / "case/train/log.npz"
    data = LoggedGraph.load(log)
    weighted, r, forks = successor_queries(data)
    children, = forks.values()
    assert (data.n, data.e, len(children)) == (256, 257, 2)
    np.testing.assert_allclose(weighted.mu[0, children], .25 + .5 / 2540, atol=1e-14, rtol=0.)
    np.savez(root / "query_measures.npz", mu=data.mu, r=r, nu=weighted.mu)
    plan = dict(tau=.5, seeds=SEEDS, method_config=selected["config"], schedule=selected["candidate"],
                sampler_seed=previous["sampler_seed"], training=previous["training"], train_log_sha256=file_hash(log),
                baseline_selection_sha256=file_hash(BASE / "selection.json"), protocol_sha256=file_hash(root / "PROTOCOL.md"),
                query_measures_sha256=file_hash(root / "query_measures.npz"), forks=forks,
                train_source_sha256=file_hash(__file__), query_source_sha256=file_hash(Path(__file__).with_name("queries.py")))
    write_json(root / "plan.json", plan)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

    def launch(seed):
        cmd = [sys.executable, "-m", MODULE, "--root", str(root), "--seed", str(seed)]
        subprocess.run(cmd, cwd=BASE / "source", env=env, check=True, timeout=previous["training"]["wall_seconds"] + 30)
        return dict(seed=seed, path=f"runs/nu_s{seed}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = list(pool.map(launch, SEEDS))
    write_json(root / "matrix.json", dict(runs=jobs, plan_sha256=file_hash(root / "plan.json"),
               updates=sum(read_json(root / j["path"] / "run.json")["steps"] for j in jobs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seed is None:
        run(args.root.resolve(), args.workers)
    else:
        worker(args.root.resolve(), args.seed)
