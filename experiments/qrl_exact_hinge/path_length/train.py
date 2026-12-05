"""Train original and fork-successor-weighted B on the 31/33 cheap graph."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.train import (
    CHEAP, REPO, SEEDS, archived_jobs, execute, export_suite,
)
from experiments.qrl_exact_hinge.successor_weighted import queries
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.runner import verify_case
from mechanism_suite.tasks import prepare_case, write_case


DEFAULT = CHEAP.parent / "short_path_64_cheap_successor_weighted"
LONG_WEIGHTED = CHEAP.parent / "long_path_256_successor_weighted"
TASK = REPO / "configs/mechanism_suite/tasks/two_route_31_33_cheap.json"
ARMS = ("mu", "nu")


def prepare_cases(root, task, tau):
    base, weighted = (root / "cases" / arm for arm in ARMS)
    base.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base.parent) as tmp:
        staged = Path(tmp) / "case"
        if not base.exists():
            prepare_case(staged, task)
            staged.rename(base)
        assert verify_case(base)["task_config"] == task
        raw = LoggedGraph.load(base / "train/log.npz")
        changed, r, forks = queries.successor_queries(raw, tau)
        changed.validate()
        weighted_task = dict(task, successor_mix=tau)
        if not weighted.exists():
            structure = read_json(base / "evaluation/structure.json")
            write_case(staged, weighted_task, changed, structure)
            staged.rename(weighted)
        assert verify_case(weighted)["task_config"] == weighted_task
        saved = LoggedGraph.load(weighted / "train/log.npz")
        for field, value in vars(changed).items():
            np.testing.assert_array_equal(getattr(saved, field), value)
    return dict(forks=forks, r=r, cases={arm: file_hash(root / "cases" / arm / "manifest.json") for arm in ARMS})


def run(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "PROTOCOL.md").exists():
        shutil.copyfile(DEFAULT / "PROTOCOL.md", root / "PROTOCOL.md")
    archive = read_json(LONG_WEIGHTED / "plan.json")
    assert archive["schedule"] == "fast_hold" and tuple(archive["seeds"]) == SEEDS
    assert archive["tau"] == .5 and archive["method_config"]["gamma"] == 1. and archive["method_config"]["rho"] == 0.
    assert file_hash(queries.__file__) == archive["query_source_sha256"]
    task = read_json(TASK)
    graph = prepare_cases(root, task, archive["tau"])
    controls = archived_jobs(labels=("exact_hinge",))
    saved = torch.load(REPO / controls[0]["old_path"] / "checkpoint.pt", map_location="cpu", weights_only=False)
    export_suite(root, "exact_hinge", saved["metadata"]["source"])
    jobs = []
    for control in controls:
        assert control["config"] == archive["method_config"]
        for arm in ARMS:
            jobs.append(dict(control, label=arm, path=f"runs/{arm}_s{control['seed']}", case=f"cases/{arm}"))
    plan = dict(task=task, graph=graph, tau=archive["tau"], schedule=archive["schedule"], training=archive["training"],
                sampler_seed=archive["sampler_seed"], jobs=jobs, old_plan_sha256=file_hash(LONG_WEIGHTED / "plan.json"),
                query_source_sha256=archive["query_source_sha256"], protocol_sha256=file_hash(root / "PROTOCOL.md"))
    path = root / "plan.json"
    if path.exists():
        assert object_hash(read_json(path)) == object_hash(plan), "existing output has a different training plan"
    else:
        write_json(path, plan)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda job: execute(root, "train", job), jobs))
    updates = sum(read_json(root / j["path"] / "run.json")["steps"] for j in jobs)
    write_json(root / "matrix.json", dict(plan_sha256=file_hash(path), runs=len(jobs), new_updates=updates))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root.resolve(), args.workers)
