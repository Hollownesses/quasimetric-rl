"""Train the two archived QRL budgets on the archived 31/33 successor distribution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.train import REPO, archived_jobs, execute, export_suite
from experiments.qrl_exact_hinge.path_length.train import DEFAULT as SHORT
from experiments.qrl_exact_hinge.successor_weighted.queries import successor_queries
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.runner import verify_case


DEFAULT = SHORT / "qrl_comparison"
CASE = SHORT / "cases/nu"
BUDGETS = {"qrl": .05, "qrl_tight": .0001}


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "PROTOCOL.md").exists():
        shutil.copyfile(DEFAULT / "PROTOCOL.md", root / "PROTOCOL.md")
    short_plan_path = SHORT / "plan.json"
    archived = read_json(short_plan_path)
    assert archived["tau"] == .5 and archived["task"]["arm"] == "cheap"
    for arm, digest in archived["graph"]["cases"].items():
        case = SHORT / "cases" / arm
        verify_case(case)
        assert file_hash(case / "manifest.json") == digest
    raw = LoggedGraph.load(SHORT / "cases/mu/train/log.npz")
    weighted = LoggedGraph.load(CASE / "train/log.npz")
    rebuilt, _, forks = successor_queries(raw, archived["tau"])
    for field, value in vars(rebuilt).items():
        np.testing.assert_array_equal(getattr(weighted, field), value, err_msg=field)
    successors, = forks.values()
    assert (weighted.n, weighted.e, len(successors)) == (64, 65, 2)
    np.testing.assert_allclose(weighted.mu[0, successors], .25 + 1 / 1240, rtol=0., atol=1e-14)

    jobs = archived_jobs(labels=tuple(BUDGETS))
    for job in jobs:
        assert job["method"] == "qrl" and job["config"]["risk_budget"] == BUDGETS[job["label"]]
        job["case"] = os.path.relpath(CASE, root)
    first = torch.load(REPO / jobs[0]["old_path"] / "checkpoint.pt", weights_only=False, map_location="cpu")
    export_suite(root, "qrl", first["metadata"]["source"])
    plan = dict(jobs=jobs, training=archived["training"], sampler_seed=archived["sampler_seed"],
                original_plan_sha256=file_hash(short_plan_path), case_sha256=file_hash(CASE / "manifest.json"),
                protocol_sha256=file_hash(root / "PROTOCOL.md"), source_sha256=file_hash(__file__))
    path = root / "plan.json"
    if path.exists():
        assert object_hash(read_json(path)) == object_hash(plan), "output contains a different training plan"
    else:
        write_json(path, plan)
    return plan


def run(root, workers):
    plan = prepare(root)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda job: execute(root, "train", job), plan["jobs"]))
    updates = sum(read_json(root / job["path"] / "run.json")["steps"] for job in plan["jobs"])
    write_json(root / "matrix.json", dict(plan_sha256=file_hash(root / "plan.json"),
               runs=len(plan["jobs"]), new_updates=updates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root.resolve(), args.workers)
