"""Run the balanced and fork-successor query intervention with the archived learners."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from experiments.qrl_exact_hinge.balanced.train import (
    CHEAP, DEFAULT as BALANCED, REPO, REVISIONS, archived_jobs, comparison_case, execute, export_suite,
)
from experiments.qrl_exact_hinge.successor_weighted import queries
from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.references import reference
from mechanism_suite.runner import verify_case
from mechanism_suite.tasks import generate


DEFAULT = CHEAP.parent / "long_path_256_balanced_successor_weighted"
CHEAP_SUCCESSOR = CHEAP.parent / "long_path_256_successor_weighted"
TAU = .5


def combine(cheap, balanced, structure):
    data, r, forks = queries.successor_queries(balanced, TAU)
    masses = comparison_case(cheap, balanced, structure)
    successors, = forks.values()
    np.testing.assert_array_equal(successors, np.sort(masses["successors"]))
    np.testing.assert_array_equal(data.mu > 0., balanced.mu > 0.)
    np.testing.assert_allclose(data.mu.sum(), 1., rtol=0., atol=1e-14)
    anchors = masses["anchors"]
    base = masses["successor_mass"]
    np.testing.assert_allclose(data.mu[0, anchors], .5 * (.425 + base), rtol=0., atol=1e-14)
    np.testing.assert_allclose(data.mu[0, successors], .25 + .5 * base, rtol=0., atol=1e-14)
    return data.validate(), dict(**masses, forks=forks, successor_distribution=r,
                                 combined_anchors=data.mu[0, anchors], combined_successors=data.mu[0, successors])


def prepare_case(root):
    baseline = BALANCED / "case"
    manifest = verify_case(baseline)
    task = manifest["task_config"]
    assert task["arm"] == "balanced"
    direct, structure = generate(**task)
    assert (direct.n, direct.e) == (256, 257)
    assert structure == read_json(baseline / "evaluation/structure.json")
    balanced = LoggedGraph.load(baseline / "train/log.npz")
    for name, field in vars(direct).items():
        np.testing.assert_array_equal(getattr(balanced, name), field, err_msg=name)
    cheap = LoggedGraph.load(CHEAP / "case/train/log.npz")
    data, masses = combine(cheap, balanced, structure)

    case = root / "case"
    config = dict(task, successor_mix=TAU)
    if not case.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            prepared = Path(tmp) / "case"
            shutil.copytree(baseline, prepared)
            data.save(prepared / "train/log.npz")
            budgets = read_json(baseline / "evaluation/references.json")
            write_json(prepared / "evaluation/references.json",
                       {b: reference(data, structure, float(b)) for b in budgets})
            artifacts = {path: file_hash(prepared / path) for path in manifest["artifacts"]}
            write_json(prepared / "manifest.json", dict(manifest, task_config=config,
                       task_id=object_hash(config)[:16], artifacts=artifacts))
            prepared.rename(case)
    assert verify_case(case)["task_config"] == config
    saved = LoggedGraph.load(case / "train/log.npz")
    for name, field in vars(data).items():
        np.testing.assert_array_equal(getattr(saved, name), field, err_msg=name)
    return config, masses


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    if root != DEFAULT and not (root / "PROTOCOL.md").exists():
        shutil.copyfile(DEFAULT / "PROTOCOL.md", root / "PROTOCOL.md")
    task, masses = prepare_case(root)
    balanced_plan = read_json(BALANCED / "plan.json")
    jobs = archived_jobs()
    assert object_hash(jobs) == object_hash(balanced_plan["jobs"])
    for method in REVISIONS:
        first = next(job for job in jobs if job["method"] == method)
        saved = torch.load(REPO / first["old_path"] / "checkpoint.pt", map_location="cpu", weights_only=False)
        export_suite(root, method, saved["metadata"]["source"])
    plan = dict(task=task, jobs=jobs, training=balanced_plan["training"], sampler_seed=balanced_plan["sampler_seed"],
                masses=masses, sources=REVISIONS, case_sha256=file_hash(root / "case/manifest.json"),
                balanced_plan_sha256=file_hash(BALANCED / "plan.json"),
                balanced_train_sha256=file_hash(BALANCED / "case/train/log.npz"),
                cheap_train_sha256=file_hash(CHEAP / "case/train/log.npz"),
                protocol_sha256=file_hash(root / "PROTOCOL.md"), source_sha256=file_hash(__file__),
                successor_source_sha256=file_hash(queries.__file__))
    path = root / "plan.json"
    if path.exists():
        assert object_hash(plan) == object_hash(read_json(path)), "output contains a different plan"
    else:
        write_json(path, plan)
    return plan


def run(root, workers):
    plan = prepare(root)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: execute(root, "train", j), plan["jobs"]))
    write_json(root / "matrix.json", dict(plan_sha256=file_hash(root / "plan.json"), runs=len(plan["jobs"]),
               new_updates=sum(read_json(root / j["path"] / "run.json")["steps"] for j in plan["jobs"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root.resolve(), args.workers)
