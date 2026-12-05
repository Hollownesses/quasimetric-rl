"""Change only the long graph generator's query arm and train 15 paired endpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from mechanism_suite.data import LoggedGraph
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.tasks import generate, prepare_case


REPO = Path(__file__).resolve().parents[3]
CHEAP = REPO / "results/qrl_exact_hinge_20261129/long_path_256"
DEFAULT = CHEAP.parent / "long_path_256_balanced"
QRL = REPO / "results/suite_calibrated_max_20261120/comparison"
LABELS = ("qrl", "qrl_tight", "exact_hinge")
SEEDS = (2001, 2004, 2005, 2006, 2007)
REVISIONS = dict(qrl="4fa7b94c7083570f8696609c4f23ad3fba210fe5",
                 exact_hinge="23cea49310e14bd9a7c7163bd62b8ec977d0a29f")
SOURCE_KEYS = ("files", "method_source_hash", "torchqmet_sources", "versions")
MODULE = "experiments.qrl_exact_hinge.balanced"


def comparison_case(cheap, balanced, structure):
    for field in vars(cheap):
        if field != "mu":
            np.testing.assert_array_equal(getattr(balanced, field), getattr(cheap, field), err_msg=field)
    a, b = structure["anchors"]
    base = structure["uniform_mass"] / (cheap.n - 2)
    background = 1. - structure["source_mass"] - structure["uniform_mass"]
    np.testing.assert_array_equal(np.flatnonzero(cheap.mu != balanced.mu), sorted([a, b]))
    np.testing.assert_allclose(cheap.mu[0, [a, b]], [base + background, base], atol=1e-14, rtol=0.)
    np.testing.assert_allclose(balanced.mu[0, [a, b]], base + background / 2, atol=1e-14, rtol=0.)
    children = cheap.dst[structure["probe_edges"]]
    np.testing.assert_allclose(balanced.mu[0, children], base, atol=1e-14, rtol=0.)
    return dict(anchors=[a, b], cheap_mass=cheap.mu[0, [a, b]], balanced_mass=balanced.mu[0, [a, b]],
                successors=children, successor_mass=base)


def archived_jobs(labels=LABELS):
    checks = read_json(CHEAP / "verification.json")
    digests = {(r["method"], r["seed"]): r["checkpoint_sha256"] for r in checks["checkpoints"] if r["identical"]}
    archives = (CHEAP, QRL) if any(label.startswith("qrl") for label in labels) else (CHEAP,)
    slots = {(r["label"], r["seed"]): archive / r["path"] for archive in archives
             for r in read_json(archive / "matrix.json")["runs"] if r["label"] in labels}
    jobs = []
    for seed in SEEDS:
        for label in labels:
            old = slots[label, seed] / "checkpoint.pt"
            digest = file_hash(old)
            assert digest == digests[label, seed]
            meta = torch.load(old, map_location="cpu", weights_only=False)["metadata"]
            assert meta["seed"] == seed and meta["label"] == label and meta["task_config"]["arm"] == "cheap"
            assert meta["task_manifest_hash"] == file_hash(CHEAP / "case/manifest.json")
            jobs.append(dict(seed=seed, label=label, method=meta["method"], config=meta["method_config"],
                             old_path=str(old.parent.relative_to(REPO)), old_sha256=digest,
                             distance_init=checks["network_initial_sha256"][str(seed)],
                             path=f"runs/{label}_s{seed}"))
    return jobs


def export_suite(root, name, source):
    # These Git trees contain the files used in the archived checkpoints. Verify
    # their contents against the original run, independently of the checkout.
    files = dict(source["files"])
    if name == "exact_hinge":
        files.update({"plugins/__init__.py": None, "plugins/exact_hinge.py": source["method_source_hash"]})
    for relative, digest in files.items():
        path = root / "sources" / name / "mechanism_suite" / relative
        content = subprocess.check_output(["git", "show", REVISIONS[name] + ":mechanism_suite/" + relative], cwd=REPO)
        if digest and hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"archived {name} source mismatch for {relative}")
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f"execution copy changed: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    if root != DEFAULT and not (root / "PROTOCOL.md").exists():
        shutil.copyfile(DEFAULT / "PROTOCOL.md", root / "PROTOCOL.md")
    old_plan = read_json(CHEAP / "plan.json")
    old_task = read_json(CHEAP / "case/manifest.json")["task_config"]
    task = dict(old_task, arm="balanced")
    case = root / "case"
    if not case.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            prepared = Path(tmp) / "case"
            prepare_case(prepared, task)
            prepared.rename(case)
    from mechanism_suite.runner import verify_case
    assert verify_case(case)["task_config"] == task
    old = LoggedGraph.load(CHEAP / "case/train/log.npz")
    direct, structure = generate(**task)
    on_disk = LoggedGraph.load(case / "train/log.npz")
    for field in vars(direct):
        np.testing.assert_array_equal(getattr(on_disk, field), getattr(direct, field))
    assert structure == dict(read_json(CHEAP / "case/evaluation/structure.json"), arm="balanced")
    masses = comparison_case(old, on_disk, structure)
    jobs = archived_jobs()
    for method in REVISIONS:
        first = next(j for j in jobs if j["method"] == method)
        old_checkpoint = REPO / first["old_path"] / "checkpoint.pt"
        export_suite(root, method, torch.load(old_checkpoint, map_location="cpu", weights_only=False)["metadata"]["source"])
    plan = dict(task=task, jobs=jobs, training=old_plan["training"], sampler_seed=old_plan["sampler_seed"],
                masses=masses, sources=REVISIONS, case_sha256=file_hash(case / "manifest.json"),
                cheap_train_sha256=file_hash(CHEAP / "case/train/log.npz"), protocol_sha256=file_hash(root / "PROTOCOL.md"))
    if (root / "plan.json").exists():
        assert object_hash(plan) == object_hash(read_json(root / "plan.json")), "output contains a different plan"
    else:
        write_json(root / "plan.json", plan)
    return plan


def digest_network(module):
    h = hashlib.sha256()
    for key, value in module.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def worker(root, job, plan):
    from mechanism_suite import runner
    from mechanism_suite.methods import create_method
    if job["method"] == "exact_hinge":
        from mechanism_suite.plugins import exact_hinge  # register the archived plugin

    path, case = root / job["path"], root / job.get("case", "case")
    assert Path(runner.__file__).resolve().parents[1] == root / "sources" / job["method"]
    old = torch.load(REPO / job["old_path"] / "checkpoint.pt", map_location="cpu", weights_only=False)["metadata"]
    settings = plan["training"]
    source = runner.source_manifest(job["method"])
    assert all(source[k] == old["source"][k] for k in SOURCE_KEYS)
    assert all(settings[k] == old[k] for k in ("batch_size", "threads", "sampling", "checkpoint_every"))
    assert old["planned_steps"] == settings["steps"] == 15000 and old["sampler_seed"] == plan["sampler_seed"] == 3001
    initial_file = root / "initial" / (path.name + ".json")
    reference = create_method(job["method"], LoggedGraph.load(CHEAP / "case/train/log.npz"), job["config"], job["seed"])
    initial_hash = digest_network(reference.networks)

    def check_initial(*args, **kwargs):
        model = create_method(*args, **kwargs)
        assert model.steps == 0 and all(not o.state for o in model.optimizers.values())
        assert digest_network(model.networks) == initial_hash
        distance_hash = digest_network(model.networks["distance"])
        assert distance_hash == job["distance_init"]
        write_json(initial_file, dict(seed=job["seed"], label=job["label"], step=0, empty_adam=True,
                                     network_sha256=initial_hash, distance_sha256=distance_hash))
        return model

    if (path / "run.json").exists():
        result = read_json(path / "run.json")
        if result["status"] == result.get("evaluation_status") == "completed":
            assert result["steps"] == 15000 and file_hash(path / "checkpoint.pt") == result["checkpoint_sha256"]
            return
    with patch.object(runner, "create_method", check_initial):
        result = runner.train(case, path, job["method"], job["config"], seed=job["seed"], label=job["label"],
                              sampler_seed=plan["sampler_seed"], resume=(path / "checkpoint.pt").exists(), **settings)
    if result["status"] != "completed" or result.get("evaluation_status") != "completed":
        raise RuntimeError(f"{path.name}: {result['status']}, {result.get('error') or result.get('evaluation_error')}")
    assert result["steps"] == 15000 and not result["budget_changed"]
    print(f"{path.name}: 15000 updates in {result['training_seconds']:.1f}s", flush=True)


def execute(root, module, job, *extra, package=MODULE):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    subprocess.run([sys.executable, "-m", package + "." + module, "--root", str(root), "--job",
                    job["label"], str(job["seed"]), *extra], cwd=root / "sources" / job["method"], env=env, check=True)


def get_job(plan, label, seed):
    return next(j for j in plan["jobs"] if (j["label"], j["seed"]) == (label, int(seed)))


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
    parser.add_argument("--job", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.job:
        plan = read_json(root / "plan.json")
        worker(root, get_job(plan, *args.job), plan)
    else:
        run(root, args.workers)
