"""Match the 9094d36d development screen, freeze on seed 2001, then run its four held-out seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib
import multiprocessing
from pathlib import Path
import shutil
import time

from experiments.suite_calibrated_max.run import CANDIDATES, archive
from mechanism_suite.io import file_hash, read_json, write_json


REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "results/suite_calibrated_max_20261120/comparison"
METHOD = "feasible_normalization"


def worker(case, path, config, seed, sampler_seed, training, deadline, method=METHOD):
    importlib.import_module("mechanism_suite.plugins." + method)
    from mechanism_suite.runner import train

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("stage budget exhausted before starting " + str(path))
    settings = dict(training, wall_seconds=min(remaining, training["wall_seconds"]))
    return train(case, path, method, config, seed=seed, sampler_seed=sampler_seed, label=method, **settings)


def train_stage(root, plan, stage, jobs):
    start = time.monotonic()
    deadline = start + plan["stage_seconds"]
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(worker, root / "case", root / job["path"], job["config"], job["seed"],
                               plan["sampler_seed"], plan["training"], deadline, plan["method"]): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                job.update(status=result["status"], evaluation_status=result.get("evaluation_status"),
                           steps=result["steps"], training_seconds=result["training_seconds"])
            except Exception as exc:
                job.update(status="failed", error=repr(exc))
            write_json(root / (stage + ".json"), jobs)
            print(stage, job["path"], job["status"], job.get("steps"), flush=True)
    if not all(j["status"] == j.get("evaluation_status") == "completed"
               and j["steps"] == plan["training"]["steps"] for j in jobs):
        raise RuntimeError("Incomplete " + stage + " stage; see its run records")
    return time.monotonic() - start


def run(root, *, method=METHOD, protocol=Path(__file__).with_name("PROTOCOL.md"), fixed_config=None):
    template = read_json(BASELINE / "config.json")
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(BASELINE / "cases/fixed_graph", root / "case")
    archive(root / "source")
    shutil.copy2(protocol, root / "PROTOCOL.md")
    plan = dict(method=method, reference_commit="9094d36d", task=template["tasks"],
                seeds=template["train_seeds"], sampler_seed=template["sampler_seed"], training=template["training"],
                stage_seconds=template["matrix_wall_seconds"], trace_every=100,
                candidates=CANDIDATES, coarse_threshold=.02, strict_threshold=.025,
                protocol_sha256=file_hash(protocol), case_manifest_sha256=file_hash(root / "case/manifest.json"))
    write_json(root / "plan.json", plan)
    development_seed, *heldout = plan["seeds"]
    jobs = [dict(candidate=name, config=dict(schedule, trace_every=plan["trace_every"], **(fixed_config or {})),
                 seed=development_seed, path="development/" + name, status="planned")
            for name, schedule in CANDIDATES.items()]
    write_json(root / "development.json", jobs)
    dev_seconds = train_stage(root, plan, "development", jobs)
    candidates = []
    for job in jobs:
        directory = root / job["path"]
        diagnostics = read_json(directory / "evaluation.json")["diagnostics"][method]
        candidates.append(dict(candidate=job["candidate"], config=job["config"], path=job["path"],
                               objective_gap=diagnostics["objective_gap"], relative_gap=diagnostics["relative_objective_gap"],
                               max_query_error=diagnostics["query_max_absolute_error"], checkpoint_sha256=file_hash(directory / "checkpoint.pt")))
    best = min(candidates, key=lambda r: (r["objective_gap"], r["max_query_error"], r["candidate"]))
    frozen = dict(selected=best, candidates=candidates, development_seed=development_seed, heldout=heldout,
                  rule="endpoint full objective gap, then maximum covered error, then name", plan_sha256=file_hash(root / "plan.json"))
    write_json(root / "selection.json", frozen)
    frozen_sha = file_hash(root / "selection.json")
    print("FROZEN", best["candidate"], best["objective_gap"], frozen_sha, flush=True)
    comparison = [dict(config=best["config"], seed=seed, path=f"runs/{method}_s{seed}", status="planned")
                  for seed in heldout]
    write_json(root / "heldout.json", comparison)
    heldout_seconds = train_stage(root, plan, "heldout", comparison)
    assert file_hash(root / "selection.json") == frozen_sha
    selected_job = next(j for j in jobs if j["candidate"] == best["candidate"])
    task_id = read_json(root / "case/manifest.json")["task_id"]
    slots = [dict(job, task_id=task_id, label=method, sampler_seed=plan["sampler_seed"])
             for job in [selected_job, *comparison]]
    write_json(root / "matrix.json", dict(status="completed", runs=slots, selection_sha256=frozen_sha,
               new_training_runs=len(jobs) + len(comparison), new_updates=sum(j["steps"] for j in jobs + comparison),
               development_wall_seconds=dev_seconds, heldout_wall_seconds=heldout_seconds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root.resolve())
