"""Run the 2001 schedule screen, freeze one matched schedule, then train four held-out seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.qrl_paired_bellman.support import MODES, REFRESH, ZETA
from experiments.suite_calibrated_max.run import CANDIDATES
from experiments.suite_feasible_normalization.run import BASELINE
from mechanism_suite.io import file_hash, read_json, write_json


PLUGIN = "paired_bellman"
CASE = BASELINE / "cases/fixed_graph"
REPO = Path(__file__).resolve().parents[2]
SEEDS = (2001, 2004, 2005, 2006, 2007)


def worker(root, plan, job):
    from mechanism_suite.plugins import paired_bellman  # Register for the suite runner.
    from mechanism_suite.runner import train

    path = root / job["path"]
    record = train(CASE, path, PLUGIN, job["config"], seed=job["seed"], label=job["mode"],
                   sampler_seed=plan["sampler_seed"], **plan["training"])
    if record["status"] != "completed" or record.get("evaluation_status") != "completed":
        raise RuntimeError(f"Incomplete run at {path}: {record.get('error') or record.get('evaluation_error')}")
    assert record["steps"] == record["gradient_evaluations"] == plan["training"]["steps"]
    return dict(job, steps=record["steps"], eta_20=record["postprocess"]["eta_20"],
                checkpoint_sha256=record["checkpoint_sha256"])


def job(stage, schedule, seed, mode):
    config = dict(CANDIDATES[schedule], mode=mode, refresh=REFRESH, trace_every=100)
    return dict(path=f"{stage}/{schedule}_s{seed}_{mode}", schedule=schedule, seed=seed, mode=mode, config=config)


def stage(root, plan, jobs, workers):
    completed = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(worker, root, plan, j) for j in jobs]
        for future in as_completed(futures):
            row = future.result()
            print(row["path"], row["steps"], "eta_20", row["eta_20"], flush=True)
            completed.append(row)
    return sorted(completed, key=lambda r: r["path"])


def select(development):
    scores = {}
    for candidate in CANDIDATES:
        runs = [r for r in development if r["schedule"] == candidate]
        assert len(runs) == 3 and {r["mode"] for r in runs} == set(MODES)
        assert all(r["seed"] == SEEDS[0] and r["steps"] == 15000 and np.isfinite(r["eta_20"]) for r in runs)
        scores[candidate] = float(np.mean([r["eta_20"] for r in runs]))
    return min(scores, key=lambda name: (scores[name], name)), scores


def run(root, workers):
    from mechanism_suite.runner import verify_case

    root.mkdir(parents=True, exist_ok=False)
    template = read_json(BASELINE / "config.json")
    assert tuple(template["train_seeds"]) == SEEDS
    manifest = verify_case(CASE)
    sources = [Path(__file__), Path(__file__).with_name("neural.py"), Path(__file__).with_name("support.py"),
               REPO / "mechanism_suite/plugins/paired_bellman.py"]
    plan = dict(seeds=SEEDS, modes=MODES, zeta=ZETA, refresh=REFRESH, sampler_seed=template["sampler_seed"],
                training=template["training"], candidates=CANDIDATES, task_id=manifest["task_id"],
                case_manifest=file_hash(CASE / "manifest.json"), train_log=manifest["artifacts"][manifest["train_file"]],
                protocol_sha256=file_hash(Path(__file__).with_name("long_protocol.md")),
                source_sha256={p.name: file_hash(p) for p in sources},
                rule="lowest mean full current eta_20 across the three development runs, then name")
    write_json(root / "plan.json", plan)
    dev = stage(root, plan, [job("development", name, SEEDS[0], m) for name in CANDIDATES for m in MODES], workers)
    selected, scores = select(dev)
    write_json(root / "selection.json", dict(selected=selected, scores=scores, development=dev,
                                             plan_sha256=file_hash(root / "plan.json")))
    frozen = file_hash(root / "selection.json")
    print("Frozen schedule", selected, scores, flush=True)
    held = stage(root, plan, [job("heldout", selected, s, m) for s in SEEDS[1:] for m in MODES], workers)
    assert file_hash(root / "selection.json") == frozen
    write_json(root / "matrix.json", dict(runs=[r for r in dev if r["schedule"] == selected] + held,
                                          selection_sha256=frozen, total_updates=sum(r["steps"] for r in dev + held)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root.resolve(), args.workers)
