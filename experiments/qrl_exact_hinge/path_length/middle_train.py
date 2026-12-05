"""Train both QRL budgets and exact-hinge B on the two query measures of the 63/65 graph."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil

import torch

from experiments.qrl_exact_hinge.balanced.train import CHEAP, LABELS, REPO, SEEDS, archived_jobs, execute, export_suite
from experiments.qrl_exact_hinge.path_length.train import ARMS, DEFAULT as SHORT, LONG_WEIGHTED, TASK as SHORT_TASK, prepare_cases
from experiments.qrl_exact_hinge.successor_weighted import queries
from mechanism_suite.io import file_hash, object_hash, read_json, write_json
from mechanism_suite.runner import verify_case


DEFAULT = CHEAP.parent / "mid_path_128_cheap_successor_weighted"
TASK = REPO / "configs/mechanism_suite/tasks/two_route_63_65_cheap.json"


def prepare(root, short_original=False):
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "PROTOCOL.md").exists():
        protocol = DEFAULT / "short_original_qrl" if short_original else DEFAULT
        shutil.copyfile(protocol / "PROTOCOL.md", root / "PROTOCOL.md")
    archived = read_json(LONG_WEIGHTED / "plan.json")
    assert tuple(archived["seeds"]) == SEEDS and archived["tau"] == .5 and archived["schedule"] == "fast_hold"
    assert file_hash(queries.__file__) == archived["query_source_sha256"]
    if short_original:
        task = read_json(SHORT_TASK)
        case = SHORT / "cases/mu"
        digest = file_hash(case / "manifest.json")
        assert verify_case(case)["task_config"] == task and digest == read_json(SHORT / "plan.json")["graph"]["cases"]["mu"]
        graph = dict(cases=dict(mu=digest))
        case_paths = dict(mu=os.path.relpath(case, root))
        labels = ("qrl", "qrl_tight")
    else:
        task = read_json(TASK)
        graph = prepare_cases(root, task, archived["tau"])
        case_paths = {arm: f"cases/{arm}" for arm in ARMS}
        labels = LABELS
    controls = archived_jobs(labels=labels)
    for method in sorted({j["method"] for j in controls}):
        first = next(j for j in controls if j["method"] == method)
        old = torch.load(REPO / first["old_path"] / "checkpoint.pt", weights_only=False, map_location="cpu")
        export_suite(root, method, old["metadata"]["source"])
    jobs = []
    for control in controls:
        base = control["label"]
        if base == "exact_hinge":
            assert control["config"] == archived["method_config"]
        else:
            assert control["config"]["risk_budget"] == {"qrl": .05, "qrl_tight": .0001}[base]
        for arm, case_path in case_paths.items():
            label = f"{base}_{arm}"
            jobs.append(dict(control, label=label, base_label=base, arm=arm, case=case_path,
                             path=f"runs/{label}_s{control['seed']}"))
    plan = dict(task=task, graph=graph, tau=archived["tau"], training=archived["training"], jobs=jobs,
                sampler_seed=archived["sampler_seed"], old_plan_sha256=file_hash(LONG_WEIGHTED / "plan.json"),
                protocol_sha256=file_hash(root / "PROTOCOL.md"), query_source_sha256=file_hash(queries.__file__))
    plan_path = root / "plan.json"
    if plan_path.exists():
        assert object_hash(read_json(plan_path)) == object_hash(plan), "existing output has a different plan"
    else:
        write_json(plan_path, plan)
    return plan


def run(root, workers, short_original=False):
    plan = prepare(root, short_original)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda j: execute(root, "train", j), plan["jobs"]))
    updates = sum(read_json(root / j["path"] / "run.json")["steps"] for j in plan["jobs"])
    assert updates == len(plan["jobs"]) * plan["training"]["steps"]
    write_json(root / "matrix.json", dict(plan_sha256=file_hash(root / "plan.json"),
                                         runs=len(plan["jobs"]), new_updates=updates))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--short-original", action="store_true", help="fill the two missing original QRL budgets on 31/33")
    args = p.parse_args()
    default = DEFAULT / "short_original_qrl" if args.short_original else DEFAULT
    run((args.root or default).resolve(), args.workers, args.short_original)
