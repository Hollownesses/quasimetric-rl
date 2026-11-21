"""Development-only optimizer selection, then a frozen paired suite comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib
import multiprocessing
from pathlib import Path
import shutil
import subprocess
import sys
import time

from mechanism_suite.io import file_hash, object_hash, read_json, write_json


PLUGIN = "mechanism_suite.plugins.calibrated_max"
BASELINE = Path("results/neural_local_optimization_20261119/comparison")
TEMPLATE = Path("configs/mechanism_suite/local_comparison.json")
CANDIDATES = {
    "common_decay": dict(lr=.0003, lr_decay_start=5000, lr_decay_end=15000, lr_final_ratio=1/300),
    "faster_decay": dict(lr=.001, lr_decay_start=5000, lr_decay_end=15000, lr_final_ratio=1/300),
    "faster_hold": dict(lr=.001, lr_decay_start=5000, lr_decay_end=13000, lr_final_ratio=.01),
    "fast_hold": dict(lr=.003, lr_decay_start=5000, lr_decay_end=13000, lr_final_ratio=1/300),
}


def archive(destination):
    root = Path("mechanism_suite")
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        target = destination / "mechanism_suite" / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def worker(case, output, config, seed, settings, deadline):
    importlib.import_module(PLUGIN)
    from mechanism_suite.runner import train
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return dict(status="not_started_budget_exhausted")
    settings = dict(settings, wall_seconds=min(settings["wall_seconds"], remaining))
    return train(case, output, "calibrated_max", config, seed=seed, sampler_seed=3001,
                 label="calibrated_max", **settings)


def execute(jobs, case, settings, deadline, progress_file):
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        submitted = {pool.submit(worker, case, row["output"], row["config"], row["seed"], settings, deadline): row for row in jobs}
        for future in as_completed(submitted):
            row = submitted[future]
            try:
                result = future.result()
                row.update(status=result["status"], evaluation_status=result.get("evaluation_status"),
                           steps=result.get("steps"), seconds=result.get("training_seconds"))
            except Exception as exc:
                row.update(status="setup_failed", error=repr(exc))
            write_json(progress_file, jobs)
            print(row["name"], row["status"], row.get("steps"), row.get("seconds"), flush=True)
    return jobs


def screen(root):
    root.mkdir(parents=True, exist_ok=False)
    template = read_json(TEMPLATE)
    shutil.copytree(BASELINE / "cases/fixed_graph", root / "cases/fixed_graph")
    archive(root / "source")
    shutil.copy2(Path(__file__), root / "launcher.py")
    shutil.copy2(Path(__file__).with_name("PROTOCOL.md"), root / "PROTOCOL.md")
    config = dict(template=template, candidates=CANDIDATES, penalty=5., trace_every=100,
                  development_seed=2001, candidate_updates=15000, workers=2,
                  selection="minimum endpoint complete-objective gap; then query max error; then name",
                  selection_uses_action_outcome=False, launcher_sha256=file_hash(__file__))
    write_json(root / "development_config.json", config)
    jobs = [dict(name=name, output=str(root / "development" / (name + "_s2001")), seed=2001,
                 config=dict(values, penalty=5., trace_every=100), status="planned") for name, values in CANDIDATES.items()]
    write_json(root / "development_progress.json", jobs)
    started = time.monotonic()
    execute(jobs, root / "cases/fixed_graph", template["training"], started + 1500, root / "development_progress.json")
    write_json(root / "development_time.json", dict(wall_seconds=time.monotonic() - started))


def freeze(root):
    if (root / "selection.json").exists():
        raise FileExistsError("selection already frozen")
    rows = []
    for name in CANDIDATES:
        path = root / "development" / (name + "_s2001")
        run = read_json(path / "run.json")
        if run["status"] != "completed" or run.get("evaluation_status") != "completed" or run["steps"] != 15000:
            raise RuntimeError("all planned development endpoints must be available before freezing")
        evaluation = read_json(path / "evaluation.json")
        diagnostics = evaluation["diagnostics"]["calibrated_max"]
        rows.append(dict(name=name, path=str(path), objective_gap=diagnostics["objective_gap"],
                         relative_objective_gap=diagnostics["relative_objective_gap"],
                         query_max_absolute_error=diagnostics["query_max_absolute_error"],
                         tail=diagnostics["last_1000_snapshot_summary"], config=run["method_config"],
                         checkpoint_sha256=run["checkpoint_sha256"]))
    chosen = min(rows, key=lambda row: (row["objective_gap"], row["query_max_absolute_error"], row["name"]))
    selection = dict(selected=chosen, candidates=rows,
                     rule="endpoint complete-objective gap, then query max error, then name; no action outcomes",
                     development_seed=2001, heldout_training_seeds=[2004,2005,2006,2007])
    write_json(root / "selection.json", selection)
    config = read_json(TEMPLATE)
    config["description"] = "Frozen calibrated maximum relative slack; same IQE, paired seeds, steps and queries; complete local-support maximum"
    config["plugins"] = [PLUGIN]
    config["methods"].append(dict(label="calibrated_max", name="calibrated_max", config=chosen["config"]))
    write_json(root / "frozen_comparison.json", config)
    write_json(Path("configs/mechanism_suite/calibrated_max_comparison.json"), config)
    print(dict(selected=chosen["name"], objective_gap=chosen["objective_gap"],
               query_max_absolute_error=chosen["query_max_absolute_error"]), flush=True)


def compare(root):
    selection = read_json(root / "selection.json")
    config = read_json(root / "frozen_comparison.json")
    out = root / "comparison"
    out.mkdir(exist_ok=False)
    write_json(out / "config.json", config)
    shutil.copytree(BASELINE / "cases", out / "cases")
    shutil.copytree(BASELINE / "sources", out / "sources")
    archive(out / "sources/calibrated_max")
    old = read_json(BASELINE / "matrix.json")
    slots = []
    for slot in old["runs"]:
        copied = dict(slot, reused_from=str((BASELINE / slot["path"]).resolve()))
        shutil.copytree(BASELINE / slot["path"], out / slot["path"])
        slots.append(copied)
    chosen = Path(selection["selected"]["path"])
    cm = read_json(out / "cases/fixed_graph/manifest.json")
    jobs = []
    for seed in config["train_seeds"]:
        path = "runs/calibrated_max_s%d" % seed
        slot = dict(path=path, task_id=cm["task_id"], seed=seed, sampler_seed=config["sampler_seed"],
                    label="calibrated_max", status="planned", source_directory="sources/calibrated_max")
        if seed == 2001:
            shutil.copytree(chosen, out / path)
            slot.update(status="completed", evaluation_status="completed", reused_from=str(chosen))
        else:
            jobs.append(dict(name=path, output=str(out / path), config=selection["selected"]["config"], seed=seed, status="planned"))
        slots.append(slot)
    matrix = dict(schema_version=1, runs=slots, config_hash=object_hash(config), status="running",
                  source_selection_sha256=file_hash(root / "selection.json"),
                  note="15 existing controls and one development endpoint reused byte-for-byte; 4 new paired runs")
    write_json(out / "matrix.json", matrix)
    started = time.monotonic()
    execute(jobs, out / "cases/fixed_graph", config["training"], started + config["matrix_wall_seconds"], out / "progress.json")
    for job in jobs:
        slot = next(s for s in slots if s["path"] == job["name"])
        slot.update(status=job["status"], evaluation_status=job.get("evaluation_status"))
    matrix.update(new_training_wall_seconds=time.monotonic() - started,
                  status="completed" if all(s["status"] == "completed" and s.get("evaluation_status") == "completed" for s in slots) else "incomplete")
    write_json(out / "matrix.json", matrix)
    from mechanism_suite.report import write_report
    from mechanism_suite.baseline import qualify
    write_report(out)
    qualify(out)
    rechecks = []
    for slot in slots:
        if slot.get("evaluation_status") != "completed":
            continue
        run = out / slot["path"]
        destination = run / "calibrated_max_comparison_recheck.json"
        cmd = [sys.executable, "-m", "mechanism_suite", "evaluate", "--run", str(run), "--out", str(destination)]
        if slot["label"] == "calibrated_max":
            cmd += ["--plugin", PLUGIN]
        subprocess.run(cmd, cwd=out / slot["source_directory"], check=True, capture_output=True, text=True)
        rechecks.append(dict(run=slot["path"], identical=read_json(destination) == read_json(run / "evaluation.json")))
    write_json(out / "checkpoint_rechecks.json", rechecks)
    assert all(row["identical"] for row in rechecks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["screen", "freeze", "compare"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    globals()[args.command](args.root.resolve())


if __name__ == "__main__":
    main()
