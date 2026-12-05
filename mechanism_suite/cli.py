"""CLI for cases, bounded runs, resumption, independent evaluation and reports."""
import argparse
import importlib
import itertools
import json
from pathlib import Path
import time

from .io import object_hash, read_json, write_json
from .tasks import ARMS, FAMILIES, prepare_case


def run_matrix(config, output):
    from .runner import train
    from .report import write_report
    allowed = {"tasks", "methods", "training", "train_seeds", "sampler_seed", "matrix_wall_seconds", "description", "plugins"}
    if set(config) - allowed:
        raise ValueError("unknown matrix keys: " + str(sorted(set(config) - allowed)))
    for plugin in config.get("plugins", []):
        importlib.import_module(plugin)
    tasks = config.get("tasks", {})
    task_allowed = {"nodes", "families", "arms", "seeds", "gap", "source_mass", "uniform_mass", "risk_frequency_ratio"}
    if set(tasks) - task_allowed:
        raise ValueError("unknown task keys")
    labels = [item["label"] for item in config["methods"]]
    if len(labels) != len(set(labels)) or any(not label.replace("_", "").isalnum() for label in labels):
        raise ValueError("method labels must be distinct alphanumeric/underscore names")
    if "qrl" not in labels:
        raise ValueError("paired matrix requires a baseline labeled qrl")
    training = dict(config.get("training", {}))
    train_allowed = {"steps", "batch_size", "wall_seconds", "checkpoint_every", "threads", "sampling"}
    if set(training) - train_allowed:
        raise ValueError("unknown training keys")
    for method in config["methods"]:
        if set(method.get("training", {})) - train_allowed:
            raise ValueError("unknown method training override keys")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    budgets = [float(next(item for item in config["methods"] if item["label"] == "qrl").get("config", {}).get("risk_budget", .05))]
    budgets += [float(item.get("config", {}).get("risk_budget", .05)) for item in config["methods"] if item["name"] == "qrl"]
    budgets = list(dict.fromkeys(budgets))
    manifest = dict(schema_version=1, config_hash=object_hash(config), status="running", runs=[])
    started = time.perf_counter()
    limit = float(config.get("matrix_wall_seconds", 600))
    if limit <= 0:
        raise ValueError("matrix wall limit must be positive")
    entries = []
    for n, family, arm, seed in itertools.product(tasks.get("nodes", [256]), tasks.get("families", ["two_route"]),
                                                 tasks.get("arms", list(ARMS)), tasks.get("seeds", [0])):
        task = dict(nodes=n, family=family, arm=arm, seed=seed)
        task.update({key: tasks[key] for key in ("gap", "source_mass", "uniform_mass", "risk_frequency_ratio") if key in tasks})
        case_name = "%s_n%d_%s_g%d" % (family, n, arm, seed)
        case_path = output / "cases" / case_name
        case_manifest = prepare_case(case_path, task, budgets)
        for train_seed, method in itertools.product(config.get("train_seeds", [2001]), config["methods"]):
            name = "%s__%s_s%d" % (case_name, method["label"], train_seed)
            slot = dict(path="runs/" + name, task_id=case_manifest["task_id"], seed=train_seed,
                        sampler_seed=config.get("sampler_seed", 3001), label=method["label"], status="planned")
            manifest["runs"].append(slot)
            entries.append((slot, case_path, method))
    write_json(output / "matrix.json", manifest)
    for slot, task, method in entries:
        remaining = limit - (time.perf_counter() - started)
        if remaining <= 0:
            slot["status"] = "not_started_budget_exhausted"
            write_json(output / "matrix.json", manifest)
            continue
        settings = dict(training)
        settings.update(method.get("training", {}))
        settings["wall_seconds"] = min(float(settings.get("wall_seconds", 300)), remaining)
        print("RUN", slot["path"], flush=True)
        try:
            result = train(task, output / slot["path"], method["name"], method.get("config", {}),
                           seed=slot["seed"], sampler_seed=slot["sampler_seed"], label=slot["label"], **settings)
            slot["status"] = result["status"]
            slot["evaluation_status"] = result.get("evaluation_status", "not_evaluated")
            print("END", slot["status"], result["steps"], round(result["training_seconds"], 2), flush=True)
            if slot["status"] == "interrupted":
                for pending, _, _ in entries:
                    if pending["status"] == "planned":
                        pending["status"] = "not_started_interrupted"
                break
        except Exception as exc:
            slot["status"] = "setup_failed"
            slot["error"] = type(exc).__name__ + ": " + str(exc)
            print("ERROR", slot["error"], flush=True)
        write_json(output / "matrix.json", manifest)
    manifest["elapsed_seconds"] = time.perf_counter() - started
    manifest["status"] = "completed" if all(s["status"] == "completed" and s.get("evaluation_status") == "completed"
                                                for s in manifest["runs"]) else "incomplete"
    write_json(output / "matrix.json", manifest)
    write_report(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="generate logs and an independent full-graph mechanism reference")
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--task-config", type=Path, help="generator JSON with optional command-line graph overrides")
    prepare.add_argument("--nodes", type=int)
    prepare.add_argument("--family", choices=FAMILIES)
    prepare.add_argument("--arm", choices=ARMS)
    prepare.add_argument("--task-seed", dest="seed", type=int)
    prepare.add_argument("--gap", type=int)
    prepare.add_argument("--risk-budgets", type=float, nargs="+", default=[.05, .0001])
    prepare.add_argument("--risk-frequency-ratio", type=float)
    training = sub.add_parser("train", help="bounded from-scratch training, followed by independent evaluation")
    training.add_argument("--task", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--method", default="qrl")
    training.add_argument("--method-config", type=Path)
    training.add_argument("--plugin", action="append", default=[])
    training.add_argument("--label")
    training.add_argument("--steps", type=int, default=2000)
    training.add_argument("--batch-size", type=int, default=256)
    training.add_argument("--seed", type=int, default=2001)
    training.add_argument("--sampler-seed", type=int, default=3001)
    training.add_argument("--wall-seconds", type=float, default=300.)
    training.add_argument("--checkpoint-every", type=int, default=100)
    training.add_argument("--threads", type=int, default=1)
    training.add_argument("--sampling", choices=["iid", "stratified"], default="iid")
    resume = sub.add_parser("resume", help="resume a trusted local checkpoint; budget extensions are marked")
    resume.add_argument("--run", type=Path, required=True)
    resume.add_argument("--steps", type=int)
    resume.add_argument("--wall-seconds", type=float, default=300.)
    resume.add_argument("--plugin", action="append", default=[])
    evaluate = sub.add_parser("evaluate", help="re-evaluate a trusted local checkpoint without training")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--plugin", action="append", default=[])
    report = sub.add_parser("report")
    report.add_argument("--root", type=Path, required=True)
    report.add_argument("--no-plot", action="store_true")
    qualify = sub.add_parser("qualify-baseline", help="require a stable same-graph two-budget QRL baseline")
    qualify.add_argument("--root", type=Path, required=True)
    qualify.add_argument("--min-seeds", type=int, default=3)
    matrix = sub.add_parser("run", help="execute an explicitly budgeted matrix")
    matrix.add_argument("--config", type=Path, required=True)
    matrix.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for plugin in getattr(args, "plugin", []):
        importlib.import_module(plugin)
    if args.command == "prepare":
        defaults = dict(nodes=256, family="two_route", arm="cheap", seed=0, gap=2, risk_frequency_ratio=1.)
        task = read_json(args.task_config) if args.task_config else defaults.copy()
        task.update({k: getattr(args, k) for k in defaults if getattr(args, k) is not None})
        result = prepare_case(args.out, task, args.risk_budgets)
    elif args.command == "train":
        from .runner import train
        result = train(args.task, args.out, args.method, read_json(args.method_config) if args.method_config else {},
                       args.steps, args.batch_size, args.seed, args.sampler_seed, args.wall_seconds,
                       args.checkpoint_every, args.threads, args.label, sampling=args.sampling)
    elif args.command == "resume":
        from .runner import resume_run
        result = resume_run(args.run, args.steps, args.wall_seconds)
    elif args.command == "evaluate":
        from .runner import reevaluate
        reevaluate(args.run, args.out)
        result = dict(evaluation=str(args.out))
    elif args.command == "report":
        from .report import write_report
        result = write_report(args.root, plot=not args.no_plot)
    elif args.command == "qualify-baseline":
        from .baseline import qualify
        result = qualify(args.root, min_seeds=args.min_seeds)
        print(json.dumps(dict(passed=result['passed'], pairs=len(result['pairs']))))
        return 0 if result['passed'] else 1
    else:
        result = run_matrix(read_json(args.config), args.out)
    print(json.dumps({k: result[k] for k in ("status", "steps", "evaluation_status", "report", "task_id", "evaluation") if k in result}, ensure_ascii=False))
    if result.get("status") in ("failed", "incomplete", "interrupted", "budget_exhausted") or result.get("evaluation_status") == "failed":
        return 1
    return 0
