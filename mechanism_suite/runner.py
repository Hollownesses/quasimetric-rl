"""Bounded training, checkpoint/RNG recovery and independent final assessment."""
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform
import resource
import subprocess
import time
import traceback

import numpy as np
import torch
import torchqmet

from .data import LoggedGraph, Sampler
from .io import file_hash, object_hash, plain, read_json, write_json
from .methods import create_method, REGISTRY


def verify_case(task_dir):
    task_dir = Path(task_dir)
    manifest = read_json(task_dir / "manifest.json")
    for relative, expected in manifest["artifacts"].items():
        if file_hash(task_dir / relative) != expected:
            raise ValueError("task artifact hash mismatch: " + relative)
    return manifest


def source_manifest(method_name=None):
    root = Path(__file__).parent
    files = {p.name: file_hash(p) for p in sorted(root.glob("*.py"))}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.SubprocessError, OSError):
        commit = None
    versions = {}
    for package in ("torch", "torchqmet", "numpy", "scipy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    qmet_root = Path(torchqmet.__file__).parent
    qmet_files = {str(p.relative_to(qmet_root)): file_hash(p) for p in sorted(qmet_root.rglob("*.py"))}
    plugin_file = inspect.getsourcefile(REGISTRY[method_name]) if method_name in REGISTRY else None
    return dict(files=files, git_commit=commit, versions=versions, torchqmet_sources=qmet_files,
                method_source_hash=file_hash(plugin_file) if plugin_file else None,
                python=platform.python_version(), platform=platform.platform())


def _checkpoint(path, method, sampler, metadata, elapsed, gradient_evaluations):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(method=method.state_dict(), sampler=sampler.state_dict(),
                    torch_rng=torch.get_rng_state(), metadata=metadata,
                    elapsed_seconds=elapsed, gradient_evaluations=gradient_evaluations), temporary)
    temporary.replace(path)


def train(task_dir, output, method_name="qrl", method_config=None, steps=1000, batch_size=256,
          seed=2001, sampler_seed=3001, wall_seconds=300, checkpoint_every=100,
          threads=1, label=None, resume=False, sampling="iid"):
    if steps < 1 or batch_size < 1 or wall_seconds <= 0 or checkpoint_every < 1 or threads < 1:
        raise ValueError("training counts and time limits must be positive")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    task_dir, output = Path(task_dir).resolve(), Path(output).resolve()
    manifest = verify_case(task_dir)
    data = LoggedGraph.load(task_dir / manifest["train_file"])
    method_config = dict(method_config or {})
    current_source = source_manifest(method_name)
    if resume:
        saved = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
        metadata = saved["metadata"]
        if metadata["task_manifest_hash"] != file_hash(task_dir / "manifest.json"):
            raise ValueError("resume task does not match original task")
        if metadata["source"]["files"] != current_source["files"]:
            raise ValueError("source changed since checkpoint; resume requires the original implementation")
        for key in ("versions", "torchqmet_sources", "method_source_hash"):
            if metadata["source"].get(key) != current_source.get(key):
                raise ValueError("dependency or plugin source changed since checkpoint: " + key)
        if (method_name != metadata["method"] or seed != metadata["seed"] or
            sampler_seed != metadata["sampler_seed"] or batch_size != metadata["batch_size"] or
            sampling != metadata.get("sampling", "iid") or
            object_hash(method_config) != object_hash(metadata["method_config"])):
            raise ValueError("resume must retain method, initialization, sampler, batch and configuration")
        metadata = dict(metadata)
        metadata["resume_events"] = list(metadata.get("resume_events", [])) + [dict(from_step=saved["method"]["steps"], target_steps=steps)]
        metadata["budget_changed"] = bool(metadata.get("budget_changed", False) or steps != metadata["planned_steps"])
        if steps < saved["method"]["steps"]:
            raise ValueError("cannot resume to an earlier step")
        prior_seconds, gradient_evaluations = saved["elapsed_seconds"], saved["gradient_evaluations"]
        # Preserve any logs written after the last committed checkpoint on an interrupted run.
        history = output / "history.jsonl"
        if history.exists():
            rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
            if any(row["step"] > saved["method"]["steps"] for row in rows):
                backup = output / ("history.uncommitted.%d.jsonl" % len(metadata["resume_events"]))
                history.rename(backup)
                history.write_text("".join(json.dumps(row) + "\n" for row in rows if row["step"] <= saved["method"]["steps"]))
    else:
        output.mkdir(parents=True, exist_ok=False)
        metadata = dict(schema_version=1, task_dir=str(task_dir), task_id=manifest["task_id"],
                        task_config=manifest["task_config"], task_manifest_hash=file_hash(task_dir / "manifest.json"),
                        method=method_name, label=label or method_name, method_config=method_config,
                        seed=seed, sampler_seed=sampler_seed, batch_size=batch_size, planned_steps=steps,
                        sampling=sampling,
                        checkpoint_every=checkpoint_every, threads=threads, source=current_source,
                        budget_changed=False, resume_events=[],
                        protocol="end-to-end implementation validation unless separately frozen for scientific evaluation")
        prior_seconds, gradient_evaluations = 0., 0
    method = create_method(method_name, data, method_config, seed)
    sampler = Sampler(data, sampler_seed, sampling)
    if resume:
        method.load_state_dict(saved["method"])
        sampler.load_state_dict(saved["sampler"])
        torch.set_rng_state(saved["torch_rng"])
    metadata["resolved_method_config"] = method.resolved_config() if hasattr(method, "resolved_config") else method_config
    write_json(output / "run.json", dict(metadata, status="running", steps=method.steps))
    started = time.perf_counter()
    status, error = "completed", None
    try:
        with (output / "history.jsonl").open("a", encoding="utf-8") as log:
            while method.steps < steps:
                if time.perf_counter() - started >= wall_seconds:
                    status = "budget_exhausted"
                    break
                metrics = method.update(sampler.sample(batch_size))
                gradient_evaluations += int(metrics.get("gradient_evaluations", 1))
                if method.steps == 1 or method.steps % checkpoint_every == 0 or method.steps == steps:
                    row = dict(step=method.steps, elapsed_seconds=prior_seconds + time.perf_counter() - started, **metrics)
                    log.write(json.dumps(plain(row), allow_nan=False) + "\n")
                    log.flush()
                    _checkpoint(output / "checkpoint.pt", method, sampler, metadata,
                                prior_seconds + time.perf_counter() - started, gradient_evaluations)
    except (Exception, KeyboardInterrupt) as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        error = type(exc).__name__ + ": " + str(exc)
        (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    elapsed = prior_seconds + time.perf_counter() - started
    postprocess, postprocess_seconds = {}, 0.
    if status != "failed" and hasattr(method, "finalize"):
        postprocess_start = time.perf_counter()
        try:
            postprocess = method.finalize(data)
        except Exception as exc:
            status, error = "failed", type(exc).__name__ + ": " + str(exc)
            (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        postprocess_seconds = time.perf_counter() - postprocess_start
    if status != "failed":
        _checkpoint(output / "checkpoint.pt", method, sampler, metadata, elapsed, gradient_evaluations)
    result = dict(metadata, status=status, error=error, steps=method.steps, target_steps=steps,
                  training_seconds=elapsed, gradient_evaluations=gradient_evaluations,
                  postprocess=postprocess, postprocess_seconds=postprocess_seconds,
                  transition_samples=sampler.samples, query_samples=sampler.samples,
                  edge_hash=sampler.edge_hash, query_hash=sampler.query_hash,
                  unexposed_edges=int(np.sum(sampler.edge_counts == 0)),
                  parameters=method.parameter_count() if hasattr(method, "parameter_count") else None,
                  process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                  (1024 ** 2 if platform.system() == "Darwin" else 1024),
                  memory_note="process high-water mark, shared by sequential matrix runs; not an isolated per-run peak",
                  checkpoint_sha256=file_hash(output / "checkpoint.pt") if (output / "checkpoint.pt").exists() else None)
    if hasattr(method, "data_access"):
        result["data_access"] = method.data_access()
    write_json(output / "run.json", result)
    if status not in ("failed", "interrupted"):
        # Imported only after training; update() has no access to this data or labels.
        from .assessment import assess
        evaluate_start = time.perf_counter()
        try:
            evaluation = assess(method, data, task_dir)
            write_json(output / "evaluation.json", evaluation)
            result["evaluation_status"] = "completed"
        except Exception as exc:
            result["evaluation_status"] = "failed"
            result["evaluation_error"] = type(exc).__name__ + ": " + str(exc)
            (output / "evaluation_error.txt").write_text(traceback.format_exc())
        result["evaluation_seconds"] = time.perf_counter() - evaluate_start
        write_json(output / "run.json", result)
    return result


def resume_run(output, steps=None, wall_seconds=300):
    saved = torch.load(Path(output) / "checkpoint.pt", map_location="cpu", weights_only=False)
    m = saved["metadata"]
    return train(m["task_dir"], output, m["method"], m["method_config"],
                 m["planned_steps"] if steps is None else steps, m["batch_size"], m["seed"],
                 m["sampler_seed"], wall_seconds, m["checkpoint_every"], m["threads"], m["label"], resume=True,
                 sampling=m.get("sampling", "iid"))


def reevaluate(output, destination):
    output, destination = Path(output), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    saved = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=False)
    m = saved["metadata"]
    current_source = source_manifest(m["method"])
    for key in ("files", "versions", "torchqmet_sources", "method_source_hash"):
        if m["source"].get(key) != current_source.get(key):
            raise ValueError("independent evaluation requires unchanged code/dependencies: " + key)
    torch.set_num_threads(m["threads"])
    torch.use_deterministic_algorithms(True)
    record = read_json(output / "run.json")
    if record["checkpoint_sha256"] != file_hash(output / "checkpoint.pt"):
        raise ValueError("checkpoint hash mismatch")
    manifest = verify_case(m["task_dir"])
    if file_hash(Path(m["task_dir"]) / "manifest.json") != m["task_manifest_hash"]:
        raise ValueError("checkpoint/task manifest mismatch")
    data = LoggedGraph.load(Path(m["task_dir"]) / manifest["train_file"])
    method = create_method(m["method"], data, m["method_config"], m["seed"])
    method.load_state_dict(saved["method"])
    from .assessment import assess
    evaluation = assess(method, data, m["task_dir"])
    write_json(destination, evaluation)
    return evaluation
