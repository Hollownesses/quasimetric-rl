"""Atomic complete checkpoints, reproducible random streams and failure records."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import time
import traceback

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return repr(value)
    return value


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, data):
    atomic_bytes(path, (json.dumps(safe(data), indent=2, allow_nan=False) + "\n").encode())


def capture_rng(env):
    return dict(numpy=np.random.get_state(), python=random.getstate(),
                environment=copy.deepcopy(env.unwrapped.np_random.bit_generator.state),
                action_space=copy.deepcopy(env.action_space.np_random.bit_generator.state),
                observation_space=copy.deepcopy(env.observation_space.np_random.bit_generator.state))


def restore_rng(env, state):
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    env.unwrapped.np_random.bit_generator.state = copy.deepcopy(state["environment"])
    env.action_space.np_random.bit_generator.state = copy.deepcopy(state["action_space"])
    env.observation_space.np_random.bit_generator.state = copy.deepcopy(state["observation_space"])


def output_snapshot(main):
    paths = [main / "train.csv", main / "eval.csv"]
    paths += list(main.glob("separation_*.json")) + list(main.glob("audit_*.json"))
    return {p.name: dict(size=p.stat().st_size, sha256=sha(p)) for p in paths if p.exists()}


def rollback_outputs(main, expected, attempt):
    """Archive outputs newer than the checkpoint; never append duplicate rows."""
    current = output_snapshot(main)
    for name, record in expected.items():
        p = main / name
        if not p.exists():
            raise RuntimeError(f"checkpoint output missing: {name}")
        prefix = p.read_bytes()[:record["size"]]
        if hashlib.sha256(prefix).hexdigest() != record["sha256"]:
            raise RuntimeError(f"checkpoint output prefix changed: {name}")
    for name, record in current.items():
        if expected.get(name) == record:
            continue
        p = main / name
        archive = main / "attempts" / attempt / "rolled_back_outputs" / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, archive)
        if name in expected:
            atomic_bytes(p, p.read_bytes()[:expected[name]["size"]])
        else:
            p.unlink()


def save_checkpoint(main, agent, state, env, config_sha, kind="scheduled"):
    import flax.serialization
    step = state["step"]
    if int(agent.network.step) != step + 1 or int(agent.network.opt_state[0].count) != step:
        raise RuntimeError("Adam / model / cursor step mismatch")
    stamp = f"{kind}_{time.time_ns()}"
    path = main / "checkpoints" / f"state_{step:06d}_{stamp}.pkl"
    if path.exists():
        raise FileExistsError(path)
    payload = dict(format=1, config_sha256=config_sha,
                   agent=flax.serialization.to_state_dict(agent),
                   state=copy.deepcopy(state), random=capture_rng(env),
                   outputs=output_snapshot(main),
                   oracle_state="stateless; candidates recomputed at current parameters",
                   evaluation_boundary="between rollouts; any pending post-update stage restarts from its saved RNG")
    atomic_bytes(path, pickle.dumps(payload, protocol=4))
    manifest = dict(file=str(path.relative_to(main)), sha256=sha(path), step=step,
                    phase=state["phase"], kind=kind, bytes=path.stat().st_size,
                    adam_count=int(agent.network.opt_state[0].count),
                    contains=["model", "Adam count/m/v", "JAX RNG", "NumPy RNG", "Python RNG",
                              "environment/action/observation RNG", "loop cursor", "counters",
                              "batch digest", "diagnostics", "output cursors"],
                    saved_unix=time.time())
    atomic_json(path.with_suffix(".json"), manifest)
    atomic_json(main / "latest_checkpoint.json", manifest)
    return manifest


def load_checkpoint(main, initial, config_sha, checkpoint=None):
    import flax.serialization
    manifest = read(main / "latest_checkpoint.json") if checkpoint is None else read(checkpoint.with_suffix(".json"))
    path = main / manifest["file"]
    if sha(path) != manifest["sha256"]:
        raise RuntimeError("checkpoint checksum mismatch")
    with path.open("rb") as f:
        payload = pickle.load(f)
    if payload["format"] != 1 or payload["config_sha256"] != config_sha:
        raise RuntimeError("checkpoint format/config identity mismatch")
    agent = flax.serialization.from_state_dict(initial, payload["agent"])
    step = payload["state"]["step"]
    if int(agent.network.opt_state[0].count) != step or int(agent.network.step) != step + 1:
        raise RuntimeError("restored Adam / cursor step mismatch")
    return agent, payload, manifest


def append_csv(path, row):
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def mark_failure(main, context, error, state=None, attempt=None):
    """Publish failure BEFORE checkpoint IO or subprocess cleanup can block."""
    data = dict(status="failed", failure_unix=time.time(), pid=os.getpid(),
                error_type=type(error).__name__, error=str(error),
                traceback=traceback.format_exc(), context=copy.deepcopy(context),
                attempted_step=context.get("attempted_step"),
                committed_step=state["step"] if state else context.get("committed_step", 0),
                formal_comparison_complete=False)
    atomic_json(main / "failure.json", data)
    atomic_json(main / "FAILED", data)
    progress = dict(data, step=data["committed_step"], target_steps=100000)
    if state:
        progress.update(counters=state["counters"], native_batch_digest=state["digest"].hex())
    atomic_json(main / "progress.json", progress)
    if attempt:
        atomic_json(main / "attempts" / attempt / "failure.json", data)
    return data
