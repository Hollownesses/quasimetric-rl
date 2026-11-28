"""Real 500-step checkpoint, process exit, injected failure and exact continuation."""
import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from experiments.ogbench_calibrated_max_v3.state import atomic_json, read, sha
from experiments.ogbench_calibrated_max_v3.run import source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    verify = root / "verification"
    verify.mkdir(parents=True, exist_ok=True)
    assert read(verify / "numerics/numerics.json")["passed"]
    frozen_sources = source_hashes()
    atomic_json(verify / "source_sha256.json", frozen_sources)
    started = time.time()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1",
               MPLCONFIGDIR="/private/tmp/qrl-max-mpl", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def command(module, output, extra=()):
        return [sys.executable, "-u", "-m", "experiments.ogbench_calibrated_max_v3." + module,
                *extra, "--raw", str(args.raw.resolve()), "--output", str(output)]

    def run(output, extra=(), expected=0):
        print(json.dumps(dict(event="start_process", output=str(output), arguments=list(extra))), flush=True)
        code = subprocess.call(command("launch", output, extra), env=env)
        if code != expected:
            raise RuntimeError(f"verification worker exit {code}, expected {expected}; inspect {output}")
        return read(output / "main/runtime.json")

    pilot = verify / "pilot"
    subprocess.run(command("run", pilot, ["freeze", "--verification"]), check=True, env=env)
    # One uninterrupted execution crosses the real scheduled 500-step boundary.
    # It exits at 502 so the continuation has a reference, not just 'it ran'.
    pilot_runtime = run(pilot, ["--stop-after", "502"])
    reference_manifest = read(pilot / "main/latest_checkpoint.json")
    with (pilot / "main" / reference_manifest["file"]).open("rb") as f:
        reference = pickle.load(f)
    assert reference["state"]["step"] == 502
    candidates = list((pilot / "main/checkpoints").glob("state_000500_scheduled_*.json"))
    assert len(candidates) == 1
    checkpoint500 = read(candidates[0])
    assert checkpoint500["step"] == 500 and checkpoint500["phase"] == "post_update"
    with (pilot / "main" / checkpoint500["file"]).open("rb") as f:
        saved500 = pickle.load(f)
    assert saved500["agent"]["network"]["opt_state"]["0"]["count"] == 500
    clone = verify / "restored"
    shutil.copytree(pilot, clone)
    atomic_json(clone / "verification_clone.json", dict(source=str(pilot),
                purpose="replay scheduled step 500 after original process exited", checkpoint=checkpoint500))
    failure_runtime = run(clone, ["--resume", "--checkpoint", str(clone / "main" / checkpoint500["file"]),
                                  "--fail-at", "501"], expected=2)
    failure = read(clone / "main/failure.json")
    assert read(clone / "main/progress.json")["status"] == "failed"
    assert failure["attempted_step"] == 501 and failure["committed_step"] == 500
    context = failure["context"]
    assert context["injected_failure"] and isinstance(context["selected_source_row"], int)
    assert np.isfinite(context["selected_max_risk"]) and len(context["native_candidate_distances"]) == 256
    assert failure["failure_unix"] <= failure["emergency_checkpoint"]["saved_unix"]
    atomic_json(verify / "injected_failure_proof.json", failure)
    restored_runtime = run(clone, ["--resume", "--stop-after", "502"])
    restored_manifest = read(clone / "main/latest_checkpoint.json")
    with (clone / "main" / restored_manifest["file"]).open("rb") as f:
        restored = pickle.load(f)
    sys.path.insert(0, str(args.raw.resolve() / "experiments/ogbench_critic"))
    import common
    assert common.tree_equal(reference["agent"], restored["agent"])
    for key in ("numpy", "python", "environment", "action_space", "observation_space"):
        assert pickle.dumps(reference["random"][key], protocol=4) == pickle.dumps(restored["random"][key], protocol=4), key
    assert reference["state"]["digest"] == restored["state"]["digest"]
    assert restored["state"]["counters"]["committed_updates"] == 502
    extra_reads = restored["state"]["counters"]["native_training_transition_reads"] - reference["state"]["counters"]["native_training_transition_reads"]
    assert extra_reads == 1024, "failed attempt's actual data access must not disappear"
    for name in ("eval.csv",):
        assert (pilot / "main" / name).read_bytes() == (clone / "main" / name).read_bytes()
    audit = read(pilot / "main/separation_500.json")
    replay_audit = read(clone / "main/separation_500.json")
    for key in ("global_max_risk", "canonical_max_risk", "global_worst_source_row", "passed"):
        assert audit[key] == replay_audit[key]
    continuation = dict(passed=True, saved_step=500, continued_to=502,
        original_process_exited=True, exact_full_agent_including_Adam_and_JAX_rng=True,
        exact_numpy_python_environment_rng=True, exact_native_batch_digest=True,
        no_duplicate_evaluation_rows=True, failed_update_not_committed=True,
        failed_attempt_extra_transition_reads=extra_reads, checkpoint500=checkpoint500,
        reference_checkpoint=reference_manifest, restored_checkpoint=restored_manifest,
        reference_agent_digest=common.tree_digest(reference["agent"]),
        restored_agent_digest=common.tree_digest(restored["agent"]),
        pilot_runtime=pilot_runtime, injected_failure_runtime=failure_runtime, resume_runtime=restored_runtime)
    atomic_json(verify / "continuation_proof.json", continuation)

    # Exercise the independent supervisor, not just Python's exception handler.
    log_path = verify / "sigkill_supervisor.log"
    with log_path.open("x") as log:
        supervisor = subprocess.Popen(command("launch", clone, ["--resume", "--stop-after", "503"]),
                                      stdout=log, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 120
        victim = None
        while time.monotonic() < deadline:
            if supervisor.poll() is not None:
                raise RuntimeError("SIGKILL verification worker exited before injection")
            launch = read(clone / "main/launcher.json")
            path = clone / "main/inflight.json"
            if launch["launcher_pid"] == supervisor.pid and path.exists():
                inflight = read(path)
                if inflight.get("pid") == launch["training_pid"] and inflight.get("attempted_step") == 503:
                    victim = launch["training_pid"]
                    killed_at = time.time()
                    os.kill(victim, signal.SIGKILL)
                    break
            time.sleep(.05)
        if victim is None:
            supervisor.terminate()
            raise RuntimeError("SIGKILL verification setup timed out")
        supervisor.wait(timeout=60)
    killed = read(clone / "main/failure.json")
    assert killed["pid"] == victim and killed["launcher_exit_code"] == -9
    assert read(clone / "main/progress.json")["status"] == "failed"
    delay = killed["launcher_observed_exit_unix"] - killed_at
    assert delay < 5, f"supervisor failure publication delayed by {delay}s"
    atomic_json(verify / "sigkill_proof.json", dict(passed=True, failure=killed, killed_unix=killed_at,
                detection_seconds=delay, training_pid=victim))
    # Also demonstrate last-durable-state recovery after an uncatchable exit.
    run(clone, ["--resume", "--stop-after", "503"])
    assert read(clone / "main/latest_checkpoint.json")["step"] == 503
    assert source_hashes() == frozen_sources
    result = dict(passed=True, source_sha256=frozen_sources, actual_scheduled_checkpoint_step=500,
                  continued_to=503, exact_continuation=continuation,
                  injected_exception_failed_immediately=True, sigkill_supervisor_passed=True,
                  sigkill_detection_seconds=delay, numerics_sha256=sha(verify / "numerics/numerics.json"),
                  elapsed_seconds=time.time()-started, formal_weights_reused=False,
                  solver="current full support Metal candidates + single canonical JAX risk/gradient",
                  independent_audits=[read(p) for p in sorted((pilot / "main").glob("separation_*.json"))])
    atomic_json(verify / "verification.json", result)
    print(json.dumps(dict(passed=True, verification=str(verify / "verification.json"), seconds=result["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()
