"""Supervise a run; even SIGKILL/native crashes publish failure immediately."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiments.ogbench_calibrated_max_v3.state import atomic_json, read


def supervise(args):
    root = args.output.resolve()
    main = root / "main"
    attempt = f"{time.time_ns()}_{os.getpid()}"
    command = [sys.executable, "-u", "-m", "experiments.ogbench_calibrated_max_v3.run", "train",
               "--raw", str(args.raw.resolve()), "--output", str(root), "--attempt", attempt]
    if args.resume:
        command.append("--resume")
    for flag, value in (("--checkpoint", args.checkpoint), ("--stop-after", args.stop_after), ("--fail-at", args.fail_at)):
        if value is not None:
            command.extend([flag, str(value)])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", MPLBACKEND="Agg",
               MPLCONFIGDIR="/private/tmp/qrl-max-mpl", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    start = time.time()
    console = main / f"console_{attempt}.log"
    with console.open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        record = dict(launcher_pid=os.getpid(), training_pid=process.pid, command=command,
                      start_unix=start, attempt=attempt, console=str(console.relative_to(main)))
        atomic_json(main / "launcher.json", record)
        atomic_json(main / "launches" / f"{attempt}.json", record)
        def forward(signum, frame):
            if process.poll() is None:
                process.send_signal(signum)
        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        print(str(record), flush=True)
        code = process.wait()
    end = time.time()
    completed = (main / "COMPLETE").exists()
    stopped = (main / "STOPPED.json").exists() and read(main / "STOPPED.json").get("attempt") == attempt
    if code != 0 or not (completed or stopped):
        if (main / "failure.json").exists() and read(main / "failure.json").get("pid") == process.pid:
            failure = read(main / "failure.json")
        else:
            context = read(main / "inflight.json") if (main / "inflight.json").exists() else {}
            failure = dict(status="failed", failure_unix=end, pid=process.pid,
                           error_type="WorkerExited", error=f"training process exited {code}",
                           attempted_step=context.get("attempted_step"),
                           committed_step=context.get("committed_step", 0), context=context,
                           formal_comparison_complete=False,
                           latest_durable_checkpoint=read(main / "latest_checkpoint.json") if (main / "latest_checkpoint.json").exists() else None)
        failure.update(launcher_exit_code=code, launcher_observed_exit_unix=end)
        atomic_json(main / "failure.json", failure)
        atomic_json(main / "FAILED", failure)
        previous = read(main / "progress.json") if (main / "progress.json").exists() else {}
        previous.update(status="failed", step=failure["committed_step"], failure=failure,
                        formal_comparison_complete=False, updated_unix=end)
        atomic_json(main / "progress.json", previous)
        atomic_json(main / "launches" / f"{attempt}_failure.json", failure)
        if code == 0:
            code = 4
    runtime = dict(exit_code=code, start_unix=start, end_unix=end, elapsed_seconds=end-start,
                   training_pid=process.pid, attempt=attempt)
    atomic_json(main / "runtime.json", runtime)
    atomic_json(main / "launches" / f"{attempt}_runtime.json", runtime)
    subprocess.call([sys.executable, "-m", "experiments.ogbench_calibrated_max_v3.report", "--output", str(root)], env=env)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--fail-at", type=int)
    args = parser.parse_args()
    with (args.output / "main/supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(supervise(args))


if __name__ == "__main__":
    main()
