"""Locate the repository's pinned, unmodified OGBench checkout."""
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PIN = HERE.parent / "ogbench_official_qrl"


def prepare():
    relative = Path("experiments/ogbench_official_qrl/vendor/ogbench")
    repo = HERE.parents[1]
    override = os.environ.get("OGBENCH_ROOT")
    candidates = [Path(override)] if override else [
        repo / relative, repo.parent / "quasimetric-rl-topology-improvements" / relative
    ]
    source = next((p.resolve() for p in candidates if (p / "impls/agents/qrl.py").is_file()), None)
    if source is None:
        raise FileNotFoundError("Set OGBENCH_ROOT to the checkout from experiments/ogbench_official_qrl/setup.sh")
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != (PIN / "OFFICIAL_COMMIT").read_text().strip():
        raise ValueError(f"Unexpected OGBench revision {commit}")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--", "ogbench", "impls"], check=True)
    sys.path[:0] = [str(source), str(source / "impls")]
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/powderworld-paired-mpl")
    return commit
