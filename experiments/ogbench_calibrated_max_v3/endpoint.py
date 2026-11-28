"""Load only a completed, audited fixed 100k endpoint for existing evaluations."""
from pathlib import Path
import sys
import numpy as np
from experiments.ogbench_calibrated_max_v3.state import read, sha


def load(path):
    path = Path(path)
    if not (path / "COMPLETE").exists() or (path / "FAILED").exists():
        raise RuntimeError("a complete, nonfailed fixed 100k endpoint is required")
    protocol, done = read(path / "frozen_config.json"), read(path / "completion.json")
    if done["step"] != 100000 or not done["formal_comparison_complete"]:
        raise RuntimeError("fixed endpoint evaluation incomplete")
    if sha(path / "params_100000.pkl") != done["final_checkpoint_sha256"]:
        raise RuntimeError("final checkpoint changed")
    sys.path.insert(0, str(Path(protocol["raw_root"]) / "experiments/ogbench_critic"))
    import common
    from utils.flax_utils import restore_agent
    from experiments.ogbench_calibrated_max_v3.agent import CoherentMaxAgent
    from experiments.ogbench_calibrated_max.endpoint import Endpoint
    config = protocol["agent_config"]
    for key in ("actor_hidden_dims", "value_hidden_dims"):
        config[key] = tuple(config[key])
    initial = CoherentMaxAgent.create(0, np.zeros((1, 2), np.float32), np.zeros((1, 2), np.float32), config)
    agent = restore_agent(initial, str(path), 100000)
    audit = read(path / "separation_100000.json")
    if not audit["passed"] or audit["edges"] != 1000000:
        raise RuntimeError("final independent full-support audit did not pass")
    return Endpoint(agent, audit["calibration_alpha"])
