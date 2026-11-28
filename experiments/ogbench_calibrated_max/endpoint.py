"""Load the completed endpoint, exposing calibrated distance and native actor."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import jax


@jax.jit
def raw_distance(agent, observations, goals):
    return agent.network.select("value")(observations, goals)


@dataclass(frozen=True)
class Endpoint:
    agent: object
    alpha: float

    def distance(self, observations, goals):
        return raw_distance(self.agent, observations, goals) / self.alpha

    def sample_actions(self, *args, **kwargs):
        return self.agent.sample_actions(*args, **kwargs)


def load(path):
    """Require the verified fixed endpoint; never calibrate from a minibatch."""
    path = Path(path)
    protocol = json.loads((path / "frozen_config.json").read_text())
    done = json.loads((path / "completion.json").read_text())
    assert done["steps"] == 100000 and (path / "COMPLETE").exists()
    checkpoint = path / "params_100000.pkl"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == done["final_checkpoint_sha256"]
    raw = Path(protocol["raw_root"])
    sys.path.insert(0, str(raw / "experiments/ogbench_critic"))
    import common
    from utils.flax_utils import restore_agent
    from experiments.ogbench_calibrated_max.agent import CalibratedMaxAgent
    import numpy as np
    config = protocol["agent_config"]
    for key in ("value_hidden_dims", "actor_hidden_dims"):
        config[key] = tuple(config[key])
    initial = CalibratedMaxAgent.create(0, np.zeros((1, 2), np.float32),
                                         np.zeros((1, 2), np.float32), config)
    agent = restore_agent(initial, str(path), 100000)
    audit = json.loads((path / "audit_100000.json").read_text())
    assert audit["step"] == 100000 and audit["complete_logged_edges"] == 1000000
    assert np.isfinite(audit["calibration_alpha"]) and audit["calibration_alpha"] >= 1
    return Endpoint(agent=agent, alpha=audit["calibration_alpha"])
