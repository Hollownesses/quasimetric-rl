"""Independent finite-difference and inactive-constraint checks of the risk gradient."""
import argparse
import copy
from pathlib import Path
import sys
import numpy as np
from experiments.ogbench_calibrated_max_v3.state import read, atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.raw.resolve() / "experiments/ogbench_critic"))
    import common
    import jax
    import jax.numpy as jnp
    from utils.flax_utils import restore_agent
    from experiments.ogbench_calibrated_max_v3.agent import CoherentMaxAgent, maximum_value_and_grad
    config = read(Path("results/ogbench_calibrated_max_v2_20261123/main/frozen_config.json"))["agent_config"]
    for key in ("actor_hidden_dims", "value_hidden_dims"):
        config[key] = tuple(config[key])
    env, data, _ = common.load_data(config)
    env.close()
    initial = CoherentMaxAgent.create(0, np.zeros((1, 2), np.float32), np.zeros((1, 2), np.float32), config)
    agent = restore_agent(initial, "results/ogbench_calibrated_max_20261123/main", 50000)
    valid = np.asarray(data.dataset.valid_idxs)
    rows = valid[np.linspace(0, len(valid)-1, 256, dtype=int)]
    rows[0] = 812301  # Fixed fixture only; never supplied to the training oracle.
    obs = np.asarray(data.dataset["observations"])
    def evaluate(a):
        return maximum_value_and_grad(a, obs[rows], obs[rows+1], rows.astype(np.int32))
    risk, info, grad = evaluate(agent)
    derivative = float(grad["modules_value"]["alpha"]["value"])
    h = .01
    values, selected = [], []
    for sign in (-1, 1):
        params = copy.deepcopy(agent.network.params)
        params["modules_value"]["alpha"]["value"] += sign * h
        shifted = agent.replace(network=agent.network.replace(params=params))
        v, aux, _ = evaluate(shifted)
        values.append(float(v))
        selected.append(int(aux["selected_source_row"]))
    assert selected[0] == selected[1] == int(info["selected_source_row"])
    fd = (values[1] - values[0]) / (2 * h)
    relative = abs(fd - derivative) / max(abs(fd), abs(derivative), 1e-8)
    assert abs(derivative) > 1e-4 and relative < .005
    zero = copy.deepcopy(agent.network.params)
    zero["modules_value"] = jax.tree_util.tree_map(jnp.zeros_like, zero["modules_value"])
    zero_agent = agent.replace(network=agent.network.replace(params=zero))
    zero_risk, _, zero_grad = evaluate(zero_agent)
    assert float(zero_risk) == 0
    assert all(np.count_nonzero(np.asarray(x)) == 0 for x in jax.tree_util.tree_leaves(zero_grad))
    result = dict(passed=True, maximum_risk=float(risk), selected_edge=int(info["selected_source_row"]),
                  alpha_autodiff=derivative, alpha_centered_difference=fd,
                  relative_error=relative, step_size=h, argmax_unchanged=True,
                  inactive_constraints_have_exact_zero_gradient=True)
    atomic_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
