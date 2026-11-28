"""One compiled maximum-risk value/gradient, followed by one official Adam step.

The outer update is deliberately NOT jitted. This is a compilation boundary:
selection, reported distances, risk and its gradient come from exactly the same
256-edge forward, including when the independent audit requests that value.
No batch-one reevaluation or cross-executable equality assumption is used.
"""
import jax
import jax.numpy as jnp
from agents.qrl import QRLAgent


class CoherentMaxAgent(QRLAgent):
    def update(self, batch):
        raise RuntimeError("use update_with_risk with the current canonical maximum_value_and_grad result")

    def value_loss(self, batch, grad_params):
        d = self.network.select("value")(
            batch["observations"], batch["value_goals"], params=grad_params)
        query = (100 * jax.nn.softplus(5 - d / 100)).mean()
        return query, dict(total_loss=query, value_loss=query, d_neg_loss=query,
                          d_neg_mean=d.mean(), d_neg_max=d.max(), d_neg_min=d.min())

    def update_with_risk(self, batch, risk_result):
        risk, risk_info, risk_grad = risk_result
        rng, native_grad, info = native_gradients(self, batch)
        updated, grad_info = apply_joint_gradient(self, native_grad, risk_grad, rng)
        info = dict(info, **grad_info)
        info.update({"value/" + key: value for key, value in risk_info.items()})
        for key in ("value/total_loss", "value/value_loss"):
            info[key] = info[key] + self.config["max_penalty"] * risk
        return updated, info


@jax.jit
def maximum_value_and_grad(agent, source, target, source_rows):
    """Canonical forward AND derivative. A single maximizing edge is a subgradient.

    Taking argmax(distance) also selects a valid subgradient when every risk is
    zero; every derivative is then zero. No independently calculated scalar is
    substituted into this loss (which would sever or mis-scale its gradient).
    """
    def loss(params):
        d = agent.network.select("value")(source, target, params=params)
        pos = jnp.argmax(d)
        selected = d[pos]
        risk = jnp.square(jax.nn.relu(selected - 1))
        return risk, dict(candidate_distances=d, selected_candidate_position=pos,
                          selected_source_row=source_rows[pos],
                          selected_edge_distance=selected, selected_max_risk=risk)
    (risk, info), grad = jax.value_and_grad(loss, has_aux=True)(agent.network.params)
    return risk, info, grad


@jax.jit
def native_gradients(agent, batch):
    new_rng, rng = jax.random.split(agent.rng)
    # Inherited total_loss retains official actor/dynamics functions, shared
    # encoder gradients, sampler and random-key splitting, with query-only value.
    grad, info = jax.grad(lambda p: agent.total_loss(batch, p, rng=rng), has_aux=True)(agent.network.params)
    return new_rng, grad, info


@jax.jit
def apply_joint_gradient(agent, native_grad, risk_grad, rng):
    grad = jax.tree_util.tree_map(
        lambda a, b: a + agent.config["max_penalty"] * b, native_grad, risk_grad)
    leaves = jax.tree_util.tree_leaves(grad)
    info = {"grad/max": jnp.max(jnp.stack([jnp.max(x) for x in leaves])),
            "grad/min": jnp.min(jnp.stack([jnp.min(x) for x in leaves])),
            "grad/norm": jnp.sum(jnp.stack([jnp.linalg.norm(x) for x in leaves]))}
    updated = agent.replace(network=agent.network.apply_gradients(grads=grad), rng=rng)
    info["state/finite"] = jnp.all(jnp.stack([
        jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(updated)]))
    return updated, info
