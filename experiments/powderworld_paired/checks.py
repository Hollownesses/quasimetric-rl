"""Independent analytic checks for the objective derivatives and normalized AWR advantage."""
import jax
import jax.numpy as jnp
import numpy as np

from training import DeliveredNetwork, METHODS, critic_objective, embeddings


def check_gradients(cfg):
    d = np.array([0.7, 1.4, 2.0], np.float32)
    p = np.array([0.5, 0.3, 0.2], np.float32)
    push, lam = 3.25, 1.7
    budget, penalty = cfg["squared_budget"], cfg["max_lambda"]
    x = np.maximum(d-1, 0)
    norm = np.linalg.norm(x)
    expected = (
        (-1.0, 2*lam*p*x, budget - np.dot(p, x**2), 1.0),
        (-1.0, np.array([0, 0, 2*penalty*x.max()]), 0.0, 1.0+x.max()),
        (-1/(1+norm), push*x / (norm*(1+norm)**2), 0.0, 1.0+norm),
        (-1.0, 2*(x > 0), 0.0, 1.0),
    )
    for i, _ in enumerate(METHODS):
        def loss(push, d, lam):
            return critic_objective(i, push, d, p, lam, budget, penalty)[0]

        dq, de, dl = jax.grad(loss, (0, 1, 2))(push, d, lam)
        scale = critic_objective(i, push, d, p, lam, budget, penalty)[1]
        for actual, ref in zip((dq, de, dl, scale), expected[i]):
            np.testing.assert_allclose(actual, ref, rtol=2e-6, atol=2e-7)
        np.testing.assert_array_equal(jax.grad(loss, 1)(push, jnp.ones(3), lam), np.zeros(3))


def check_awr(agent, graph, goal_ids):
    """Compare the indexed training path to a direct forward pass on official six-channel pixels."""
    net = agent.network
    pixels = jnp.asarray(graph.pixels)
    src, actions, dst = graph.edges.T
    phi = embeddings(net, pixels, net.params)
    direct = net.select("value")
    s_raw = direct(pixels[src], pixels[goal_ids])
    t_raw = direct(pixels[dst], pixels[goal_ids])
    logp = net.select("actor")(pixels[src], pixels[goal_ids]).log_prob(actions)
    batch = dict(observations=src, actions=actions, next_observations=dst, actor_goals=goal_ids)
    for scale in (1.0, 2.5):
        wrapped = agent.replace(network=DeliveredNetwork(net, pixels, phi, scale))

        def per_row(row):
            loss, info = wrapped.actor_loss(row, net.params)
            return loss, info["adv"]

        loss, adv = jax.vmap(per_row)(batch)
        direct_adv = (s_raw-t_raw)/scale
        expected = -jnp.minimum(jnp.exp(agent.config["alpha"]*direct_adv), 100.0)*logp
        np.testing.assert_allclose(adv, direct_adv, rtol=2e-4, atol=5e-6)
        np.testing.assert_allclose(loss, expected, rtol=1e-4, atol=5e-6)
