"""Paired pixel IQE updates. No reference cost or preferred action is an input."""
import functools

from agents.qrl import QRLAgent, get_config
import jax
import jax.numpy as jnp
import numpy as np

from fixture import digest, edge_weights


METHODS = ("squared", "max", "A", "B")
LABELS = {"squared": "原平方松弛 + 线性推远", "max": "最大值法", "A": "方案 A", "B": "方案 B"}


def schedule(graph, cfg, steps):
    """Sample pixel-query indices from topology only, independently of edge frequencies."""
    qrng, frng, arng = (np.random.default_rng(seed) for seed in np.random.SeedSequence(cfg["schedule_seed"]).spawn(3))
    support = np.argwhere(graph.reach & ~np.eye(len(graph.reach), dtype=bool)).astype(np.int32)
    final = support[support[:, 1] == graph.final_goal]
    queries = np.concatenate([
        support[qrng.integers(len(support), size=(steps, cfg["query_batch_uniform"]))],
        final[frng.integers(len(final), size=(steps, cfg["query_batch_final_goal"]))]
    ], axis=1)
    # One goal per source and update. Every observed action at that source
    # can still reach this goal, including via the redraw loop.
    src, _, dst = graph.edges.T
    actor_goals = np.empty((steps, len(src)), dtype=np.int32)
    for s in np.unique(src):
        rows = src == s
        available = np.all(graph.reach[dst[rows]], axis=0)
        available[s] = False
        actor_goals[:, rows] = arng.choice(np.flatnonzero(available), size=steps)[:, None]
    return queries, actor_goals


def training_weights(graph, cfg, mirror):
    w = edge_weights(graph, cfg, mirror)
    src = graph.edges[:, 0]
    outgoing = np.bincount(src, weights=w)
    # The AWR (s,g) marginal stays identical. Only the conditional action
    # likelihood within that query uses the route frequency.
    actor = w / outgoing[src] / len(np.unique(src))
    return w / w.sum(), actor.astype(np.float32)


def initialize(graph, action_count, cfg):
    config = get_config().to_dict()
    config.update(encoder=cfg["encoder"], discrete=True, actor_loss="awr", quasimetric_type="iqe",
                  actor_hidden_dims=tuple(cfg["hidden_dims"]), value_hidden_dims=tuple(cfg["hidden_dims"]),
                  alpha=cfg["awr_alpha"], eps=cfg["squared_budget"], lr=cfg["learning_rate"],
                  latent_dim=cfg["latent_dim"], max_lambda=cfg["max_lambda"])
    return QRLAgent.create(cfg["network_seed"], graph.pixels[:1], np.array([action_count - 1]), config)


def tree_digest(tree):
    return digest(*jax.tree_util.tree_leaves(tree))


def embeddings(network, pixels, params):
    # The official IQE's info interface exposes phi. XLA prunes the unused
    # distance and duplicate encoder call. Re-encode all states on every update.
    _, phi, _ = network.select("value")(pixels, pixels, info=True, params=params)
    return phi


def edge_l2(x):
    # Exact Euclidean norm, with the zero subgradient at the all-feasible point.
    sq = jnp.sum(x * x)
    positive = sq > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, sq, 1.0)), 0.0)


def critic_objective(method, push, edge_d, p, lam, budget, max_lambda):
    x = jax.nn.relu(edge_d - 1.0)

    def squared():
        h = jnp.dot(p, x**2)
        critic = -push + jax.lax.stop_gradient(lam) * h
        dual = lam * (budget - jax.lax.stop_gradient(h))
        return critic + dual, 1.0

    def maximum():
        t = jnp.max(x)
        return -push + max_lambda * t**2, 1.0 + t

    def feasible():
        scale = 1.0 + edge_l2(x)
        return -push / scale, scale

    def hinge():
        return -push + 2.0 * jnp.sum(x), 1.0

    return jax.lax.switch(method, [squared, maximum, feasible, hinge])


class DeliveredNetwork:
    """Give the unmodified upstream QRLAgent.actor_loss indexed pixels and delivered distances."""

    def __init__(self, network, pixels, phi, scale):
        self.network, self.pixels, self.phi, self.scale = network, pixels, phi, scale

    def select(self, name):
        if name == "value":
            def value(s, g):
                raw = self.network.select("value")(self.phi[s], self.phi[g], is_phi=True)
                return jax.lax.stop_gradient(raw / self.scale)
            return value
        if name == "actor":
            def actor(s, g, params):
                return self.network.select("actor")(self.pixels[s], self.pixels[g], params=params)
            return actor
        raise KeyError(name)


@jax.jit
def update(agent, pixels, edges, p, actor_p, method, queries, actor_goals):
    src, action, dst = edges.T
    net = agent.network

    def loss(params):
        phi = embeddings(net, pixels, params)
        distance = functools.partial(net.select("value"), is_phi=True, params=params)
        edge_d = distance(phi[src], phi[dst])
        push = distance(phi[queries[:, 0]], phi[queries[:, 1]]).mean()
        critic, scale = critic_objective(method, push, edge_d, p, net.select("lam")(params=params),
                                         agent.config["eps"], agent.config["max_lambda"])
        # Average the actual upstream discrete AWR per example with explicit
        # conditional action weights. Its advantage has no gradient to the critic.
        awr = agent.replace(network=DeliveredNetwork(net, pixels, phi, scale))
        rows = dict(observations=src, actions=action, next_observations=dst, actor_goals=actor_goals)

        def one(row):
            return awr.actor_loss(row, params)[0]

        actor = jnp.dot(actor_p, jax.vmap(one)(rows))
        return critic + actor

    value, grads = jax.value_and_grad(loss)(net.params)
    return agent.replace(network=net.apply_gradients(grads)), value


@jax.jit
def endpoint(agent, pixels, edges, p, method, start, goals):
    net = agent.network
    phi = embeddings(net, pixels, net.params)
    raw = net.select("value")(phi[:, None], phi[None, :], is_phi=True)
    edge_d = raw[edges[:, 0], edges[:, 2]]
    lam = net.select("lam")()
    _, scale = critic_objective(method, 0.0, edge_d, p, lam, agent.config["eps"], agent.config["max_lambda"])
    obs = jnp.broadcast_to(pixels[start], (len(goals), *pixels.shape[1:]))
    probs = net.select("actor")(obs, pixels[goals]).probs
    return raw, raw / scale, scale, lam, probs
