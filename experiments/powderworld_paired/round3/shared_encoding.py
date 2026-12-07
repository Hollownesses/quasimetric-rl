"""Reuse critic embeddings inside one paired public-training update."""

import jax

from agents.qrl import QRLAgent
from public_train import HingeAgent
from training import embeddings


ROLES = ("observations", "next_observations", "value_goals", "actor_goals")


class EncodedNetwork:
    def __init__(self, network, batch, params):
        self.network = network
        self.images = tuple(batch[role] for role in ROLES)
        self.latents = tuple(embeddings(network, images, params) for images in self.images)

    def select(self, name):
        module = self.network.select(name)
        if name == "value":
            def distance(source, goal, params=None):
                left, right = self.latents[source], self.latents[goal]
                if params is None:
                    # The upstream AWR critic acts as a fixed target.
                    left, right = jax.lax.stop_gradient((left, right))
                return module(left, right, is_phi=True, params=params)
            return distance
        if name == "actor":
            def actor(source, goal, params):
                return module(self.images[source], self.images[goal], params=params)
            return actor
        return module


class SharedEncoding:
    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        indexed = dict(batch)
        indexed.update(zip(ROLES, range(len(ROLES))))
        scoring = self.replace(network=EncodedNetwork(self.network, batch, grad_params))
        return QRLAgent.total_loss.__wrapped__(scoring, indexed, grad_params, rng)


class SharedQRL(SharedEncoding, QRLAgent):
    pass


class SharedHinge(SharedEncoding, HingeAgent):
    pass


def with_shared_encoding(agents):
    classes = {"QRL": SharedQRL, "B": SharedHinge}
    return {name: classes[name](agent.rng, agent.network, agent.config) for name, agent in agents.items()}
