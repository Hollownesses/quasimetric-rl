"""Two-player ExtraAdam with independent rates and an explicit gradient clock.

The operator must already negate gradients of maximization parameters. Parameter
groups are arbitrary pytree entries; this update has no graph or oracle inputs.
"""
import jax
import jax.numpy as jnp
import optax


def rate_factor(gradient_calls, schedule):
    if schedule == 'constant':
        return jnp.asarray(1.0)
    if schedule != 'cosine_40k_100k_floor01':
        raise ValueError(schedule)
    progress = jnp.clip((gradient_calls - 40000) / 60000, 0.0, 1.0)
    return 0.01 + 0.99 * (1 + jnp.cos(jnp.pi * progress)) / 2


def extraadam_step(params, state, operator, normalizer, rates):
    """Two moment updates; both increments start from the original parameters."""
    def apply(base, direction):
        return {k: jax.tree_util.tree_map(
            lambda p, d: p - rates[k] * d, base[k], direction[k]) for k in base}

    first, intermediate_state = normalizer.update(operator(params), state, params)
    predicted = apply(params, first)
    second, next_state = normalizer.update(operator(predicted), intermediate_state, predicted)
    return apply(params, second), next_state


def adam_normalizer():
    return optax.scale_by_adam(b1=0.0, b2=0.999, eps=1e-8)
