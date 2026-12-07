"""Revised signed protection with independent widths and maximum team mixing.

Implements adaptive_gradient_adjustment_revision.md independently of the legacy
adaptive solvers. Constraints apply to each conditional PPO gradient pair before
shared-actor pooling, entropy, clipping and Adam, not to realized episode returns.
"""

import jax
import jax.numpy as jnp

from .state_priority import group_dot


def protection_levels(gaps, h_positive, h_negative):
    """Signed half-saturation coordinates: rho(H+) = .5, rho(H-) = -.5."""
    width = jnp.where(gaps >= 0, h_positive, -h_negative)
    return jax.lax.stop_gradient(jnp.tanh((.5 * jnp.log(3.)) * (gaps / width)))


def total_reward_protection(past_returns, individual_values, h_positive, h_negative):
    """Freeze pre-action mean(C+V)-(C+V), preserving small V gaps and exact ties."""
    if past_returns.shape != individual_values.shape:
        raise ValueError('Past returns and individual values must have the same shape')

    def gap(x):
        relative = x - x[..., :1]
        n = x.shape[-1]
        return (relative.sum(axis=-1, keepdims=True) - n * relative) / n

    gaps = jax.lax.stop_gradient(gap(past_returns) + gap(individual_values))
    return gaps, protection_levels(gaps, h_positive, h_negative)


def maximum_collective_weight(a, b, rho):
    """Maximize beta on [0,1] subject to (1-beta)*a+beta*b >= tau(rho)."""
    required = jnp.where(rho >= 0, rho * a, jnp.where(b < 0, rho * (-b), 0.))
    binding = b < required
    # Safe unused denominator keeps zero gradients and exact ties finite under JIT.
    denominator = jnp.where(binding, a - b, 1.)
    beta = jnp.where(binding, jnp.clip((a - required) / denominator, 0., 1.), 1.)
    return beta, required


def grouped_adaptive_revision(individual, collective, counts, rho):
    """Trees [N,G,...]: project conflicts, solve each pair, pool by sample count.

The collective endpoint is preferred even when its directional derivative is
smaller than at the personal endpoint. This is the deliberate nonconflict
objective change from legacy adaptive mixing. Empty groups contribute nothing.
"""
    active = counts > 0
    b = group_dot(individual, collective)
    col_norm2 = group_dot(collective, collective)
    # Guard only zero, so small nonzero gradients retain the specified projection.
    factor = b / jnp.where(col_norm2 > 0, col_norm2, 1.)

    def endpoint(u, c):
        shape = u.shape[:2] + (1,) * (u.ndim - 2)
        return jnp.where((b < 0).reshape(shape), u - factor.reshape(shape) * c, u)

    personal = jax.tree_util.tree_map(endpoint, individual, collective)
    a = group_dot(individual, personal)
    beta, required = maximum_collective_weight(a, b, rho)

    def mix(u, c):
        shape = u.shape[:2] + (1,) * (u.ndim - 2)
        w = beta.reshape(shape)
        adjusted = jnp.where(w == 0, u, jnp.where(w == 1, c, (1-w)*u + w*c))
        return jnp.where(active.reshape(shape), adjusted, 0.)

    adjusted = jax.tree_util.tree_map(mix, personal, collective)
    weights = counts / jnp.maximum(counts.sum(), 1)

    def pool(x):
        shape = x.shape[:2] + (1,) * (x.ndim - 2)
        return (weights.reshape(shape) * x).sum(axis=(0, 1))

    direction = jax.tree_util.tree_map(pool, adjusted)
    shared = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (*counts.shape, *x.shape)), direction)
    ind_norm2 = group_dot(individual, individual)
    metrics = {'beta': jnp.where(active, beta, 0.)}
    for name, tree in (('local', adjusted), ('shared', shared)):
        dot = group_dot(individual, tree)
        margin = dot - required
        tolerance = 2e-6 * (jnp.sqrt(ind_norm2 * group_dot(tree, tree)) + jnp.abs(required))
        metrics[name + '_violation'] = active & (margin < -tolerance)
        metrics['min_' + name + '_margin'] = jnp.where(
            active.any(), jnp.where(active, margin, jnp.inf).min(), 0.)
    metrics['lower_bound'] = jnp.where(active, required, 0.)
    return direction, metrics
