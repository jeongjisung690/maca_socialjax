"""State-conditioned FCGrad: classify samples, project conditional mean gradients.

Group 0: collected V_ind[i](s) <= mean_j V_ind[j](s); group 1: above mean.
Collected predictions are constants throughout PPO. Normalize advantages BEFORE
partitioning, average within each group, then weight by its sample frequency.
The three-group experiment compares pre-action past returns and future values
SEPARATELY: A=future low/past low, B=future low/past high, C=future high.
The older cumulative_grouped sum-score experiment remains a separate mode.
Four-group order is LL,LH,HL,HH (past first, future second); future selects the
projection; retention can be set independently for each group.
"""

import math
from numbers import Real

import jax
import jax.numpy as jnp

from .core import batch_dot


GROUP_METRICS = (
    "priority_low_sample_fraction", "priority_empty_group_fraction",
    "priority_min_active_group_count", "priority_low_group_min_count",
    "priority_high_group_min_count", "priority_group_pair_dot_after_min",
)
THREE_GROUP_METRICS = tuple(
    f"priority_group_{group}_{metric}"
    for group in ("a", "b", "c") for metric in ("sample_fraction", "conflict_rate")
)
FOUR_GROUP_METRICS = tuple(
    f"priority_group_{group}_{metric}"
    for group in ("ll", "lh", "hl", "hh") for metric in ("sample_fraction", "conflict_rate")
)


def resolve_four_group_lambdas(config):
    """Resolve LL/LH/HL/HH overrides, falling back to the past-rank rule."""
    defaults = (config.get("FCGRAD_CONFLICT_LAMBDA_PAST_LOW", 1.),) * 2 + (
        config.get("FCGRAD_CONFLICT_LAMBDA_PAST_HIGH", .5),) * 2
    result = []
    for group, default in zip(("LL", "LH", "HL", "HH"), defaults):
        name = f"FCGRAD_CONFLICT_LAMBDA_{group}"
        value = config.get(name)
        value = default if value is None else value
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be null or finite and in [0,1]")
        result.append(float(value))
    return tuple(result)


def state_priority_groups(collected_values):
    """[B,N+1] -> boolean [B,N]; never compare with the team critic's head."""
    individual = jax.lax.stop_gradient(collected_values[..., :-1])
    return individual <= individual.mean(axis=-1, keepdims=True)


def cumulative_priority_scores(collected_values, past_returns):
    """Use pre-action raw reward prefixes; no gamma**t or reward rescaling."""
    individual = collected_values[..., :-1]
    if past_returns.shape != individual.shape:
        raise ValueError("past_returns must match the collected personal-value shape")
    return jax.lax.stop_gradient(past_returns + individual)


def cumulative_priority_groups(collected_values, past_returns):
    scores = cumulative_priority_scores(collected_values, past_returns)
    return scores <= scores.mean(axis=-1, keepdims=True)


def three_priority_groups(collected_values, past_returns):
    """0=A: future low/past low, 1=B: future low/past high, 2=C: future high.

    Means are over agents at the same time/environment. Equality belongs to
    low, so zero past returns reduce to the original future-value partition.
    """
    if past_returns.shape != collected_values[..., :-1].shape:
        raise ValueError("past_returns must match the collected personal-value shape")
    future_low = state_priority_groups(collected_values)
    past = jax.lax.stop_gradient(past_returns)
    past_low = past <= past.mean(axis=-1, keepdims=True)
    return jax.lax.stop_gradient(jnp.where(future_low, jnp.where(past_low, 0, 1), 2))


def four_priority_groups(collected_values, past_returns):
    """0=LL, 1=LH, 2=HL, 3=HH: past low/high then future low/high.

    Compare each signal with its own mean over agents at the same time/env.
    Both comparisons include equality in low. No past/future score addition.
    """
    if past_returns.shape != collected_values[..., :-1].shape:
        raise ValueError("past_returns must match the collected personal-value shape")
    future_low = state_priority_groups(collected_values)
    past = jax.lax.stop_gradient(past_returns)
    past_low = past <= past.mean(axis=-1, keepdims=True)
    return jax.lax.stop_gradient(2 * (~past_low).astype(jnp.int32)
                                 + (~future_low).astype(jnp.int32))


def ppo_group_gradients(actor, params, obs, action, old_log_prob, advantages, low, clip,
                        *, num_groups=2):
    """Return personal/team gradient trees [N,G,...] and counts [N,G].

    Two groups take boolean low labels; three/four take integer group labels.
    The jacobian has 2*G outputs per agent, not one per sample. Empty
    groups have exactly zero gradients. clip and normalization match the baseline.
    """
    if num_groups not in (2, 3, 4):
        raise ValueError("num_groups must be 2, 3 or 4")
    membership = jax.lax.stop_gradient(
        jnp.stack((low, ~low), axis=-1) if num_groups == 2
        else low[..., None] == jnp.arange(num_groups))
    counts = membership.sum(axis=0)

    def objectives(p, o, a, old, adv, mask):
        log_prob = actor.apply(p, o).log_prob(a)
        ratio = jnp.exp(log_prob - old)
        surrogate = jnp.minimum(ratio[:, None] * adv,
                               jnp.clip(ratio, 1 - clip, 1 + clip)[:, None] * adv)
        sums = jnp.einsum("bg,bq->gq", mask.astype(surrogate.dtype), surrogate)
        return sums / jnp.maximum(mask.sum(axis=0)[:, None], 1)

    jacobian = jax.vmap(jax.jacrev(objectives), in_axes=(None, 1, 1, 1, 1, 1))(
        params, obs, action, old_log_prob, advantages, membership)
    individual = jax.tree_util.tree_map(lambda x: x[:, :, 0], jacobian)
    collective = jax.tree_util.tree_map(lambda x: x[:, :, 1], jacobian)
    return individual, collective, counts


def group_dot(a, b):
    """Whole-actor dot products, preserving [agent,group] axes."""
    return sum(jnp.sum(x * y, axis=tuple(range(2, x.ndim)))
               for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def pool_groups(tree, weights):
    """[N,G,...] -> [N,...], retaining original minibatch sample frequencies."""
    return jax.tree_util.tree_map(
        lambda x: (x * weights.reshape(weights.shape + (1,) * (x.ndim - 2))).sum(axis=1), tree)


def grouped_fcgrad(individual, collective, counts, beta, *,
                   conflict_lambda_low=1., conflict_lambda_high=1.,
                   conflict_lambda_b=None, conflict_lambda_past_low=None,
                   conflict_lambda_past_high=None, conflict_lambdas=None,
                   norm_epsilon=1e-12):
    """Adjust conditional pairs per agent, then count-weight and average.

    With three groups A/B use the low-value projection and C the high-value
    projection. B's lambda is independent; lambda_B=0 uses c on conflict only.
    With four groups, LL/HL use pL, LH/HH use pH. Retention depends on past
    reward (LL/LH use past_low, HL/HH past_high) unless conflict_lambdas supplies
    four independent coefficients in LL/LH/HL/HH order.

    No rare-group oversampling, per-group advantage normalization, or minimum
    group-size fallback is introduced. Every nonempty group is used; log counts
    to assess noisy small groups. Zero-count groups contribute exactly zero.
    """
    weights = counts / jnp.maximum(counts.sum(axis=1, keepdims=True), 1)
    num_groups = counts.shape[1]
    if num_groups not in (2, 3, 4) or (num_groups == 3 and conflict_lambda_b is None):
        raise ValueError("Three groups require conflict_lambda_b; otherwise use two groups")
    if conflict_lambdas is not None and (num_groups != 4 or len(conflict_lambdas) != 4):
        raise ValueError("conflict_lambdas requires four groups and four coefficients")
    if num_groups == 4 and conflict_lambdas is None and (conflict_lambda_past_low is None or conflict_lambda_past_high is None):
        raise ValueError("Four groups require conflict_lambda_past_low and conflict_lambda_past_high")
    dot = group_dot(individual, collective)
    ind_norm2 = group_dot(individual, individual)
    col_norm2 = group_dot(collective, collective)
    conflict = dot < 0
    if num_groups == 4:
        low = jnp.asarray([[True, False, True, False]])
        retention = jnp.asarray([conflict_lambdas if conflict_lambdas is not None else
                                 (conflict_lambda_past_low, conflict_lambda_past_low,
                                  conflict_lambda_past_high, conflict_lambda_past_high)])
    else:
        low = jnp.arange(num_groups)[None, :] < num_groups - 1
        retention = (jnp.asarray([[conflict_lambda_low, conflict_lambda_b, conflict_lambda_high]])
                     if num_groups == 3 else jnp.where(low, conflict_lambda_low, conflict_lambda_high))
    ind_factor = dot / jnp.maximum(ind_norm2, norm_epsilon)
    col_factor = dot / jnp.maximum(col_norm2, norm_epsilon)

    def adjust(u, c):
        shape = u.shape[:2] + (1,) * (u.ndim - 2)
        p_low = u - col_factor.reshape(shape) * c
        p_high = c - ind_factor.reshape(shape) * u
        label_shape = (1, num_groups) + (1,) * (u.ndim - 2)
        projected = jnp.where(low.reshape(label_shape), p_low, p_high)
        keep = retention.reshape(label_shape)
        relaxed = (1 - keep) * c + keep * projected
        relaxed = jnp.where(keep == 1, projected, jnp.where(keep == 0, c, relaxed))
        return jnp.where(conflict.reshape(shape), relaxed, (1 - beta) * u + beta * c)

    adjusted = jax.tree_util.tree_map(adjust, individual, collective)
    pooled_u = pool_groups(individual, weights)
    pooled_c = pool_groups(collective, weights)
    pooled_d = pool_groups(adjusted, weights)
    direction = jax.tree_util.tree_map(lambda x: x.mean(axis=0), pooled_d)
    mean_col = jax.tree_util.tree_map(lambda x: x.mean(axis=0), pooled_c)
    final_dot = sum(jnp.sum(x * y) for x, y in zip(
        jax.tree_util.tree_leaves(mean_col), jax.tree_util.tree_leaves(direction)))
    active = counts > 0
    metrics = {
        # These rates weight groups by their sample frequency, then average agents.
        "conflict_rate": (weights * conflict).sum(axis=1).mean(),
        "individual_priority_rate": (weights * conflict * low).sum(axis=1).mean(),
        "collective_priority_rate": (weights * conflict * ~low).sum(axis=1).mean(),
        "individual_gradient_norm": jnp.sqrt(batch_dot(pooled_u, pooled_u)).mean(),
        "collective_gradient_norm": jnp.sqrt(batch_dot(pooled_c, pooled_c)).mean(),
        "mean_collective_dot_direction": final_dot,
        "pair_dot_after_min": batch_dot(pooled_c, pooled_d).min(),
        "priority_low_sample_fraction": (weights * low).sum(axis=1).mean(),
        "priority_empty_group_fraction": (~active).mean(),
        "priority_min_active_group_count": jnp.where(active, counts, jnp.inf).min(),
        "priority_low_group_min_count": (counts * low).sum(axis=1).min().astype(jnp.float32),
        "priority_high_group_min_count": (counts * ~low).sum(axis=1).min().astype(jnp.float32),
        "priority_group_pair_dot_after_min": jnp.where(
            active, group_dot(collective, adjusted), jnp.inf).min(),
    }
    if num_groups in (3, 4):
        labels = ("a", "b", "c") if num_groups == 3 else ("ll", "lh", "hl", "hh")
        for index, label in enumerate(labels):
            metrics[f"priority_group_{label}_sample_fraction"] = weights[:, index].mean()
            metrics[f"priority_group_{label}_conflict_rate"] = (weights[:, index] * conflict[:, index]).mean()
    return direction, metrics, pooled_u, pooled_c
