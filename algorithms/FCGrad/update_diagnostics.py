"""Optional update ablations and diagnostics; defaults preserve the baseline."""

import jax
import jax.numpy as jnp

from core import independent_policy


def tree_dot(a, b):
    return sum(jnp.sum(x * y) for x, y in zip(
        jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def tree_norm(a):
    return jnp.sqrt(tree_dot(a, a))


def select_direction(individual, collective, adjusted, mode, beta, *, aggregate=True):
    def reduce(tree):
        return jax.tree_util.tree_map(lambda x: x.mean(axis=0), tree) if aggregate else tree

    if mode == "fcgrad":
        return adjusted
    if mode == "collective":
        return reduce(collective)
    if mode == "weighted":
        return reduce(jax.tree_util.tree_map(
            lambda u, c: (1 - beta) * u + beta * c, individual, collective))
    if mode == "individual":
        return reduce(individual)
    raise ValueError(f"Unknown ACTOR_OBJECTIVE: {mode}")


def mix_with_collective(direction, collective, coefficient, *, aggregate=True):
    """Mix after FCGrad, before entropy/Adam; retain agent blocks if unshared."""
    if not 0 <= coefficient <= 1:
        raise ValueError("FCGRAD_MIX must be in [0,1]")
    if coefficient == 1:
        return direction
    mean_collective = (jax.tree_util.tree_map(lambda c: c.mean(axis=0), collective)
                       if aggregate else collective)
    if coefficient == 0:
        return mean_collective
    return jax.tree_util.tree_map(
        lambda c, d: (1 - coefficient) * c + coefficient * d, mean_collective, direction)


def center_advantages(advantages, mode):
    if mode == "none":
        return advantages
    if mode == "per_head":
        # One state-independent offset per individual/collective head. Retain the
        # common scale; this is an explicit ablation, not the original baseline.
        return advantages - advantages.mean(axis=(0, 1), keepdims=True)
    raise ValueError(f"Unknown ADVANTAGE_CENTER: {mode}")


def standardize_collective_minibatch(advantages, epsilon=1e-8):
    """Center/scale raw collective GAE over this minibatch's acting samples.

    Input [B,N,2] retains the individual diagnostic channel; channel 1 must
    contain raw collective GAE, before any common rollout normalization.
    """
    collective = advantages[..., 1]
    normalized = (collective - collective.mean()) / (collective.std() + epsilon)
    return advantages.at[..., 1].set(jax.lax.stop_gradient(normalized))


def standardize_per_head_minibatch(advantages, epsilon=1e-8):
    """Raw [B,N,2]: one personal scale per agent, collective scale as in B/D."""
    individual = advantages[..., 0]
    normalized = (individual - individual.mean(axis=0, keepdims=True)) / (
        individual.std(axis=0, keepdims=True) + epsilon)
    advantages = advantages.at[..., 0].set(jax.lax.stop_gradient(normalized))
    return standardize_collective_minibatch(advantages, epsilon)


def individual_value_loss(prediction, old_values, target, value_clip, vf_coef,
                          weight=.5, clip_loss=True):
    """Standalone personal loss, retaining its original contribution's weight."""
    errors = (prediction - target) ** 2
    if clip_loss:
        clipped = old_values + jnp.clip(prediction - old_values, -value_clip, value_clip)
        errors = jnp.maximum(errors, (clipped - target) ** 2)
    return .5 * vf_coef * weight * errors.mean()


def critic_value_loss(prediction, old_values, target, value_clip, vf_coef,
                      individual_weight=.5, clip_loss=True):
    """Retain collective weight .5 when removing the individual auxiliary loss."""
    errors = (prediction - target) ** 2
    if clip_loss:
        clipped = old_values + jnp.clip(prediction - old_values, -value_clip, value_clip)
        errors = jnp.maximum(errors, (clipped - target) ** 2)
    collective = .5 * errors[..., -1].mean()
    if individual_weight == 0:
        # Do not evaluate 0 * an unused head's possibly nonfinite error.
        return .5 * vf_coef * collective
    return .5 * vf_coef * (individual_weight * errors[..., :-1].mean() + collective)


def evaluation_guard(candidate, accepted, team_return, baseline, retention):
    """Accept a block or restore actor/critic AND their optimizer states.

    Environment progress and randomness are not rewound. This is a finite-sample
    evaluation gate, not a per-update or statistical performance guarantee.
    """
    if baseline <= 0 or not 0 < retention <= 1:
        raise ValueError("Evaluation guard requires a positive baseline and retention in (0,1]")
    if team_return >= baseline * retention:
        return candidate, candidate, True
    restore = {"actor": accepted.actor, "critic": accepted.critic}
    if hasattr(accepted, "individual_critic"):
        restore["individual_critic"] = accepted.individual_critic
    return candidate._replace(**restore), accepted, False


def mean_policy_kl(actor, before, after, observations, *, parameter_sharing=True):
    if not parameter_sharing:
        return jnp.maximum(independent_policy(actor, before, observations).kl_divergence(
            independent_policy(actor, after, observations)).mean(), 0.)
    flat = observations.reshape((-1, *observations.shape[-3:]))
    return jnp.maximum(actor.apply(before, flat).kl_divergence(actor.apply(after, flat)).mean(), 0.)


def constrain_policy_step(actor, before, proposed, observations, limit, iterations=16,
                          *, parameter_sharing=True):
    """Shrink the complete Adam/entropy proposal using empirical forward KL.

    Reference: actor before this rollout's updates. Mean: all rollout states and
    agents. The caller retains optimizer moments. Tested feasible endpoints are
    maintained without assuming KL is monotone along the parameter segment.
    """
    flat = observations.reshape((-1, *observations.shape[-3:]))
    def policy(params):
        return (actor.apply(params, flat) if parameter_sharing
                else independent_policy(actor, params, observations))

    reference = policy(before)

    def interpolate(fraction):
        return jax.tree_util.tree_map(
            lambda a, b: jnp.where(fraction == 0, a, a + fraction * (b - a)), before, proposed)

    def measure(params):
        return jnp.maximum(reference.kl_divergence(policy(params)).mean(), 0.)

    raw = measure(proposed)

    def shrink(_):
        def bisect(_, bounds):
            low, high = bounds
            midpoint = .5 * (low + high)
            value = measure(interpolate(midpoint))
            feasible = jnp.isfinite(value) & (value <= .98 * limit)
            return jnp.where(feasible, midpoint, low), jnp.where(feasible, high, midpoint)

        fraction, _ = jax.lax.fori_loop(0, iterations, bisect,
                                       (jnp.array(0., jnp.float32), jnp.array(1., jnp.float32)))
        params = interpolate(fraction)
        return params, fraction, measure(params)

    params, fraction, applied = jax.lax.cond(
        jnp.isfinite(raw) & (raw <= limit),
        lambda _: (proposed, jnp.array(1., jnp.float32), raw), shrink, operand=None)
    feasible = jnp.isfinite(applied) & (applied <= limit)
    params = jax.tree_util.tree_map(lambda p, b: jnp.where(feasible, p, b), params, before)
    fraction = jnp.where(feasible, fraction, 0.)
    applied = jnp.where(feasible, applied, 0.)
    return params, {"actor_kl_proposed": raw, "actor_kl_applied": applied,
                    "actor_update_fraction": fraction,
                    "actor_kl_numeric_fallback": (~feasible).astype(jnp.float32),
                    "actor_kl_limited": (fraction < 1.).astype(jnp.float32)}


def policy_update_metrics(actor, before, after, reference, obs, action, old,
                          advantages, clip, collective, direction, entropy_gradient, entropy_coef,
                          *, parameter_sharing=True):
    flat = obs.reshape((-1, *obs.shape[-3:]))
    def policy(params):
        return (actor.apply(params, flat) if parameter_sharing
                else independent_policy(actor, params, obs))

    previous, current, rollout_policy = policy(before), policy(after), policy(reference)
    # The reported surrogate averages agents. Its independent-actor gradient
    # is c_i/N in each disjoint block; optimizer inputs remain unscaled c_i.
    mean_col = jax.tree_util.tree_map(
        lambda c: c.mean(axis=0) if parameter_sharing else c / c.shape[0], collective)
    delta = jax.tree_util.tree_map(lambda a, b: a - b, after, before)
    entropy_step = jax.tree_util.tree_map(lambda g: entropy_coef * g, entropy_gradient)

    def score(policy):
        ratio = jnp.exp(policy.log_prob(action.reshape(-1)).reshape(old.shape) - old)
        surrogate = jnp.minimum(ratio[..., None] * advantages,
                               jnp.clip(ratio, 1 - clip, 1 + clip)[..., None] * advantages)
        return surrogate.mean(axis=(0, 1)), ratio

    old_score, _ = score(previous)
    new_score, ratio = score(current)
    cn, dn = tree_norm(mean_col), tree_norm(delta)
    return {
        "policy_kl_from_rollout": rollout_policy.kl_divergence(current).mean(),
        "policy_kl_one_step": previous.kl_divergence(current).mean(),
        "clip_fraction_after_update": (jnp.abs(ratio - 1) > clip).mean(),
        "actual_actor_step_norm": dn,
        "collective_dot_actual_step": tree_dot(mean_col, delta),
        "collective_cosine_actual_step": tree_dot(mean_col, delta) / jnp.maximum(cn * dn, 1e-12),
        "collective_dot_requested_direction": tree_dot(mean_col, direction),
        "entropy_gradient_norm_scaled": tree_norm(entropy_step),
        "fcgrad_direction_norm": tree_norm(direction),
        "collective_surrogate_change": new_score[1] - old_score[1],
        "individual_surrogate_change": new_score[0] - old_score[0],
    }


UPDATE_METRICS = (
    "policy_kl_from_rollout", "policy_kl_one_step", "clip_fraction_after_update",
    "actual_actor_step_norm", "collective_dot_actual_step", "collective_cosine_actual_step",
    "collective_dot_requested_direction", "entropy_gradient_norm_scaled", "fcgrad_direction_norm",
    "collective_surrogate_change", "individual_surrogate_change",
)
