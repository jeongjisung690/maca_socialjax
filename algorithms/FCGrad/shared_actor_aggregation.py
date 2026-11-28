"""Minimum correction of a shared FCGrad direction for team and shortfall.

All gradients point uphill. Constraint objectives use each individual's GAE
on ALL acting-agent policy terms, with one common positive advantage scale.
The existing own-action FCGrad contributions remain the uncorrected candidate.
"""

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from update_diagnostics import tree_dot, tree_norm


def rollout_shortfall(returns, done, weighting):
    """Estimate J from completed on-policy episodes; freeze through PPO epochs."""
    count = done.sum()
    estimates = jnp.where(done[..., None], returns, 0.).sum(axis=(0, 1)) / jnp.maximum(count, 1)
    shortfall = jnp.maximum(estimates.mean() - estimates, 0.)
    mass = shortfall if weighting == "shortfall" else (shortfall > 0).astype(returns.dtype)
    total = mass.sum()
    weights = mass / jnp.where(total > 0, total, 1.)
    return tuple(jax.lax.stop_gradient(x) for x in (estimates, shortfall, weights, count))


def shared_objective_gradients(actor, params, obs, action, old_log_prob, advantages, clip):
    """Return g_i [N,...], summing acting-agent terms, averaging B samples.

    advantages[b,i] belongs to objective i, independent of the acting agent j.
    Clip each objective before averaging: clipping a weighted advantage would
    not equal a weighted sum of these PPO objective gradients.
    """
    batch, n = action.shape

    def objectives(p):
        log_prob = actor.apply(p, obs.reshape((-1, *obs.shape[2:]))).log_prob(
            action.reshape(-1)).reshape((batch, n))
        ratio = jnp.exp(log_prob - old_log_prob)[..., None]
        adv = jax.lax.stop_gradient(advantages)[:, None, :]
        surrogate = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
        return surrogate.sum(axis=1).mean(axis=0)

    return jax.jacrev(objectives)(params)


def constraint_gradients(individual, weights):
    """g_T=mean_i g_i; h=g_L-g_T, retaining the same objective units."""
    team = jax.tree_util.tree_map(lambda x: x.mean(axis=0), individual)
    gap = jax.tree_util.tree_map(
        lambda x, t: jnp.tensordot(weights, x, axes=1) - t, individual, team)
    return team, gap


def project_shared_direction(direction, team, gap, fairness_active, *, enabled=True):
    """Euclidean projection onto two homogeneous half-spaces over the full tree.

    Enumerate the free, single-active, and both-active solutions. An orthogonal
    basis avoids an ill-conditioned 2x2 Gram inverse for near-opposed normals.
    Zero normals impose no constraint. FP32 feasibility tolerance follows the
    absolute dot-product terms, rather than ||d0||: a small residual normal
    can still impose a meaningful condition near opposed constraints.
    enabled=False computes identical diagnostics for the plain-mean control.
    """
    d, unravel = ravel_pytree(direction)
    t, _ = ravel_pytree(team)
    h, _ = ravel_pytree(gap)
    h = jnp.where(fairness_active, h, jnp.zeros_like(h))

    def unit(x):
        norm = jnp.linalg.norm(x)
        return x / jnp.where(norm > 0, norm, 1.)

    a, b = unit(t), unit(h)
    x, z = jnp.dot(a, d), jnp.dot(b, d)
    # Reorthogonalize to remove cancellation parallel to a.
    residual = b - jnp.dot(a, b) * a
    residual = residual - jnp.dot(a, residual) * a
    v = unit(residual)
    both = d - x * a - jnp.dot(v, d) * v
    candidates = jnp.stack((d, d - jnp.minimum(x, 0.) * a,
                            d - jnp.minimum(z, 0.) * b, both, jnp.zeros_like(d)))
    tolerance_a = 2e-6 * (jnp.abs(candidates) @ jnp.abs(a))
    tolerance_b = 2e-6 * (jnp.abs(candidates) @ jnp.abs(b))
    feasible = ((candidates @ a >= -tolerance_a) & (candidates @ b >= -tolerance_b))
    distance = jnp.sum((candidates - d) ** 2, axis=1)
    projected = candidates[jnp.argmin(jnp.where(feasible, distance, jnp.inf))]
    result = unravel(projected) if enabled else direction
    metrics = {
        "aggregation_projection_rate": jnp.asarray(enabled, jnp.float32) *
                                       (jnp.linalg.norm(projected - d) > 0),
        "aggregation_d0_norm": tree_norm(direction),
        "aggregation_d_star_norm": tree_norm(result),
        "aggregation_correction_norm": tree_norm(jax.tree_util.tree_map(
            lambda p, q: p - q, result, direction)),
        "aggregation_team_gradient_norm": tree_norm(team),
        "aggregation_fairness_gradient_norm": jnp.linalg.norm(h),
        "aggregation_fairness_active": jnp.asarray(fairness_active, jnp.float32),
    }
    metrics.update(direction_metrics(team, gap, fairness_active, direction, "d0"))
    metrics.update(direction_metrics(team, gap, fairness_active, result, "d_star"))
    return result, metrics


def direction_metrics(team, gap, fairness_active, direction, stage):
    metrics = {}
    for name, normal, active in (("team", team, True), ("fairness", gap, fairness_active)):
        dot = jnp.where(active, tree_dot(normal, direction), 0.)
        tolerance = 2e-6 * tree_norm(normal) * tree_norm(direction)
        metrics[f"aggregation_{name}_dot_{stage}"] = dot
        metrics[f"aggregation_{name}_dot_{stage}_min"] = dot
        metrics[f"aggregation_{name}_violation_{stage}_rate"] = (
            dot < -tolerance).astype(jnp.float32)
    return metrics


def optimizer_metrics(team, gap, fairness_active, optimizer_input, before, after):
    delta = jax.tree_util.tree_map(lambda a, b: a - b, after, before)
    return {**direction_metrics(team, gap, fairness_active, optimizer_input, "optimizer_input"),
            **direction_metrics(team, gap, fairness_active, delta, "actual_step")}


AGGREGATION_METRICS = (
    "aggregation_projection_rate", "aggregation_d0_norm", "aggregation_d_star_norm",
    "aggregation_correction_norm", "aggregation_team_gradient_norm",
    "aggregation_fairness_gradient_norm", "aggregation_fairness_active",
) + tuple(f"aggregation_{name}_{metric}_{stage}{suffix}"
          for name in ("team", "fairness")
          for stage in ("d0", "d_star", "optimizer_input", "actual_step")
          for metric, suffix in (("dot", ""), ("dot", "_min"), ("violation", "_rate")))
