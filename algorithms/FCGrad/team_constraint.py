"""G1: project the aggregated FCGrad ascent direction onto a team half-space.

The team surrogate averages over time/environment samples, SUMS acting-agent
contributions, and uses team-SUM advantages divided by the existing common
rollout scale. No separate team-advantage normalization is performed.
"""

import jax
import jax.numpy as jnp

from update_diagnostics import tree_dot, tree_norm


def team_sum_gradient(collective):
    """Convert per-agent team-MEAN gradients [N,...] to the shared team sum.

    A_team = N * A_collective; shared policy gradients also sum over N agents.
    Thus g_T = N * sum_i g_col[i] = N**2 * mean_i g_col[i]. This convention
    matters for kappa; averaging the surrogate over agents would differ by N.
    """
    n = jax.tree_util.tree_leaves(collective)[0].shape[0]
    return jax.tree_util.tree_map(lambda c: n * c.sum(axis=0), collective)


def project_team_progress(direction, team, kappa, min_team_norm=1e-6):
    """Equation (1), with fixed b = kappa * ||g_T||^2, across the whole tree.

    Skip numerically degenerate team gradients instead of adding epsilon to
    the projection denominator (which would change the requested half-space).
    Inner products refer to the PPO estimate, not true episodic-return gradients.
    """
    norm2 = tree_dot(team, team)
    before = tree_dot(team, direction)
    bound = kappa * norm2
    usable = jnp.isfinite(norm2) & (norm2 > min_team_norm ** 2)
    denominator = jnp.where(usable, norm2, 1.)
    correction = jnp.where(usable, jnp.maximum(bound - before, 0.) / denominator, 0.)
    projected = jax.tree_util.tree_map(lambda d, g: d + correction * g, direction, team)
    after = tree_dot(team, projected)
    # Allow FP32 roundoff when reporting violations, without relaxing projection.
    tolerance = 1e-5 * jnp.maximum(jnp.abs(bound) + jnp.abs(before), norm2)
    metrics = {
        "g1_team_gradient_norm": jnp.sqrt(norm2),
        "g1_d0_norm": tree_norm(direction),
        "g1_d_star_norm": tree_norm(projected),
        "g1_team_dot_d0": before,
        "g1_team_dot_d_star": after,
        "g1_required_dot": bound,
        "g1_constraint_margin_min": after - bound,
        "g1_projection_rate": (correction > 0).astype(jnp.float32),
        "g1_degenerate_team_gradient_rate": (~usable).astype(jnp.float32),
        "g1_projected_violation_rate": (usable & (after < bound - tolerance)).astype(jnp.float32),
        "g1_correction_norm": correction * jnp.sqrt(norm2),
        "g1_progress_ratio_before": jnp.where(usable, before / denominator, 0.),
        "g1_progress_ratio_after": jnp.where(usable, after / denominator, 0.),
    }
    return projected, metrics


def actual_step_metrics(team, optimizer_input, before, after):
    """Measure entropy's contribution and the parameter displacement after Adam."""
    delta = jax.tree_util.tree_map(lambda a, b: a - b, after, before)
    actual_dot = tree_dot(team, delta)
    input_dot = tree_dot(team, optimizer_input)
    return {
        "g1_team_dot_optimizer_input": input_dot,
        "g1_optimizer_input_negative_rate": (input_dot < 0).astype(jnp.float32),
        "g1_team_dot_actual_step": actual_dot,
        "g1_team_dot_actual_step_min": actual_dot,
        "g1_actual_step_negative_rate": (actual_dot < 0).astype(jnp.float32),
    }


G1_METRICS = (
    "g1_team_gradient_norm", "g1_d0_norm", "g1_d_star_norm",
    "g1_team_dot_d0", "g1_team_dot_d_star", "g1_required_dot",
    "g1_constraint_margin_min", "g1_projection_rate", "g1_degenerate_team_gradient_rate",
    "g1_projected_violation_rate", "g1_correction_norm",
    "g1_progress_ratio_before", "g1_progress_ratio_after",
    "g1_team_dot_optimizer_input", "g1_optimizer_input_negative_rate",
    "g1_team_dot_actual_step", "g1_team_dot_actual_step_min", "g1_actual_step_negative_rate",
)
