"""Value-gap sigmoid mixing with raw or projected collective endpoints.

Only conflicting pairs use this rule. Values and weights are frozen before the
rollout's PPO updates; gradients and conflict decisions are recomputed per batch.
"""

import jax
import jax.numpy as jnp

from core import batch_dot


SIGMOID_FORMULAS = {
    "sigmoid": (
        "w*p_ind + (1-w)*raw_g_col; w=sigmoid((mean(V_ind)-V_ind-center)/scale); "
        "both value-gap sides, weights frozen before rollout PPO updates"),
    "projected_sigmoid_low": (
        "h=mean(V_ind)-V_ind; h<=0: p_col; h>0: w*p_ind+(1-w)*p_col; "
        "p_col=g_col-dot(g_ind,g_col)/||g_ind||^2*g_ind; "
        "w=max(0,2*sigmoid(h/scale)-1)=tanh(max(h,0)/(2*scale)); center=0; "
        "weights frozen before rollout PPO updates"),
}
SIGMOID_MODES = tuple(SIGMOID_FORMULAS)


GROUPS = ("conflict", "low_conflict", "high_conflict")
GROUP_SUMS = ("count", "weight", "value_gap", "individual_gradient_norm",
              "collective_gradient_norm", "collective_norm_squared",
              "individual_dot_direction", "collective_dot_direction",
              "individual_negative")


def sigmoid_weights(individual_values, scale, center=0., *, projected_collective=False):
    """Frozen weight: original sigmoid, or a zero-anchored projected ramp.

    The projected variant has w=0 at h<=0 and approaches 1 as h grows. Tanh
    evaluates 2*sigmoid(h/scale)-1 without cancellation near h=0.
    """
    gaps = jax.lax.stop_gradient(individual_values.mean() - individual_values)
    if projected_collective:
        if center != 0:
            raise ValueError("Projected sigmoid ramp requires FCGRAD_SIGMOID_CENTER=0")
        weights = jax.lax.stop_gradient(jnp.tanh(.5 * jnp.maximum(gaps, 0.) / scale))
    else:
        weights = jax.lax.stop_gradient(jax.nn.sigmoid((gaps - center) / scale))
    return gaps, weights


def empty_sigmoid_metrics(num_agents):
    """Match the active branch's shapes during critic-only warmup."""
    return {"sigmoid_conflict_rate_by_agent": jnp.zeros(num_agents, jnp.float32),
            **{f"_sigmoid_{name}": jnp.zeros(len(GROUPS), jnp.float32)
               for name in GROUP_SUMS}}


def sigmoid_fcgrad(individual, collective, gaps, weights, beta,
                   norm_epsilon=1e-12, *, aggregate=True, projected_collective=False):
    """Conflict: w*p_ind+(1-w)*g_col on BOTH sides of the value gap.

    Whole-tree projections retain the original gradient magnitudes. Diagnostic
    sums are reduced across PPO batches before computing conditional means, so
    batches with no conflicts do not bias the reported group means toward zero.
    With projected_collective=True, the endpoint is p_col and h<=0 uses that
    endpoint exactly; h>0 mixes p_ind with p_col using the zero-anchored weight.
    For fixed gradient endpoints, the direction is continuous through h=0.
    """
    dot = batch_dot(individual, collective)
    ind_norm2 = batch_dot(individual, individual)
    col_norm2 = batch_dot(collective, collective)
    conflict = dot < 0
    low = gaps >= 0
    factor = dot / jnp.maximum(col_norm2, norm_epsilon)
    if projected_collective:
        individual_factor = dot / jnp.maximum(ind_norm2, norm_epsilon)
        weights = jnp.where(gaps > 0, weights, 0.)

    def adjust(u, c):
        shape = (u.shape[0],) + (1,) * (u.ndim - 1)
        projected = u - factor.reshape(shape) * c
        w = weights.reshape(shape)
        if projected_collective:
            endpoint = c - individual_factor.reshape(shape) * u
            mixed = w * projected + (1 - w) * endpoint
            # h=0 also returns p_col exactly, even if a caller supplied w>0.
            mixed = jnp.where((gaps > 0).reshape(shape), mixed, endpoint)
        else:
            mixed = w * projected + (1 - w) * c
        return jnp.where(conflict.reshape(shape), mixed, (1 - beta) * u + beta * c)

    adjusted = jax.tree_util.tree_map(adjust, individual, collective)
    if aggregate:
        direction = jax.tree_util.tree_map(lambda x: x.mean(axis=0), adjusted)
        mean_col = jax.tree_util.tree_map(lambda x: x.mean(axis=0), collective)
        final_dot = sum(jnp.sum(x * y) for x, y in zip(
            jax.tree_util.tree_leaves(mean_col), jax.tree_util.tree_leaves(direction)))
    else:
        direction = adjusted
        final_dot = batch_dot(collective, direction).mean()
    individual_dot = batch_dot(individual, adjusted)
    collective_dot = batch_dot(collective, adjusted)
    diagnostics = {
        "conflict_rate": conflict.mean(),
        "individual_priority_rate": (conflict & low).mean(),
        "collective_priority_rate": (conflict & ~low).mean(),
        "individual_gradient_norm": jnp.sqrt(ind_norm2).mean(),
        "collective_gradient_norm": jnp.sqrt(col_norm2).mean(),
        "mean_collective_dot_direction": final_dot,
        "pair_dot_after_min": collective_dot.min(),
        "sigmoid_conflict_rate_by_agent": conflict.astype(jnp.float32),
    }
    groups = jnp.stack((conflict, conflict & low, conflict & ~low))
    tolerance = 1e-6 * jnp.sqrt(ind_norm2 * batch_dot(adjusted, adjusted))
    values = (jnp.ones_like(weights), weights, gaps, jnp.sqrt(ind_norm2),
              jnp.sqrt(col_norm2), col_norm2, individual_dot, collective_dot,
              (individual_dot < -tolerance).astype(jnp.float32))
    diagnostics.update({f"_sigmoid_{name}": jnp.where(groups, value, 0.).sum(axis=1)
                        for name, value in zip(GROUP_SUMS, values)})
    return direction, diagnostics


def summarize_sigmoid_metrics(metrics, gaps, weights):
    """After PPO reduction, expose scalar W&B logs plus per-agent distributions.

    Empty groups have rate=0 and conditional statistics=0. Warmup still reports
    the value gaps/weights, but has no gradient observations.
    """
    counts = metrics.pop("_sigmoid_count")
    sums = {name: metrics.pop(f"_sigmoid_{name}") for name in GROUP_SUMS[1:]}
    for index, group in enumerate(GROUPS):
        prefix = f"sigmoid_{group}"
        metrics[f"{prefix}_rate"] = counts[index] / gaps.size
        for name, value in sums.items():
            if name == "collective_norm_squared":
                continue
            suffix = "rate" if name == "individual_negative" else "mean"
            metrics[f"{prefix}_{name}_{suffix}"] = value[index] / jnp.maximum(counts[index], 1e-12)
        metrics[f"{prefix}_collective_progress_fraction"] = (
            sums["collective_dot_direction"][index] /
            jnp.maximum(sums["collective_norm_squared"][index], 1e-12))
    metrics.update(sigmoid_value_gaps=gaps, sigmoid_weights=weights,
                   sigmoid_weight_mean=weights.mean(),
                   sigmoid_weight_min=weights.min(), sigmoid_weight_max=weights.max())
    for index in range(gaps.size):
        metrics[f"sigmoid_value_gap_agent_{index}"] = gaps[index]
        metrics[f"sigmoid_weight_agent_{index}"] = weights[index]
        metrics[f"sigmoid_conflict_rate_agent_{index}"] = metrics[
            "sigmoid_conflict_rate_by_agent"][index]
