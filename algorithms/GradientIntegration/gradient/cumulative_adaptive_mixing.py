"""Cumulative-deficit groups with per-group LP mixing and selectable aggregation.

All constraints are on fixed-batch PPO surrogates, before shared aggregation
and Adam. Diagnostics expose their violation after shared aggregation as well.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .adaptive_mixing import optimal_collective_weight
from .state_priority import group_dot


CUMULATIVE_DEFAULTS = {"FCGRAD_ADAPTIVE_GROUPING": "none", "FCGRAD_RHO_SOURCE": "initial",
                       "FCGRAD_ADAPTIVE_TIE_BREAK": "collective",
                       "FCGRAD_CUMULATIVE_AGGREGATION": "count",
                       "FCGRAD_SIGNED_PROTECTION": False}
FIELDS = ("rho", "beta", "conflict", "lower_bound", "pre_dot", "post_dot",
          "pre_margin", "post_margin", "pre_violation", "post_violation")


def cumulative_protection(past_returns, h_reference, rho_max):
    """Strict deficit uses the same environment/time, before its current action."""
    # Subtract before dividing: with Clean Up's integer-valued prefixes, this
    # keeps exact ties at zero even for N=7 (a mean computed via 1/7 may round up).
    n = past_returns.shape[-1]
    gaps = jax.lax.stop_gradient(jnp.maximum(
        (past_returns.sum(axis=-1, keepdims=True) - n*past_returns) / n, 0.))
    rho = rho_max * jnp.tanh((.5 * jnp.log(3.)) * (gaps / h_reference))
    return gaps, jax.lax.stop_gradient(rho)


def score_protection_levels(gaps, h_reference, rho_max, *, signed=False):
    """Shared horizontal scale; positive limit rho_max, negative limit -1."""
    if signed:
        f = jnp.tanh((.5*jnp.log(3.))*(gaps/h_reference))
        rho = jnp.where(gaps >= 0, rho_max*f, f)
    else:
        rho = rho_max*jnp.tanh((.5*jnp.log(3.))*(jnp.maximum(gaps, 0.)/h_reference))
    return jax.lax.stop_gradient(rho)


def total_reward_protection(past_returns, individual_values, h_reference, rho_max, *, signed=False):
    """Signed mean(C+V)-(C+V), then clip once before the sample sigmoid.

    Center each source before addition, so small value differences survive large
    prefixes. Subtract an agent anchor first to preserve exact uniform ties.
    All inputs are collected before the action and frozen throughout PPO.
    """
    if past_returns.shape != individual_values.shape:
        raise ValueError("Past returns and individual values must have the same shape")

    def gap(x):
        relative = x-x[..., :1]
        n = x.shape[-1]
        return (relative.sum(axis=-1, keepdims=True)-n*relative)/n

    gaps = jax.lax.stop_gradient(gap(past_returns)+gap(individual_values))
    return gaps, score_protection_levels(gaps, h_reference, rho_max, signed=signed)


def signed_individual_lower_bound(a, b, rho):
    """On conflict use rho*A or rho*B (B=-b); otherwise clip rho at zero."""
    return jnp.where((b < 0) & (rho < 0), rho*(-b), jnp.maximum(rho, 0.)*a)


def empty_signed_metrics():
    fields = ('count', 'rho', 'beta', 'beta_ge_095', 'negative_rho')
    return {**{f'_signed_other_conflict_{name}': jnp.array(0., jnp.float32) for name in fields},
            '_signed_other_conflict_rho_hist': jnp.zeros(10, jnp.float32),
            '_signed_other_conflict_beta_hist': jnp.zeros(10, jnp.float32)}


def signed_pair_metrics(counts, conflict, rho, beta):
    """Unweighted active group-pair distribution, restricted to h<=0 conflicts."""
    mask = (counts[:, 1] > 0) & conflict[:, 1]
    r, b = rho[:, 1], beta[:, 1]
    values = (jnp.ones_like(r), r, b, b >= .95, r < 0)
    metrics = {f'_signed_other_conflict_{name}': jnp.where(mask, value, 0.).sum().astype(jnp.float32)
               for name, value in zip(('count', 'rho', 'beta', 'beta_ge_095', 'negative_rho'), values)}
    for name, data, lo in (('rho', r, -1.), ('beta', b, 0.)):
        index = jnp.clip(jnp.floor((data-lo)*10).astype(jnp.int32), 0, 9)
        metrics[f'_signed_other_conflict_{name}_hist'] = (jax.nn.one_hot(index, 10)*mask[:, None]).sum(axis=0)
    return metrics


def summarize_signed_metrics(metrics):
    count = metrics.pop('_signed_other_conflict_count')
    metrics['signed_other_conflict_count_mean_per_minibatch'] = count
    for name, suffix in (('rho', 'mean'), ('beta', 'mean'), ('beta_ge_095', 'fraction'), ('negative_rho', 'fraction')):
        metrics[f'signed_other_conflict_{name}_{suffix}'] = metrics.pop(f'_signed_other_conflict_{name}')/jnp.maximum(count, 1e-12)
    for name in ('rho', 'beta'):
        histogram = metrics.pop(f'_signed_other_conflict_{name}_hist')/jnp.maximum(count, 1e-12)
        metrics[f'signed_other_conflict_{name}_histogram_fraction'] = histogram
        # The W&B logger accepts scalars; retain the vector in JSONL as well.
        for index in range(10):
            metrics[f'signed_other_conflict_{name}_bin_{index:02d}_fraction'] = histogram[index]


def terminal_signed_diagnostics(gaps, returns, remaining):
    """Evaluation-only false relaxation eligibility, never a training label.

    h<0 identifies eligible samples, not actual PPO group conflict events.
    Final deficits use original, undiscounted episode returns. Empty denominators
    have rate zero and explicit sample count zero.
    """
    gaps, returns, remaining = map(np.asarray, (gaps, returns, remaining))
    deficient = returns.mean(axis=-1, keepdims=True)-returns >= 10.
    metrics = {}
    for lo, hi in ((1, 10), (11, 50), (51, 100)):
        eligible = gaps[(remaining >= lo) & (remaining <= hi)] < 0
        failures = eligible & deficient[None]
        count = int(eligible.sum())
        prefix = f'signed_late_h{lo}_{hi}'
        metrics.update({prefix+'_surplus_sample_count': count,
                        prefix+'_final_deficit_ge10_given_surplus_count': int(failures.sum()),
                        prefix+'_final_deficit_ge10_given_surplus_rate': float(failures.sum()/max(count, 1)),
                        prefix+'_episode_with_surplus_then_deficit_ge10_fraction': float(failures.any(axis=(0, 2)).mean())})
    return metrics


def group_protection(gaps, sample_rho):
    """Inputs [B,N]; groups [N,2] are (strict deficit, zero deficit).

    Apply the sigmoid before this mean, including when the source is initial
    values and both cumulative groups intentionally share one agent-level rho.
    """
    low = jax.lax.stop_gradient(gaps > 0)
    membership = jnp.stack((low, ~low), axis=-1)
    counts = membership.sum(axis=0)
    rho = jnp.where(membership, sample_rho[..., None], 0.).sum(axis=0) / jnp.maximum(counts, 1)
    return low, jax.lax.stop_gradient(rho), counts


def empty_cumulative_metrics(num_agents):
    return {**{f"_cumulative_{name}": jnp.zeros((num_agents, 2), jnp.float32)
               for name in ("counts", "active", "weights", *FIELDS)},
            "cumulative_pre_margin_min": jnp.array(0., jnp.float32),
            "cumulative_post_margin_min": jnp.array(0., jnp.float32)}


def cumulative_aggregation_weights(counts, aggregation="count"):
    """Weights [N,2]; balanced gives equal mass to each nonempty global cohort.

    Within each cohort, IDs retain their sample-count proportions. A sole
    nonempty cohort receives weight one; entirely empty inputs receive zero.
    """
    if aggregation == "count":
        return counts / jnp.maximum(counts.sum(), 1)
    if aggregation == "balanced":
        totals = counts.sum(axis=0)
        present = totals > 0
        mass = present / jnp.maximum(present.sum(), 1)
        return counts / jnp.maximum(totals, 1) * mass
    raise ValueError("FCGRAD_CUMULATIVE_AGGREGATION must be count or balanced")


def grouped_adaptive_fcgrad(individual, collective, counts, rho, *, norm_epsilon=1e-12,
                            tie_break="individual", aggregation="count", signed_protection=False,
                            collective_only=None):
    """Trees [N,G,...]; adjust each pair, then aggregate the global cohorts.

    collective_only bypasses personal protection for selected groups, including
    nonconflicting pairs. Their diagnostic lower bound is the raw team endpoint's
    personal derivative, so intentional bypasses are not constraint violations.
    """
    active = counts > 0
    dot = group_dot(individual, collective)
    ind_norm2 = group_dot(individual, individual)
    col_norm2 = group_dot(collective, collective)
    conflict = dot < 0
    factor = dot / jnp.maximum(col_norm2, norm_epsilon)

    def endpoint(u, c):
        shape = u.shape[:2] + (1,) * (u.ndim - 2)
        projected = u - factor.reshape(shape) * c
        return jnp.where(conflict.reshape(shape), projected, u)

    personal = jax.tree_util.tree_map(endpoint, individual, collective)
    a, q = group_dot(individual, personal), group_dot(collective, personal)
    if signed_protection:
        required = signed_individual_lower_bound(a, dot, rho)
        beta = optimal_collective_weight(a, dot, q, col_norm2, rho, tie_break=tie_break,
                                         individual_lower_bound=required)
        # Preserve the original positive/zero branch, including its FP32 rounding.
        legacy_beta = optimal_collective_weight(a, dot, q, col_norm2, rho, tie_break=tie_break)
        beta = jnp.where(rho >= 0, legacy_beta, beta)
    else:
        beta = optimal_collective_weight(a, dot, q, col_norm2, rho, tie_break=tie_break)
        required = rho*a
    if collective_only is not None:
        beta = jnp.where(collective_only, 1., beta)
        required = jnp.where(collective_only, dot, required)

    def mix(u, c):
        shape = u.shape[:2] + (1,) * (u.ndim - 2)
        w = beta.reshape(shape)
        direction = jnp.where(w == 0, u, jnp.where(w == 1, c, (1-w)*u+w*c))
        return jnp.where(active.reshape(shape), direction, 0.)

    adjusted = jax.tree_util.tree_map(mix, personal, collective)
    sample_weights = cumulative_aggregation_weights(counts)
    weights = cumulative_aggregation_weights(counts, aggregation)

    def pool(x, w):
        shape = x.shape[:2] + (1,) * (x.ndim - 2)
        return (w.reshape(shape) * x).sum(axis=(0, 1))

    direction = jax.tree_util.tree_map(lambda x: pool(x, weights), adjusted)
    # Retain the original sample-mean team objective for diagnostics, even when
    # the adjusted directions are balanced across cohorts.
    mean_collective = jax.tree_util.tree_map(lambda x: pool(x, sample_weights), collective)
    post_tree = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (*counts.shape, *x.shape)), direction)
    pre, post = group_dot(individual, adjusted), group_dot(individual, post_tree)
    pre_tolerance = 2e-6 * (jnp.sqrt(ind_norm2 * group_dot(adjusted, adjusted)) + jnp.abs(required))
    post_tolerance = 2e-6 * (jnp.sqrt(ind_norm2 * group_dot(post_tree, post_tree)) + jnp.abs(required))
    pre_margin, post_margin = pre-required, post-required
    values = (rho, beta, conflict, required, pre, post, pre_margin, post_margin,
              pre_margin < -pre_tolerance, post_margin < -post_tolerance)
    metrics = {f"_cumulative_{name}": jnp.where(active, value, 0.).astype(jnp.float32)
               for name, value in zip(FIELDS, values)}
    metrics.update(_cumulative_counts=counts.astype(jnp.float32),
                   _cumulative_active=active.astype(jnp.float32),
                   _cumulative_weights=weights.astype(jnp.float32))
    if signed_protection:
        metrics.update(signed_pair_metrics(counts, conflict, rho, beta))
    for stage, margin in (("pre", pre_margin), ("post", post_margin)):
        metrics[f"cumulative_{stage}_margin_min"] = jnp.where(
            active.any(), jnp.where(active, margin, jnp.inf).min(), 0.)
    metrics.update(
        conflict_rate=(sample_weights*conflict).sum(),
        individual_priority_rate=(sample_weights[:, 0]*conflict[:, 0]).sum(),
        collective_priority_rate=(sample_weights[:, 1]*conflict[:, 1]).sum(),
        individual_gradient_norm=(sample_weights*jnp.sqrt(ind_norm2)).sum(),
        collective_gradient_norm=(sample_weights*jnp.sqrt(col_norm2)).sum(),
        mean_collective_dot_direction=sum(jnp.sum(x*y) for x, y in zip(
            jax.tree_util.tree_leaves(mean_collective), jax.tree_util.tree_leaves(direction))),
        pair_dot_after_min=jnp.where(active.any(), jnp.where(
            active, group_dot(collective, adjusted), jnp.inf).min(), 0.))
    return direction, metrics


def summarize_cumulative_metrics(metrics):
    """Reduce scan-averaged sums using nonempty-group counts, not empty zeros."""
    counts, active = metrics.pop("_cumulative_counts"), metrics.pop("_cumulative_active")
    weights = metrics.pop("_cumulative_weights")
    metrics["cumulative_group_count_mean"] = counts
    metrics["cumulative_group_active_rate"] = active
    metrics["cumulative_group_aggregation_weight_mean"] = weights
    metrics["cumulative_empty_group_rate"] = (1-active).mean()
    for agent in range(counts.shape[0]):
        for index, label in enumerate(("deficit", "other")):
            metrics[f"cumulative_agent_{agent}_{label}_count_mean"] = counts[agent, index]
            metrics[f"cumulative_agent_{agent}_{label}_active_rate"] = active[agent, index]
            metrics[f"cumulative_agent_{agent}_{label}_aggregation_weight_mean"] = weights[agent, index]
    for index, label in enumerate(("deficit", "other")):
        metrics[f"cumulative_{label}_sample_fraction"] = counts[:, index].sum() / jnp.maximum(counts.sum(), 1.)
        metrics[f"cumulative_{label}_sample_count_mean"] = counts[:, index].sum()
        metrics[f"cumulative_{label}_aggregation_weight_mean"] = weights[:, index].sum()
    for name in FIELDS:
        total = metrics.pop(f"_cumulative_{name}")
        suffix = "rate" if name in {"conflict", "pre_violation", "post_violation"} else "mean"
        means = total / jnp.maximum(active, 1e-12)
        metrics[f"cumulative_group_{name}_{suffix}"] = means
        metrics[f"cumulative_{name}_{suffix}"] = total.sum() / jnp.maximum(active.sum(), 1e-12)
        for index, label in enumerate(("deficit", "other")):
            metrics[f"cumulative_{label}_{name}_{suffix}"] = total[:, index].sum() / jnp.maximum(active[:, index].sum(), 1e-12)
        for agent in range(counts.shape[0]):
            for index, label in enumerate(("deficit", "other")):
                metrics[f"cumulative_agent_{agent}_{label}_{name}_{suffix}"] = means[agent, index]
