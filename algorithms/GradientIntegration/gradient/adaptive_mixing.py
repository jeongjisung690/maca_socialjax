"""Maximize the collective directional derivative subject to personal progress.

The constraint applies to a local gradient pair before shared-actor averaging,
entropy, clipping and Adam. It is not an episode-fairness guarantee.
"""

import jax
import jax.numpy as jnp

from .core import batch_dot, fcgrad


ADAPTIVE_MODES = ("off", "control", "conflict", "nonconflict", "both")
ADAPTIVE_DEFAULTS = {"FCGRAD_ADAPTIVE_MODE": "off", "FCGRAD_RHO_MAX": 1.0,
                     "FCGRAD_RHO_H": None}
GROUPS = ("conflict", "nonconflict", "low_conflict", "high_conflict",
          "low_nonconflict", "high_nonconflict")
SUM_FIELDS = ("count", "rho", "candidate_beta", "individual_lower_bound",
              "candidate_individual_dot", "candidate_collective_dot",
              "actual_individual_dot", "actual_collective_dot",
              "constraint_violation", "applied")


def protection_levels(individual_values, h_reference, rho_max):
    """rho=rho_max*tanh(ln(3)*[h]+/(2H)); rho(H)=rho_max/2."""
    gaps = jax.lax.stop_gradient(individual_values.mean() - individual_values)
    rho = rho_max * jnp.tanh((.5 * jnp.log(3.)) * (jnp.maximum(gaps, 0.) / h_reference))
    return gaps, jax.lax.stop_gradient(rho)


def optimal_collective_weight(individual_u, individual_v, collective_u, collective_v, rho,
                              *, tie_break="collective", individual_lower_bound=None):
    """Solve the one-dimensional LP from measured endpoint inner products.

    beta=0 is feasible for the nonnegative personal endpoint derivative. A
    negative personal slope imposes an upper bound; the collective slope chooses
    beta=0 or the largest feasible beta. Exact collective ties use tie_break:
    "collective" keeps legacy behavior; "individual" chooses beta=0.
    A safe unused denominator avoids 0/0 without distorting small nonzero slopes.
    An explicit individual_lower_bound supports a signed protection rule without
    changing the legacy nonnegative-rho arithmetic when the argument is absent.
    """
    required = rho * individual_u if individual_lower_bound is None else individual_lower_bound
    binding = individual_v < required
    denominator = jnp.where(binding, individual_u - individual_v, 1.)
    numerator = ((1 - rho) * jnp.maximum(individual_u, 0.) if individual_lower_bound is None
                 else jnp.maximum(individual_u - required, 0.))
    maximum = jnp.where(binding, jnp.clip(numerator / denominator, 0., 1.), 1.)
    if tie_break not in {"collective", "individual"}:
        raise ValueError("tie_break must be collective or individual")
    use_personal = (collective_v <= collective_u if tie_break == "individual"
                    else collective_v < collective_u)
    return jnp.where(use_personal, 0., maximum)


def empty_adaptive_metrics(num_agents):
    return {**{f"_adaptive_{name}": jnp.zeros(len(GROUPS), jnp.float32) for name in SUM_FIELDS},
            "_adaptive_special_counts": jnp.zeros(6, jnp.float32),
            "adaptive_candidate_beta_by_agent": jnp.zeros(num_agents, jnp.float32),
            "adaptive_conflict_rate_by_agent": jnp.zeros(num_agents, jnp.float32)}


def adaptive_fcgrad(individual, collective, individual_values, rho, beta,
                    *, adapt_conflict=True, adapt_nonconflict=True, aggregate=True,
                    norm_epsilon=1e-12, tie_break="collective"):
    """Conflict endpoints: p_ind/raw g_col; nonconflict: raw g_ind/raw g_col.

    Inactive branches use the original FCGrad exactly, not a fitted beta. The
    measured endpoint derivatives also handle epsilon-guarded projections whose
    orthogonality is approximate. In exact arithmetic the conflict solution is
    (1-rho)*||p_ind||^2/(||p_ind||^2-g_ind.dot(g_col)).
    """
    legacy, metrics = fcgrad(individual, collective, individual_values, beta,
                             norm_epsilon, aggregate=False)
    dot = batch_dot(individual, collective)
    ind_norm2 = batch_dot(individual, individual)
    col_norm2 = batch_dot(collective, collective)
    conflict = dot < 0
    low = individual_values <= individual_values.mean()
    factor = dot / jnp.maximum(col_norm2, norm_epsilon)

    def make_endpoint(u, c):
        shape = (u.shape[0],) + (1,) * (u.ndim - 1)
        projected = u - factor.reshape(shape) * c
        return jnp.where(conflict.reshape(shape), projected, u)

    personal_endpoint = jax.tree_util.tree_map(make_endpoint, individual, collective)
    individual_u = batch_dot(individual, personal_endpoint)
    collective_u = batch_dot(collective, personal_endpoint)
    selected_beta = optimal_collective_weight(individual_u, dot, collective_u, col_norm2, rho,
                                              tie_break=tie_break)

    def mix(u, c):
        shape = (u.shape[0],) + (1,) * (u.ndim - 1)
        w = selected_beta.reshape(shape)
        mixed = (1 - w) * u + w * c
        return jnp.where(w == 0, u, jnp.where(w == 1, c, mixed))

    candidate = jax.tree_util.tree_map(mix, personal_endpoint, collective)
    active = jnp.where(conflict, adapt_conflict, adapt_nonconflict)

    def select(proposed, original):
        shape = (proposed.shape[0],) + (1,) * (proposed.ndim - 1)
        return jnp.where(active.reshape(shape), proposed, original)

    adjusted = jax.tree_util.tree_map(select, candidate, legacy)
    direction = (jax.tree_util.tree_map(lambda x: x.mean(axis=0), adjusted)
                 if aggregate else adjusted)
    actual_individual = batch_dot(individual, adjusted)
    actual_collective = batch_dot(collective, adjusted)
    required = rho * individual_u
    tolerance = 2e-6 * (jnp.sqrt(ind_norm2 * batch_dot(adjusted, adjusted)) + jnp.abs(required))
    metrics["pair_dot_after_min"] = actual_collective.min()
    if aggregate:
        mean_col = jax.tree_util.tree_map(lambda x: x.mean(axis=0), collective)
        metrics["mean_collective_dot_direction"] = sum(jnp.sum(x * y) for x, y in zip(
            jax.tree_util.tree_leaves(mean_col), jax.tree_util.tree_leaves(direction)))
    else:
        metrics["mean_collective_dot_direction"] = actual_collective.mean()
    groups = jnp.stack((conflict, ~conflict, conflict & low, conflict & ~low,
                        ~conflict & low, ~conflict & ~low))
    data = (jnp.ones_like(rho), rho, selected_beta, required,
            batch_dot(individual, candidate), batch_dot(collective, candidate),
            actual_individual, actual_collective,
            (actual_individual < required - tolerance).astype(jnp.float32), active.astype(jnp.float32))
    metrics.update({f"_adaptive_{name}": jnp.where(groups, value, 0.).sum(axis=1)
                    for name, value in zip(SUM_FIELDS, data)})
    near_tie = jnp.abs(col_norm2 - collective_u) <= 1e-6 * (col_norm2 + jnp.abs(collective_u))
    metrics.update(
        adaptive_candidate_beta_by_agent=selected_beta,
        adaptive_conflict_rate_by_agent=conflict.astype(jnp.float32),
        _adaptive_special_counts=jnp.stack((
            (~conflict).sum(), ((~conflict) & (dot >= rho * ind_norm2)).sum(),
            ((~conflict) & (col_norm2 < dot)).sum(), ((~conflict) & near_tie).sum(),
            conflict.sum(), (conflict & (batch_dot(personal_endpoint, personal_endpoint) <= norm_epsilon)).sum()
        )).astype(jnp.float32))
    return direction, metrics


def summarize_adaptive_metrics(metrics, gaps, rho):
    counts = metrics.pop("_adaptive_count")
    for index, group in enumerate(GROUPS):
        metrics[f"adaptive_{group}_rate"] = counts[index] / gaps.size
    for name in SUM_FIELDS[1:]:
        total = metrics.pop(f"_adaptive_{name}")
        suffix = "rate" if name in {"constraint_violation", "applied"} else "mean"
        for index, group in enumerate(GROUPS):
            metrics[f"adaptive_{group}_{name}_{suffix}"] = total[index] / jnp.maximum(counts[index], 1e-12)
    special = metrics.pop("_adaptive_special_counts")
    for index, name in enumerate(("collective_feasible", "individual_better", "near_team_tie"), start=1):
        metrics[f"adaptive_nonconflict_{name}_rate"] = special[index] / jnp.maximum(special[0], 1e-12)
    metrics["adaptive_conflict_zero_projection_rate"] = special[5] / jnp.maximum(special[4], 1e-12)
    metrics.update(adaptive_value_gaps=gaps, adaptive_rho=rho,
                   adaptive_rho_mean=rho.mean(), adaptive_rho_max=rho.max())
    for index in range(gaps.size):
        metrics[f"adaptive_value_gap_agent_{index}"] = gaps[index]
        metrics[f"adaptive_rho_agent_{index}"] = rho[index]
        metrics[f"adaptive_candidate_beta_agent_{index}"] = metrics["adaptive_candidate_beta_by_agent"][index]
        metrics[f"adaptive_conflict_rate_agent_{index}"] = metrics["adaptive_conflict_rate_by_agent"][index]
