"""FCGrad primitives for shared or independent actors; gradients point uphill."""

import distrax
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import jax
import jax.numpy as jnp
import numpy as np


class CNN(nn.Module):
    """Keep names/shapes compatible with the existing MAE/MAPPO actor."""

    activation: str = "relu"

    @nn.compact
    def __call__(self, x):
        activate = nn.relu if self.activation == "relu" else nn.tanh
        x = nn.Conv(16, (3, 3), kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0))(x.astype(jnp.float32))
        x = activate(x).reshape((x.shape[0], -1))
        return activate(nn.Dense(16, kernel_init=orthogonal(np.sqrt(2)),
                                 bias_init=constant(0.0))(x))


class Actor(nn.Module):
    action_dim: int
    activation: str = "relu"

    @nn.compact
    def __call__(self, obs):
        activate = nn.relu if self.activation == "relu" else nn.tanh
        x = CNN(self.activation)(obs)
        x = activate(nn.Dense(16, kernel_init=orthogonal(np.sqrt(2)),
                              bias_init=constant(0.0))(x))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01),
                          bias_init=constant(0.0))(x)
        return distrax.Categorical(logits=logits)


class CentralCritic(nn.Module):
    """Heads 0..N-1 predict individual returns; head N predicts their mean."""

    num_agents: int
    activation: str = "relu"

    @nn.compact
    def __call__(self, world_state):
        activate = nn.relu if self.activation == "relu" else nn.tanh
        x = CNN(self.activation)(world_state)
        x = activate(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(x))
        return nn.Dense(self.num_agents + 1, kernel_init=orthogonal(0.01))(x)


class IndividualCritic(nn.Module):
    """Independent backbone for N individual values; no collective value head."""

    num_agents: int
    activation: str = "relu"

    @nn.compact
    def __call__(self, world_state):
        activate = nn.relu if self.activation == "relu" else nn.tanh
        x = CNN(self.activation)(world_state)
        x = activate(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(x))
        return nn.Dense(self.num_agents, kernel_init=orthogonal(0.01))(x)


def world_state(obs):
    """[B,N,H,W,C] -> [B,H,W,N*C], without per-agent global-state copies."""
    b, n, h, w, c = obs.shape
    return obs.transpose((0, 2, 3, 1, 4)).reshape((b, h, w, n * c))


def gae(rewards, values, dones, last_value, gamma, lam):
    """Values/rewards [T,E,H]; dones describe the transition, not the previous one."""
    def step(carry, data):
        advantage, next_value = carry
        reward, value, done = data
        alive = 1.0 - done[..., None].astype(value.dtype)
        delta = reward + gamma * alive * next_value - value
        advantage = delta + gamma * lam * alive * advantage
        return (advantage, value), advantage

    _, advantages = jax.lax.scan(
        step, (jnp.zeros_like(last_value), last_value),
        (rewards, values, dones), reverse=True,
    )
    return advantages, advantages + values


def actor_advantages(head_advantages, epsilon=1e-8):
    """[T,E,N+1] -> [T,E,N,2], divide by ONE rollout scale, do not center."""
    n = head_advantages.shape[-1] - 1
    individual = head_advantages[..., :n]
    collective = jnp.broadcast_to(head_advantages[..., -1:], individual.shape)
    both = jnp.stack((individual, collective), axis=-1)
    scale = jnp.maximum(jnp.std(both), epsilon)
    return jax.lax.stop_gradient(both / scale), scale


def batch_dot(a, b):
    """A whole-actor dot product for pytrees with a leading agent dimension."""
    return sum(jnp.sum(x * y, axis=tuple(range(1, x.ndim)))
               for x, y in zip(jax.tree_util.tree_leaves(a),
                               jax.tree_util.tree_leaves(b)))


def fcgrad(individual, collective, individual_values, beta, norm_epsilon=1e-12,
           *, conflict_lambda_low=1., conflict_lambda_high=1., aggregate=True):
    """Adjust pairs; average only when updating a shared actor.

    Low means V_ind[i] <= mean(V_ind), using the existing frozen value decision.
    In conflict, lambda retains the original projection p: lambda*p+(1-lambda)*c.
    Nonconflict pairs always retain (1-beta)*u+beta*c. Both lambdas default to 1.
    """
    dot = batch_dot(individual, collective)
    ind_norm2 = batch_dot(individual, individual)
    col_norm2 = batch_dot(collective, collective)
    conflict = dot < 0
    low = individual_values <= individual_values.mean()
    ind_factor = dot / jnp.maximum(ind_norm2, norm_epsilon)
    col_factor = dot / jnp.maximum(col_norm2, norm_epsilon)

    def adjust(u, c):
        shape = (u.shape[0],) + (1,) * (u.ndim - 1)
        ind_projection = u - col_factor.reshape(shape) * c
        col_projection = c - ind_factor.reshape(shape) * u
        projected = jnp.where(low.reshape(shape), ind_projection, col_projection)
        retention = jnp.where(low, conflict_lambda_low, conflict_lambda_high).reshape(shape)
        relaxed = (1 - retention) * c + retention * projected
        # Keep the original projection exactly at lambda=1, including signed zero.
        relaxed = jnp.where(retention == 1, projected,
                            jnp.where(retention == 0, c, relaxed))
        return jnp.where(conflict.reshape(shape), relaxed, (1 - beta) * u + beta * c)

    adjusted = jax.tree_util.tree_map(adjust, individual, collective)
    if aggregate:
        direction = jax.tree_util.tree_map(lambda x: x.mean(axis=0), adjusted)
        mean_col = jax.tree_util.tree_map(lambda x: x.mean(axis=0), collective)
        final_dot = sum(jnp.sum(x * y) for x, y in zip(
            jax.tree_util.tree_leaves(mean_col), jax.tree_util.tree_leaves(direction)))
    else:
        direction = adjusted
        # Disjoint parameter blocks: no cross-agent dot products.
        final_dot = batch_dot(collective, direction).mean()
    diagnostics = {
        "conflict_rate": conflict.mean(),
        "individual_priority_rate": (conflict & low).mean(),
        "collective_priority_rate": (conflict & ~low).mean(),
        "individual_gradient_norm": jnp.sqrt(ind_norm2).mean(),
        "collective_gradient_norm": jnp.sqrt(col_norm2).mean(),
        "mean_collective_dot_direction": final_dot,
        "pair_dot_after_min": batch_dot(collective, adjusted).min(),
    }
    return direction, diagnostics


def ppo_agent_gradients(actor, params, obs, action, old_log_prob, advantages, clip,
                        *, parameter_sharing=True):
    """Samples [B,N,...]; each objective uses only the acting agent's samples.

    With nonshared actors, params have a leading N axis and objective i is
    differentiated at params[i], retaining one gradient tree per actor.
    """
    def objectives(p, o, a, old, adv):
        log_prob = actor.apply(p, o).log_prob(a)
        ratio = jnp.exp(log_prob - old)
        surrogate = jnp.minimum(ratio[:, None] * adv,
                               jnp.clip(ratio, 1 - clip, 1 + clip)[:, None] * adv)
        return surrogate.mean(axis=0)

    jacobian = jax.vmap(jax.jacrev(objectives), in_axes=(None if parameter_sharing else 0,
                                                       1, 1, 1, 1))(
        params, obs, action, old_log_prob, advantages)
    individual = jax.tree_util.tree_map(lambda x: x[:, 0], jacobian)
    collective = jax.tree_util.tree_map(lambda x: x[:, 1], jacobian)
    return individual, collective


def independent_policy(actor, params, observations):
    """Categorical in flattened sample/agent order, using actor i for obs[...,i].

    Observations have shape [...,N,H,W,C]; params have a leading N axis.
    The distribution's flat batch order matches the shared actor call sites.
    """
    n = observations.shape[-4]
    obs = observations.reshape((-1, n, *observations.shape[-3:]))
    logits = jax.vmap(lambda p, o: actor.apply(p, o).logits, in_axes=(0, 1),
                      out_axes=1)(params, obs)
    return distrax.Categorical(logits=logits.reshape((-1, logits.shape[-1])))


def fairness(returns):
    """Episode-wise metrics for nonnegative original rewards, never pooled returns.

    All-zero episodes have undefined Gini/Jain: return NaN for those entries and
    report their frequency separately. Summaries must label conditional averages.
    """
    n = returns.shape[-1]
    total = returns.sum(axis=-1)
    differences = jnp.abs(returns[..., :, None] - returns[..., None, :]).sum((-2, -1))
    gini = jnp.where(total > 0, differences / jnp.maximum(2 * n * total, 1e-12), jnp.nan)
    jain = jnp.where(total > 0, total ** 2 / jnp.maximum(
        n * (returns ** 2).sum(axis=-1), 1e-12), jnp.nan)
    return {"team_return": total, "gini": gini, "jain": jain,
            "min_return": returns.min(axis=-1), "all_zero": total == 0,
            "zero_agent_fraction": (returns == 0).mean(axis=-1)}
