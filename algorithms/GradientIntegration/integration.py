"""Add personal PPO objectives to the copied MAPPO / MAE training loops.

Keep the original networks and collective estimators, with mean personal
rewards, actual transition terminals and minibatches of complete agent groups.
Only the policy-surrogate gradient is adjusted; entropy is added once afterwards.
"""

from copy import copy
from numbers import Integral, Real
from typing import NamedTuple

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .gradient.core import IndividualCritic, batch_dot, fairness, fcgrad, gae, world_state
from .gradient.cumulative_adaptive_mixing import (
    grouped_adaptive_fcgrad, total_reward_protection,
)
from .gradient.adaptive_revision import (
    grouped_adaptive_revision, total_reward_protection as revised_total_reward_protection,
)
from .rollout_schedule import RolloutSchedule
from .startup_retry import StartupPolicy


class PersonalBatch(NamedTuple):
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    gap: jax.Array
    rho: jax.Array
    advantage: jax.Array
    target: jax.Array
    agent: jax.Array
    episode_return: jax.Array


def actor_order(x):
    """[E,N] -> [N*E], matching the original actor-major rollout order."""
    return x.T.reshape(-1)


def env_order(x, num_envs, num_agents):
    """[...,N*E] -> [...,E,N]."""
    return x.reshape((*x.shape[:-1], num_agents, num_envs)).swapaxes(-1, -2)


def collective_reward(original_rewards, num_envs, num_agents):
    """Mean personal reward, repeated in the rollout's actor-major order.

    Construct this from original_rewards so the training scale is independent
    of the environment's shared-reward reduction and its logging convention.
    """
    raw = original_rewards.reshape((num_envs, num_agents)).astype(jnp.float32)
    return actor_order(jnp.broadcast_to(raw.mean(axis=-1, keepdims=True), raw.shape))


def collective_gae(trajectory, last_value, gamma, lam):
    """GAE on actual transition terminals, including MAE's replaced baseline."""
    advantages, targets = gae(
        trajectory.reward[..., None], trajectory.value[..., None],
        trajectory.global_done, last_value[..., None], gamma, lam,
    )
    return advantages[..., 0], targets[..., 0]


def paired_minibatch_indices(key, num_steps, num_envs, num_agents, num_minibatches):
    """Shuffle (time, env) pairs, keeping every acting ID in the same batch.

    Returned indices address the base loops' flattened [T, N*E] arrays, where
    actor = agent * E + env. Within each pair the returned order is ID 0..N-1,
    matching the old FCGrad [pair, ID] minibatch layout.
    """
    pairs = jax.random.permutation(key, num_steps * num_envs).reshape((num_minibatches, -1))
    time, environment = pairs // num_envs, pairs % num_envs
    indices = (time[..., None] * (num_agents * num_envs)
               + jnp.arange(num_agents) * num_envs + environment[..., None])
    return indices.reshape((num_minibatches, -1))


def learning_rate(config, count, *, critic=False, num_updates=None, warmup_updates=0):
    """Independent actor/collective-critic rates with rollout-wise decay."""
    rate = config['CRITIC_LR'] if critic else config['LR']
    if not config['ANNEAL_LR']:
        return jnp.asarray(rate, jnp.float32)
    steps_per_rollout = config['NUM_MINIBATCHES'] * config['UPDATE_EPOCHS']
    if config.get('NUM_STEPS_SWITCH_ENV_STEPS', 0):
        schedule = RolloutSchedule.from_config(config)
        fraction = schedule.remaining_fraction(count // steps_per_rollout + warmup_updates, warmup_updates)
        return rate * fraction
    updates = config['NUM_UPDATES'] if num_updates is None else num_updates
    fraction = jnp.maximum(0., 1. - (count // steps_per_rollout) / updates)
    return rate * fraction


def conditional_gradients(actor, params, observations, actions, old_log_probs,
                          personal_advantages, collective_advantages, agents,
                          num_agents, clip, gaps=None, *, separate_zero_gap=False):
    """Conditional PPO gradients for a flattened minibatch.

    Personal advantages are standardized per ID BEFORE partitioning by h.
    Collective advantages use the original global minibatch normalization.
    Counts allow sample-weighted reconstruction of the collective objective.
    Training batches have equal ID counts; deficit/surplus counts may differ.
    Optional groups are (h>0, h<0, h=0), preserving strict negative-h routing.
    """
    membership = agents[None, :] == jnp.arange(num_agents)[:, None]
    counts = membership.sum(axis=-1)
    means = (membership * personal_advantages).sum(axis=-1) / jnp.maximum(counts, 1)
    centered = personal_advantages - means[agents]
    variance = (membership * centered**2).sum(axis=-1) / jnp.maximum(counts, 1)
    personal = centered / (jnp.sqrt(variance[agents]) + 1e-8)
    collective = ((collective_advantages - collective_advantages.mean()) /
                  (collective_advantages.std() + 1e-8))
    advantages = jax.lax.stop_gradient(jnp.stack((personal, collective), axis=-1))
    if gaps is None:
        mask = membership[:, None, :]
    else:
        cohorts = (jnp.stack((gaps > 0, gaps < 0, gaps == 0), axis=0)
                   if separate_zero_gap else jnp.stack((gaps > 0, gaps <= 0), axis=0))
        mask = membership[:, None, :] & cohorts[None, :, :]
    counts = mask.sum(axis=-1)

    def objectives(p):
        policy = actor.apply(p, observations)
        ratio = jnp.exp(policy.log_prob(actions) - old_log_probs)
        surrogate = jnp.minimum(ratio[:, None] * advantages,
                               jnp.clip(ratio, 1-clip, 1+clip)[:, None] * advantages)
        return (jnp.einsum('ngb,bq->ngq', mask.astype(surrogate.dtype), surrogate) /
                jnp.maximum(counts[..., None], 1))

    jacobian = jax.jacrev(objectives)(params)
    individual = jax.tree_util.tree_map(lambda x: x[:, :, 0], jacobian)
    collective = jax.tree_util.tree_map(lambda x: x[:, :, 1], jacobian)
    return individual, collective, counts, mask


def weighted_pool(tree, counts):
    weights = counts / jnp.maximum(counts.sum(), 1)
    return jax.tree_util.tree_map(
        lambda x: (x * weights.reshape(weights.shape + (1,) * (x.ndim-2))).sum((0, 1)),
        tree,
    )


METRICS = (
    'gradient_adjustment_enabled',
    'gradient_conflict_fraction', 'gradient_individual_norm', 'gradient_collective_norm',
    'gradient_collective_dot_direction', 'gradient_active_groups',
    'gradient_rho_mean', 'gradient_beta_mean', 'gradient_negative_rho_fraction',
    'gradient_collective_only_fraction',
    'gradient_local_violation_fraction', 'gradient_shared_violation_fraction',
    'gradient_min_local_margin', 'gradient_min_shared_margin',
)


def empty_metrics():
    return {name: jnp.array(0., jnp.float32) for name in METRICS}


def reduce_loss_metrics(metrics):
    return {name: (value.min() if name.startswith('gradient_min_') else value.mean())
            for name, value in metrics.items()}


def masked_mean(x, mask):
    """Same episode aggregation and empty-mask behavior as existing FCGrad."""
    return jnp.where(mask.sum() > 0,
                     jnp.where(mask, x, 0).sum() / jnp.maximum(mask.sum(), 1), jnp.nan)


def validate_config(config):
    """Fail before creating the environment or any output files."""
    StartupPolicy.from_config(config)
    if config.get('COLLECTIVE_ESTIMATOR') not in {'mappo', 'mae'}:
        raise ValueError('COLLECTIVE_ESTIMATOR must be mappo or mae')
    if config.get('GRADIENT_METHOD') not in {'collective', 'fcgrad', 'adaptive', 'adaptive_revision'}:
        raise ValueError('GRADIENT_METHOD must be collective, fcgrad, adaptive or adaptive_revision')
    revised = config['GRADIENT_METHOD'] == 'adaptive_revision'
    if config.get('ENV_NAME') not in {'clean_up', 'harvest_common_open'}:
        raise ValueError('ENV_NAME must be clean_up or harvest_common_open')
    env = config.get('ENV_KWARGS', {})
    if config['ENV_NAME'] == 'clean_up' and env.get('observation_version') not in ('legacy', 'corrected'):
        raise ValueError('ENV_KWARGS.observation_version must be legacy or corrected')
    if config['ENV_NAME'] == 'harvest_common_open' and 'observation_version' in env:
        raise ValueError('harvest_common_open does not accept ENV_KWARGS.observation_version; use its scenario config')
    if not env.get('cnn', True):
        raise ValueError('ENV_KWARGS.cnn must be true')
    if not env.get('shared_rewards') or env.get('num_outer_steps', 1) != 1:
        raise ValueError('Use shared_rewards=true and num_outer_steps=1')
    if config.get('NUM_SEEDS', 1) != 1:
        raise ValueError('Use NUM_SEEDS=1 and run each seed in its own output directory')
    for key in ('num_agents', 'num_inner_steps'):
        value = env.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'ENV_KWARGS.{key} must be a positive integer')
    for key in ('NUM_ENVS', 'NUM_STEPS', 'NUM_MINIBATCHES', 'UPDATE_EPOCHS', 'INITIAL_STATE_COUNT'):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    RolloutSchedule.from_config(config)
    start = config.get('GRADIENT_START_ENV_STEPS', 0)
    if isinstance(start, bool) or not isinstance(start, Integral) or start < 0:
        raise ValueError('GRADIENT_START_ENV_STEPS must be an integer >= 0')
    negative_collective = config.get('FCGRAD_NEGATIVE_H_COLLECTIVE', False)
    if not isinstance(negative_collective, bool):
        raise ValueError('FCGRAD_NEGATIVE_H_COLLECTIVE must be a boolean')
    if negative_collective and config['GRADIENT_METHOD'] != 'adaptive':
        raise ValueError('FCGRAD_NEGATIVE_H_COLLECTIVE requires GRADIENT_METHOD=adaptive')
    for key in ('LOG_INTERVAL_UPDATES', 'CHECKPOINT_INTERVAL_STEPS', 'TEST_EPISODES'):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    ranges = [('FCGRAD_MIX', 0., 1.), ('BETA', 0., 1.)]
    if not revised:
        ranges.append(('FCGRAD_RHO_MAX', 0., 1.))
    for key, lo, hi in ranges:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key} must be finite and in [{lo},{hi}]')
    positive_keys = ['LR', 'CRITIC_LR', 'INDIVIDUAL_CRITIC_LR']
    positive_keys.append('ADAPTIVE_REVISION_H_POSITIVE' if revised else 'FCGRAD_RHO_H')
    for key in positive_keys:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if revised:
        key = 'ADAPTIVE_REVISION_H_NEGATIVE'
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value >= 0:
            raise ValueError(f'{key} must be finite and negative')
        # Reject misleading old settings rather than silently ignoring overrides.
        for key in ('FCGRAD_RHO_H', 'FCGRAD_RHO_MAX', 'FCGRAD_ADAPTIVE_MODE',
                    'FCGRAD_ADAPTIVE_GROUPING', 'FCGRAD_RHO_SOURCE', 'FCGRAD_SIGNED_PROTECTION',
                    'FCGRAD_CUMULATIVE_AGGREGATION', 'FCGRAD_ADAPTIVE_TIE_BREAK'):
            if key in config:
                raise ValueError(f'{key} is a legacy setting; remove it for adaptive_revision')
    elif any(key.startswith('ADAPTIVE_REVISION_') for key in config):
        raise ValueError('ADAPTIVE_REVISION_* settings require GRADIENT_METHOD=adaptive_revision')
    value = config.get('INDIVIDUAL_CRITIC_LOSS_WEIGHT')
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError('INDIVIDUAL_CRITIC_LOSS_WEIGHT must be finite and nonnegative')
    if config.get('COLLECTIVE_ESTIMATOR') == 'mae':
        maca = config.get('MACA', {})
        if (maca.get('MODE') != 'maca_full' or maca.get('ADVANTAGE_SOURCE') != 'full_maca_gae'
                or maca.get('PSI_TYPE') != 'varmin'):
            raise ValueError('MAE requires maca_full, full_maca_gae and PSI_TYPE=varmin')
    if config.get('GRADIENT_METHOD') == 'adaptive':
        required = dict(FCGRAD_ADAPTIVE_MODE='both', FCGRAD_ADAPTIVE_GROUPING='total_reward',
                        FCGRAD_RHO_SOURCE='total_reward', FCGRAD_SIGNED_PROTECTION=True,
                        FCGRAD_CUMULATIVE_AGGREGATION='count', FCGRAD_ADAPTIVE_TIE_BREAK='individual')
        for key, value in required.items():
            if config.get(key) != value:
                raise ValueError(f'Signed C+V adaptive mixing requires {key}={value}')


class GradientIntegration:
    def __init__(self, config, env):
        self.config = config
        self.n, self.e = env.num_agents, config['NUM_ENVS']
        self.method = config['GRADIENT_METHOD']
        self.network = IndividualCritic(self.n, config['ACTIVATION'])
        self.initial_world = None
        if self.method == 'fcgrad' and config['FCGRAD_MIX'] > 0:
            # Pure, independent reset stream: never split or replace training RNG.
            observations, _ = jax.vmap(env.reset)(jax.random.split(
                jax.random.PRNGKey(config['INITIAL_STATE_SEED']), config['INITIAL_STATE_COUNT']))
            self.initial_world = world_state(observations)

    def with_num_envs(self, num_envs):
        """Use phase-local sample shapes without resetting networks or priorities."""
        if self.e == num_envs:
            return self
        phase = copy(self)
        phase.e = num_envs
        return phase

    def initialize(self, collective_key, observation_shape):
        key = jax.random.fold_in(collective_key, 0x494E44)
        shape = (1, *observation_shape[:-1], observation_shape[-1]*self.n)
        rate = self.config['INDIVIDUAL_CRITIC_LR']
        if self.config['ANNEAL_LR']:
            steps_per_rollout = self.config['NUM_MINIBATCHES']*self.config['UPDATE_EPOCHS']
            if self.config.get('NUM_STEPS_SWITCH_ENV_STEPS', 0):
                schedule = RolloutSchedule.from_config(self.config)
                initial_rate = rate
                rate = lambda count: initial_rate*schedule.remaining_fraction(count/steps_per_rollout)
            else:
                count = self.config['NUM_UPDATES']*steps_per_rollout
                rate = optax.linear_schedule(rate, 0., count)
        return TrainState.create(
            apply_fn=self.network.apply,
            params=self.network.init(key, jnp.zeros(shape)),
            tx=optax.chain(optax.clip_by_global_norm(self.config['MAX_GRAD_NORM']),
                           optax.adam(rate, eps=1e-5)),
        )

    def record(self, state, observations, prefix, info, terminal):
        """Called before info is flattened by the original training loop."""
        values = self.network.apply(state.params, world_state(observations))
        raw = info['original_rewards'].reshape((self.e, self.n)).astype(jnp.float32)
        if self.config['GRADIENT_METHOD'] == 'adaptive_revision':
            gaps, rho = revised_total_reward_protection(
                prefix, values, self.config['ADAPTIVE_REVISION_H_POSITIVE'],
                self.config['ADAPTIVE_REVISION_H_NEGATIVE'])
        else:
            gaps, rho = total_reward_protection(prefix, values, self.config['FCGRAD_RHO_H'],
                                                 self.config['FCGRAD_RHO_MAX'], signed=True)
        returns = prefix + raw
        zero = jnp.zeros((self.n*self.e,), jnp.float32)
        sample = PersonalBatch(
            actor_order(values), actor_order(raw),
            actor_order(jnp.broadcast_to(terminal[:, None], raw.shape)),
            actor_order(gaps), actor_order(rho), zero, zero,
            jnp.repeat(jnp.arange(self.n), self.e), actor_order(returns),
        )
        next_prefix = jnp.where(terminal[:, None], 0., returns)
        return jax.lax.stop_gradient(sample), next_prefix

    def finish_rollout(self, state, personal, last_obs):
        rewards, values = (env_order(x, self.e, self.n) for x in (personal.reward, personal.value))
        dones = env_order(personal.done, self.e, self.n)[..., 0]
        last = self.network.apply(state.params, world_state(last_obs))
        advantages, targets = gae(rewards, values, dones, last,
                                  self.config['GAMMA'], self.config['GAE_LAMBDA'])
        flatten = lambda x: x.swapaxes(-1, -2).reshape(personal.value.shape)
        return personal._replace(advantage=jax.lax.stop_gradient(flatten(advantages)),
                                 target=jax.lax.stop_gradient(flatten(targets)))

    def priority_values(self, state):
        if self.initial_world is None:
            return jnp.zeros((self.n,), jnp.float32)
        return jax.lax.stop_gradient(self.network.apply(state.params, self.initial_world).mean(axis=0))

    def update_critic(self, state, observations, personal):
        def loss_fn(params):
            values = self.network.apply(params, observations)[jnp.arange(personal.agent.size), personal.agent]
            clipped = personal.value + jnp.clip(values-personal.value,
                                                -self.config['CLIP_EPS'], self.config['CLIP_EPS'])
            errors = jnp.maximum((values-personal.target)**2, (clipped-personal.target)**2)
            return .5*self.config['VF_COEF']*self.config['INDIVIDUAL_CRITIC_LOSS_WEIGHT']*errors.mean()
        loss, gradients = jax.value_and_grad(loss_fn)(state.params)
        return state.apply_gradients(grads=gradients), loss

    def adjust(self, actor, params, traj, advantages, original_gradients, priority,
               *, env_steps=0):
        if self.method == 'collective' or self.config['FCGRAD_MIX'] == 0:
            # Direct original gradient, including entropy: no reconstructive sum.
            return original_gradients, empty_metrics()
        start = self.config.get('GRADIENT_START_ENV_STEPS', 0)
        if start == 0:
            return self._adjust(actor, params, traj, advantages, priority)
        # Use the consumed env steps at rollout START for every PPO minibatch.
        # The bypass keeps entropy and the exact original PPO gradient intact.
        return jax.lax.cond(
            env_steps >= start,
            lambda: self._adjust(actor, params, traj, advantages, priority),
            lambda: (original_gradients, empty_metrics()),
        )

    def _adjust(self, actor, params, traj, advantages, priority):
        negative_collective = self.config.get('FCGRAD_NEGATIVE_H_COLLECTIVE', False)
        personal, collective, counts, mask = conditional_gradients(
            actor, params, traj.obs, traj.action, traj.log_prob, traj.personal.advantage,
            advantages, traj.personal.agent, self.n, self.config['CLIP_EPS'],
            gaps=traj.personal.gap if self.method in {'adaptive', 'adaptive_revision'} else None,
            separate_zero_gap=negative_collective,
        )
        active = counts > 0
        weights = counts / jnp.maximum(counts.sum(), 1)
        if self.method == 'adaptive_revision':
            rho = ((mask * traj.personal.rho[None, None, :]).sum(axis=-1) /
                   jnp.maximum(counts, 1))
            direction, diagnostics = grouped_adaptive_revision(personal, collective, counts, rho)
            stats = empty_metrics()
            average = lambda x: jnp.where(active, x, 0.).sum()/jnp.maximum(active.sum(), 1)
            stats.update(
                gradient_rho_mean=average(rho),
                gradient_beta_mean=average(diagnostics['beta']),
                gradient_negative_rho_fraction=average(rho < 0),
                gradient_collective_only_fraction=(weights*(diagnostics['beta'] == 1)).sum(),
                gradient_local_violation_fraction=average(diagnostics['local_violation']),
                gradient_shared_violation_fraction=average(diagnostics['shared_violation']),
                gradient_min_local_margin=diagnostics['min_local_margin'],
                gradient_min_shared_margin=diagnostics['min_shared_margin'],
            )
        elif self.method == 'adaptive':
            # Group 1 contains strictly negative gaps only in the opt-in mode.
            collective_only = (jnp.broadcast_to(jnp.arange(counts.shape[1]) == 1, counts.shape)
                               if negative_collective else jnp.zeros_like(active))
            rho = ((mask * traj.personal.rho[None, None, :]).sum(axis=-1) /
                   jnp.maximum(counts, 1))
            direction, diagnostics = grouped_adaptive_fcgrad(
                personal, collective, counts, rho, tie_break='individual',
                aggregation='count', signed_protection=True,
                collective_only=collective_only,
            )
            stats = empty_metrics()
            average = lambda x: jnp.where(active, x, 0.).sum()/jnp.maximum(active.sum(), 1)
            stats.update(
                gradient_rho_mean=average(rho),
                gradient_beta_mean=average(diagnostics['_cumulative_beta']),
                gradient_negative_rho_fraction=average(rho < 0),
                gradient_collective_only_fraction=(weights*collective_only).sum(),
                gradient_local_violation_fraction=average(diagnostics['_cumulative_pre_violation']),
                gradient_shared_violation_fraction=average(diagnostics['_cumulative_post_violation']),
                gradient_min_local_margin=diagnostics['cumulative_pre_margin_min'],
                gradient_min_shared_margin=diagnostics['cumulative_post_margin_min'],
            )
        else:
            u, c = (jax.tree_util.tree_map(lambda x: x[:, 0], tree) for tree in (personal, collective))
            adjusted, _ = fcgrad(u, c, priority, self.config['BETA'], aggregate=False)
            direction = weighted_pool(jax.tree_util.tree_map(lambda x: x[:, None], adjusted), counts)
            stats = empty_metrics()
        mean_collective = weighted_pool(collective, counts)
        mixed = self.config['FCGRAD_MIX']
        if mixed != 1:
            direction = jax.tree_util.tree_map(lambda d, c: mixed*d+(1-mixed)*c, direction, mean_collective)
        flat = lambda tree: jax.tree_util.tree_map(lambda x: x.reshape((-1, *x.shape[2:])), tree)
        dot = batch_dot(flat(personal), flat(collective)).reshape(counts.shape)
        stats.update(
            gradient_adjustment_enabled=jnp.array(1., jnp.float32),
            gradient_conflict_fraction=(weights*(dot < 0)).sum(),
            gradient_individual_norm=(weights*jnp.sqrt(batch_dot(flat(personal), flat(personal)).reshape(counts.shape))).sum(),
            gradient_collective_norm=(weights*jnp.sqrt(batch_dot(flat(collective), flat(collective)).reshape(counts.shape))).sum(),
            gradient_active_groups=active.sum().astype(jnp.float32),
            gradient_collective_dot_direction=sum(jnp.sum(x*y) for x, y in zip(
                jax.tree_util.tree_leaves(mean_collective), jax.tree_util.tree_leaves(direction))),
        )
        entropy_gradient = jax.grad(lambda p: actor.apply(p, traj.obs).entropy().mean())(params)
        gradients = jax.tree_util.tree_map(
            lambda d, h: -d-self.config['ENT_COEF']*h, direction, entropy_gradient)
        return gradients, stats

    def rollout_metrics(self, personal):
        returns = env_order(personal.episode_return, self.e, self.n)
        terminal = env_order(personal.done, self.e, self.n)[..., 0]
        count = terminal.sum()
        mean_done = lambda x: jnp.where(terminal, x, 0.).sum()/jnp.maximum(count, 1)
        # Reuse the byte-copied FCGrad fairness formulas and its exact episode
        # mask/reduction. Do not pool returns across episodes before scoring.
        episode_fairness = fairness(returns)
        total = episode_fairness['team_return']
        nonzero = terminal & ~episode_fairness['all_zero']
        jain = masked_mean(episode_fairness['jain'], nonzero)
        gini = masked_mean(episode_fairness['gini'], nonzero)
        return {
            'personal_episode_count': count.astype(jnp.float32),
            'personal_team_return': mean_done(total),
            'personal_min_return': masked_mean(episode_fairness['min_return'], terminal),
            'personal_any_zero_fraction': mean_done((returns == 0).any(axis=-1)),
            'personal_all_zero_fraction': mean_done(total == 0),
            'personal_nonzero_episode_count': nonzero.sum().astype(jnp.float32),
            'jain_positive_episodes': jain,
            'gini_positive_episodes': gini,
            'personal_jain_given_nonzero': jain,
            'personal_gini_given_nonzero': gini,
            'score_gap_mean': personal.gap.mean(),
            'score_rho_mean': personal.rho.mean(),
            'score_negative_rho_fraction': (personal.rho < 0).mean(),
            'score_deficit_fraction': (personal.gap > 0).mean(),
        }
