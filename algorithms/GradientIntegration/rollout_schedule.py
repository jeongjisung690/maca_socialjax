"""Static rollout phases with a continuous training state and env-step clock."""

from dataclasses import dataclass
from functools import partial
from numbers import Integral, Real

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class RolloutSchedule:
    num_envs: int
    initial_num_envs: int
    num_steps: int
    initial_num_steps: int
    switch_env_steps: int
    total_env_steps: int

    @classmethod
    def from_config(cls, config):
        regular = config['NUM_STEPS']
        initial = config.get('INITIAL_NUM_STEPS', regular)
        initial_envs = config.get('INITIAL_NUM_ENVS', config['NUM_ENVS'])
        switch = config.get('NUM_STEPS_SWITCH_ENV_STEPS', 0)
        for key, value in [('INITIAL_NUM_STEPS', initial), ('INITIAL_NUM_ENVS', initial_envs),
                           ('NUM_STEPS_SWITCH_ENV_STEPS', switch)]:
            lower = 0 if key == 'NUM_STEPS_SWITCH_ENV_STEPS' else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError(f'{key} must be an integer >= {lower}')
        budget = config['TOTAL_TIMESTEPS']
        if (isinstance(budget, bool) or not isinstance(budget, Real)
                or not np.isfinite(budget) or budget <= 0 or budget != int(budget)):
            raise ValueError('TOTAL_TIMESTEPS must be a positive integer number of env steps')
        envs, minibatches = config['NUM_ENVS'], config['NUM_MINIBATCHES']
        if switch > budget:
            raise ValueError('NUM_STEPS_SWITCH_ENV_STEPS must not exceed TOTAL_TIMESTEPS')
        if switch and initial_envs > envs:
            raise ValueError('INITIAL_NUM_ENVS must not exceed NUM_ENVS; shrinking live environments is not supported')
        if switch and switch % (initial_envs * initial):
            raise ValueError('NUM_STEPS_SWITCH_ENV_STEPS must be a multiple of INITIAL_NUM_ENVS * INITIAL_NUM_STEPS')
        if (budget - switch) % (envs * regular):
            raise ValueError('Remaining TOTAL_TIMESTEPS must be a multiple of NUM_ENVS * NUM_STEPS')
        sizes = {envs * regular}
        if switch:
            sizes.add(initial_envs * initial)
        for size in sizes:
            if size % minibatches:
                raise ValueError('NUM_MINIBATCHES must divide each phase rollout to keep all IDs together')
        return cls(envs, initial_envs, regular, initial, int(switch), int(budget))

    @property
    def initial_updates(self):
        return self.switch_env_steps // (self.initial_num_envs * self.initial_num_steps)

    @property
    def num_updates(self):
        return self.initial_updates + (self.total_env_steps - self.switch_env_steps) // (self.num_envs * self.num_steps)

    @property
    def phases(self):
        """(rollout length, number of updates); empty phases are omitted."""
        return tuple((steps, count) for _, steps, count in self.environment_phases)

    @property
    def environment_phases(self):
        """(environment count, rollout length, number of updates)."""
        if not self.switch_env_steps or (self.initial_num_steps == self.num_steps
                                        and self.initial_num_envs == self.num_envs):
            return ((self.num_envs, self.num_steps, self.num_updates),)
        phases = [(self.initial_num_envs, self.initial_num_steps, self.initial_updates),
                  (self.num_envs, self.num_steps, self.num_updates - self.initial_updates)]
        return tuple(phase for phase in phases if phase[2])

    @property
    def starting_num_envs(self):
        return self.environment_phases[0][0]

    def env_steps(self, updates):
        """Environment transitions consumed after an integer/fractional update count."""
        # Host checkpoint callbacks should not dispatch JAX operations.
        if isinstance(updates, Integral):
            early, later = min(updates, self.initial_updates), max(updates-self.initial_updates, 0)
        else:
            early = jnp.minimum(updates, self.initial_updates)
            later = jnp.maximum(updates-self.initial_updates, 0)
        return (early*self.initial_num_envs*self.initial_num_steps
                + later*self.num_envs*self.num_steps)

    def remaining_fraction(self, updates, warmup_updates=0):
        start = self.env_steps(warmup_updates)
        elapsed = self.env_steps(updates) - start
        return jnp.clip(1. - elapsed / max(self.total_env_steps-start, 1), 0., 1.)


def expand_runner_state(update_state, num_envs, *, env):
    """Append independently reset environments; leave existing trajectories intact.

    Both trainers use (runner, update_count, ...), with MAE auxiliary state in
    the tail. A folded-in reset stream leaves the training RNG unchanged.
    """
    runner = update_state[0]
    train_states, env_state, obs, done, rng, past_returns = runner
    current_envs = obs.shape[0]
    added = num_envs - current_envs
    if added < 0:
        raise ValueError('Cannot discard live environments')
    if added == 0:
        return update_state
    reset_key = jax.random.fold_in(rng, 0x455850)
    reset_keys = jax.vmap(lambda index: jax.random.fold_in(reset_key, index))(
        jnp.arange(current_envs, num_envs, dtype=jnp.uint32))
    new_obs, new_state = jax.vmap(env.reset)(reset_keys)
    env_state = jax.tree_util.tree_map(lambda old, new: jnp.concatenate((old, new), axis=0),
                                     env_state, new_state)
    obs = jnp.concatenate((obs, new_obs), axis=0)
    # done is agent-major [ID * E + environment], unlike the env-major prefix.
    done = jnp.concatenate((done.reshape((env.num_agents, current_envs)),
                            jnp.zeros((env.num_agents, added), dtype=done.dtype)), axis=1).reshape(-1)
    past_returns = jnp.concatenate((past_returns,
        jnp.zeros((added, env.num_agents), dtype=past_returns.dtype)), axis=0)
    runner = (train_states, env_state, obs, done, rng, past_returns)
    return (runner, *update_state[1:])


def scan_rollouts(update_step, initial_state, schedule, *, resize_state=None, startup=None):
    """Compile each fixed-length phase, carrying every training state across it."""
    if startup is not None:
        return _startup_rollouts(update_step, initial_state, schedule, resize_state, startup)
    state = initial_state
    metrics = []
    previous_envs = schedule.starting_num_envs
    for num_envs, num_steps, num_updates in schedule.environment_phases:
        if num_envs != previous_envs:
            if resize_state is None:
                raise ValueError('Changing NUM_ENVS requires a state expansion callback')
            state = resize_state(state, num_envs)
        kwargs = dict(num_steps=num_steps)
        if schedule.switch_env_steps and schedule.initial_num_envs != schedule.num_envs:
            kwargs['num_envs'] = num_envs
        state, phase_metrics = jax.lax.scan(
            partial(update_step, **kwargs), state, None, num_updates)
        metrics.append(phase_metrics)
        previous_envs = num_envs
    if len(metrics) == 1:
        return state, metrics[0]
    return state, jax.tree_util.tree_map(lambda *parts: jnp.concatenate(parts, axis=0), *metrics)


def _startup_rollouts(update_step, initial_state, schedule, resize_state, options):
    """Stop before another rollout when the deadline is reached without a hit.

    The gate lives in JAX, so stopping does not rely on host callbacks or killing
    a GPU process. Accepted runs retain their complete optimizer/RNG state and
    original full-budget learning-rate schedule. JSONL holds the history; the
    returned metrics contain only the final rollout plus the startup decision.
    """
    deadline = options.get('DEADLINE_ENV_STEPS', 2_000_000)
    threshold = options.get('RETURN_THRESHOLD', 40.)
    state, last = initial_state, None
    passed, peak, first_hit = jnp.array(False), None, None
    previous_envs = schedule.starting_num_envs
    for num_envs, num_steps, num_updates in schedule.environment_phases:
        if num_envs != previous_envs:
            if resize_state is None:
                raise ValueError('Changing NUM_ENVS requires a state expansion callback')
            # Later phases need their static shapes even if a run was rejected.
            # Resizing performs no training rollout and does not advance counters.
            state = resize_state(state, num_envs)
        kwargs = dict(num_steps=num_steps)
        if schedule.switch_env_steps and schedule.initial_num_envs != schedule.num_envs:
            kwargs['num_envs'] = num_envs
        step = partial(update_step, **kwargs)
        if last is None:
            spec = jax.eval_shape(lambda s: step(s, None)[1], state)
            last = jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), spec)
            peak = jnp.asarray(-jnp.inf, dtype=last['returned_episode_returns'].dtype)
            first_hit = jnp.zeros_like(last['env_step'])

        def condition(carry):
            count, _, metric, accepted, _, _ = carry
            return (count < num_updates) & (accepted | (metric['env_step'] < deadline))

        def body(carry):
            count, current, _, accepted, maximum, first = carry
            current, metric = step(current, None)
            value = metric['returned_episode_returns']
            eligible = (metric['env_step'] <= deadline) & jnp.isfinite(value)
            hit = eligible & (value >= threshold)
            first = jnp.where(hit & ~accepted, metric['env_step'], first)
            maximum = jnp.maximum(maximum, jnp.where(eligible, value, -jnp.inf))
            return count+1, current, metric, accepted | hit, maximum, first

        _, state, last, passed, peak, first_hit = jax.lax.while_loop(
            condition, body, (jnp.array(0), state, last, passed, peak, first_hit))
        previous_envs = num_envs
    last = dict(last, startup_retry_passed=passed, startup_retry_peak_return=peak,
                startup_retry_first_hit_env_step=first_hit)
    return state, jax.tree_util.tree_map(lambda x: x[None], last)
