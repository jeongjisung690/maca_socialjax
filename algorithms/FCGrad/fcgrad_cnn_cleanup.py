"""MAPPO FCGrad for Cleanup with shared or independent decentralized actors."""

import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
from typing import NamedTuple

# Permit launching this file directly, without installing/editing SocialJax.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hydra
from omegaconf import OmegaConf
from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax
import socialjax

from core import (Actor, CentralCritic, IndividualCritic, actor_advantages, fairness, fcgrad,
                  gae, ppo_agent_gradients, world_state, independent_policy, batch_dot)
from initialization import evaluation_comparison, initialize_actor
from wandb_logging import log_record, start_run
from adaptive_mixing import (ADAPTIVE_DEFAULTS, ADAPTIVE_MODES, adaptive_fcgrad,
                             empty_adaptive_metrics, protection_levels, summarize_adaptive_metrics)
from cumulative_adaptive_mixing import (CUMULATIVE_DEFAULTS, cumulative_protection,
    total_reward_protection, group_protection, grouped_adaptive_fcgrad,
    empty_cumulative_metrics, summarize_cumulative_metrics, score_protection_levels,
    empty_signed_metrics, summarize_signed_metrics, terminal_signed_diagnostics)
from state_priority import ppo_group_gradients, pool_groups, group_dot
from sigmoid_mixing import (SIGMOID_FORMULAS, SIGMOID_MODES, empty_sigmoid_metrics,
                            sigmoid_fcgrad, sigmoid_weights, summarize_sigmoid_metrics)
from update_diagnostics import (UPDATE_METRICS, center_advantages, policy_update_metrics,
                                select_direction, mix_with_collective, constrain_policy_step, mean_policy_kl,
                                standardize_collective_minibatch, standardize_per_head_minibatch,
                                critic_value_loss, individual_value_loss)
from team_constraint import (G1_METRICS, actual_step_metrics, project_team_progress,
                             team_sum_gradient)
from shared_actor_aggregation import (AGGREGATION_METRICS, rollout_shortfall,
                                      shared_objective_gradients, constraint_gradients,
                                      project_shared_direction, optimizer_metrics)


class Runner(NamedTuple):
    actor: TrainState
    critic: TrainState
    env_state: object
    obs: jax.Array
    rng: jax.Array
    episode_returns: jax.Array
    discounted_returns: jax.Array
    episode_lengths: jax.Array
    cleaning: jax.Array
    individual_critic: object = None


class Transition(NamedTuple):
    obs: jax.Array
    action: jax.Array
    log_prob: jax.Array
    values: jax.Array
    rewards: jax.Array
    done: jax.Array
    returns: jax.Array
    discounted: jax.Array
    cleaning: jax.Array
    reward_discrepancy: jax.Array
    past_returns: object = None


def masked_mean(x, mask):
    return jnp.where(mask.sum() > 0,
                     jnp.where(mask, x, 0).sum() / jnp.maximum(mask.sum(), 1), jnp.nan)


def make_training(config):
    parameter_sharing = config.get("ACTOR_PARAMETER_SHARING", True)
    if not isinstance(parameter_sharing, bool):
        raise ValueError("ACTOR_PARAMETER_SHARING must be a boolean")
    if not parameter_sharing:
        if config.get("G1_KAPPA") is not None:
            raise ValueError("G1 requires ACTOR_PARAMETER_SHARING=true (shared-actor constraint)")
        if config.get("CRITIC_FORK_SOURCE"):
            raise ValueError("CRITIC_FORK_SOURCE requires ACTOR_PARAMETER_SHARING=true")
        if not config.get("RESUME") and (config.get("INIT_ACTOR_PATH")
                                         or config.get("REQUIRE_PRETRAINED_ACTOR")):
            raise ValueError("Nonshared actors currently require training from scratch or RESUME")
    objective = config.get("ACTOR_OBJECTIVE", "fcgrad")
    centering = config.get("ADVANTAGE_CENTER", "none")
    normalization = config.get("ADVANTAGE_NORMALIZATION", "common_rollout")
    individual_value_weight = config.get("CRITIC_INDIVIDUAL_LOSS_WEIGHT", .5)
    critic_mode = config.get("CRITIC_MODE", "shared")
    separate = critic_mode == "separate"
    personal_weight = config.get("INDIVIDUAL_CRITIC_LOSS_WEIGHT", .5)
    personal_lr = config.get("INDIVIDUAL_CRITIC_LR")
    if separate and personal_lr is None:
        personal_lr = config["CRITIC_LR"]
    if critic_mode not in {"shared", "separate"}:
        raise ValueError(f"Unknown CRITIC_MODE: {critic_mode}")
    if separate:
        if individual_value_weight != 0:
            raise ValueError("CRITIC_MODE=separate requires CRITIC_INDIVIDUAL_LOSS_WEIGHT=0")
        for name, value in (("INDIVIDUAL_CRITIC_LOSS_WEIGHT", personal_weight),
                            ("INDIVIDUAL_CRITIC_LR", personal_lr)):
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
    if (isinstance(individual_value_weight, bool) or not np.isfinite(individual_value_weight)
            or individual_value_weight < 0):
        raise ValueError("CRITIC_INDIVIDUAL_LOSS_WEIGHT must be finite and nonnegative")
    diagnostics = config.get("UPDATE_DIAGNOSTICS", False)
    mixing = config.get("FCGRAD_MIX", 1.0)
    conflict_lambda_low = config.get("FCGRAD_CONFLICT_LAMBDA_LOW", 1.)
    conflict_lambda_high = config.get("FCGRAD_CONFLICT_LAMBDA_HIGH", 1.)
    conflict_mode = config.get("FCGRAD_CONFLICT_MODE", "branch")
    sigmoid_scale = config.get("FCGRAD_SIGMOID_SCALE")
    sigmoid_center = config.get("FCGRAD_SIGMOID_CENTER", 0.)
    if conflict_mode not in ("branch", *SIGMOID_MODES):
        raise ValueError("FCGRAD_CONFLICT_MODE must be branch, sigmoid or projected_sigmoid_low")
    sigmoid_mode = conflict_mode in SIGMOID_MODES
    projected_collective = conflict_mode == "projected_sigmoid_low"
    if (isinstance(sigmoid_center, bool) or not isinstance(sigmoid_center, (int, float))
            or not np.isfinite(sigmoid_center) or abs(sigmoid_center) > np.finfo(np.float32).max):
        raise ValueError("FCGRAD_SIGMOID_CENTER must be finite")
    if projected_collective and sigmoid_center != 0:
        raise ValueError("Projected sigmoid ramp requires FCGRAD_SIGMOID_CENTER=0 to anchor h=0 at p_col")
    if sigmoid_mode:
        if (isinstance(sigmoid_scale, bool) or not isinstance(sigmoid_scale, (int, float))
                or not np.isfinite(sigmoid_scale) or sigmoid_scale <= 0
                or sigmoid_scale > np.finfo(np.float32).max
                or sigmoid_scale < np.finfo(np.float32).tiny):
            raise ValueError("FCGRAD_SIGMOID_SCALE must be an explicitly specified finite positive float32 scale")
        if (objective != "fcgrad" or mixing != 1 or conflict_lambda_low != 1
                or conflict_lambda_high != 1 or config.get("G1_KAPPA") is not None
                or config.get("COLLECTIVE_AFTER_ENV_STEPS") is not None
                or config.get("SHARED_ACTOR_AGGREGATION", "none") != "none"):
            raise ValueError("Sigmoid mixing requires ACTOR_OBJECTIVE=fcgrad, FCGRAD_MIX=1, "
                             "both FCGRAD_CONFLICT_LAMBDA settings=1, G1_KAPPA=null, "
                             "SHARED_ACTOR_AGGREGATION=none and no objective switch")
    elif sigmoid_scale is not None or sigmoid_center != 0:
        raise ValueError("FCGRAD_SIGMOID_SCALE/CENTER require a sigmoid conflict mode")
    adaptive_mode = config.get("FCGRAD_ADAPTIVE_MODE", "off")
    rho_max = config.get("FCGRAD_RHO_MAX", 1.0)
    rho_h = config.get("FCGRAD_RHO_H")
    if adaptive_mode not in ADAPTIVE_MODES:
        raise ValueError(f"FCGRAD_ADAPTIVE_MODE must be one of {ADAPTIVE_MODES}")
    adaptive_enabled = adaptive_mode != "off"
    adaptive_grouping = config.get("FCGRAD_ADAPTIVE_GROUPING", "none")
    rho_source = config.get("FCGRAD_RHO_SOURCE", "initial")
    tie_break = config.get("FCGRAD_ADAPTIVE_TIE_BREAK", "collective")
    cumulative_aggregation = config.get("FCGRAD_CUMULATIVE_AGGREGATION", "count")
    if adaptive_grouping not in {"none", "cumulative", "total_reward"}:
        raise ValueError("FCGRAD_ADAPTIVE_GROUPING must be none, cumulative or total_reward")
    if rho_source not in {"initial", "cumulative", "total_reward"}:
        raise ValueError("FCGRAD_RHO_SOURCE must be initial, cumulative or total_reward")
    if tie_break not in {"collective", "individual"}:
        raise ValueError("FCGRAD_ADAPTIVE_TIE_BREAK must be collective or individual")
    total_reward_grouping = adaptive_grouping == "total_reward"
    cumulative_grouping = adaptive_grouping in {"cumulative", "total_reward"}
    signed_protection = config.get("FCGRAD_SIGNED_PROTECTION", False)
    if not isinstance(signed_protection, bool):
        raise ValueError("FCGRAD_SIGNED_PROTECTION must be a boolean")
    if signed_protection and (not total_reward_grouping or cumulative_aggregation != "count"):
        raise ValueError("FCGRAD_SIGNED_PROTECTION requires total_reward grouping and count aggregation")
    if total_reward_grouping != (rho_source == "total_reward"):
        raise ValueError("total_reward requires matching FCGRAD_ADAPTIVE_GROUPING and FCGRAD_RHO_SOURCE")
    if cumulative_aggregation not in {"count", "balanced"}:
        raise ValueError("FCGRAD_CUMULATIVE_AGGREGATION must be count or balanced")
    if cumulative_aggregation != "count" and not cumulative_grouping:
        raise ValueError("FCGRAD_CUMULATIVE_AGGREGATION=balanced requires cumulative grouping")
    if cumulative_grouping and (adaptive_mode != "both" or not parameter_sharing):
        raise ValueError("Cumulative grouping requires FCGRAD_ADAPTIVE_MODE=both and shared actors")
    if rho_source == "cumulative" and not cumulative_grouping:
        raise ValueError("FCGRAD_RHO_SOURCE=cumulative requires cumulative grouping")
    if tie_break != "collective" and not adaptive_enabled:
        raise ValueError("FCGRAD_ADAPTIVE_TIE_BREAK requires an adaptive mode")
    if (isinstance(rho_max, bool) or not isinstance(rho_max, (int, float))
            or not np.isfinite(rho_max) or not 0 <= rho_max <= 1):
        raise ValueError("FCGRAD_RHO_MAX must be finite and in [0,1]")
    if adaptive_enabled:
        if (isinstance(rho_h, bool) or not isinstance(rho_h, (int, float))
                or not np.isfinite(rho_h) or rho_h < np.finfo(np.float32).tiny
                or rho_h > np.finfo(np.float32).max):
            raise ValueError("FCGRAD_RHO_H must be a finite positive float32 reference gap")
        if (objective != "fcgrad" or conflict_mode != "branch" or mixing != 1
                or conflict_lambda_low != 1 or conflict_lambda_high != 1
                or config.get("G1_KAPPA") is not None
                or config.get("COLLECTIVE_AFTER_ENV_STEPS") is not None
                or config.get("SHARED_ACTOR_AGGREGATION", "none") != "none"):
            raise ValueError("Adaptive mixing requires ACTOR_OBJECTIVE=fcgrad, conflict mode=branch, "
                             "FCGRAD_MIX=1, both conflict lambdas=1, G1_KAPPA=null, "
                             "SHARED_ACTOR_AGGREGATION=none and no objective switch")
    for name, value in (("FCGRAD_CONFLICT_LAMBDA_LOW", conflict_lambda_low),
                        ("FCGRAD_CONFLICT_LAMBDA_HIGH", conflict_lambda_high)):
        if isinstance(value, bool) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [0,1]")
    kl_limit = config.get("ACTOR_KL_LIMIT")
    collective_after = config.get("COLLECTIVE_AFTER_ENV_STEPS")
    g1_kappa = config.get("G1_KAPPA")
    g1_min_norm = config.get("G1_MIN_TEAM_NORM", 1e-6)
    aggregation = config.get("SHARED_ACTOR_AGGREGATION", "none")
    if aggregation not in {"none", "mean", "equal", "shortfall"}:
        raise ValueError(f"Unknown SHARED_ACTOR_AGGREGATION: {aggregation}")
    if aggregation != "none":
        if (not parameter_sharing or objective != "fcgrad" or mixing != 1
                or g1_kappa is not None or collective_after is not None):
            raise ValueError("SHARED_ACTOR_AGGREGATION requires shared actors, "
                             "ACTOR_OBJECTIVE=fcgrad, FCGRAD_MIX=1, G1_KAPPA=null "
                             "and no objective switch")
        if normalization != "common_rollout" or centering != "none":
            raise ValueError("SHARED_ACTOR_AGGREGATION requires ADVANTAGE_NORMALIZATION="
                             "common_rollout and ADVANTAGE_CENTER=none for comparable objectives")
    if conflict_lambda_low != 1 or conflict_lambda_high != 1:
        if (objective != "fcgrad" or mixing != 1 or g1_kappa is not None
                or collective_after is not None):
            raise ValueError("Conflict relaxation requires ACTOR_OBJECTIVE=fcgrad, "
                             "FCGRAD_MIX=1, G1_KAPPA=null and no objective switch")
    if g1_kappa is not None:
        if isinstance(g1_kappa, bool) or not np.isfinite(g1_kappa) or g1_kappa < 0:
            raise ValueError("G1_KAPPA must be null or a finite nonnegative number")
        if not np.isfinite(g1_min_norm) or g1_min_norm <= 0:
            raise ValueError("G1_MIN_TEAM_NORM must be finite and positive")
        if objective != "fcgrad" or mixing != 1:
            raise ValueError("G1 requires ACTOR_OBJECTIVE=fcgrad and FCGRAD_MIX=1")
    if kl_limit is not None and (not np.isfinite(kl_limit) or kl_limit <= 0):
        raise ValueError("ACTOR_KL_LIMIT must be null or a finite positive number")
    if not 0 <= mixing <= 1:
        raise ValueError("FCGRAD_MIX must be in [0,1]")
    if objective != "fcgrad" and mixing != 1:
        raise ValueError("FCGRAD_MIX requires ACTOR_OBJECTIVE=fcgrad")
    if objective not in {"fcgrad", "collective", "weighted", "individual"}:
        raise ValueError(f"Unknown ACTOR_OBJECTIVE: {objective}")
    if centering not in {"none", "per_head"}:
        raise ValueError(f"Unknown ADVANTAGE_CENTER: {centering}")
    if normalization not in {"common_rollout", "collective_minibatch", "per_head_minibatch"}:
        raise ValueError(f"Unknown ADVANTAGE_NORMALIZATION: {normalization}")
    if normalization == "collective_minibatch" and (
            objective != "collective" or centering != "none" or collective_after is not None):
        raise ValueError("ADVANTAGE_NORMALIZATION=collective_minibatch requires "
                         "ACTOR_OBJECTIVE=collective, ADVANTAGE_CENTER=none and no objective switch")
    if normalization == "per_head_minibatch" and centering != "none":
        raise ValueError("ADVANTAGE_NORMALIZATION=per_head_minibatch requires ADVANTAGE_CENTER=none")
    if separate and normalization not in {"collective_minibatch", "per_head_minibatch"}:
        raise ValueError("Separate critics require minibatch normalization independent of personal GAE scale")
    n = int(config["ENV_KWARGS"]["num_agents"])
    e, t = int(config["NUM_ENVS"]), int(config["NUM_STEPS"])
    minibatches = int(config["NUM_MINIBATCHES"])
    updates = int(config["TOTAL_TIMESTEPS"]) // (e * t)
    warmup = int(config["CRITIC_WARMUP_UPDATES"])
    if aggregation != "none":
        horizon = int(config["ENV_KWARGS"]["num_inner_steps"])
        if horizon <= 0 or t % horizon or e * t // horizon < 2:
            raise ValueError("SHARED_ACTOR_AGGREGATION requires NUM_STEPS to be a multiple "
                             "of num_inner_steps and at least two complete episodes per rollout")
    if collective_after is not None:
        if (isinstance(collective_after, bool) or not np.isfinite(collective_after)
                or int(collective_after) != collective_after
                or not warmup * e * t < collective_after < int(config["TOTAL_TIMESTEPS"])
                or collective_after % (e * t)):
            raise ValueError("COLLECTIVE_AFTER_ENV_STEPS must be an integer rollout boundary "
                             "after critic warmup and before TOTAL_TIMESTEPS")
        if objective != "fcgrad" or mixing != 1 or g1_kappa is not None:
            raise ValueError("COLLECTIVE_AFTER_ENV_STEPS requires ACTOR_OBJECTIVE=fcgrad, "
                             "FCGRAD_MIX=1 and G1_KAPPA=null")
        collective_after = int(collective_after)
    if e * t % minibatches:
        raise ValueError("NUM_ENVS * NUM_STEPS must be divisible by NUM_MINIBATCHES")
    if not 0 <= warmup < updates:
        raise ValueError("Need at least one actor update after critic warmup")
    if int(config["TOTAL_TIMESTEPS"]) % (e * t):
        raise ValueError("TOTAL_TIMESTEPS must be divisible by NUM_ENVS * NUM_STEPS")
    if not config["ENV_KWARGS"]["shared_rewards"]:
        raise ValueError("Use shared_rewards=true; individual rewards come from original_rewards")
    if config["ENV_KWARGS"].get("num_outer_steps", 1) != 1:
        raise ValueError("This baseline evaluates one inner episode; num_outer_steps must be 1")
    if not 0 <= config["BETA"] <= 1:
        raise ValueError("BETA must lie in [0,1]")
    env = socialjax.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    actor = Actor(env.action_space().n, config["ACTIVATION"])
    critic = CentralCritic(n, config["ACTIVATION"])
    personal_critic = IndividualCritic(n, config["ACTIVATION"]) if separate else None
    shape = env.observation_space()[0].shape
    steps_per_update = minibatches * int(config["UPDATE_EPOCHS"])
    actor_steps = max((updates - warmup) * steps_per_update, 1)
    critic_steps = updates * steps_per_update

    def optimizer(rate, count):
        schedule = optax.linear_schedule(rate, 0., count) if config["ANNEAL_LR"] else rate
        return optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                           optax.adam(schedule, eps=1e-5))

    rng, ak, ck, rk = jax.random.split(jax.random.PRNGKey(config["SEED"]), 4)
    def create_actor(key):
        return TrainState.create(
            apply_fn=actor.apply, params=actor.init(key, jnp.zeros((1, *shape))),
            tx=optimizer(config["LR"], actor_steps))

    actor_state = (create_actor(ak) if parameter_sharing else
                   jax.vmap(create_actor)(jax.random.split(ak, n)))
    critic_state = TrainState.create(
        apply_fn=critic.apply,
        params=critic.init(ck, jnp.zeros((1, shape[0], shape[1], shape[2] * n))),
        tx=optimizer(config["CRITIC_LR"], critic_steps))
    personal_state = None
    if separate:
        # A separate stream leaves all existing actor/team/environment keys intact.
        personal_key = jax.random.fold_in(ck, 0x494E44)
        personal_state = TrainState.create(
            apply_fn=personal_critic.apply,
            params=personal_critic.init(personal_key, jnp.zeros((1, shape[0], shape[1], shape[2] * n))),
            tx=optimizer(personal_lr, critic_steps))
    obs, env_state = jax.vmap(env.reset)(jax.random.split(rk, e))
    runner = Runner(actor_state, critic_state, env_state, obs, rng,
                    jnp.zeros((e, n)), jnp.zeros((e, n)), jnp.zeros(e, jnp.int32),
                    jnp.zeros((e, n)), personal_state)
    initial_obs, _ = jax.vmap(env.reset)(jax.random.split(
        jax.random.PRNGKey(config["INITIAL_STATE_SEED"]), config["INITIAL_STATE_COUNT"]))
    initial_world = world_state(initial_obs)
    clip = config["CLIP_EPS"] / n if config["SCALE_CLIP_EPS"] else config["CLIP_EPS"]

    def values_for(cstate, istate, observations):
        world = world_state(observations)
        values = critic.apply(cstate.params, world)
        if separate:
            values = values.at[..., :n].set(personal_critic.apply(istate.params, world))
        return values

    def rollout_step(carry, _):
        rng, sample_key, step_key = jax.random.split(carry.rng, 3)
        pi = (actor.apply(carry.actor.params, carry.obs.reshape((-1, *shape))) if parameter_sharing
              else independent_policy(actor, carry.actor.params, carry.obs))
        actions = pi.sample(seed=sample_key).reshape((e, n))
        log_prob = pi.log_prob(actions.reshape(-1)).reshape((e, n))
        values = values_for(carry.critic, carry.individual_critic, carry.obs)
        obs, state, env_reward, done, info = jax.vmap(env.step)(
            jax.random.split(step_key, e), carry.env_state,
            [actions[:, i] for i in range(n)])
        raw = info["original_rewards"].reshape((e, n)).astype(jnp.float32)
        rewards = jnp.concatenate((raw, raw.mean(axis=-1, keepdims=True)), axis=-1)
        terminal = done["__all__"]
        returns = carry.episode_returns + raw
        discounted = carry.discounted_returns + config["GAMMA"] ** carry.episode_lengths[:, None] * raw
        clean = carry.cleaning + info["clean_action_info"].reshape((e, n))
        transition = Transition(carry.obs, actions, log_prob, values, rewards, terminal,
                                returns, discounted, clean,
                                env_reward[:, 0] - raw.sum(axis=-1),
                                carry.episode_returns if cumulative_grouping else None)
        alive = (~terminal)[:, None]
        carry = carry._replace(env_state=state, obs=obs, rng=rng,
                               episode_returns=jnp.where(alive, returns, 0),
                               discounted_returns=jnp.where(alive, discounted, 0),
                               episode_lengths=jnp.where(terminal, 0, carry.episode_lengths + 1),
                               cleaning=jnp.where(alive, clean, 0))
        return carry, transition

    def update(runner, update_index):
        # Freeze the value-gap decision before ANY minibatch updates of this rollout.
        initial_values = critic.apply(runner.critic.params, initial_world).mean(axis=0)
        if separate:
            initial_values = initial_values.at[:n].set(
                personal_critic.apply(runner.individual_critic.params, initial_world).mean(axis=0))
        individual_values = jax.lax.stop_gradient(initial_values[:n])
        if sigmoid_mode:
            value_gaps, mixing_weights = sigmoid_weights(
                individual_values, sigmoid_scale, sigmoid_center,
                projected_collective=projected_collective)
        if adaptive_enabled and not cumulative_grouping:
            adaptive_gaps, rho = protection_levels(individual_values, rho_h, rho_max)
        runner, traj = jax.lax.scan(rollout_step, runner, None, t)
        if cumulative_grouping:
            if total_reward_grouping:
                score_gaps, sample_rho = total_reward_protection(
                    traj.past_returns, traj.values[..., :n], rho_h, rho_max, signed=signed_protection)
                cumulative_gaps = jnp.maximum(score_gaps, 0.)
            else:
                cumulative_gaps, sample_rho = cumulative_protection(traj.past_returns, rho_h, rho_max)
            if rho_source == "initial":
                _, initial_rho = protection_levels(individual_values, rho_h, rho_max)
                sample_rho = jnp.broadcast_to(initial_rho, cumulative_gaps.shape)
        if aggregation != "none":
            episode_estimates, shortfall, low_weights, episode_count = rollout_shortfall(
                traj.returns, traj.done, "equal" if aggregation == "equal" else "shortfall")
            fairness_active = low_weights.sum() > 0
        last_value = values_for(runner.critic, runner.individual_critic, runner.obs)
        adv, targets = gae(traj.rewards, traj.values, traj.done, last_value,
                           config["GAMMA"], config["GAE_LAMBDA"])
        both, scale = actor_advantages(center_advantages(adv, centering))
        if normalization == "collective_minibatch":
            # Condition B: keep RAW collective GAE until after minibatch selection.
            # Individual values retain their old scale for diagnostics only.
            both = both.at[..., 1].set(jnp.broadcast_to(adv[..., -1:], both.shape[:-1]))
        elif normalization == "per_head_minibatch":
            # Both channels remain raw until minibatch statistics are computed.
            both = jnp.stack((adv[..., :n], jnp.broadcast_to(adv[..., -1:], adv[..., :n].shape)), axis=-1)
        reference_params = runner.actor.params
        # Shuffle time/environment pairs, keeping all N acting agents together.
        data = (traj.obs.reshape((t * e, n, *shape)), traj.action.reshape((t * e, n)),
                traj.log_prob.reshape((t * e, n)), both.reshape((t * e, n, 2)),
                traj.values.reshape((t * e, n + 1)), targets.reshape((t * e, n + 1)))
        if cumulative_grouping:
            data += (cumulative_gaps.reshape((t*e, n)), sample_rho.reshape((t*e, n)))
        warming = update_index < warmup
        # A checkpoint at the boundary still contains the FCGrad-trained policy.
        # The next rollout's PPO updates use only the collective objective.
        collective_phase = (jnp.asarray(objective == "collective") if collective_after is None
                            else update_index >= collective_after // (e * t))

        def epoch(carry, _):
            astate, cstate, istate, key = carry
            key, permutation_key = jax.random.split(key)
            indices = jax.random.permutation(permutation_key, t * e).reshape((minibatches, -1))

            def minibatch(states, index):
                astate, cstate, istate = states
                selected = jax.tree_util.tree_map(lambda x: x[index], data)
                ob, ac, old, advantages, old_values, target = selected[:6]
                if normalization == "collective_minibatch":
                    advantages = standardize_collective_minibatch(advantages)
                elif normalization == "per_head_minibatch":
                    advantages = standardize_per_head_minibatch(advantages)

                def actor_update(astate):
                    if not cumulative_grouping:
                        u, c = ppo_agent_gradients(actor, astate.params, ob, ac, old,
                                                   advantages, clip, parameter_sharing=parameter_sharing)
                    if cumulative_grouping:
                        low, group_rho, _ = group_protection(*selected[6:])
                        grouped_u, grouped_c, counts = ppo_group_gradients(
                            actor, astate.params, ob, ac, old, advantages, low, clip)
                        direction, metrics = grouped_adaptive_fcgrad(
                            grouped_u, grouped_c, counts, group_rho, tie_break=tie_break,
                            aggregation=cumulative_aggregation, signed_protection=signed_protection)
                        # Recover the original per-agent PPO gradients for shared
                        # diagnostics without another actor Jacobian calculation.
                        group_weights = counts / jnp.maximum(counts.sum(axis=1, keepdims=True), 1)
                        u, c = pool_groups(grouped_u, group_weights), pool_groups(grouped_c, group_weights)
                    elif adaptive_enabled:
                        direction, metrics = adaptive_fcgrad(
                            u, c, individual_values, rho, config["BETA"],
                            adapt_conflict=adaptive_mode in {"conflict", "both"},
                            adapt_nonconflict=adaptive_mode in {"nonconflict", "both"},
                            aggregate=parameter_sharing, tie_break=tie_break)
                    elif sigmoid_mode:
                        direction, metrics = sigmoid_fcgrad(
                            u, c, value_gaps, mixing_weights, config["BETA"],
                            aggregate=parameter_sharing, projected_collective=projected_collective)
                    else:
                        direction, metrics = fcgrad(
                            u, c, individual_values, config["BETA"],
                            conflict_lambda_low=conflict_lambda_low,
                            conflict_lambda_high=conflict_lambda_high, aggregate=parameter_sharing)
                    metrics["fcgrad_low_relaxation_rate"] = (
                        metrics["individual_priority_rate"] * (conflict_lambda_low < 1))
                    metrics["fcgrad_high_relaxation_rate"] = (
                        metrics["collective_priority_rate"] * (conflict_lambda_high < 1))
                    metrics["fcgrad_relaxation_rate"] = (
                        metrics["fcgrad_low_relaxation_rate"] + metrics["fcgrad_high_relaxation_rate"])
                    direction = select_direction(u, c, direction, objective, config["BETA"],
                                                 aggregate=parameter_sharing)
                    direction = mix_with_collective(direction, c, mixing, aggregate=parameter_sharing)
                    if collective_after is not None:
                        direction = jax.tree_util.tree_map(
                            lambda d, g: jnp.where(collective_phase,
                                                   g.mean(axis=0) if parameter_sharing else g, d),
                            direction, c)
                    if g1_kappa is not None:
                        team = team_sum_gradient(c)
                        direction, projection_metrics = project_team_progress(
                            direction, team, g1_kappa, g1_min_norm)
                        metrics.update(projection_metrics)
                    if aggregation != "none":
                        shared_individual = shared_objective_gradients(
                            actor, astate.params, ob, ac, old, advantages[..., 0], clip)
                        shared_team, shared_gap = constraint_gradients(shared_individual, low_weights)
                        direction, projection_metrics = project_shared_direction(
                            direction, shared_team, shared_gap, fairness_active,
                            enabled=aggregation != "mean")
                        metrics.update(projection_metrics)

                    def entropy(p, observations):
                        return actor.apply(p, observations).entropy().mean()

                    if parameter_sharing:
                        entropy_value, entropy_grad = jax.value_and_grad(entropy)(
                            astate.params, ob.reshape((-1, *shape)))
                    else:
                        entropy_values, entropy_grad = jax.vmap(
                            jax.value_and_grad(entropy), in_axes=(0, 1))(astate.params, ob)
                        entropy_value = entropy_values.mean()
                    # Optax descends: negate the FCGrad ascent direction plus entropy.
                    grads = jax.tree_util.tree_map(
                        lambda d, h: -d - config["ENT_COEF"] * h, direction, entropy_grad)
                    before = astate.params
                    astate = (astate.apply_gradients(grads=grads) if parameter_sharing else
                              jax.vmap(lambda state, g: state.apply_gradients(grads=g))(astate, grads))
                    if total_reward_grouping:
                        delta = jax.tree_util.tree_map(lambda a, b: a-b, astate.params, before)
                        expanded = jax.tree_util.tree_map(
                            lambda x: jnp.broadcast_to(x, (n, 2, *x.shape)), delta)
                        dots = group_dot(grouped_u, expanded)
                        tolerance = 2e-6*jnp.sqrt(group_dot(grouped_u, grouped_u)*group_dot(expanded, expanded))
                        metrics["_total_reward_actual_dot"] = jnp.where(counts > 0, dots, 0.)
                        metrics["_total_reward_actual_negative"] = ((counts > 0) & (dots < -tolerance)).astype(jnp.float32)
                    if not parameter_sharing:
                        delta = jax.tree_util.tree_map(lambda a, b: a - b, astate.params, before)
                        optimizer_input = jax.tree_util.tree_map(lambda g: -g, grads)
                        for stage, step_direction in (("direction", direction),
                                                       ("optimizer_input", optimizer_input),
                                                       ("actual_step", delta)):
                            dots = batch_dot(c, step_direction)
                            metrics[f"nonshared_collective_dot_{stage}"] = dots.mean()
                            metrics[f"nonshared_collective_dot_{stage}_min"] = dots.min()
                            # Relative FP32 tolerance for nearly perpendicular projections.
                            tolerance = 1e-6 * jnp.sqrt(batch_dot(c, c) *
                                                        batch_dot(step_direction, step_direction))
                            metrics[f"nonshared_collective_negative_{stage}_rate"] = (
                                dots < -tolerance).mean()
                    if g1_kappa is not None:
                        ascent_input = jax.tree_util.tree_map(lambda g: -g, grads)
                        metrics.update(actual_step_metrics(team, ascent_input, before, astate.params))
                    if aggregation != "none":
                        metrics.update(optimizer_metrics(
                            shared_team, shared_gap, fairness_active,
                            jax.tree_util.tree_map(lambda g: -g, grads), before, astate.params))
                    metrics["entropy"] = entropy_value
                    if diagnostics:
                        metrics.update(policy_update_metrics(
                            actor, before, astate.params, reference_params, ob, ac, old,
                            advantages, clip, c, direction, entropy_grad, config["ENT_COEF"],
                            parameter_sharing=parameter_sharing))
                    return astate, metrics

                def actor_frozen(astate):
                    names = ("conflict_rate", "individual_priority_rate", "collective_priority_rate",
                             "individual_gradient_norm", "collective_gradient_norm",
                             "mean_collective_dot_direction", "pair_dot_after_min", "entropy",
                             "fcgrad_low_relaxation_rate", "fcgrad_high_relaxation_rate",
                             "fcgrad_relaxation_rate")
                    if diagnostics:
                        names += UPDATE_METRICS
                    if g1_kappa is not None:
                        names += G1_METRICS
                    if aggregation != "none":
                        names += AGGREGATION_METRICS
                    if not parameter_sharing:
                        names += tuple(f"nonshared_collective_{metric}_{stage}{suffix}"
                                       for stage in ("direction", "optimizer_input", "actual_step")
                                       for metric, suffix in (("dot", ""), ("dot", "_min"),
                                                               ("negative", "_rate")))
                    metrics = {name: jnp.array(0., jnp.float32) for name in names}
                    if sigmoid_mode:
                        metrics.update(empty_sigmoid_metrics(n))
                    if cumulative_grouping:
                        metrics.update(empty_cumulative_metrics(n))
                        if signed_protection:
                            metrics.update(empty_signed_metrics())
                        if total_reward_grouping:
                            metrics.update(_total_reward_actual_dot=jnp.zeros((n, 2), jnp.float32),
                                           _total_reward_actual_negative=jnp.zeros((n, 2), jnp.float32))
                    elif adaptive_enabled:
                        metrics.update(empty_adaptive_metrics(n))
                    return astate, metrics

                astate, metrics = jax.lax.cond(warming, actor_frozen, actor_update, astate)
                if diagnostics:
                    metrics.update({
                        "actor_collective_advantage_mean": advantages[..., 1].mean(),
                        "actor_collective_advantage_std": advantages[..., 1].std(),
                        "actor_collective_advantage_positive_fraction": (advantages[..., 1] > 0).mean(),
                    })
                    if normalization == "per_head_minibatch":
                        metrics["actor_individual_advantage_mean_abs"] = jnp.abs(
                            advantages[..., 0].mean(axis=0)).mean()
                        metrics["actor_individual_advantage_std"] = advantages[..., 0].std(axis=0).mean()

                value_clip = config.get("VALUE_CLIP_EPS")
                value_clip = clip if value_clip is None else value_clip

                def value_loss(p):
                    prediction = critic.apply(p, world_state(ob))
                    loss = critic_value_loss(
                        prediction, old_values, target, value_clip, config["VF_COEF"],
                        individual_value_weight, config.get("CLIP_VALUE_LOSS", True))
                    return loss, prediction

                (loss, prediction), gradients = jax.value_and_grad(value_loss, has_aux=True)(cstate.params)
                cstate = cstate.apply_gradients(grads=gradients)
                metrics["value_loss"] = loss
                if separate:
                    def personal_loss(p):
                        predicted = personal_critic.apply(p, world_state(ob))
                        loss = individual_value_loss(
                            predicted, old_values[:, :n], target[:, :n], value_clip,
                            config["VF_COEF"], personal_weight, config.get("CLIP_VALUE_LOSS", True))
                        return loss, predicted

                    (iloss, iprediction), igradients = jax.value_and_grad(
                        personal_loss, has_aux=True)(istate.params)
                    istate = istate.apply_gradients(grads=igradients)
                    metrics["individual_value_loss"] = iloss
                    metrics["individual_critic_mse"] = ((iprediction - target[:, :n]) ** 2).mean()
                if diagnostics:
                    residual = prediction[:, -1] - target[:, -1]
                    variance = target[:, -1].var()
                    metrics.update({
                        "critic_individual_loss_weight": jnp.asarray(individual_value_weight),
                        "critic_collective_mse": (residual ** 2).mean(),
                        "critic_collective_explained_variance": jnp.where(
                            variance > 1e-8, 1 - residual.var() / jnp.maximum(variance, 1e-8), jnp.nan),
                        "critic_collective_value_clip_fraction":
                            (jnp.abs(prediction[:, -1] - old_values[:, -1]) > value_clip).mean(),
                    })
                return (astate, cstate, istate), metrics

            (astate, cstate, istate), metrics = jax.lax.scan(minibatch, (astate, cstate, istate), indices)
            return (astate, cstate, istate, key), metrics

        (astate, cstate, istate, key), metrics = jax.lax.scan(
            epoch, (runner.actor, runner.critic, runner.individual_critic, runner.rng),
            None, config["UPDATE_EPOCHS"])
        # Reduce epochs/batches only; sigmoid diagnostics also have agent/group axes.
        metrics = {name: (jnp.min(value) if name.startswith(("g1_", "nonshared_", "aggregation_", "cumulative_")) and name.endswith("_min")
                          else jnp.mean(value, axis=(0, 1))) for name, value in metrics.items()}
        if sigmoid_mode:
            summarize_sigmoid_metrics(metrics, value_gaps, mixing_weights)
        if cumulative_grouping:
            summarize_cumulative_metrics(metrics)
            if signed_protection:
                summarize_signed_metrics(metrics)
                negative = score_gaps < 0
                metrics.update(signed_rollout_negative_score_fraction=negative.mean(),
                               signed_rollout_rho_min=sample_rho.min(),
                               signed_rollout_negative_rho_mean=jnp.where(negative, sample_rho, 0.).sum()/
                                   jnp.maximum(negative.sum(), 1))
            if total_reward_grouping:
                active = metrics["cumulative_group_active_rate"]
                for step_metric, suffix in (("dot", "mean"), ("negative", "rate")):
                    total = metrics.pop(f"_total_reward_actual_{step_metric}")
                    metrics[f"total_reward_group_actual_{step_metric}_{suffix}"] = total/jnp.maximum(active, 1e-12)
                    metrics[f"total_reward_actual_{step_metric}_{suffix}"] = total.sum()/jnp.maximum(active.sum(), 1e-12)
                metrics.update(total_reward_rollout_first_signed_gaps=score_gaps[0],
                               total_reward_signed_gap_mean_by_agent=score_gaps.mean(axis=(0, 1)),
                               total_reward_signed_gap_min=score_gaps.min(),
                               total_reward_signed_gap_max=score_gaps.max(),
                               total_reward_future_value_mean_by_agent=traj.values[..., :n].mean(axis=(0, 1)))
            metrics.update(
                cumulative_rollout_start_returns=traj.past_returns[0],
                cumulative_rollout_end_returns=runner.episode_returns,
                cumulative_rollout_first_gaps=cumulative_gaps[0],
                cumulative_rollout_positive_fraction=(cumulative_gaps > 0).mean(),
                cumulative_rollout_rho_mean=sample_rho.mean(),
                cumulative_rollout_rho_max=sample_rho.max(),
                cumulative_rollout_positive_gap_mean=jnp.where(cumulative_gaps > 0, cumulative_gaps, 0.).sum()
                    / jnp.maximum((cumulative_gaps > 0).sum(), 1))
        elif adaptive_enabled:
            summarize_adaptive_metrics(metrics, adaptive_gaps, rho)
        if kl_limit is not None:
            applied, step_metrics = constrain_policy_step(
                actor, reference_params, astate.params, traj.obs, kl_limit,
                parameter_sharing=parameter_sharing)
            astate = astate.replace(params=applied)
            metrics.update(step_metrics)
        elif diagnostics:
            divergence = mean_policy_kl(actor, reference_params, astate.params, traj.obs,
                                        parameter_sharing=parameter_sharing)
            metrics.update(actor_kl_proposed=divergence, actor_kl_applied=divergence,
                           actor_update_fraction=jnp.array(1., jnp.float32),
                           actor_kl_limited=jnp.array(0., jnp.float32))
        runner = runner._replace(actor=astate, critic=cstate, individual_critic=istate, rng=key)
        f = fairness(traj.returns)
        completed = traj.done
        positive = completed & ~f["all_zero"]
        metrics.update({
            "episodes": completed.sum(), "warmup": warming.astype(jnp.int32),
            "actor_collective_only": (collective_phase & ~warming).astype(jnp.int32),
            "team_return": masked_mean(f["team_return"], completed),
            "gini_positive_episodes": masked_mean(f["gini"], positive),
            "jain_positive_episodes": masked_mean(f["jain"], positive),
            "all_zero_episode_fraction": masked_mean(f["all_zero"], completed),
            "min_return": masked_mean(f["min_return"], completed),
            "any_zero_agent_episode_fraction": masked_mean(f["min_return"] == 0, completed),
            "advantage_common_scale": scale,
            "initial_individual_values": individual_values,
            "initial_collective_value_from_individuals": individual_values.mean(),
            "initial_collective_value_head": initial_values[-1],
            "environment_reward_discrepancy_count": (traj.reward_discrepancy != 0).sum(),
        })
        if aggregation != "none":
            metrics.update(aggregation_estimation_episodes=episode_count,
                           aggregation_shortfall_sum=shortfall.sum())
            for i in range(n):
                metrics[f"aggregation_return_agent_{i}"] = episode_estimates[i]
                metrics[f"aggregation_weight_agent_{i}"] = low_weights[i]
        if diagnostics:
            metrics.update({
                "advantage_mean_by_head": adv.mean(axis=(0, 1)),
                "advantage_std_by_head": adv.std(axis=(0, 1)),
                "advantage_positive_fraction_by_head": (adv > 0).mean(axis=(0, 1)),
                "value_mean_by_head": traj.values.mean(axis=(0, 1)),
                "target_mean_by_head": targets.mean(axis=(0, 1)),
                "terminal_sample_fraction": traj.done.mean(),
            })
        if separate:
            metrics["individual_critic_optimizer_steps"] = runner.individual_critic.step
        return runner, metrics

    return env, actor, critic, runner, initial_world, jax.jit(update)


def make_evaluation(env, actor, critic, config, episodes):
    n = env.num_agents
    horizon = int(config["ENV_KWARGS"]["num_inner_steps"])
    shape = env.observation_space()[0].shape
    parameter_sharing = config.get("ACTOR_PARAMETER_SHARING", True)
    separate = config.get("CRITIC_MODE", "shared") == "separate"
    personal_critic = IndividualCritic(n, config["ACTIVATION"]) if separate else None
    signed_protection = config.get("FCGRAD_SIGNED_PROTECTION", False)
    late_length = min(100, horizon)

    @jax.jit
    def evaluate(actor_params, critic_params, key, individual_params=None):
        key, reset_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
        predicted = (personal_critic.apply(individual_params, world_state(obs)) if separate
                     else critic.apply(critic_params, world_state(obs))[:, :n])

        def step(carry, time_index):
            obs, state, key, returns, discounted, cleaning, env_team = carry
            late_gap = None
            if signed_protection:
                def predict_gap(_):
                    personal_values = (personal_critic.apply(individual_params, world_state(obs)) if separate
                                       else critic.apply(critic_params, world_state(obs))[:, :n])
                    return total_reward_protection(returns, personal_values,
                        config["FCGRAD_RHO_H"], config["FCGRAD_RHO_MAX"], signed=True)[0]
                late_gap = jax.lax.cond(time_index >= horizon-late_length, predict_gap,
                                         lambda _: jnp.zeros((episodes, n)), operand=None)
            key, sample_key, step_key = jax.random.split(key, 3)
            pi = (actor.apply(actor_params, obs.reshape((-1, *shape))) if parameter_sharing
                  else independent_policy(actor, actor_params, obs))
            actions = pi.sample(seed=sample_key).reshape((episodes, n))
            obs, state, reward, _, info = jax.vmap(env.step)(
                jax.random.split(step_key, episodes), state, [actions[:, i] for i in range(n)])
            raw = info["original_rewards"].reshape((episodes, n))
            return (obs, state, key, returns + raw,
                    discounted + config["GAMMA"] ** time_index * raw,
                    cleaning + info["clean_action_info"].reshape((episodes, n)),
                    env_team + reward[:, 0]), late_gap

        carry = (obs, state, key, jnp.zeros((episodes, n)), jnp.zeros((episodes, n)),
                 jnp.zeros((episodes, n)), jnp.zeros(episodes))
        result, late_gaps = jax.lax.scan(step, carry, jnp.arange(horizon))
        returns, discounted, cleaning, env_team = result[3:]
        result = {"returns": returns, "discounted_returns": discounted, "cleaning": cleaning,
                "initial_value_predictions": predicted, "environment_team_returns": env_team,
                **fairness(returns)}
        if signed_protection:
            result.update(signed_terminal_score_gaps=late_gaps[-late_length:],
                          signed_terminal_sample_rho=score_protection_levels(
                              late_gaps[-late_length:], config["FCGRAD_RHO_H"], config["FCGRAD_RHO_MAX"], signed=True),
                          signed_terminal_remaining_steps=jnp.arange(late_length, 0, -1))
        return result

    return evaluate


def json_value(value):
    array = np.asarray(value)
    if array.ndim:
        return [json_value(v) for v in array]
    value = array.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def append_record(path, record):
    record = {key: json_value(value) for key, value in record.items()}
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def checkpoint(path, runner, updates, config, experiment=None):
    if config["ENV_NAME"] == "clean_up":
        config = {**config, "ENV_KWARGS": {
            **config["ENV_KWARGS"], "observation_version":
            config["ENV_KWARGS"].get("observation_version", "corrected")}}
    state = {
        "actor": serialization.to_state_dict(runner.actor),
        "critic": serialization.to_state_dict(runner.critic),
        "env_state": serialization.to_state_dict(runner.env_state),
        **{name: getattr(runner, name) for name in Runner._fields[3:-1]},
    }
    if runner.individual_critic is not None:
        state["individual_critic"] = serialization.to_state_dict(runner.individual_critic)
    state = jax.tree_util.tree_map(lambda x: np.asarray(x), state)
    payload = {"state": state, "updates": updates, "config": config}
    if experiment is not None:
        payload["experiment"] = experiment
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        pickle.dump(payload, stream)
    temp.replace(path)
    # Nonshared actors retain their leading agent axis; load with the same mode.
    with path.with_name(path.stem + "_actor.pkl").open("wb") as stream:
        pickle.dump(jax.tree_util.tree_map(np.asarray, runner.actor.params), stream)


def load_checkpoint(path, runner, config, *, with_experiment=False, allow_guarded_diagnostic=False):
    with Path(path).open("rb") as stream:
        saved = pickle.load(stream)
    if saved.get("experiment", {}).get("diagnostic_evaluation_guard") and not allow_guarded_diagnostic:
        raise ValueError("Guarded diagnostic checkpoints cannot use ordinary RESUME; "
                         "use diagnose_finetune.py --guard --resume-guarded")
    for name in ("ENV_NAME", "ENV_KWARGS", "NUM_ENVS", "NUM_STEPS", "NUM_MINIBATCHES", "UPDATE_EPOCHS",
                 "TOTAL_TIMESTEPS", "CRITIC_WARMUP_UPDATES", "LR", "CRITIC_LR", "BETA",
                 "INITIAL_STATE_SEED", "INITIAL_STATE_COUNT", "ANNEAL_LR", "ACTIVATION",
                 "GAMMA", "GAE_LAMBDA", "CLIP_EPS", "SCALE_CLIP_EPS", "VF_COEF",
                 "ENT_COEF", "MAX_GRAD_NORM", "SEED"):
        before, after = saved["config"][name], config[name]
        if name == "ENV_KWARGS" and config["ENV_NAME"] == "clean_up":
            before = {**before, "observation_version": before.get("observation_version", "legacy")}
            after = {**after, "observation_version": after.get("observation_version", "corrected")}
        if before != after:
            raise ValueError(f"Resume config mismatch: {name}")
    for name, default in (("ACTOR_OBJECTIVE", "fcgrad"), ("ADVANTAGE_CENTER", "none"),
                          ("ACTOR_PARAMETER_SHARING", True),
                          ("SHARED_ACTOR_AGGREGATION", "none"),
                          ("CRITIC_MODE", "shared"),
                          ("ADVANTAGE_NORMALIZATION", "common_rollout"),
                          ("CRITIC_INDIVIDUAL_LOSS_WEIGHT", .5),
                          ("CLIP_VALUE_LOSS", True), ("VALUE_CLIP_EPS", None), ("FCGRAD_MIX", 1.0),
                          ("FCGRAD_CONFLICT_LAMBDA_LOW", 1.),
                          ("FCGRAD_CONFLICT_LAMBDA_HIGH", 1.),
                          ("FCGRAD_CONFLICT_MODE", "branch"),
                          ("FCGRAD_SIGMOID_SCALE", None), ("FCGRAD_SIGMOID_CENTER", 0.),
                          ("ACTOR_KL_LIMIT", None), ("G1_KAPPA", None), ("G1_MIN_TEAM_NORM", 1e-6),
                          ("COLLECTIVE_AFTER_ENV_STEPS", None), *ADAPTIVE_DEFAULTS.items(),
                          *CUMULATIVE_DEFAULTS.items()):
        if saved["config"].get(name, default) != config.get(name, default):
            raise ValueError(f"Resume config mismatch: {name}; use an explicit diagnostic fork")
    if config.get("CRITIC_MODE", "shared") == "separate":
        before = saved["config"].get("INDIVIDUAL_CRITIC_LR")
        after = config.get("INDIVIDUAL_CRITIC_LR")
        before = saved["config"]["CRITIC_LR"] if before is None else before
        after = config["CRITIC_LR"] if after is None else after
        if before != after:
            raise ValueError("Resume config mismatch: INDIVIDUAL_CRITIC_LR")
        if saved["config"].get("INDIVIDUAL_CRITIC_LOSS_WEIGHT", .5) != config.get("INDIVIDUAL_CRITIC_LOSS_WEIGHT", .5):
            raise ValueError("Resume config mismatch: INDIVIDUAL_CRITIC_LOSS_WEIGHT")
    # Stored baseline returns are valid only for their original evaluation setup.
    for label, keys in (("validation", ("EVAL_SEED", "EVAL_EPISODES")),
                        ("test", ("TEST_SEED", "TEST_EPISODES"))):
        if f"baseline_{label}_team_return" in saved.get("experiment", {}):
            for name in keys:
                if saved["config"][name] != config[name]:
                    raise ValueError(f"Resume config mismatch: {name} (stored baseline evaluation)")
    state = saved["state"]
    personal_state = None
    if runner.individual_critic is not None:
        if "individual_critic" not in state:
            raise ValueError("Separate-critic checkpoint is missing individual_critic")
        personal_state = serialization.from_state_dict(runner.individual_critic, state["individual_critic"])
    elif "individual_critic" in state:
        raise ValueError("Shared-critic runner cannot discard an individual_critic checkpoint state")
    runner = Runner(serialization.from_state_dict(runner.actor, state["actor"]),
                    serialization.from_state_dict(runner.critic, state["critic"]),
                    serialization.from_state_dict(runner.env_state, state["env_state"]),
                    *(state[name] for name in Runner._fields[3:-1]), personal_state)
    result = (jax.tree_util.tree_map(jnp.asarray, runner), saved["updates"])
    if with_experiment:
        return (*result, saved.get("experiment", {}))
    return result


def fork_separate_critics(path, runner, config):
    """Explicit fork at a common warmup boundary, never an implicit RESUME change."""
    if config.get("CRITIC_MODE", "shared") != "separate":
        raise ValueError("CRITIC_FORK_SOURCE requires CRITIC_MODE=separate")
    path = Path(path).expanduser().resolve()
    data = path.read_bytes()
    saved = pickle.loads(data)
    source = saved["config"]
    if source.get("CRITIC_MODE", "shared") != "shared":
        raise ValueError("CRITIC_FORK_SOURCE must be a shared-critic warmup checkpoint")
    warmup = int(config["CRITIC_WARMUP_UPDATES"])
    if (saved["updates"] != warmup or int(saved["state"]["actor"]["step"]) != 0
            or int(saved["state"]["critic"]["step"]) !=
            warmup * int(config["NUM_MINIBATCHES"]) * int(config["UPDATE_EPOCHS"])):
        raise ValueError("CRITIC_FORK_SOURCE must be at the common warmup end with actor step 0")
    if source.get("CRITIC_INDIVIDUAL_LOSS_WEIGHT", .5) <= 0:
        raise ValueError("CRITIC_FORK_SOURCE must have trained individual heads during warmup")
    # Actor-only options can change at the frozen-actor boundary. All other
    # established resume checks (environment, LR, horizon, etc.) remain active.
    allowed = {"ACTOR_OBJECTIVE": "fcgrad", "ADVANTAGE_CENTER": "none", "BETA": .7,
               "ADVANTAGE_NORMALIZATION": "common_rollout", "FCGRAD_MIX": 1.,
               "FCGRAD_CONFLICT_LAMBDA_LOW": 1., "FCGRAD_CONFLICT_LAMBDA_HIGH": 1.,
               "FCGRAD_CONFLICT_MODE": "branch", "FCGRAD_SIGMOID_SCALE": None,
               "FCGRAD_SIGMOID_CENTER": 0.,
               "G1_KAPPA": None, "G1_MIN_TEAM_NORM": 1e-6,
               "ACTOR_KL_LIMIT": None, "COLLECTIVE_AFTER_ENV_STEPS": None,
               "CRITIC_MODE": "shared", "CRITIC_INDIVIDUAL_LOSS_WEIGHT": .5,
               **ADAPTIVE_DEFAULTS, **CUMULATIVE_DEFAULTS}
    source_view = {**config, **{key: source.get(key, default) for key, default in allowed.items()}}
    restored, index, experiment = load_checkpoint(
        path, runner._replace(individual_critic=None), source_view, with_experiment=True)
    n = int(config["ENV_KWARGS"]["num_agents"])

    def personal_copy(template, original, keys=()):
        if isinstance(template, dict):
            if template.keys() != original.keys():
                raise ValueError(f"Individual critic transfer keys mismatch: {'/'.join(keys)}")
            return {key: personal_copy(value, original[key], (*keys, key))
                    for key, value in template.items()}
        expected, value = np.asarray(template), np.asarray(original)
        if expected.shape != value.shape:
            if (keys[-2:] not in {("Dense_1", "kernel"), ("Dense_1", "bias")}
                    or value.shape[:-1] != expected.shape[:-1]
                    or value.shape[-1] != n + 1 or expected.shape[-1] != n):
                raise ValueError(f"Individual critic transfer shape mismatch: {'/'.join(keys)}")
            value = value[..., :n]
        # TrainState.create uses a Python int for step; trained checkpoints hold
        # a JAX int32 scalar. Preserve the saved counter rather than reject it.
        counter = keys == ("step",) and np.issubdtype(value.dtype, np.integer)
        if (expected.dtype != value.dtype and not counter) or not np.isfinite(value).all():
            raise ValueError(f"Individual critic transfer dtype/nonfinite mismatch: {'/'.join(keys)}")
        return value.copy()

    individual = serialization.from_state_dict(
        runner.individual_critic, personal_copy(
            serialization.to_state_dict(runner.individual_critic), saved["state"]["critic"]))
    restored = restored._replace(individual_critic=individual)
    changed = {key: [source.get(key, default), config.get(key, default)]
               for key, default in allowed.items()
               if source.get(key, default) != config.get(key, default)}
    experiment = {**experiment, "mode": "separate_critics_from_common_warmup",
                  "critic_fork": {"source": str(path), "source_sha256": hashlib.sha256(data).hexdigest(),
                                  "starting_env_step": index * config["NUM_ENVS"] * config["NUM_STEPS"],
                                  "config_changes": changed,
                                  "transfer": "Actor/team/env/RNG unchanged; individual network and Adam copied from first N shared value heads"}}
    return jax.tree_util.tree_map(jnp.asarray, restored), index, experiment


@hydra.main(version_base=None, config_path="config", config_name="fcgrad_cnn_cleanup")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    if config.get("CRITIC_FORK_SOURCE") and (config["RESUME"] or config.get("INIT_ACTOR_PATH")
                                            or config.get("REQUIRE_PRETRAINED_ACTOR")):
        raise ValueError("CRITIC_FORK_SOURCE cannot be combined with RESUME or pretrained actor initialization")
    if config.get("REQUIRE_PRETRAINED_ACTOR") and not (config.get("INIT_ACTOR_PATH") or config["RESUME"]):
        raise ValueError("Fine-tuning requires INIT_ACTOR_PATH (or RESUME for an existing Phase 2 run)")
    if config.get("INIT_ACTOR_CONFIG") and not (config.get("INIT_ACTOR_PATH") or config["RESUME"]):
        raise ValueError("INIT_ACTOR_CONFIG requires INIT_ACTOR_PATH")
    phase1_steps = config.get("PHASE1_ENV_STEPS")
    if phase1_steps is not None:
        if isinstance(phase1_steps, bool) or int(phase1_steps) != phase1_steps or phase1_steps < 0:
            raise ValueError("PHASE1_ENV_STEPS must be a nonnegative integer or null")
        phase1_steps = int(phase1_steps)
    if config.get("REQUIRE_GPU", True) and not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError("No GPU available. Use a GPU-enabled shell for the full run; "
                           "set REQUIRE_GPU=false only for an intentional CPU smoke test.")
    output = Path(config["OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.yaml").exists() and not config["RESUME"]:
        # Earlier versions saved config before environment/network initialization.
        # Permit retrying a failed startup, but never overwrite training artifacts.
        if any(path.name not in {"config.yaml", "hydra"} for path in output.iterdir()):
            raise ValueError("OUTPUT_DIR already contains a run; choose another directory or RESUME")
    env, actor, critic, runner, _, train_update = make_training(config)
    total_updates = int(config["TOTAL_TIMESTEPS"]) // (config["NUM_ENVS"] * config["NUM_STEPS"])
    first_update = 0
    experiment = {"mode": ("separate_critics_from_scratch" if runner.individual_critic is not None
                            else "fcgrad_from_scratch"), "phase1_env_steps": 0,
                  "initialization": None}
    if not config.get("ACTOR_PARAMETER_SHARING", True):
        experiment["mode"] = "nonshared_actors_from_scratch"
    if config["RESUME"]:
        runner, first_update, restored = load_checkpoint(
            config["RESUME"], runner, config, with_experiment=True)
        experiment.update(restored)
        if config.get("REQUIRE_PRETRAINED_ACTOR") and experiment["mode"] != "mae_to_fcgrad":
            raise ValueError("Fine-tuning RESUME must be a Phase 2 checkpoint")
        if phase1_steps is not None and phase1_steps != experiment["phase1_env_steps"]:
            raise ValueError("Resume config mismatch: PHASE1_ENV_STEPS")
    elif config.get("CRITIC_FORK_SOURCE"):
        runner, first_update, restored = fork_separate_critics(config["CRITIC_FORK_SOURCE"], runner, config)
        experiment.update(restored)
    elif config.get("INIT_ACTOR_PATH"):
        runner, provenance = initialize_actor(runner, config, env)
        experiment.update(mode="mae_to_fcgrad", phase1_env_steps=phase1_steps,
                          initialization=provenance)
    OmegaConf.save(OmegaConf.create(config), output / "config.yaml")
    devices = [str(device) for device in jax.devices()]
    parameter_sharing = config.get("ACTOR_PARAMETER_SHARING", True)
    print(f"FCGrad MAPPO: agents={env.num_agents}, actor_parameter_sharing={parameter_sharing}, "
          f"beta={config['BETA']}, devices={devices}", flush=True)
    with (output / "metadata.json").open("w") as stream:
        json.dump({"devices": devices, "jax_version": jax.__version__, "seed": config["SEED"],
                   "checkpoint_selection": "last training step; no fairness-based selection",
                   "fairness_zero_convention": "undefined Gini/Jain; conditional means and zero rate reported",
                   "reward_source": "info.original_rewards, including terminal apple events",
                   "reproduction": "MAPPO with centralized critic, 7 agents by default; not original 4-agent IPPO",
                   "actor_parameter_sharing": parameter_sharing,
                   "actor_gradient_reduction": (("50:50 nonempty global cumulative cohorts; sample-count weighted IDs within each cohort"
                       if config.get("FCGRAD_CUMULATIVE_AGGREGATION", "count") == "balanced" else
                       "global sample-count weighted agent/cumulative groups")
                       if config.get("FCGRAD_ADAPTIVE_GROUPING", "none") in {"cumulative", "total_reward"}
                       else "mean over agents" if parameter_sharing else "none"),
                   "shared_actor_aggregation": config.get("SHARED_ACTOR_AGGREGATION", "none"),
                   "shared_aggregation_return_estimate": "mean original return of completed episodes in current rollout; fixed during PPO",
                   "shared_aggregation_constraint_gradients": "personal PPO advantage on all acting-agent terms; g_T=mean_i g_i, g_L=sum_i w_i*g_i; common scale",
                   "shared_aggregation_projection_stage": "after mean FCGrad, before entropy/clip/Adam; actual-step logs before optional rollout KL scaling",
                   "actor_optimizer_scope": "shared actor" if parameter_sharing else "per-agent clip and Adam",
                   "mode": experiment["mode"], "initialization": experiment["initialization"],
                   "phase1_env_steps": experiment["phase1_env_steps"],
                   "phase2_env_steps": int(config["TOTAL_TIMESTEPS"]),
                   "critic_warmup_rollouts": config["CRITIC_WARMUP_UPDATES"],
                   "critic_warmup_env_steps": config["CRITIC_WARMUP_UPDATES"] *
                   config["NUM_ENVS"] * config["NUM_STEPS"],
                   "actor_objective": config.get("ACTOR_OBJECTIVE", "fcgrad"),
                   "collective_after_env_steps": config.get("COLLECTIVE_AFTER_ENV_STEPS"),
                   "collective_gradient_convention": ("mean_i g_col[i]" if parameter_sharing else
                                                       "g_col[i] applied to actor i, without division by N") +
                   " after configured advantage normalization",
                   "fcgrad_mix": config.get("FCGRAD_MIX", 1.0),
                   "fcgrad_conflict_lambda_low": config.get("FCGRAD_CONFLICT_LAMBDA_LOW", 1.),
                   "fcgrad_conflict_lambda_high": config.get("FCGRAD_CONFLICT_LAMBDA_HIGH", 1.),
                   "fcgrad_conflict_mode": config.get("FCGRAD_CONFLICT_MODE", "branch"),
                   "fcgrad_sigmoid_scale": config.get("FCGRAD_SIGMOID_SCALE"),
                   "fcgrad_sigmoid_center": config.get("FCGRAD_SIGMOID_CENTER", 0.),
                   "fcgrad_conflict_formula": ("adaptive LP on active branches; see fcgrad_adaptive_formula"
                       if config.get("FCGRAD_ADAPTIVE_MODE", "off") in {"conflict", "both"} else SIGMOID_FORMULAS.get(
                       config.get("FCGRAD_CONFLICT_MODE", "branch"),
                       "lambda_branch * original projection + (1-lambda_branch) * g_col[i]")),
                   "fcgrad_adaptive_mode": config.get("FCGRAD_ADAPTIVE_MODE", "off"),
                   "fcgrad_adaptive_grouping": config.get("FCGRAD_ADAPTIVE_GROUPING", "none"),
                   "fcgrad_cumulative_aggregation": config.get("FCGRAD_CUMULATIVE_AGGREGATION", "count"),
                   "fcgrad_rho_source": config.get("FCGRAD_RHO_SOURCE", "initial"),
                   "fcgrad_signed_protection": config.get("FCGRAD_SIGNED_PROTECTION", False),
                   "fcgrad_signed_protocol": ({
                       "negative_rho_limit": -1.,
                       "conflict_negative_lower_bound": "rho*(-g_ind dot g_col)",
                       "nonconflict_negative_lower_bound": 0.,
                       "rho_histogram_edges": np.linspace(-1., 0., 11).tolist(),
                       "beta_histogram_edges": np.linspace(0., 1., 11).tolist(),
                       "histogram_unit": "active h<=0 conflict group pairs; unweighted by sample count",
                       "late_evaluation_remaining_steps": 100,
                       "late_final_deficit_threshold": 10.,
                       "late_evaluation_unit": "h<0 eligibility, not actual PPO conflict-triggered relaxation",
                   } if config.get("FCGRAD_SIGNED_PROTECTION", False) else None),
                   "fcgrad_adaptive_tie_break": config.get("FCGRAD_ADAPTIVE_TIE_BREAK", "collective"),
                   "fcgrad_grouping_protocol": (("strict positive pre-action mean(C+V)-(C+V), collected individual V; "
                       if config.get("FCGRAD_ADAPTIVE_GROUPING") == "total_reward" else
                       "strict positive pre-action raw cumulative gap, per environment; ") +
                   "prefix persists across rollouts and resets at episode boundaries; "
                   "sigmoid applied per sample before group mean; empty groups excluded; "
                   "advantages normalized on original minibatch before grouping"
                       if config.get("FCGRAD_ADAPTIVE_GROUPING", "none") in {"cumulative", "total_reward"} else None),
                   "fcgrad_rho_max": config.get("FCGRAD_RHO_MAX", 1.0),
                   "fcgrad_rho_H": config.get("FCGRAD_RHO_H"),
                   "fcgrad_rho_scale": (None if config.get("FCGRAD_RHO_H") is None else
                                        config["FCGRAD_RHO_H"] / np.log(3.)),
                   "fcgrad_rho_formula": ("f=tanh(ln(3)*h/(2*H)); rho=rho_max*f if h>=0 else f; "
                       "h=mean(C+V)-(C+V), collected individual V; mean rho after sample transform"
                       if config.get("FCGRAD_SIGNED_PROTECTION", False) else
                       "rho_max*tanh(ln(3)*max(mean(C+V)-(C+V),0)/(2*H)); "
                       "collected discounted individual V; frozen samples; mean rho within each group"
                       if config.get("FCGRAD_RHO_SOURCE") == "total_reward" else
                       "rho_max*tanh(ln(3)*max(mean(C)-C,0)/(2*H)); "
                       "frozen pre-action samples; group mean of transformed rho"
                       if config.get("FCGRAD_RHO_SOURCE", "initial") == "cumulative" else
                       "rho_max*tanh(ln(3)*max(mean(V_ind)-V_ind,0)/(2*H)); frozen per rollout"),
                   "fcgrad_rho_calibration": config.get("FCGRAD_RHO_CALIBRATION"),
                   "fcgrad_adaptive_formula": "maximize g_col dot ((1-beta)*u+beta*g_col) subject to " +
                   ("g_ind dot direction >= L; conflict L=rho*(g_ind dot u) for rho>=0, "
                    "L=rho*(-g_ind dot g_col) for rho<0; nonconflict L=max(rho,0)*(g_ind dot u); "
                    if config.get("FCGRAD_SIGNED_PROTECTION", False) else
                    "g_ind dot direction >= rho*g_ind dot u; ") +
                   "u=p_ind on conflict, g_ind otherwise; "
                   "inactive branches use original FCGrad; collective ties use " +
                   config.get("FCGRAD_ADAPTIVE_TIE_BREAK", "collective"),
                   "actor_kl_limit": config.get("ACTOR_KL_LIMIT"),
                   "g1_kappa": config.get("G1_KAPPA"),
                   "g1_min_team_norm": config.get("G1_MIN_TEAM_NORM", 1e-6),
                   "g1_team_gradient_convention": "N * sum_i g_col[i], using configured actor advantage normalization",
                   "g1_projection_stage": "after FCGrad aggregation, before entropy/clip/Adam",
                   "advantage_center": config.get("ADVANTAGE_CENTER", "none"),
                   "advantage_normalization": config.get("ADVANTAGE_NORMALIZATION", "common_rollout"),
                   "critic_individual_loss_weight": config.get("CRITIC_INDIVIDUAL_LOSS_WEIGHT", .5),
                   "critic_collective_loss_weight": .5,
                   "critic_mode": config.get("CRITIC_MODE", "shared"),
                   "individual_critic_lr": (config["CRITIC_LR"] if config.get("INDIVIDUAL_CRITIC_LR") is None
                                              else config["INDIVIDUAL_CRITIC_LR"]),
                   "individual_critic_loss_weight": config.get("INDIVIDUAL_CRITIC_LOSS_WEIGHT", .5),
                   "fcgrad_priority_reference": ("mean_i(C_i(t)+V_ind[i](s_t)), same environment/time; "
                       "raw pre-action prefix plus collected discounted value; heuristic score, not expected final undiscounted return"
                       if config.get("FCGRAD_RHO_SOURCE") == "total_reward" else
                       "mean_i C_i(t) in the same environment/episode, pre-action raw rewards"
                       if config.get("FCGRAD_RHO_SOURCE", "initial") == "cumulative" else
                       "mean_i V_ind on fixed initial states, in raw reward units"),
                   "critic_fork": experiment.get("critic_fork"),
                   "update_diagnostics": config.get("UPDATE_DIAGNOSTICS", False),
                   "guard": False}, stream, indent=2)
    wandb_run = start_run(config, output, experiment["mode"])
    # Persist a generated W&B ID for subsequent checkpoint/online continuation.
    OmegaConf.save(OmegaConf.create(config), output / "config.yaml")
    warmup_steps = config["CRITIC_WARMUP_UPDATES"] * config["NUM_ENVS"] * config["NUM_STEPS"]
    evaluate = make_evaluation(env, actor, critic, config, config["EVAL_EPISODES"])
    test = make_evaluation(env, actor, critic, config, config["TEST_EPISODES"])
    started = time.monotonic()
    train_samples = 0
    evaluation_steps = 0

    def report_evaluation(step, final=False):
        nonlocal evaluation_steps
        evaluator = test if final else evaluate
        seed = config["TEST_SEED"] if final else config["EVAL_SEED"]
        args = (runner.actor.params, runner.critic.params, jax.random.PRNGKey(seed))
        if runner.individual_critic is not None:
            args = (*args, runner.individual_critic.params)
        result = jax.device_get(evaluator(*args))
        evaluation_steps += len(result["returns"]) * config["ENV_KWARGS"]["num_inner_steps"]
        label = "test" if final else "validation"
        np.savez(output / f"{label}_step{step}.npz", **result)
        positive = ~result["all_zero"]
        predicted = result["initial_value_predictions"].mean(axis=0)
        observed = result["discounted_returns"].mean(axis=0)
        record = {"env_step": step, "split": label,
                  "evaluation_env_steps_this_process": evaluation_steps,
                  "team_return": result["team_return"].mean(),
                  "team_return_std": result["team_return"].std(),
                  "gini_positive_episodes": result["gini"][positive].mean() if positive.any() else np.nan,
                  "jain_positive_episodes": result["jain"][positive].mean() if positive.any() else np.nan,
                  "all_zero_episode_fraction": result["all_zero"].mean(),
                  "min_return": result["min_return"].mean(),
                  "any_zero_agent_episode_fraction": (result["min_return"] == 0).mean(),
                  "min_over_mean_positive_episodes": (result["min_return"][positive] /
                      result["returns"][positive].mean(axis=-1)).mean() if positive.any() else np.nan,
                  "zero_agent_fraction": result["zero_agent_fraction"].mean(),
                  "individual_returns": result["returns"].mean(axis=0),
                  "individual_cleaning": result["cleaning"].mean(axis=0),
                  "initial_value_predictions": predicted,
                  "discounted_individual_returns": observed,
                  "value_gap_decision_agreement": ((predicted <= predicted.mean()) ==
                                                   (observed <= observed.mean())).mean(),
                  "individual_value_mae": np.abs(predicted - observed).mean(),
                  "environment_team_return": result["environment_team_returns"].mean()}
        if config.get("FCGRAD_SIGNED_PROTECTION", False):
            record.update(terminal_signed_diagnostics(result["signed_terminal_score_gaps"], result["returns"],
                                                       result["signed_terminal_remaining_steps"]))
        record.update(evaluation_comparison(experiment, record["team_return"], step, label))
        record = append_record(output / "evaluations.jsonl", record)
        print(f"EVAL {json.dumps(record)}", flush=True)
        log_record(wandb_run, label, record, warmup_steps)

    if first_update == 0:
        report_evaluation(0)
        if experiment["mode"] == "mae_to_fcgrad":
            # Same held-out seeds/episode count as final test; no model selection.
            report_evaluation(0, final=True)
        checkpoint(output / "initial.pkl", runner, 0, config, experiment)
    elif config.get("EVAL_ON_RESUME", True):
        # New W&B runs need an immediate point at the restored policy, while
        # keeping the original MAE return baseline and all training state.
        report_evaluation(first_update * config["NUM_ENVS"] * config["NUM_STEPS"])
        checkpoint(output / "resumed.pkl", runner, first_update, config, experiment)
    previous_step = first_update * config["NUM_ENVS"] * config["NUM_STEPS"]
    collective_after = config.get("COLLECTIVE_AFTER_ENV_STEPS")
    for update in range(first_update, total_updates):
        runner, metric = train_update(runner, jnp.asarray(update, jnp.int32))
        step = (update + 1) * config["NUM_ENVS"] * config["NUM_STEPS"]
        train_samples += config["NUM_ENVS"] * config["NUM_STEPS"]
        if (update + 1) % config["LOG_INTERVAL_UPDATES"] == 0 or update == total_updates - 1:
            metrics = jax.device_get(metric)
            elapsed = time.monotonic() - started
            metrics.update(env_step=step, actor_optimizer_steps=(runner.actor.step if parameter_sharing
                                                                 else runner.actor.step[0]),
                           elapsed_seconds=elapsed, training_steps_per_second=train_samples / elapsed)
            record = append_record(output / "training.jsonl", metrics)
            #print(f"TRAIN {json.dumps(record)}", flush=True)
            log_record(wandb_run, "train", record, warmup_steps)
            finite_metrics = ["value_loss", "entropy", "individual_gradient_norm",
                              "collective_gradient_norm", "advantage_common_scale"]
            if runner.individual_critic is not None:
                finite_metrics += ["individual_value_loss", "individual_critic_mse"]
            if config.get("ACTOR_KL_LIMIT") is not None:
                finite_metrics += ["actor_kl_proposed", "actor_kl_applied", "actor_update_fraction"]
            if config.get("G1_KAPPA") is not None:
                finite_metrics += list(G1_METRICS)
            if config.get("SHARED_ACTOR_AGGREGATION", "none") != "none":
                finite_metrics += list(AGGREGATION_METRICS)
            if config.get("FCGRAD_CONFLICT_MODE", "branch") in SIGMOID_MODES:
                finite_metrics += [name for name in metrics if name.startswith("sigmoid_")]
            if config.get("FCGRAD_ADAPTIVE_MODE", "off") != "off":
                finite_metrics += [name for name in metrics if name.startswith("adaptive_")]
            if config.get("FCGRAD_ADAPTIVE_GROUPING", "none") in {"cumulative", "total_reward"}:
                finite_metrics += [name for name in metrics if name.startswith(("cumulative_", "total_reward_", "signed_"))]
            for name in finite_metrics:
                if not np.isfinite(metrics[name]).all():
                    raise FloatingPointError(f"Nonfinite {name}; stopping instead of reporting an invalid run")
        warmup_finished = update + 1 == config["CRITIC_WARMUP_UPDATES"]
        at_objective_switch = collective_after is not None and step == collective_after
        if (warmup_finished or at_objective_switch
                or step // config["EVAL_INTERVAL_STEPS"] > previous_step // config["EVAL_INTERVAL_STEPS"]):
            report_evaluation(step)
        if warmup_finished:
            checkpoint(output / "warmup.pkl", runner, update + 1, config, experiment)
        if at_objective_switch:
            checkpoint(output / "switch.pkl", runner, update + 1, config, experiment)
            print(f"OBJECTIVE_SWITCH env_step={step}: subsequent actor updates use collective only; "
                  "critic and optimizer states retained", flush=True)
        if step // config["CHECKPOINT_INTERVAL_STEPS"] > previous_step // config["CHECKPOINT_INTERVAL_STEPS"]:
            checkpoint(output / "latest.pkl", runner, update + 1, config, experiment)
        snapshot_interval = int(config.get("SNAPSHOT_INTERVAL_STEPS", 0))
        if snapshot_interval and step // snapshot_interval > previous_step // snapshot_interval:
            checkpoint(output / f"step{step}.pkl", runner, update + 1, config, experiment)
        previous_step = step
    checkpoint(output / "final.pkl", runner, total_updates, config, experiment)
    report_evaluation(config["TOTAL_TIMESTEPS"], final=True)
    if wandb_run:
        wandb_run.finish()
    print(f"Completed {config['TOTAL_TIMESTEPS']} training env steps -> {output}", flush=True)


if __name__ == "__main__":
    main()
