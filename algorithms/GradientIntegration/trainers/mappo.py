""" 
Based on PureJaxRL & jaxmarl Implementation of PPO
Fixed bugs of jaxmarl
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Any
from flax.training.train_state import TrainState
import distrax
from gymnax.wrappers.purerl import LogWrapper, FlattenObservationWrapper
import socialjax
from socialjax.wrappers.baselines import MAPPOWorldStateWrapper, LogWrapper
import hydra
from omegaconf import OmegaConf
import wandb
import copy
import pickle
import os
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from ..periodic_checkpoint import make_periodic_saver
from ..integration import (
    GradientIntegration, validate_config, reduce_loss_metrics, collective_reward,
    collective_gae, paired_minibatch_indices, learning_rate,
)
from ..run_io import log_metrics
from ..rollout_schedule import RolloutSchedule, scan_rollouts, expand_runner_state

class CNN(nn.Module):
    activation: str = "relu"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        x = nn.Conv(
            features=16,
            kernel_size=(3, 3),
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = activation(x)
        # x = nn.Conv(
        #     features=32,
        #     kernel_size=(3, 3),
        #     kernel_init=orthogonal(np.sqrt(2)),
        #     bias_init=constant(0.0),
        # )(x)
        # x = activation(x)
        # x = nn.Conv(
        #     features=32,
        #     kernel_size=(3, 3),
        #     kernel_init=orthogonal(np.sqrt(2)),
        #     bias_init=constant(0.0),
        # )(x)
        # x = activation(x)
        x = x.reshape((x.shape[0], -1))  # Flatten

        x = nn.Dense(
            features=16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        x = activation(x)

        return x


class Actor(nn.Module):
    action_dim: int
    activation: str = "relu"

    @nn.compact
    def __call__(self, obs):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        embedding = CNN(self.activation)(obs)
        actor_mean = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(embedding)

        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        return pi


class Critic(nn.Module):
    activation: str = "relu"

    @nn.compact
    def __call__(self, x):
        world_state = x

        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        embedding = CNN(self.activation)(world_state)
        hidden = nn.Dense(
            features=16,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(embedding)

        hidden = activation(hidden)

        value = nn.Dense(
            features=1,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(hidden)
        # squeeze 去除最后一个维度
        return jnp.squeeze(value, axis=-1)
    

class Transition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray  # None in the rollout buffer; rebuilt per minibatch from env_obs
    world_state: jnp.ndarray  # None in the rollout buffer; rebuilt per minibatch from env_obs
    info: jnp.ndarray
    env_obs: jnp.ndarray  # (num_envs, num_agents, H, W, C): stored once per env, not per actor
    personal: Any = None  # extra personal objectives, never the collective estimator


def gather_minibatch_obs(env_obs, idx, num_actors, num_envs):
    """Rebuild per-actor obs / world_state for flat sample indices.

    env_obs: (T, num_envs, num_agents, H, W, C). Flat index = t * num_actors + actor,
    actor = agent * num_envs + env (actor-major, same order as obs_batch).
    """
    t = idx // num_actors
    actor = idx % num_actors
    agent = actor // num_envs
    env_idx = actor % num_envs
    obs = env_obs[t, env_idx, agent]
    env_obs_mb = env_obs[t, env_idx]
    world_state = jnp.transpose(env_obs_mb, (0, 2, 3, 1, 4)).reshape(
        (idx.shape[0], *env_obs.shape[3:-1], -1)
    )
    return obs, world_state


def batchify(x: dict, agent_list, num_actors):
    x = jnp.stack([x[str(a)] for a in agent_list])
    return x.reshape((num_actors, -1))

def batchify_numpy(x: dict, agent_list, num_actors):
    x = jnp.stack([x[:, a] for a in agent_list])
    return x.reshape((num_actors, -1))

def batchify_dict(x: dict, agent_list, num_actors):
    x = jnp.stack([x[str(a)] for a in agent_list])
    return x.reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


def make_train(config):
    validate_config(config)
    if config["COLLECTIVE_ESTIMATOR"] != "mappo":
        raise ValueError("This trainer requires COLLECTIVE_ESTIMATOR=mappo")
    env = socialjax.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    rollout_schedule = RolloutSchedule.from_config(config)
    config["NUM_UPDATES"] = rollout_schedule.num_updates
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["CLIP_EPS"] = config["CLIP_EPS"] / env.num_agents if config["SCALE_CLIP_EPS"] else config["CLIP_EPS"]

    env = MAPPOWorldStateWrapper(env)
    env = LogWrapper(env)
    integration = GradientIntegration(config, env)
    training_config, base_integration = config, integration
    initial_num_envs = rollout_schedule.starting_num_envs

    def train(rng):

        # INIT NETWORK
        actor_network = Actor(env.action_space().n, activation=config["ACTIVATION"])
        critic_network = Critic(activation=config["ACTIVATION"])

        rng, _rng_actor, _rng_critic = jax.random.split(rng, 3)
        ac_init_x = jnp.zeros((1, *(env.observation_space()[0]).shape))
            
        actor_network_params = actor_network.init(_rng_actor, ac_init_x)

        obs_shape = env.observation_space()[0].shape
        global_shape = (1, *obs_shape[:-1], obs_shape[-1] * env.num_agents)
        cr_init_x = jnp.zeros(global_shape)
        # cr_init_x = jnp.zeros((1, *(env.observation_space()[0]).shape)) 

        critic_network_params = critic_network.init(_rng_critic, cr_init_x)

        if config["ANNEAL_LR"]:            
            actor_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=lambda count: learning_rate(config, count), eps=1e-5),
            )
            critic_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=lambda count: learning_rate(config, count, critic=True), eps=1e-5),
            )
        else:
            actor_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
            critic_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["CRITIC_LR"], eps=1e-5),
            )
        actor_train_state = TrainState.create(
            apply_fn=actor_network.apply,
            params=actor_network_params,
            tx=actor_tx,
        )
        critic_train_state = TrainState.create(
            apply_fn=critic_network.apply,
            params=critic_network_params,
            tx=critic_tx,
        )

        personal_train_state = integration.initialize(_rng_critic, obs_shape)

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, initial_num_envs)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)

        # TRAIN LOOP
        def _update_step(update_runner_state, unused, *, num_steps, num_envs=None):
            phase_envs = training_config['NUM_ENVS'] if num_envs is None else num_envs
            config = dict(training_config, NUM_ENVS=phase_envs, NUM_STEPS=num_steps,
                          NUM_ACTORS=phase_envs*env.num_agents,
                          MINIBATCH_SIZE=phase_envs*num_steps*env.num_agents//training_config['NUM_MINIBATCHES'])
            integration = base_integration.with_num_envs(phase_envs)
            # COLLECT TRAJECTORIES
            runner_state, update_steps = update_runner_state
            rollout_start_env_step = rollout_schedule.env_steps(update_steps)
            priority_values = integration.priority_values(runner_state[0][2])
            def _env_step(runner_state, unused):
                train_states, env_state, last_obs, last_done, rng, past_returns = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)


                obs_batch = jnp.transpose(last_obs,(1,0,2,3,4)).reshape(-1, *(env.observation_space()[0]).shape)
                # obs_batch = jnp.stack([last_obs[a] for a in env.agents]).reshape(-1, *env.observation_space().shape)



                pi = actor_network.apply(train_states[0].params, obs_batch)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                env_act = unbatchify(
                    action, env.agents, config["NUM_ENVS"], env.num_agents
                )

                # env_act = {k: v.flatten() for k, v in env_act.items()}
                env_act = [v for v in env_act.values()]

                #VALUE
                world_state = jnp.transpose(last_obs, (0,2,3,1,4)).reshape(config["NUM_ENVS"], *(env.observation_space()[0]).shape[:-1], -1)
                world_state = jnp.expand_dims(world_state, axis=0)
                world_state = jnp.tile(world_state, (env.num_agents, 1, 1, 1, 1))
                world_state = jnp.reshape(world_state, (-1, *(world_state.shape[2:])))
                # world_state = last_obs["world_state"].swapaxes(0,1)  
                # world_state = world_state.reshape((config["NUM_ACTORS"],-1))
                value = critic_network.apply(train_states[1].params, world_state)
                # expanded_value = jnp.expand_dims(value, axis=0)
                # value = jnp.tile(expanded_value, (env.num_agents, 1))
                value = value.reshape(config["NUM_ACTORS"])


                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])

                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0)
                )(rng_step, env_state, env_act)

                personal, next_returns = integration.record(
                    train_states[2], last_obs, past_returns, info, done["__all__"]
                )
                mean_reward = collective_reward(
                    info['original_rewards'], config['NUM_ENVS'], env.num_agents)
                info = jax.tree_util.tree_map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
                done_batch = batchify(done, env.agents, config["NUM_ACTORS"]).squeeze()
                transition = Transition(
                    jnp.tile(done["__all__"], env.num_agents),
                    done_batch,
                    action,
                    value,
                    mean_reward,
                    log_prob,
                    None,
                    None,
                    info,
                    last_obs,
                    personal=personal,
                )
                runner_state = (train_states, env_state, obsv, done_batch, rng, next_returns)
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, num_steps
            )

            # CALCULATE ADVANTAGE
            train_states, env_state, last_obs, last_done, rng, past_returns = runner_state
            actor_learning_rate = learning_rate(training_config, train_states[0].step)
            critic_learning_rate = learning_rate(training_config, train_states[1].step, critic=True)
            traj_batch = traj_batch._replace(personal=integration.finish_rollout(
                train_states[2], traj_batch.personal, last_obs))

            # last_world_state = last_obs["world_state"].swapaxes(0,1)
            # last_world_state = last_world_state.reshape((config["NUM_ACTORS"],-1))
            last_world_state = jnp.transpose(last_obs, (0,2,3,1,4)).reshape(config["NUM_ENVS"], *(env.observation_space()[0]).shape[:-1], -1)
            last_val = critic_network.apply(train_states[1].params, last_world_state)
            last_val = jnp.expand_dims(last_val, axis=0)
            last_val = jnp.tile(last_val, (env.num_agents, 1))
            last_val = last_val.reshape((config["NUM_ACTORS"],-1))
            last_val = last_val.squeeze()

            def _calculate_gae(traj_batch, last_val):
                return collective_gae(traj_batch, last_val, config['GAMMA'], config['GAE_LAMBDA'])

            advantages, targets = _calculate_gae(traj_batch, last_val)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    # Match standalone MAPPO: each minibatch starts from the epoch's
                    # parameters, Adam moments and counters. Only the last result
                    # survives the minibatch scan and carries into the next epoch.
                    # actor_train_state, critic_train_state, personal_train_state = train_states # original code
                    actor_train_state, critic_train_state, personal_train_state = train_state # revised

                    traj_batch, advantages, targets = batch_info

                    def _actor_loss_fn(actor_params, traj_batch, gae):
                        # RERUN NETWORK
                        pi = actor_network.apply(
                            actor_params,
                            jnp.reshape(traj_batch.obs, (-1, *(traj_batch.obs).shape[-3:])),
                        ) #.reshape(traj_batch.action.shape)

                        log_prob = pi.log_prob(traj_batch.action.reshape(-1))

                        # CALCULATE ACTOR LOSS
                        logratio = log_prob - jnp.reshape(traj_batch.log_prob, (-1,))
                        logratio = jnp.reshape(logratio, traj_batch.action.shape)
                        log_prob = jnp.reshape(log_prob, traj_batch.action.shape)
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()
                        # debug
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clip_frac = jnp.mean(jnp.abs(ratio - 1) > config["CLIP_EPS"])
                        
                        actor_loss = (
                            loss_actor
                            - config["ENT_COEF"] * entropy
                        )
                        return actor_loss, (loss_actor, entropy, ratio, approx_kl, clip_frac)

                    def _critic_loss_fn(critic_params, traj_batch, targets):
                        # RERUN NETWORK
                        value = critic_network.apply(critic_params, traj_batch.world_state.reshape(-1, *(traj_batch.world_state).shape[-3:])) 
                        value = jnp.reshape(value, traj_batch.value.shape)
                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (
                            0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        )
                        critic_loss = config["VF_COEF"] * value_loss
                        return critic_loss, (value_loss)

                    actor_grad_fn = jax.value_and_grad(_actor_loss_fn, has_aux=True)
                    actor_loss, actor_grads = actor_grad_fn(
                        actor_train_state.params, traj_batch, advantages
                    )
                    actor_grads, gradient_info = integration.adjust(
                        actor_network, actor_train_state.params, traj_batch, advantages,
                        actor_grads, priority_values, env_steps=rollout_start_env_step)
                    critic_grad_fn = jax.value_and_grad(_critic_loss_fn, has_aux=True)
                    critic_loss, critic_grads = critic_grad_fn(
                        critic_train_state.params, traj_batch, targets
                    )
                    
                    actor_train_state = actor_train_state.apply_gradients(grads=actor_grads)
                    critic_train_state = critic_train_state.apply_gradients(grads=critic_grads)
                    
                    personal_train_state, individual_loss = integration.update_critic(
                        personal_train_state, traj_batch.world_state, traj_batch.personal)

                    total_loss = actor_loss[0] + critic_loss[0]
                    loss_info = {
                        "total_loss": total_loss,
                        "actor_loss": actor_loss[0],
                        "value_loss": critic_loss[0],
                        "entropy": actor_loss[1][1],
                        "ratio": actor_loss[1][2],
                        "approx_kl": actor_loss[1][3],
                        "clip_frac": actor_loss[1][4],
                    }
                    
                    loss_info.update(gradient_info, individual_value_loss=individual_loss)
                    return (actor_train_state, critic_train_state, personal_train_state), loss_info

                (
                    train_states,
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                ) = update_state
                rng, _rng = jax.random.split(rng)

                batch_size = num_steps * config["NUM_ACTORS"]
                minibatch_idxs = paired_minibatch_indices(
                    _rng, num_steps, config['NUM_ENVS'],
                    env.num_agents, config['NUM_MINIBATCHES'])
                # Rebuild observations lazily; each selected (time, env) includes all IDs.
                env_obs = traj_batch.env_obs
                batch = (traj_batch._replace(env_obs=None), advantages, targets)
                batch = jax.tree_util.tree_map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )

                def _gather_and_update(train_state, mb_idx):
                    mb_traj, mb_advantages, mb_targets = jax.tree_util.tree_map(
                        lambda x: jnp.take(x, mb_idx, axis=0), batch
                    )
                    mb_obs, mb_world_state = gather_minibatch_obs(
                        env_obs, mb_idx, config["NUM_ACTORS"], config["NUM_ENVS"]
                    )
                    mb_traj = mb_traj._replace(obs=mb_obs, world_state=mb_world_state)
                    return _update_minbatch(train_state, (mb_traj, mb_advantages, mb_targets))

                train_states, loss_info = jax.lax.scan(
                    _gather_and_update, train_states, minibatch_idxs
                )
                update_state = (
                    train_states,
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                )
                return update_state, loss_info

            update_state = (
                train_states,
                traj_batch,
                advantages,
                targets,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_states = update_state[0]
            metric = traj_batch.info
            # loss_info["ratio_0"] = loss_info["ratio"].at[0,0].get()
            # loss_info = jax.tree_util.tree_map(lambda x: x.mean(), loss_info)
            # metric["loss"] = loss_info
            rng = update_state[-1]

            def callback(metric):
                log_metrics(config, metric)

            update_steps = update_steps + 1
            metric = jax.tree_util.tree_map(lambda x: x.mean(), metric)
            metric.update(reduce_loss_metrics(loss_info))
            metric.update(integration.rollout_metrics(traj_batch.personal))
            metric.update(actor_learning_rate=actor_learning_rate,
                          critic_learning_rate=critic_learning_rate,
                          collective_reward_mean=traj_batch.reward.mean())
            metric["update_steps"] = update_steps
            metric["env_step"] = rollout_schedule.env_steps(update_steps)
            metric["rollout_start_env_step"] = rollout_start_env_step
            metric["rollout_num_steps"] = jnp.asarray(num_steps, jnp.int32)
            metric["rollout_num_envs"] = jnp.asarray(phase_envs, jnp.int32)
            if "clean_action_info" in metric:
                metric["clean_action_info"] = metric["clean_action_info"] * config["ENV_KWARGS"]["num_inner_steps"]

            # jax.experimental.io_callback(callback, None, metric)

            jax.debug.callback(callback, metric)
            jax.debug.callback(_periodic_saver, update_steps, train_states[0].params)
            
            runner_state = (train_states, env_state, last_obs, last_done, rng, past_returns)
            return (runner_state, update_steps), metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            (actor_train_state, critic_train_state, personal_train_state),
            env_state,
            obsv,
            jnp.zeros((initial_num_envs*env.num_agents,), dtype=bool),
            _rng,
            jnp.zeros((initial_num_envs, env.num_agents), jnp.float32),
        )
        _periodic_saver = make_periodic_saver(
            config, f'{config["ENV_NAME"]}_seed{config["SEED"]}_reward_{config["REWARD"]}'
        )
        runner_state, metric = scan_rollouts(
            _update_step, (runner_state, 0), rollout_schedule,
            resize_state=lambda state, size: expand_runner_state(state, size, env=env),
            startup=config.get('STARTUP_RETRY'))
        return {"runner_state": runner_state, "metrics": metric}

    return train
