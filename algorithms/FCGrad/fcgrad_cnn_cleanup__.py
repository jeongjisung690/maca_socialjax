"""One-stage MAPPO FCGrad for Cleanup. No imports from other algorithm folders."""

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

from core import (Actor, CentralCritic, actor_advantages, fairness, fcgrad,
                  gae, ppo_agent_gradients, world_state)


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


def masked_mean(x, mask):
    return jnp.where(mask.sum() > 0,
                     jnp.where(mask, x, 0).sum() / jnp.maximum(mask.sum(), 1), jnp.nan)


def make_training(config):
    n = int(config["ENV_KWARGS"]["num_agents"])
    e, t = int(config["NUM_ENVS"]), int(config["NUM_STEPS"])
    minibatches = int(config["NUM_MINIBATCHES"])
    updates = int(config["TOTAL_TIMESTEPS"]) // (e * t)
    warmup = int(config["CRITIC_WARMUP_UPDATES"])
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
    shape = env.observation_space()[0].shape
    steps_per_update = minibatches * int(config["UPDATE_EPOCHS"])
    actor_steps = max((updates - warmup) * steps_per_update, 1)
    critic_steps = updates * steps_per_update

    def optimizer(rate, count):
        schedule = optax.linear_schedule(rate, 0., count) if config["ANNEAL_LR"] else rate
        return optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                           optax.adam(schedule, eps=1e-5))

    rng, ak, ck, rk = jax.random.split(jax.random.PRNGKey(config["SEED"]), 4)
    actor_state = TrainState.create(
        apply_fn=actor.apply, params=actor.init(ak, jnp.zeros((1, *shape))),
        tx=optimizer(config["LR"], actor_steps))
    critic_state = TrainState.create(
        apply_fn=critic.apply,
        params=critic.init(ck, jnp.zeros((1, shape[0], shape[1], shape[2] * n))),
        tx=optimizer(config["CRITIC_LR"], critic_steps))
    obs, env_state = jax.vmap(env.reset)(jax.random.split(rk, e))
    runner = Runner(actor_state, critic_state, env_state, obs, rng,
                    jnp.zeros((e, n)), jnp.zeros((e, n)), jnp.zeros(e, jnp.int32),
                    jnp.zeros((e, n)))
    initial_obs, _ = jax.vmap(env.reset)(jax.random.split(
        jax.random.PRNGKey(config["INITIAL_STATE_SEED"]), config["INITIAL_STATE_COUNT"]))
    initial_world = world_state(initial_obs)
    clip = config["CLIP_EPS"] / n if config["SCALE_CLIP_EPS"] else config["CLIP_EPS"]

    def rollout_step(carry, _):
        rng, sample_key, step_key = jax.random.split(carry.rng, 3)
        pi = actor.apply(carry.actor.params, carry.obs.reshape((-1, *shape)))
        actions = pi.sample(seed=sample_key).reshape((e, n))
        log_prob = pi.log_prob(actions.reshape(-1)).reshape((e, n))
        values = critic.apply(carry.critic.params, world_state(carry.obs))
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
                                env_reward[:, 0] - raw.sum(axis=-1))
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
        individual_values = jax.lax.stop_gradient(initial_values[:n])
        runner, traj = jax.lax.scan(rollout_step, runner, None, t)
        last_value = critic.apply(runner.critic.params, world_state(runner.obs))
        adv, targets = gae(traj.rewards, traj.values, traj.done, last_value,
                           config["GAMMA"], config["GAE_LAMBDA"])
        both, scale = actor_advantages(adv)
        # Shuffle time/environment pairs, keeping all N acting agents together.
        data = (traj.obs.reshape((t * e, n, *shape)), traj.action.reshape((t * e, n)),
                traj.log_prob.reshape((t * e, n)), both.reshape((t * e, n, 2)),
                traj.values.reshape((t * e, n + 1)), targets.reshape((t * e, n + 1)))
        warming = update_index < warmup

        def epoch(carry, _):
            astate, cstate, key = carry
            key, permutation_key = jax.random.split(key)
            indices = jax.random.permutation(permutation_key, t * e).reshape((minibatches, -1))

            def minibatch(states, index):
                astate, cstate = states
                ob, ac, old, advantages, old_values, target = jax.tree_util.tree_map(
                    lambda x: x[index], data)

                def actor_update(astate):
                    u, c = ppo_agent_gradients(actor, astate.params, ob, ac, old,
                                               advantages, clip)
                    direction, metrics = fcgrad(u, c, individual_values, config["BETA"])

                    def entropy(p):
                        return actor.apply(p, ob.reshape((-1, *shape))).entropy().mean()

                    entropy_value, entropy_grad = jax.value_and_grad(entropy)(astate.params)
                    # Optax descends: negate the FCGrad ascent direction plus entropy.
                    grads = jax.tree_util.tree_map(
                        lambda d, h: -d - config["ENT_COEF"] * h, direction, entropy_grad)
                    astate = astate.apply_gradients(grads=grads)
                    metrics["entropy"] = entropy_value
                    return astate, metrics

                def actor_frozen(astate):
                    names = ("conflict_rate", "individual_priority_rate", "collective_priority_rate",
                             "individual_gradient_norm", "collective_gradient_norm",
                             "mean_collective_dot_direction", "pair_dot_after_min", "entropy")
                    return astate, {name: jnp.array(0., jnp.float32) for name in names}

                astate, metrics = jax.lax.cond(warming, actor_frozen, actor_update, astate)

                def value_loss(p):
                    prediction = critic.apply(p, world_state(ob))
                    clipped = old_values + jnp.clip(prediction - old_values, -clip, clip)
                    errors = jnp.maximum((prediction - target) ** 2, (clipped - target) ** 2)
                    # Equal total weight for individual heads and the collective head.
                    return .5 * config["VF_COEF"] * (
                        .5 * errors[:, :n].mean() + .5 * errors[:, -1].mean())

                loss, gradients = jax.value_and_grad(value_loss)(cstate.params)
                cstate = cstate.apply_gradients(grads=gradients)
                metrics["value_loss"] = loss
                return (astate, cstate), metrics

            (astate, cstate), metrics = jax.lax.scan(minibatch, (astate, cstate), indices)
            return (astate, cstate, key), metrics

        (astate, cstate, key), metrics = jax.lax.scan(
            epoch, (runner.actor, runner.critic, runner.rng), None, config["UPDATE_EPOCHS"])
        runner = runner._replace(actor=astate, critic=cstate, rng=key)
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        f = fairness(traj.returns)
        completed = traj.done
        positive = completed & ~f["all_zero"]
        metrics.update({
            "episodes": completed.sum(), "warmup": warming.astype(jnp.int32),
            "team_return": masked_mean(f["team_return"], completed),
            "gini_positive_episodes": masked_mean(f["gini"], positive),
            "jain_positive_episodes": masked_mean(f["jain"], positive),
            "all_zero_episode_fraction": masked_mean(f["all_zero"], completed),
            "min_return": masked_mean(f["min_return"], completed),
            "advantage_common_scale": scale,
            "initial_individual_values": individual_values,
            "initial_collective_value_from_individuals": individual_values.mean(),
            "initial_collective_value_head": initial_values[-1],
            "environment_reward_discrepancy_count": (traj.reward_discrepancy != 0).sum(),
        })
        return runner, metrics

    return env, actor, critic, runner, initial_world, jax.jit(update)


def make_evaluation(env, actor, critic, config, episodes):
    n = env.num_agents
    horizon = int(config["ENV_KWARGS"]["num_inner_steps"])
    shape = env.observation_space()[0].shape

    @jax.jit
    def evaluate(actor_params, critic_params, key):
        key, reset_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
        predicted = critic.apply(critic_params, world_state(obs))[:, :n]

        def step(carry, time_index):
            obs, state, key, returns, discounted, cleaning, env_team = carry
            key, sample_key, step_key = jax.random.split(key, 3)
            pi = actor.apply(actor_params, obs.reshape((-1, *shape)))
            actions = pi.sample(seed=sample_key).reshape((episodes, n))
            obs, state, reward, _, info = jax.vmap(env.step)(
                jax.random.split(step_key, episodes), state, [actions[:, i] for i in range(n)])
            raw = info["original_rewards"].reshape((episodes, n))
            return (obs, state, key, returns + raw,
                    discounted + config["GAMMA"] ** time_index * raw,
                    cleaning + info["clean_action_info"].reshape((episodes, n)),
                    env_team + reward[:, 0]), None

        carry = (obs, state, key, jnp.zeros((episodes, n)), jnp.zeros((episodes, n)),
                 jnp.zeros((episodes, n)), jnp.zeros(episodes))
        result, _ = jax.lax.scan(step, carry, jnp.arange(horizon))
        returns, discounted, cleaning, env_team = result[3:]
        return {"returns": returns, "discounted_returns": discounted, "cleaning": cleaning,
                "initial_value_predictions": predicted, "environment_team_returns": env_team,
                **fairness(returns)}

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


def checkpoint(path, runner, updates, config):
    state = {
        "actor": serialization.to_state_dict(runner.actor),
        "critic": serialization.to_state_dict(runner.critic),
        "env_state": serialization.to_state_dict(runner.env_state),
        **{name: getattr(runner, name) for name in Runner._fields[3:]},
    }
    state = jax.tree_util.tree_map(lambda x: np.asarray(x), state)
    payload = {"state": state, "updates": updates, "config": config}
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        pickle.dump(payload, stream)
    temp.replace(path)
    # Plain actor parameters match the established evaluation checkpoint format.
    with path.with_name(path.stem + "_actor.pkl").open("wb") as stream:
        pickle.dump(jax.tree_util.tree_map(np.asarray, runner.actor.params), stream)


def load_checkpoint(path, runner, config):
    with Path(path).open("rb") as stream:
        saved = pickle.load(stream)
    for name in ("ENV_NAME", "ENV_KWARGS", "NUM_ENVS", "NUM_STEPS", "NUM_MINIBATCHES", "UPDATE_EPOCHS",
                 "TOTAL_TIMESTEPS", "CRITIC_WARMUP_UPDATES", "LR", "CRITIC_LR", "BETA",
                 "INITIAL_STATE_SEED", "INITIAL_STATE_COUNT", "ANNEAL_LR", "ACTIVATION",
                 "GAMMA", "GAE_LAMBDA", "CLIP_EPS", "SCALE_CLIP_EPS", "VF_COEF",
                 "ENT_COEF", "MAX_GRAD_NORM", "SEED"):
        if saved["config"][name] != config[name]:
            raise ValueError(f"Resume config mismatch: {name}")
    state = saved["state"]
    runner = Runner(serialization.from_state_dict(runner.actor, state["actor"]),
                    serialization.from_state_dict(runner.critic, state["critic"]),
                    serialization.from_state_dict(runner.env_state, state["env_state"]),
                    *(state[name] for name in Runner._fields[3:]))
    return jax.tree_util.tree_map(jnp.asarray, runner), saved["updates"]


@hydra.main(version_base=None, config_path="config", config_name="fcgrad_cnn_cleanup")
def main(cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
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
    OmegaConf.save(OmegaConf.create(config), output / "config.yaml")
    total_updates = int(config["TOTAL_TIMESTEPS"]) // (config["NUM_ENVS"] * config["NUM_STEPS"])
    first_update = 0
    if config["RESUME"]:
        runner, first_update = load_checkpoint(config["RESUME"], runner, config)
    devices = [str(device) for device in jax.devices()]
    print(f"FCGrad MAPPO: agents={env.num_agents}, beta={config['BETA']}, devices={devices}", flush=True)
    with (output / "metadata.json").open("w") as stream:
        json.dump({"devices": devices, "jax_version": jax.__version__, "seed": config["SEED"],
                   "checkpoint_selection": "last training step; no fairness-based selection",
                   "fairness_zero_convention": "undefined Gini/Jain; conditional means and zero rate reported",
                   "reward_source": "info.original_rewards, including terminal apple events",
                   "reproduction": "shared MAPPO, 7 agents by default; not original 4-agent IPPO"}, stream, indent=2)
    wandb_run = None
    if config["WANDB_MODE"] != "disabled":
        import wandb
        wandb_run = wandb.init(project=config["PROJECT"], entity=config["ENTITY"],
                               mode=config["WANDB_MODE"], config=config, dir=str(output),
                               name=f"fcgrad_mappo_cleanup_seed{config['SEED']}")
    evaluate = make_evaluation(env, actor, critic, config, config["EVAL_EPISODES"])
    test = make_evaluation(env, actor, critic, config, config["TEST_EPISODES"])
    started = time.monotonic()
    train_samples = 0
    evaluation_steps = 0

    def report_evaluation(step, final=False):
        nonlocal evaluation_steps
        evaluator = test if final else evaluate
        seed = config["TEST_SEED"] if final else config["EVAL_SEED"]
        result = jax.device_get(evaluator(runner.actor.params, runner.critic.params,
                                          jax.random.PRNGKey(seed)))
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
                  "zero_agent_fraction": result["zero_agent_fraction"].mean(),
                  "individual_returns": result["returns"].mean(axis=0),
                  "individual_cleaning": result["cleaning"].mean(axis=0),
                  "initial_value_predictions": predicted,
                  "discounted_individual_returns": observed,
                  "value_gap_decision_agreement": ((predicted <= predicted.mean()) ==
                                                   (observed <= observed.mean())).mean(),
                  "individual_value_mae": np.abs(predicted - observed).mean(),
                  "environment_team_return": result["environment_team_returns"].mean()}
        record = append_record(output / "evaluations.jsonl", record)
        print(f"EVAL {json.dumps(record)}", flush=True)
        if wandb_run:
            wandb_run.log({f"{label}/{k}": v for k, v in record.items()
                           if isinstance(v, (float, int))}, step=step)

    if first_update == 0:
        checkpoint(output / "initial.pkl", runner, 0, config)
        report_evaluation(0)
    previous_step = first_update * config["NUM_ENVS"] * config["NUM_STEPS"]
    for update in range(first_update, total_updates):
        runner, metric = train_update(runner, jnp.asarray(update, jnp.int32))
        step = (update + 1) * config["NUM_ENVS"] * config["NUM_STEPS"]
        train_samples += config["NUM_ENVS"] * config["NUM_STEPS"]
        if (update + 1) % config["LOG_INTERVAL_UPDATES"] == 0 or update == total_updates - 1:
            metrics = jax.device_get(metric)
            elapsed = time.monotonic() - started
            metrics.update(env_step=step, actor_optimizer_steps=runner.actor.step,
                           elapsed_seconds=elapsed, training_steps_per_second=train_samples / elapsed)
            record = append_record(output / "training.jsonl", metrics)
            #print(f"TRAIN {json.dumps(record)}", flush=True)
            if wandb_run:
                wandb_run.log({f"train/{k}": v for k, v in record.items()
                               if isinstance(v, (float, int))}, step=step)
            for name in ("value_loss", "entropy", "individual_gradient_norm",
                         "collective_gradient_norm", "advantage_common_scale"):
                if not np.isfinite(metrics[name]):
                    raise FloatingPointError(f"Nonfinite {name}; stopping instead of reporting an invalid run")
        if step // config["EVAL_INTERVAL_STEPS"] > previous_step // config["EVAL_INTERVAL_STEPS"]:
            report_evaluation(step)
        if step // config["CHECKPOINT_INTERVAL_STEPS"] > previous_step // config["CHECKPOINT_INTERVAL_STEPS"]:
            checkpoint(output / "latest.pkl", runner, update + 1, config)
        previous_step = step
    checkpoint(output / "final.pkl", runner, total_updates, config)
    report_evaluation(config["TOTAL_TIMESTEPS"], final=True)
    if wandb_run:
        wandb_run.finish()
    print(f"Completed {config['TOTAL_TIMESTEPS']} training env steps -> {output}", flush=True)


if __name__ == "__main__":
    main()
