"""Calibrate the positive C+V gap median using frozen baseline actors.

Old baseline checkpoints contain actors only. Fit an independent IndividualCritic
to complete discounted personal returns, without any actor update. Training,
validation (epoch selection), and calibration use disjoint random streams.
"""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import OmegaConf
import socialjax

from .gradient.core import IndividualCritic, world_state
from .gradient.cumulative_adaptive_mixing import total_reward_protection
from .run_io import write_json
from .trainers.mappo import Actor


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def discounted_returns(rewards, dones, gamma):
    """Include the current action's original reward, including terminal actions."""
    def step(future, data):
        reward, done = data
        value = reward + gamma * (~done[..., None]) * future
        return value, value
    return jax.lax.scan(step, jnp.zeros_like(rewards[0]),
                        (rewards, dones), reverse=True)[1]


def positive_summary(gaps):
    gaps = np.asarray(gaps)
    if not np.isfinite(gaps).all():
        raise ValueError('Nonfinite gaps cannot be calibrated')
    positive = gaps[gaps > 0]
    if not positive.size:
        raise ValueError('No strictly positive gaps; H is undefined')
    return {'sample_count': int(gaps.size), 'positive_count': int(positive.size),
            'positive_median': float(np.median(positive)),
            'positive_quantiles': dict(zip(('p10', 'p25', 'p50', 'p75', 'p90', 'p95'),
                                          map(float, np.quantile(positive, [.1, .25, .5, .75, .9, .95])))),
            'negative_fraction': float((gaps < 0).mean()),
            'zero_fraction': float((gaps == 0).mean())}


def prediction_metrics(predicted, targets):
    predicted, targets = map(lambda x: np.asarray(x, np.float64), (predicted, targets))
    relative = lambda x: x - x.mean(axis=-1, keepdims=True)
    p, t = relative(predicted), relative(targets)
    def ev(a, b):
        return float(1 - np.var(a-b)/np.var(b)) if np.var(b) > 0 else None
    return {'rmse': float(np.sqrt(np.mean((predicted-targets)**2))),
            'explained_variance': ev(predicted, targets),
            'relative_rmse': float(np.sqrt(np.mean((p-t)**2))),
            'relative_zero_prediction_rmse': float(np.sqrt(np.mean(t*t))),
            'relative_explained_variance': ev(p, t),
            'relative_correlation': float(np.corrcoef(p.ravel(), t.ravel())[0, 1])
                if p.std() > 0 and t.std() > 0 else None}


def make_collector(env, actor, episodes, horizon):
    """The saved observation, prefix and V all precede the current action."""
    @jax.jit
    def collect(params, key):
        key, reset_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
        prefix = jnp.zeros((episodes, env.num_agents), jnp.float32)

        def step(carry, _):
            obs, state, key, prefix = carry
            key, sample_key, env_key = jax.random.split(key, 3)
            actions = actor.apply(params, obs.reshape((-1, *obs.shape[-3:]))).sample(
                seed=sample_key).reshape((episodes, env.num_agents))
            next_obs, next_state, _, done, info = jax.vmap(env.step)(
                jax.random.split(env_key, episodes), state,
                [actions[:, i] for i in range(env.num_agents)])
            reward = info['original_rewards'].reshape(prefix.shape).astype(jnp.float32)
            saved = (world_state(obs), prefix, reward, done['__all__'])
            prefix = jnp.where(done['__all__'][:, None], 0., prefix+reward)
            return (next_obs, next_state, key, prefix), saved

        _, saved = jax.lax.scan(step, (obs, state, key, prefix), None, horizon)
        return saved
    return collect


def check_episodes(rewards, dones):
    done = np.asarray(dones)
    if done[:-1].any() or not done[-1].all():
        raise ValueError('Expected exactly one complete episode in each trajectory')
    if not np.isfinite(np.asarray(rewards)).all():
        raise ValueError('Nonfinite personal rewards')


def make_fit_epoch(critic, batch_size):
    @jax.jit
    def epoch(state, observations, targets, key):
        count = targets.shape[0]
        # Drop only a randomized incomplete minibatch; never insert fake samples.
        batches = jax.random.permutation(key, count)[:count//batch_size*batch_size].reshape((-1, batch_size))
        def update(state, indices):
            def loss(params):
                error = critic.apply(params, observations[indices]) - targets[indices]
                return .5*jnp.mean(error**2)
            value, gradients = jax.value_and_grad(loss)(state.params)
            return state.apply_gradients(grads=gradients), value
        state, loss = jax.lax.scan(update, state, batches)
        return state, loss.mean()
    return epoch


def make_predict(critic, batch_size):
    @jax.jit
    def predict(params, observations):
        size = observations.shape[0]
        padding = (-size) % batch_size
        padded = jnp.pad(observations, ((0, padding), (0, 0), (0, 0), (0, 0)))
        batches = padded.reshape((-1, batch_size, *observations.shape[1:]))
        return jax.lax.map(lambda x: critic.apply(params, x), batches).reshape((-1, critic.num_agents))[:size]
    return predict


def calibrate_source(path, output, cfg, args, collect_train, collect_validation,
                     collect_calibration, critic, fit_epoch, predict):
    started = time.monotonic()
    output.mkdir(exist_ok=False)
    checkpoint_hash = sha256(path)
    with path.open('rb') as stream:
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(stream))
    # Shape validation occurs in actor.apply during collection; no actor optimizer exists.
    print(f'{output.name}: collecting {args.train_episodes} training episodes', flush=True)
    train_world, _, train_reward, train_done = collect_train(params, jax.random.PRNGKey(args.train_seed))
    jax.block_until_ready(train_world)
    check_episodes(train_reward, train_done)
    train_targets = discounted_returns(train_reward, train_done, cfg['GAMMA']).reshape((-1, critic.num_agents))
    train_world = train_world.reshape((-1, *train_world.shape[-3:]))
    val_world, _, val_reward, val_done = collect_validation(params, jax.random.PRNGKey(args.validation_seed))
    jax.block_until_ready(val_world)
    check_episodes(val_reward, val_done)
    val_targets = discounted_returns(val_reward, val_done, cfg['GAMMA']).reshape((-1, critic.num_agents))
    val_world = val_world.reshape((-1, *val_world.shape[-3:]))
    state = TrainState.create(apply_fn=critic.apply,
        params=critic.init(jax.random.PRNGKey(args.critic_seed), jnp.zeros((1, *train_world.shape[-3:]))),
        tx=optax.chain(optax.clip_by_global_norm(.5), optax.adam(args.learning_rate, eps=1e-5)))
    history, best_loss, best_params, best_epoch = [], float('inf'), None, None
    for epoch in range(1, args.epochs+1):
        state, train_loss = fit_epoch(state, train_world, train_targets,
                                     jax.random.fold_in(jax.random.PRNGKey(args.fit_seed), epoch))
        predictions = predict(state.params, val_world)
        loss = float(jnp.mean((predictions-val_targets)**2))
        if not np.isfinite(loss):
            raise ValueError('IndividualCritic diverged')
        if loss < best_loss:
            best_loss, best_params, best_epoch = loss, state.params, epoch
        record = {'epoch': epoch, 'train_half_mse': float(train_loss), 'validation_mse': loss}
        history.append(record)
        print(f'{output.name}: epoch {epoch}/{args.epochs}, validation MSE={loss:.5f}', flush=True)
    validation = prediction_metrics(predict(best_params, val_world), val_targets)
    with (output/'individual_critic.pkl').open('xb') as stream:
        pickle.dump(jax.device_get(best_params), stream, protocol=pickle.HIGHEST_PROTOCOL)
    # Release the fitting datasets before collecting held-out calibration episodes.
    del train_world, train_targets, val_world, val_targets, state
    print(f'{output.name}: measuring {args.episodes} held-out episodes', flush=True)
    world, prefixes, rewards, dones = collect_calibration(params, jax.random.PRNGKey(args.evaluation_seed))
    jax.block_until_ready(world)
    check_episodes(rewards, dones)
    values = predict(best_params, world.reshape((-1, *world.shape[-3:]))).reshape(prefixes.shape)
    gaps, _ = total_reward_protection(prefixes, values, 1., .5, signed=True)
    oracle_values = discounted_returns(rewards, dones, cfg['GAMMA'])
    oracle_gaps, _ = total_reward_protection(prefixes, oracle_values, 1., .5, signed=True)
    past_gaps, _ = total_reward_protection(prefixes, jnp.zeros_like(values), 1., .5, signed=True)
    evaluation_accuracy = prediction_metrics(values, oracle_values)
    arrays = dict(prefixes=prefixes, individual_values=values, original_rewards=rewards,
                  dones=dones, signed_gaps=gaps, discounted_returns=oracle_values,
                  realized_score_gaps=oracle_gaps, past_only_gaps=past_gaps)
    arrays = {name: np.asarray(value) for name, value in arrays.items()}
    np.savez_compressed(output/'trajectories.npz', **arrays)
    if sha256(path) != checkpoint_hash:
        raise ValueError('Source checkpoint changed during calibration')
    report = {'checkpoint': str(path.relative_to(ROOT)), 'checkpoint_sha256': checkpoint_hash,
              'actor_frozen': True, 'critic_training': 'posthoc supervised discounted Monte Carlo returns',
              'selected_epoch': best_epoch, 'history': history,
              'validation': validation, 'held_out_value_accuracy': evaluation_accuracy,
              'gap_distribution': positive_summary(arrays['signed_gaps']),
              'past_only_distribution': positive_summary(arrays['past_only_gaps']),
              'realized_score_distribution': positive_summary(arrays['realized_score_gaps']),
              'personal_episode_returns': arrays['original_rewards'].sum(axis=0),
              'team_return_mean': float(arrays['original_rewards'].sum(axis=(0, 2)).mean()),
              'elapsed_seconds': time.monotonic()-started,
              'trajectories_sha256': sha256(output/'trajectories.npz'),
              'critic_sha256': sha256(output/'individual_critic.pkl')}
    write_json(output/'report.json', report)
    return report, arrays['signed_gaps'][arrays['signed_gaps'] > 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--train-episodes', type=int, default=64)
    parser.add_argument('--validation-episodes', type=int, default=16)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=.0005)
    parser.add_argument('--train-seed', type=int, default=812031)
    parser.add_argument('--validation-seed', type=int, default=812032)
    parser.add_argument('--evaluation-seed', type=int, default=811022)
    parser.add_argument('--critic-seed', type=int, default=710031)
    parser.add_argument('--fit-seed', type=int, default=812033)
    parser.add_argument('--require-gpu', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.train_episodes, args.validation_episodes, args.episodes, args.batch_size) < 1:
        parser.error('Episode, epoch and batch counts must be positive')
    if len({args.train_seed, args.validation_seed, args.evaluation_seed}) != 3:
        parser.error('Training, validation and calibration seeds must be distinct')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive')
    if args.require_gpu and not any(d.platform == 'gpu' for d in jax.devices()):
        raise RuntimeError('GPU requested but unavailable')
    cfg = OmegaConf.to_container(OmegaConf.load(DIRECTORY/'config/harvest_common_open/mappo_collective.yaml'), resolve=True)
    if cfg['ENV_NAME'] != 'harvest_common_open':
        raise ValueError('This calibration is for harvest_common_open')
    env = socialjax.make(cfg['ENV_NAME'], **cfg['ENV_KWARGS'])
    horizon = cfg['ENV_KWARGS']['num_inner_steps']
    if args.train_episodes*horizon < args.batch_size:
        parser.error('Training set must contain at least one minibatch')
    actor = Actor(env.action_space().n, cfg['ACTIVATION'])
    critic = IndividualCritic(env.num_agents, cfg['ACTIVATION'])
    collect_train = make_collector(env, actor, args.train_episodes, horizon)
    collect_validation = make_collector(env, actor, args.validation_episodes, horizon)
    collect_calibration = make_collector(env, actor, args.episodes, horizon)
    fit_epoch = make_fit_epoch(critic, args.batch_size)
    predict = make_predict(critic, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=False)
    sources = []
    for estimator, folder, reward in [('mappo', 'mappo', 'MAPPO'), ('mae', 'maca', 'MACA_JNT')]:
        for seed in (31, 32):
            path = ROOT/f'checkpoints/exp/{folder}/harvest_open/harvest_common_open_seed{seed}_reward_{reward}_step150000000.pkl'
            if not path.is_file():
                raise FileNotFoundError(path)
            sources.append((estimator, seed, path))
    metadata = {'scenario': cfg['ENV_NAME'], 'environment_kwargs': cfg['ENV_KWARGS'],
                'gamma': cfg['GAMMA'], 'activation': cfg['ACTIVATION'],
                'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'jax_version': jax.__version__, 'devices': list(map(str, jax.devices())),
                'sources': [{'estimator': e, 'training_seed': s, 'checkpoint': str(p.relative_to(ROOT)),
                             'checkpoint_sha256': sha256(p)} for e, s, p in sources],
                'code_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in (
                    Path(__file__), DIRECTORY/'gradient/core.py', DIRECTORY/'gradient/cumulative_adaptive_mixing.py',
                    ROOT/'socialjax/environments/common_harvest/harvest_open.py')}}
    write_json(args.output/'metadata.json', metadata)
    reports, positives = [], []
    for estimator, seed, path in sources:
        report, positive = calibrate_source(path, args.output/f'{estimator}_seed{seed}', cfg, args,
            collect_train, collect_validation, collect_calibration, critic, fit_epoch, predict)
        report.update(estimator=estimator, training_seed=seed)
        reports.append(report)
        positives.append(positive)
    pooled = np.concatenate(positives)
    result = {'method': 'pooled median of strictly positive pre-action mean(C+V)-(C+V)',
              'H': float(np.median(pooled)), 'positive_gap_count': int(pooled.size),
              'metadata': metadata, 'sources': reports,
              'limitations': ['Individual critics were fitted after actor training, not jointly with actors.',
                             'H is a calibration scale, not a tuned optimum or a fairness guarantee.']}
    write_json(args.output/'calibration.json', result)
    print(f"Pooled positive-gap median H={result['H']:.12g} from {len(pooled)} samples", flush=True)


if __name__ == '__main__':
    main()
