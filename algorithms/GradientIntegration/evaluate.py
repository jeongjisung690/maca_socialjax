"""Same-seed, unshaped episode returns for integration actor checkpoints."""

import argparse
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import socialjax

from .gradient.core import fairness
from .run_io import write_json


def evaluate(actor, params, config, episodes=None, seed=None):
    episodes = int(episodes if episodes is not None else config['TEST_EPISODES'])
    seed = int(seed if seed is not None else config['TEST_SEED'])
    if episodes < 1:
        raise ValueError('episodes must be positive')
    env = socialjax.make(config['ENV_NAME'], **config['ENV_KWARGS'])
    num_agents = env.num_agents

    def evaluation(key):
        key, reset_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
        returns = jnp.zeros((episodes, num_agents))
        cleaning = jnp.zeros_like(returns)
        done_so_far = jnp.zeros((episodes,), bool)

        def step(carry, _):
            obs, state, key, returns, cleaning, done_so_far = carry
            key, action_key, env_key = jax.random.split(key, 3)
            policy = actor.apply(params, obs.reshape((-1, *obs.shape[-3:])))
            actions = policy.sample(seed=action_key).reshape((episodes, num_agents))
            obs, state, _, done, info = jax.vmap(env.step)(
                jax.random.split(env_key, episodes), state,
                [actions[:, agent] for agent in range(num_agents)])
            active = (~done_so_far)[:, None]
            returns = returns + active*info['original_rewards'].reshape(returns.shape)
            if 'clean_action_info' in info:
                cleaning = cleaning + active*info['clean_action_info'].reshape(cleaning.shape)
            done_so_far = done_so_far | done['__all__']
            return (obs, state, key, returns, cleaning, done_so_far), None

        final, _ = jax.lax.scan(step, (obs, state, key, returns, cleaning, done_so_far),
                                None, config['ENV_KWARGS']['num_inner_steps'])
        return final[3], final[4], final[5]

    returns, cleaning, terminated = jax.jit(evaluation)(jax.random.PRNGKey(seed))
    returns, cleaning, terminated = map(np.asarray, (returns, cleaning, terminated))
    if not terminated.all():
        raise RuntimeError('Evaluation did not reach a true episode boundary for every environment')
    metrics = jax.tree_util.tree_map(np.asarray, fairness(jnp.asarray(returns)))
    finite_mean = lambda x: float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else None
    return {
        'seed': seed, 'episodes': episodes,
        'returns': returns,
        **({'cleaning': cleaning} if config['ENV_NAME'] == 'clean_up' else {}),
        'team_return': float(metrics['team_return'].mean()),
        'min_return': float(metrics['min_return'].mean()),
        'jain_given_nonzero': finite_mean(metrics['jain']),
        'gini_given_nonzero': finite_mean(metrics['gini']),
        'nonzero_episode_count': int((~metrics['all_zero']).sum()),
        'all_zero_fraction': float(metrics['all_zero'].mean()),
        'any_zero_fraction': float((returns == 0).any(axis=-1).mean()),
        'zero_agent_fraction': float(metrics['zero_agent_fraction'].mean()),
        'episode_metrics': metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = OmegaConf.to_container(OmegaConf.load(args.run_dir / 'config.yaml'), resolve=True)
    from .trainers.mappo import Actor
    with (args.run_dir / 'actor.pkl').open('rb') as stream:
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(stream))
    result = evaluate(Actor(socialjax.make(config['ENV_NAME'], **config['ENV_KWARGS']).action_space().n,
                            config['ACTIVATION']), params, config, args.episodes, args.seed)
    output = args.output or args.run_dir / 'evaluation_recheck.json'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}; choose --output explicitly')
    write_json(output, result)
    print(f"team_return={result['team_return']}, min_return={result['min_return']}; saved {output}")


if __name__ == '__main__':
    main()

