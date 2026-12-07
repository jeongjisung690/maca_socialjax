"""Keep ongoing episodes and all learning state while adding environments."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from .. import mae_cnn_cleanup, mappo_cnn_cleanup
from ..integration import learning_rate, validate_config
from ..rollout_schedule import RolloutSchedule, expand_runner_state, scan_rollouts
from ..run_io import log_metrics
from .support import config, run, same_tree


def expanding_config(estimator='mappo', method='collective'):
    cfg = config(estimator, method)
    cfg.update(INITIAL_NUM_ENVS=1, NUM_ENVS=2, INITIAL_NUM_STEPS=4, NUM_STEPS=2,
               NUM_STEPS_SWITCH_ENV_STEPS=8, TOTAL_TIMESTEPS=16)
    cfg['ENV_KWARGS']['num_inner_steps'] = 5
    return cfg


class EnvironmentSwitchTests(unittest.TestCase):
    def test_requested_schedule_preserves_batch_and_update_frequency(self):
        cfg = config()
        cfg.update(INITIAL_NUM_ENVS=4, NUM_ENVS=8, INITIAL_NUM_STEPS=100, NUM_STEPS=50,
                   NUM_STEPS_SWITCH_ENV_STEPS=1500000, TOTAL_TIMESTEPS=160000000,
                   NUM_MINIBATCHES=4, UPDATE_EPOCHS=2)
        schedule = RolloutSchedule.from_config(cfg)
        self.assertEqual(schedule.environment_phases, ((4, 100, 3750), (8, 50, 396250)))
        self.assertEqual(schedule.num_updates, 400000)
        for envs, length, _ in schedule.environment_phases:
            self.assertEqual(envs*length, 400)
            self.assertEqual(envs*length*7//cfg['NUM_MINIBATCHES'], 700)
        np.testing.assert_array_equal(schedule.env_steps(jnp.array([3749, 3750, 3751, 400000])),
                                      [1499600, 1500000, 1500400, 160000000])
        self.assertEqual(schedule.env_steps(1000), 400000)
        cfg['NUM_UPDATES'] = schedule.num_updates
        for count in [0, 3749, 3750, 3751, 400000]:
            self.assertAlmostEqual(float(learning_rate(cfg, count*8)), cfg['LR']*(1-count/400000))

    def test_invalid_counts_are_rejected_and_disabled_initial_count_is_ignored(self):
        for count in [0, -1, True, 1.5, 3]:
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'INITIAL_NUM_ENVS'):
                validate_config(dict(expanding_config(), INITIAL_NUM_ENVS=count))
        cfg = expanding_config()
        cfg.update(INITIAL_NUM_ENVS=4, NUM_STEPS_SWITCH_ENV_STEPS=0)
        self.assertEqual(RolloutSchedule.from_config(cfg).environment_phases, ((2, 2, 4),))
        cfg = expanding_config()
        cfg['TOTAL_TIMESTEPS'] = 8
        self.assertEqual(RolloutSchedule.from_config(cfg).environment_phases, ((1, 4, 2),))

    def test_expansion_preserves_old_envs_and_agent_major_done_and_uses_distinct_resets(self):
        def reset(key):
            obs = jax.random.uniform(key, (3, 1, 1, 1))
            return obs, {'tag': obs, 'length': jnp.asarray(0)}
        env = SimpleNamespace(num_agents=3, reset=reset)
        obs = jnp.arange(6, dtype=jnp.float32).reshape((2, 3, 1, 1, 1)) + 100
        done = jnp.array([[True, False], [False, True], [True, True]])
        prefix = jnp.arange(6, dtype=jnp.float32).reshape((2, 3)) + 10
        key = jax.random.PRNGKey(32)
        runner = ({'parameters': jnp.array([8., 9.])}, {'tag': obs, 'length': jnp.array([11, 22])},
                  obs, done.ravel(), key, prefix)
        state = (runner, jnp.array(7), jnp.array([.2, .4]), {'sigma': jnp.array(.3)})
        expanded = expand_runner_state(state, 4, env=env)
        actual = expanded[0]
        same_tree(self, actual[0], runner[0])
        same_tree(self, expanded[1:], state[1:])
        same_tree(self, jax.tree_util.tree_map(lambda x: x[:2], actual[1]), runner[1])
        np.testing.assert_array_equal(actual[2][:2], obs)
        np.testing.assert_array_equal(actual[3].reshape((3, 4))[:, :2], done)
        np.testing.assert_array_equal(actual[3].reshape((3, 4))[:, 2:], False)
        np.testing.assert_array_equal(actual[4], key)
        np.testing.assert_array_equal(actual[5][:2], prefix)
        np.testing.assert_array_equal(actual[5][2:], 0.)
        np.testing.assert_array_equal(actual[1]['length'][2:], 0)
        self.assertFalse(np.array_equal(actual[2][2], actual[2][3]))
        self.assertTrue(np.all(np.asarray(actual[2][2:]) < 1))
        same_tree(self, expanded, expand_runner_state(state, 4, env=env))
        self.assertIs(expand_runner_state(state, 2, env=env), state)
        with self.assertRaises(ValueError):
            expand_runner_state(state, 1, env=env)

    def test_scan_expands_between_phases_without_duplicating_old_trajectories(self):
        schedule = RolloutSchedule.from_config(expanding_config())
        boundaries = []
        def update(state, unused, *, num_steps, num_envs):
            self.assertEqual(state.shape, (num_envs,))
            return state+num_steps, {'num_envs': jnp.asarray(num_envs)}
        def resize(state, size):
            boundaries.append(np.asarray(state))
            return jnp.concatenate((state, jnp.zeros(size-state.shape[0], state.dtype)))
        final, metrics = scan_rollouts(update, jnp.zeros(1), schedule, resize_state=resize)
        np.testing.assert_array_equal(final, [12., 4.])
        np.testing.assert_array_equal(boundaries, [[8.]])
        np.testing.assert_array_equal(metrics['num_envs'], [1, 1, 2, 2])
        with self.assertRaisesRegex(ValueError, 'expansion callback'):
            scan_rollouts(update, jnp.zeros(1), schedule)

    def test_logging_uses_initial_count_for_both_sides_of_boundary(self):
        cfg = expanding_config()
        with TemporaryDirectory() as directory:
            cfg.update(OUTPUT_DIR=directory, WRITE_METRICS=True, LOG_INTERVAL_UPDATES=10, NUM_UPDATES=4)
            for index in range(1, 5):
                log_metrics(cfg, dict(update_steps=index, env_step=index*4))
            records = [json.loads(line) for line in (Path(directory)/'training.jsonl').read_text().splitlines()]
            self.assertEqual([r['env_step'] for r in records], [4, 8, 12, 16])

    def test_all_six_methods_expand_inside_episodes_and_keep_optimizer_counters(self):
        for estimator, module in [('mappo', mappo_cnn_cleanup), ('mae', mae_cnn_cleanup)]:
            for method in ['collective', 'fcgrad', 'adaptive']:
                with self.subTest(estimator=estimator, method=method):
                    cfg = expanding_config(estimator, method)
                    result = run(module, cfg)
                    metrics = result['metrics']
                    np.testing.assert_array_equal(metrics['rollout_num_envs'], [1, 1, 2, 2])
                    np.testing.assert_array_equal(metrics['rollout_num_steps'], [4, 4, 2, 2])
                    np.testing.assert_array_equal(metrics['env_step'], [4, 8, 12, 16])
                    # The original environment ends at step 5 and 10; the new
                    # one has only completed 4 steps, so it has not ended yet.
                    np.testing.assert_array_equal(metrics['personal_episode_count'], [0, 1, 1, 0])
                    runner = result['runner_state'][0]
                    self.assertEqual(runner[2].shape[0], 2)
                    self.assertEqual(runner[3].shape, (4,))
                    expected_steps = [12, 16, 16] if estimator == 'mae' else [8, 8, 8]
                    for state, expected in zip(runner[0], expected_steps):
                        self.assertEqual(int(state.step), expected)
                        self.assertEqual(int(state.opt_state[1][0].count), expected)
                        self.assertEqual(int(state.opt_state[1][1].count), expected)
                    critic = [1., .75, .5, .25] if estimator == 'mae' else [1., 1., .75, .75]
                    np.testing.assert_allclose(metrics['critic_learning_rate'],
                                               cfg['CRITIC_LR']*np.array(critic), rtol=1e-6)
                    actor = [0., 1., 2/3, 1/3] if estimator == 'mae' else [1., 1., .75, .75]
                    np.testing.assert_allclose(metrics['actor_learning_rate'], cfg['LR']*np.array(actor), rtol=1e-6)
                    if estimator == 'mae':
                        np.testing.assert_array_equal(metrics['actor_env_step'], [0, 4, 8, 12])
                    print(f'  {estimator}_{method}: expanded and continued', flush=True)
                jax.clear_caches()

    def test_mae_boundary_full_state_matches_four_env_style_training_before_expansion(self):
        cfg = expanding_config('mae')
        cfg['ANNEAL_LR'] = False
        fixed = copy.deepcopy(cfg)
        fixed.update(NUM_ENVS=1, NUM_STEPS=4, NUM_STEPS_SWITCH_ENV_STEPS=0, TOTAL_TIMESTEPS=8)
        expected = run(mae_cnn_cleanup, fixed)['runner_state']
        before, after = [], []
        def observe_expand(state, size, *, env):
            jax.debug.callback(lambda x: before.append(x), state)
            expanded = expand_runner_state(state, size, env=env)
            jax.debug.callback(lambda x: after.append(x), expanded)
            return expanded
        with patch.object(mae_cnn_cleanup, 'expand_runner_state', observe_expand):
            run(mae_cnn_cleanup, cfg)
        self.assertEqual(len(before), 1)
        same_tree(self, before[0], expected)
        same_tree(self, after[0][0][0], before[0][0][0])
        same_tree(self, after[0][1:], before[0][1:])
        same_tree(self, jax.tree_util.tree_map(lambda x: x[:1], after[0][0][1]), before[0][0][1])
        np.testing.assert_array_equal(after[0][0][4], before[0][0][4])
        jax.clear_caches()


if __name__ == '__main__':
    unittest.main()
