"""Exercise a rollout-length change across live episodes and optimizer updates."""

import copy
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from .. import mae_cnn_cleanup, mappo_cnn_cleanup
from ..integration import learning_rate, validate_config
from ..periodic_checkpoint import make_periodic_saver
from ..rollout_schedule import RolloutSchedule, scan_rollouts
from ..run_io import log_metrics
from .support import config, run, same_tree


def switched_config(estimator='mappo', method='collective'):
    cfg = config(estimator, method)
    cfg.update(INITIAL_NUM_STEPS=4, NUM_STEPS_SWITCH_ENV_STEPS=16, TOTAL_TIMESTEPS=24)
    cfg['ENV_KWARGS']['num_inner_steps'] = 5
    return cfg


class RolloutScheduleTests(unittest.TestCase):
    def test_requested_schedule_exact_budget_and_boundary(self):
        cfg = config()
        cfg.update(NUM_ENVS=8, INITIAL_NUM_ENVS=8, INITIAL_NUM_STEPS=100, NUM_STEPS=50,
                   NUM_STEPS_SWITCH_ENV_STEPS=1_500_000, TOTAL_TIMESTEPS=160_000_000)
        schedule = RolloutSchedule.from_config(cfg)
        self.assertEqual(schedule.phases, ((100, 1875), (50, 396250)))
        self.assertEqual(schedule.num_updates, 398125)
        for count, expected in [(0, 0), (1874, 1499200), (1875, 1500000),
                                (1876, 1500400), (398125, 160000000)]:
            self.assertEqual(schedule.env_steps(count), expected)
        np.testing.assert_array_equal(schedule.env_steps(jnp.array([1874, 1875, 1876])),
                                      [1499200, 1500000, 1500400])

    def test_invalid_phase_budgets_and_batch_shapes_fail_before_training(self):
        cases = [({'NUM_STEPS_SWITCH_ENV_STEPS': 9}, 'multiple'),
                 ({'NUM_STEPS_SWITCH_ENV_STEPS': 32}, 'exceed'),
                 ({'NUM_STEPS_SWITCH_ENV_STEPS': True}, 'integer'),
                 ({'NUM_STEPS_SWITCH_ENV_STEPS': 16.0}, 'integer'),
                 ({'INITIAL_NUM_STEPS': 0}, 'INITIAL_NUM_STEPS'),
                 ({'TOTAL_TIMESTEPS': 25}, 'Remaining'),
                 ({'INITIAL_NUM_STEPS': 3, 'NUM_STEPS_SWITCH_ENV_STEPS': 12,
                   'NUM_MINIBATCHES': 4}, 'all IDs together')]
        for changes, message in cases:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                validate_config(dict(switched_config(), **changes))

    def test_disabled_missing_and_single_phase_schedules(self):
        cfg = config()
        cfg.pop('INITIAL_NUM_STEPS', None)
        cfg.pop('INITIAL_NUM_ENVS', None)
        cfg.pop('NUM_STEPS_SWITCH_ENV_STEPS', None)
        self.assertEqual(RolloutSchedule.from_config(cfg).phases, ((2, 3),))
        cfg = switched_config()
        cfg['NUM_STEPS_SWITCH_ENV_STEPS'] = 24
        self.assertEqual(RolloutSchedule.from_config(cfg).phases, ((4, 3),))

    def test_rates_follow_env_steps_and_actor_excludes_warmup_on_either_side(self):
        cfg = switched_config()
        cfg['NUM_UPDATES'] = 4
        steps = cfg['NUM_MINIBATCHES']*cfg['UPDATE_EPOCHS']
        for count, fraction in [(0, 1.), (1, 2/3), (2, 1/3), (3, 1/6), (4, 0.)]:
            self.assertAlmostEqual(float(learning_rate(cfg, count*steps, critic=True)),
                                   cfg['CRITIC_LR']*fraction)
        # A one-rollout warmup consumes 8 env steps; three rollouts consume 20.
        for warmup, fractions in [(1, [1., .5, .25, 0.]), (3, [1., 0.])]:
            for count, fraction in enumerate(fractions):
                self.assertAlmostEqual(float(learning_rate(cfg, count*steps, warmup_updates=warmup)),
                                       cfg['LR']*fraction)
        cfg['ANNEAL_LR'] = False
        self.assertAlmostEqual(float(learning_rate(cfg, 100*steps)), cfg['LR'])

    def test_scan_keeps_rng_and_auxiliary_state_and_zero_length_phases(self):
        cfg = switched_config()
        schedule = RolloutSchedule.from_config(cfg)
        key = jax.random.PRNGKey(12)
        def update(carry, unused, *, num_steps):
            consumed, key, auxiliary = carry
            key, _ = jax.random.split(key)
            return (consumed + num_steps, key, auxiliary + 1), jnp.asarray(num_steps)
        (consumed, actual_key, auxiliary), lengths = scan_rollouts(
            update, (0, key, jnp.array([10., 20.])), schedule)
        for _ in range(4):
            key, _ = jax.random.split(key)
        self.assertEqual(int(consumed), 12)
        np.testing.assert_array_equal(lengths, [4, 4, 2, 2])
        np.testing.assert_array_equal(actual_key, key)
        np.testing.assert_array_equal(auxiliary, [14., 24.])

    def test_checkpoint_names_use_actual_environment_steps(self):
        cfg = switched_config()
        with TemporaryDirectory() as directory:
            cfg.update(CHECKPOINT_DIR=directory, CHECKPOINT_INTERVAL_STEPS=10)
            saver = make_periodic_saver(cfg, 'actor')
            for update in range(1, 5):
                saver(update, {'value': jnp.array([update])})
            files = sorted(Path(directory).glob('*.pkl'))
            self.assertEqual([path.name for path in files], ['actor_step16.pkl', 'actor_step20.pkl'])
            with files[-1].open('rb') as stream:
                np.testing.assert_array_equal(pickle.load(stream)['value'], [3])

    def test_logging_includes_both_sides_of_switch_between_regular_intervals(self):
        cfg = switched_config()
        with TemporaryDirectory() as directory:
            cfg.update(OUTPUT_DIR=directory, WRITE_METRICS=True, LOG_INTERVAL_UPDATES=10, NUM_UPDATES=4)
            for update, steps, env_step in [(1, 4, 8), (2, 4, 16), (3, 2, 20), (4, 2, 24)]:
                log_metrics(cfg, dict(update_steps=update, rollout_num_steps=steps, env_step=env_step))
            records = [json.loads(line) for line in (Path(directory)/'training.jsonl').read_text().splitlines()]
            self.assertEqual([r['env_step'] for r in records], [8, 16, 20, 24])

    def test_all_four_methods_switch_inside_live_episodes_without_resetting_optimizers(self):
        for estimator, module in [('mappo', mappo_cnn_cleanup), ('mae', mae_cnn_cleanup)]:
            for method in ('fcgrad', 'adaptive'):
                with self.subTest(estimator=estimator, method=method):
                    cfg = switched_config(estimator, method)
                    result = run(module, cfg)
                    metrics = result['metrics']
                    np.testing.assert_array_equal(metrics['rollout_num_steps'], [4, 4, 2, 2])
                    np.testing.assert_array_equal(metrics['env_step'], [8, 16, 20, 24])
                    np.testing.assert_array_equal(metrics['update_steps'], [1, 2, 3, 4])
                    np.testing.assert_array_equal(metrics['personal_episode_count'], [0, 2, 2, 0])
                    states = result['runner_state'][0][0]
                    self.assertEqual(int(states[0].step), 12 if estimator == 'mae' else 8)
                    self.assertEqual(int(states[1].step), 16 if estimator == 'mae' else 8)
                    self.assertEqual(int(states[2].step), 16 if estimator == 'mae' else 8)
                    for state in states:
                        # Adam and the schedule counter must also survive the boundary.
                        self.assertEqual(int(state.opt_state[1][0].count), int(state.step))
                        self.assertEqual(int(state.opt_state[1][1].count), int(state.step))
                    critic_fractions = [1., 2/3, 1/3, 1/6] if estimator == 'mae' else [1., 1., 2/3, 2/3]
                    expected_critic = np.array(critic_fractions)*cfg['CRITIC_LR']
                    np.testing.assert_allclose(metrics['critic_learning_rate'], expected_critic, rtol=1e-6)
                    actor_fractions = [0., 1., .5, .25] if estimator == 'mae' else [1., 1., 2/3, 2/3]
                    np.testing.assert_allclose(metrics['actor_learning_rate'],
                                               np.array(actor_fractions)*cfg['LR'], rtol=1e-6)
                    if estimator == 'mae':
                        np.testing.assert_array_equal(metrics['actor_env_step'], [0, 8, 12, 16])
                        np.testing.assert_array_equal(metrics['critic_warmup'], [1, 0, 0, 0])
                jax.clear_caches()

    def test_mae_full_state_at_switch_matches_uninterrupted_long_rollout_training(self):
        cfg = switched_config('mae')
        cfg['ANNEAL_LR'] = False
        fixed = copy.deepcopy(cfg)
        fixed.update(NUM_STEPS=4, NUM_STEPS_SWITCH_ENV_STEPS=0, TOTAL_TIMESTEPS=16)
        expected = run(mae_cnn_cleanup, fixed)['runner_state']
        boundary_states = []
        def observe_scan(update_step, initial, schedule, **kwargs):
            def observe_update(carry, unused, *, num_steps):
                if num_steps == 2:
                    jax.debug.callback(lambda state: boundary_states.append(state), carry, ordered=True)
                return update_step(carry, unused, num_steps=num_steps)
            return scan_rollouts(observe_update, initial, schedule, **kwargs)
        with patch.object(mae_cnn_cleanup, 'scan_rollouts', observe_scan):
            run(mae_cnn_cleanup, cfg)
        self.assertEqual(len(boundary_states), 2)
        # Includes all three networks/Adam states, environment, observations,
        # done flags, RNG, episode prefixes, update count, varmin and CMA state.
        same_tree(self, boundary_states[0], expected)
        jax.clear_caches()


if __name__ == '__main__':
    unittest.main()
