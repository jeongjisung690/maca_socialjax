"""Delay adjustment without freezing PPO or restarting any training state."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from .. import mae_cnn_cleanup, mappo_cnn_cleanup
from ..integration import GradientIntegration, empty_metrics, validate_config
from ..run_io import log_metrics
from .support import config, run, same_tree
from .test_objectives import ToyActor


class GradientStartTests(unittest.TestCase):
    def test_before_boundary_is_exact_original_at_boundary_matches_immediate_adjustment(self):
        actor = ToyActor()
        params = {'w': jnp.array([[.3, -.2], [.1, .4]]), 'b': jnp.array([.2, -.1])}
        obs = jnp.arange(16, dtype=jnp.float32).reshape((8, 2))/10
        actions = jnp.arange(8) % 2
        advantages = jnp.array([-3., 1., 2., 7., -1., .2, -.7, 2.])
        traj = SimpleNamespace(obs=obs, action=actions,
            log_prob=actor.apply(params, obs).log_prob(actions),
            personal=SimpleNamespace(advantage=advantages[::-1], agent=jnp.arange(8) % 2,
                                     gap=jnp.tile(jnp.array([1., -1., -1., 1.]), 2),
                                     rho=jnp.tile(jnp.array([.2, -.3, -.1, .4]), 2)))
        def loss(p):
            policy = actor.apply(p, obs)
            normalized = (advantages-advantages.mean())/(advantages.std()+1e-8)
            ratio = jnp.exp(policy.log_prob(actions)-traj.log_prob)
            return -jnp.minimum(ratio*normalized, jnp.clip(ratio, .8, 1.2)*normalized).mean() - .01*policy.entropy().mean()
        original = jax.grad(loss)(params)
        priority = jnp.array([.1, .2])
        for method in ('fcgrad', 'adaptive'):
            integration = object.__new__(GradientIntegration)
            integration.n, integration.method = 2, method
            integration.config = config('mappo', method)
            immediate, expected_stats = integration.adjust(actor, params, traj, advantages, original, priority)
            integration.config['GRADIENT_START_ENV_STEPS'] = 8
            adjust = jax.jit(lambda step: integration.adjust(
                actor, params, traj, advantages, original, priority, env_steps=step))
            for step in (0, 7):
                gradients, stats = adjust(jnp.array(step))
                same_tree(self, gradients, original)
                same_tree(self, stats, empty_metrics())
            for step in (8, 12):
                gradients, stats = adjust(jnp.array(step))
                same_tree(self, gradients, immediate, exact=False)
                same_tree(self, stats, expected_stats, exact=False)
                self.assertEqual(float(stats['gradient_adjustment_enabled']), 1.)
            self.assertGreater(sum(float(jnp.sum((a-b)**2)) for a, b in zip(
                jax.tree_util.tree_leaves(immediate), jax.tree_util.tree_leaves(original))), 1e-10)

    def test_invalid_start_rejected_and_old_configs_supported(self):
        for value in (-1, True, 3.5, float('nan'), None):
            cfg = config()
            cfg['GRADIENT_START_ENV_STEPS'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'GRADIENT_START_ENV_STEPS'):
                validate_config(cfg)
        cfg = config()
        del cfg['GRADIENT_START_ENV_STEPS']
        validate_config(cfg)

    def test_delay_through_budget_matches_collective_full_state_for_all_methods(self):
        for estimator, module in [('mappo', mappo_cnn_cleanup), ('mae', mae_cnn_cleanup)]:
            baseline_cfg = config(estimator)
            baseline_cfg['UPDATE_EPOCHS'] = 1
            baseline = run(module, baseline_cfg)
            for method in ('fcgrad', 'adaptive'):
                cfg = config(estimator, method)
                cfg.update(UPDATE_EPOCHS=1, GRADIENT_START_ENV_STEPS=cfg['TOTAL_TIMESTEPS'])
                for key in ('LR', 'CRITIC_LR', 'INDIVIDUAL_CRITIC_LR'):
                    cfg[key] = baseline_cfg[key]
                with self.subTest(estimator=estimator, method=method):
                    actual = run(module, cfg)
                    old_runner, new_runner = baseline['runner_state'][0], actual['runner_state'][0]
                    for old, new in zip(old_runner[0], new_runner[0]):
                        same_tree(self, (new.params, new.opt_state, new.step),
                                  (old.params, old.opt_state, old.step))
                    same_tree(self, new_runner[1:], old_runner[1:])
                    same_tree(self, actual['runner_state'][1:], baseline['runner_state'][1:])
                    np.testing.assert_array_equal(actual['metrics']['gradient_adjustment_enabled'], 0.)
            jax.clear_caches()

    def test_all_methods_activate_and_keep_optimizer_counts_across_rollout_phases(self):
        for estimator, module in [('mappo', mappo_cnn_cleanup), ('mae', mae_cnn_cleanup)]:
            for method in ('fcgrad', 'adaptive'):
                cfg = config(estimator, method)
                # E2*T4 -> E4*T2; 8 transitions per rollout, actual live resize.
                cfg.update(NUM_ENVS=4, INITIAL_NUM_ENVS=2, INITIAL_NUM_STEPS=4,
                           NUM_STEPS_SWITCH_ENV_STEPS=8, TOTAL_TIMESTEPS=24,
                           UPDATE_EPOCHS=1, GRADIENT_START_ENV_STEPS=9)
                # A nonaligned threshold rounds up to 16 consumed env steps.
                with self.subTest(estimator=estimator, method=method):
                    actual = run(module, cfg)
                    metrics = actual['metrics']
                    np.testing.assert_array_equal(metrics['gradient_adjustment_enabled'], [0, 0, 1])
                    np.testing.assert_array_equal(metrics['rollout_start_env_step'], [0, 8, 16])
                    np.testing.assert_array_equal(metrics['env_step'], [8, 16, 24])
                    np.testing.assert_array_equal(metrics['rollout_num_envs'], [2, 4, 4])
                    states = actual['runner_state'][0][0]
                    self.assertEqual(int(states[0].step), 3 if estimator == 'mappo' else 4)
                    self.assertEqual(int(states[1].step), 3 if estimator == 'mappo' else 6)
                    self.assertEqual(int(states[2].step), 3 if estimator == 'mappo' else 6)
                    self.assertGreater(float(metrics['individual_value_loss'][0]), 0.)
                    self.assertGreater(float(metrics['gradient_active_groups'][-1]), 0.)
                jax.clear_caches()

    def test_boundary_logs_include_last_bypass_and_first_adjusted_rollouts(self):
        for switch, start, expected in [(0, 9, [1, 3, 4, 8]),
                                         (16, 17, [1, 2, 3, 4, 8]),
                                         (16, 8, [1, 2, 3, 8])]:
            cfg = config('mappo', 'adaptive')
            cfg.update(INITIAL_NUM_STEPS=4, NUM_STEPS_SWITCH_ENV_STEPS=switch,
                       NUM_UPDATES=8, LOG_INTERVAL_UPDATES=100, WRITE_METRICS=True,
                       GRADIENT_START_ENV_STEPS=start)
            with TemporaryDirectory() as directory:
                cfg['OUTPUT_DIR'] = directory
                for step in range(1, 9):
                    log_metrics(cfg, {'update_steps': step, 'env_step': step*4})
                rows = [json.loads(line) for line in (Path(directory)/'training.jsonl').read_text().splitlines()]
            self.assertEqual([row['update_steps'] for row in rows], expected)


if __name__ == '__main__':
    unittest.main()
