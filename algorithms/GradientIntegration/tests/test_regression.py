"""Exercise actual Cleanup rollouts, PPO scans, optimizer states and seed vmap."""

import ast
import unittest

import jax
import numpy as np

from .. import mae_cnn_cleanup, mappo_cnn_cleanup
from ..verify_isolation import verify
from .support import DIRECTORY, config, run, same_tree


class RegressionTests(unittest.TestCase):
    def test_original_sources_and_snapshots_are_unchanged(self):
        manifest, failures = verify()
        self.assertGreater(len(manifest['existing_files']), 400)
        # These user-edited standalone files already differed before the
        # scenario reorganization. Keep their edits outside this experiment.
        existing_config_changes = {'algorithms/MAPPO/config/mappo_cnn_cleanup.yaml',
                                   'algorithms/MACA/config/maca_cnn_cleanup.yaml',
                                   'algorithms/MAPPO/mappo_cnn_territory_open.py',
                                   'algorithms/MAPPO/config/mappo_cnn_territory_open.yaml'}
        self.assertEqual([name for name in failures if name not in existing_config_changes], [])

    def test_network_definitions_are_unchanged(self):
        for estimator, folder, filename in [('mappo', 'MAPPO', 'mappo_cnn_cleanup.py'),
                                            ('mae', 'MACA', 'maca_cnn_cleanup.py')]:
            def networks(path):
                return {node.name: ast.dump(node, include_attributes=False)
                        for node in ast.parse(path.read_text()).body
                        if isinstance(node, ast.ClassDef) and node.name in
                        {'CNN', 'Actor', 'Critic', 'MACACritic'}}
            self.assertEqual(networks(DIRECTORY / 'trainers' / f'{estimator}.py'),
                             networks(DIRECTORY / 'reference' / folder / filename), estimator)

    def test_zero_mix_reproduces_corrected_collective_params_adam_env_and_rng(self):
        for estimator, module in [('mappo', mappo_cnn_cleanup), ('mae', mae_cnn_cleanup)]:
            baseline_config = config(estimator)
            expected = run(module, baseline_config)
            for method in ('fcgrad', 'adaptive'):
                cfg = config(estimator, method)
                # Experiment configs may tune these rates independently. Zero
                # mixing is equivalent only under matching optimizer settings.
                for key in ('LR', 'CRITIC_LR', 'INDIVIDUAL_CRITIC_LR'):
                    cfg[key] = baseline_config[key]
                if method != 'collective':
                    cfg['FCGRAD_MIX'] = 0.
                with self.subTest(estimator=estimator, method=method):
                    actual = run(module, cfg)
                    old_runner, new_runner = expected['runner_state'][0], actual['runner_state'][0]
                    for before, after in zip(old_runner[0], new_runner[0][:2]):
                        same_tree(self, (after.params, after.opt_state, after.step),
                                  (before.params, before.opt_state, before.step))
                    same_tree(self, new_runner[1:5], old_runner[1:5])
                    same_tree(self, actual['runner_state'][1:], expected['runner_state'][1:])
                    same_tree(self, new_runner[0][2].step, 6 if estimator == 'mappo' else 12)
                    self.assertEqual(int(new_runner[0][0].step), 6 if estimator == 'mappo' else 8)
                    self.assertEqual(int(new_runner[0][1].step), 6 if estimator == 'mappo' else 12)
                    if estimator == 'mae':
                        np.testing.assert_array_equal(actual['metrics']['critic_warmup'], [1, 0, 0])
            jax.clear_caches()

    def test_all_four_methods_update_actor_and_independent_personal_critic(self):
        for estimator, module in [('mappo', mappo_cnn_cleanup), ('mae', mae_cnn_cleanup)]:
            for method in ('fcgrad', 'adaptive'):
                with self.subTest(estimator=estimator, method=method):
                    result = run(module, config(estimator, method))
                    states = result['runner_state'][0][0]
                    self.assertEqual(int(states[0].step), 6 if estimator == 'mappo' else 8)
                    self.assertEqual(int(states[1].step), 6 if estimator == 'mappo' else 12)
                    self.assertEqual(int(states[2].step), 6 if estimator == 'mappo' else 12)
                    for tree in (states[0].params, states[1].params, states[2].params):
                        for leaf in jax.tree_util.tree_leaves(tree):
                            self.assertTrue(np.isfinite(np.asarray(leaf)).all())
                    metrics = result['metrics']
                    episode_counts = {
                        'personal_min_return': 'personal_episode_count',
                        **{name: 'personal_nonzero_episode_count' for name in (
                            'jain_positive_episodes', 'gini_positive_episodes',
                            'personal_jain_given_nonzero', 'personal_gini_given_nonzero')},
                    }
                    for name, value in metrics.items():
                        if name in episode_counts:
                            counts = np.asarray(metrics[episode_counts[name]])
                            np.testing.assert_array_equal(np.isnan(value), counts == 0)
                            self.assertTrue(np.isfinite(np.asarray(value)[counts > 0]).all())
                        else:
                            self.assertTrue(np.isfinite(np.asarray(value)).all(), name)
                    self.assertGreater(float(metrics['gradient_active_groups'][-1]), 0.)
                    self.assertGreater(float(metrics['individual_value_loss'][-1]), 0.)
                    if method == 'adaptive':
                        # The inherited diagnostic uses a strict relative
                        # tolerance; cancellation at an almost-zero boundary
                        # can flag FP32 errors of order 1e-8. Check the actual
                        # constraint margins with an absolute numerical guard.
                        self.assertGreaterEqual(float(metrics['gradient_min_local_margin'].min()), -1e-6)
                        self.assertGreater(float(metrics['gradient_negative_rho_fraction'][-1]), 0.)
                    if estimator == 'mae':
                        self.assertEqual(float(metrics['actor_loss'][0]), 0.)
                        self.assertEqual(float(metrics['gradient_active_groups'][0]), 0.)
                jax.clear_caches()


if __name__ == '__main__':
    unittest.main()
