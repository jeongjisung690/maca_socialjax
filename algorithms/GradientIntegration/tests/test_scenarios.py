"""Scenario config isolation and actual Harvest training/evaluation."""

import copy
from pathlib import Path
import unittest

from hydra import compose, initialize_config_dir
import jax
import numpy as np
from omegaconf import OmegaConf
import socialjax

from ..evaluate import evaluate
from ..integration import validate_config
from ..trainers import mae, mappo
from .support import DIRECTORY, config, run


class ScenarioTests(unittest.TestCase):
    def tearDown(self):
        jax.clear_caches()

    def test_all_configs_and_old_cli_aliases(self):
        with initialize_config_dir(config_dir=str(DIRECTORY / 'config'), version_base=None):
            for estimator in ('mappo', 'mae'):
                for method in ('collective', 'fcgrad', 'adaptive'):
                    name = f'{estimator}_{method}'
                    cleanup = OmegaConf.to_container(compose(config_name=f'clean_up/{name}'), resolve=True)
                    legacy = OmegaConf.to_container(compose(config_name=name), resolve=True)
                    self.assertEqual(cleanup, legacy)
                    harvest = OmegaConf.to_container(compose(config_name=f'harvest_common_open/{name}'), resolve=True)
                    for scenario, cfg in [('clean_up', cleanup), ('harvest_common_open', harvest)]:
                        validate_config(cfg)
                        self.assertEqual(cfg['ENV_NAME'], scenario)
                        self.assertEqual(Path(cfg['OUTPUT_DIR']).parent.name, scenario)
                        self.assertEqual(Path(cfg['CHECKPOINT_DIR']).parent, Path(cfg['OUTPUT_DIR']))
                    self.assertNotIn('observation_version', harvest['ENV_KWARGS'])
                    self.assertNotEqual(cleanup['OUTPUT_DIR'], harvest['OUTPUT_DIR'])

    def test_invalid_scenario_options_fail_before_training(self):
        cfg = config(scenario='harvest_common_open')
        cfg['ENV_KWARGS']['observation_version'] = 'corrected'
        with self.assertRaisesRegex(ValueError, 'observation_version'):
            validate_config(cfg)
        cfg = config()
        cfg['ENV_NAME'] = 'territory_open'
        with self.assertRaisesRegex(ValueError, 'ENV_NAME'):
            validate_config(cfg)
        for version in (None, '', 'unknown', True):
            cfg = config()
            cfg['ENV_KWARGS']['observation_version'] = version
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, 'observation_version'):
                validate_config(cfg)
        cfg = config()
        del cfg['ENV_KWARGS']['observation_version']
        with self.assertRaisesRegex(ValueError, 'observation_version'):
            validate_config(cfg)

    def test_cleanup_both_observation_versions_can_be_selected_from_cli(self):
        with initialize_config_dir(config_dir=str(DIRECTORY / 'config'), version_base=None):
            for estimator in ('mappo', 'mae'):
                for method in ('collective', 'fcgrad', 'adaptive', 'adaptive_revision'):
                    for version in ('legacy', 'corrected'):
                        with self.subTest(estimator=estimator, method=method, version=version):
                            cfg = OmegaConf.to_container(compose(
                                config_name=f'clean_up/{estimator}_{method}',
                                overrides=[f'ENV_KWARGS.observation_version={version}']), resolve=True)
                            validate_config(cfg)
                            self.assertEqual(cfg['ENV_KWARGS']['observation_version'], version)

    def test_cleanup_legacy_all_eight_conditions_train_and_evaluate(self):
        for estimator, module in [('mappo', mappo), ('mae', mae)]:
            for method in ('collective', 'fcgrad', 'adaptive', 'adaptive_revision'):
                with self.subTest(estimator=estimator, method=method):
                    cfg = config(estimator, method)
                    cfg['ENV_KWARGS']['observation_version'] = 'legacy'
                    result = run(module, cfg)
                    runner = result['runner_state'][0]
                    # Check the real environment used the legacy counter type.
                    self.assertEqual(runner[1].env_state.agent_invs.dtype, np.dtype('int8'))
                    states = runner[0]
                    self.assertEqual(int(states[0].step), 6 if estimator == 'mappo' else 8)
                    for state in states:
                        self.assertGreater(int(state.step), 0)
                        for leaf in jax.tree_util.tree_leaves(state.params):
                            self.assertTrue(np.isfinite(np.asarray(leaf)).all())
                    metrics = result['metrics']
                    np.testing.assert_array_equal(metrics['env_step'], [4, 8, 12])
                    self.assertGreater(float(metrics['personal_episode_count'].sum()), 0.)
                    self.assertEqual(float(metrics['gradient_adjustment_enabled'][-1]),
                                     float(method != 'collective'))
                    # Exercise evaluation with the same legacy config as training.
                    evaluation = evaluate(module.Actor(9, cfg['ACTIVATION']), states[0].params,
                                          cfg, episodes=2)
                    self.assertEqual(evaluation['returns'].shape, (2, 2))
                    self.assertTrue(np.isfinite(evaluation['returns']).all())
                    print(f'  {estimator}_{method}: legacy training/evaluation passed', flush=True)
                jax.clear_caches()

    def test_negative_h_collective_configs_change_only_routing_and_run_identity(self):
        with initialize_config_dir(config_dir=str(DIRECTORY / 'config'), version_base=None):
            for estimator in ('mae', 'mappo'):
                name = f'harvest_common_open/{estimator}_adaptive'
                original = OmegaConf.to_container(compose(config_name=name), resolve=True)
                variant = OmegaConf.to_container(compose(
                    config_name=name+'_negative_h_collective'), resolve=True)
                validate_config(variant)
                self.assertTrue(variant.pop('FCGRAD_NEGATIVE_H_COLLECTIVE'))
                for key in ('OUTPUT_DIR', 'CHECKPOINT_DIR', 'WANDB_TAGS'):
                    self.assertNotEqual(variant.pop(key), original.pop(key))
                self.assertEqual(variant, original)

    def test_harvest_all_six_conditions_update_and_finish_episodes(self):
        for estimator, module in [('mappo', mappo), ('mae', mae)]:
            for method in ('collective', 'fcgrad', 'adaptive'):
                with self.subTest(estimator=estimator, method=method):
                    cfg = config(estimator, method, 'harvest_common_open')
                    result = run(module, cfg)
                    states = result['runner_state'][0][0]
                    self.assertEqual(int(states[0].step), 6 if estimator == 'mappo' else 8)
                    self.assertEqual(int(states[1].step), 6 if estimator == 'mappo' else 12)
                    self.assertEqual(int(states[2].step), 6 if estimator == 'mappo' else 12)
                    for state in states:
                        for leaf in jax.tree_util.tree_leaves(state.params):
                            self.assertTrue(np.isfinite(np.asarray(leaf)).all())
                    metrics = result['metrics']
                    np.testing.assert_array_equal(metrics['env_step'], [4, 8, 12])
                    self.assertGreater(float(metrics['personal_episode_count'].sum()), 0.)
                    self.assertIn('AppleCount_info', metrics)
                    self.assertNotIn('clean_action_info', metrics)
                    self.assertEqual(float(metrics['gradient_adjustment_enabled'][-1]),
                                     float(method != 'collective'))
                    if method != 'collective':
                        self.assertGreater(float(metrics['gradient_active_groups'][-1]), 0.)
                    self.assertGreater(float(metrics['individual_value_loss'][-1]), 0.)
                jax.clear_caches()

    def test_evaluation_matches_unshared_returns_for_both_scenarios(self):
        # Explicit rollout using the same independent evaluation key stream.
        # Include the terminal action's original reward, but no next episode.
        for scenario in ('clean_up', 'harvest_common_open'):
            with self.subTest(scenario=scenario):
                cfg = config(scenario=scenario)
                cfg.update(TEST_EPISODES=2, TEST_SEED=123)
                if scenario == 'harvest_common_open':
                    # Keep apples near both spawns so reward accounting is
                    # exercised with nonzero returns in a short rollout.
                    cfg['ENV_KWARGS'].update(
                        num_inner_steps=8, grid_size=(6, 6),
                        map_ASCII=['AAAAAA', 'AQAAQA', 'AAAAAA',
                                   'AAAAAA', 'AAAAAA', 'PPPPPP'])
                env = socialjax.make(cfg['ENV_NAME'], **cfg['ENV_KWARGS'])
                actor = mappo.Actor(env.action_space().n, cfg['ACTIVATION'])
                key, reset_key = jax.random.split(jax.random.PRNGKey(123))
                obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, 2))
                params = actor.init(jax.random.PRNGKey(456), obs.reshape((-1, *obs.shape[-3:])))
                expected = np.zeros((2, env.num_agents))
                cleaning = np.zeros_like(expected)
                for _ in range(cfg['ENV_KWARGS']['num_inner_steps']):
                    key, action_key, env_key = jax.random.split(key, 3)
                    policy = actor.apply(params, obs.reshape((-1, *obs.shape[-3:])))
                    actions = policy.sample(seed=action_key).reshape((2, env.num_agents))
                    obs, state, _, done, info = jax.vmap(env.step)(
                        jax.random.split(env_key, 2), state,
                        [actions[:, agent] for agent in range(env.num_agents)])
                    expected += np.asarray(info['original_rewards']).reshape(expected.shape)
                    if scenario == 'clean_up':
                        cleaning += np.asarray(info['clean_action_info']).reshape(expected.shape)
                self.assertTrue(np.asarray(done['__all__']).all())
                result = evaluate(actor, params, copy.deepcopy(cfg))
                np.testing.assert_array_equal(result['returns'], expected)
                self.assertEqual(result['team_return'], float(expected.sum(axis=-1).mean()))
                if scenario == 'clean_up':
                    np.testing.assert_array_equal(result['cleaning'], cleaning)
                else:
                    self.assertNotIn('cleaning', result)
                    self.assertGreater(expected.sum(), 0.)
            jax.clear_caches()


if __name__ == '__main__':
    unittest.main()
