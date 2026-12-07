"""Independent formula checks and integration for the isolated revision."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import distrax
from hydra import compose, initialize_config_dir
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from ..gradient.adaptive_revision import (
    grouped_adaptive_revision, protection_levels,
    total_reward_protection,
)
from ..gradient.cumulative_adaptive_mixing import grouped_adaptive_fcgrad
from ..integration import GradientIntegration, conditional_gradients, env_order, validate_config
from .support import DIRECTORY, config, run, same_tree


class RevisionFormulaTests(unittest.TestCase):
    def test_asymmetric_half_saturation_and_frozen_scores(self):
        gaps = jnp.array([-20.4, -10.2, 0., 20.4, 40.8])
        rho = jax.jit(protection_levels)(gaps, 20.4, -10.2)
        np.testing.assert_allclose(rho, [-.8, -.5, 0., .5, .8], atol=1e-7)
        wider = protection_levels(gaps, 40.8, -10.2)
        np.testing.assert_array_equal(wider[:3], rho[:3])
        self.assertLess(float(wider[3]), float(rho[3]))
        np.testing.assert_array_equal(jax.jacrev(lambda x: protection_levels(x, 20.4, -10.2))(gaps), 0.)
        # Separate centering retains small value differences with large prefixes.
        prefix = jnp.full((2, 7), 1e8)
        values = jnp.array([[0., 1., 2., 3., 4., 5., 6.], [1., 1., 1., 1., 1., 1., 1.]])
        actual, _ = total_reward_protection(prefix, values, 20.4, -10.2)
        np.testing.assert_allclose(actual[0], [3., 2., 1., 0., -1., -2., -3.])
        np.testing.assert_array_equal(actual[1], 0.)
        np.testing.assert_array_equal(jax.jacrev(
            lambda x: total_reward_protection(prefix, x, 20.4, -10.2)[1])(values), 0.)
        with self.assertRaises(ValueError):
            total_reward_protection(prefix, values[0], 20.4, -10.2)

    def test_all_branches_against_independent_scalar_formula_and_maximality(self):
        generator = np.random.default_rng(718)
        ind = generator.normal(size=(4, 37, 5)).astype(np.float32)
        col = generator.normal(size=ind.shape).astype(np.float32)
        counts = generator.integers(0, 5, size=ind.shape[:2])
        rho = generator.uniform(-1, 1, size=counts.shape).astype(np.float32)
        # Include exact rho=0 and both signs in conflicts and nonconflicts.
        rho[:, :3] = [0., -.5, .5]
        # Exercise multiple parameter leaves, including a scalar per group.
        tree = lambda x: {'vector': jnp.asarray(x[..., :4].reshape(4, 37, 2, 2)),
                          'scalar': jnp.asarray(x[..., 4])}
        direction, stats = jax.jit(grouped_adaptive_revision)(tree(ind), tree(col), jnp.array(counts), jnp.array(rho))
        expected = np.zeros(5)
        expected_beta = np.zeros_like(rho)
        for i, g in np.ndindex(counts.shape):
            if counts[i, g] == 0:
                continue
            u, c = ind[i, g].astype(float), col[i, g].astype(float)
            b = u @ c
            endpoint = u - b/(c @ c)*c if b < 0 else u
            a, r = u @ endpoint, float(rho[i, g])
            required = r*a if r >= 0 else r*(-b) if b < 0 else 0.
            beta = 1. if b >= required else (a-required)/(a-b)
            adjusted = (1-beta)*endpoint + beta*c
            self.assertGreaterEqual(u @ adjusted-required, -1e-12)
            if beta < 1.:
                larger = beta + (1-beta)/2
                self.assertLess(u @ ((1-larger)*endpoint+larger*c), required)
            expected += counts[i, g]/counts.sum()*adjusted
            expected_beta[i, g] = beta
        np.testing.assert_allclose(stats['beta'], expected_beta, atol=2e-7)
        actual = np.r_[np.asarray(direction['vector']).reshape(-1), direction['scalar']]
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7)
        self.assertGreaterEqual(float(stats['min_local_margin']), -3e-6)

    def test_nonconflict_chooses_collective_even_when_personal_team_dot_is_larger(self):
        u = {'x': jnp.array([[[2., 0.], [2., 0.], [2., 0.], [2., 0.]]])}
        c = {'x': jnp.array([[[1., 0.]]*4])}
        counts = jnp.ones((1, 4))
        rho = jnp.array([[-.5, 0., .5, .75]])
        direction, stats = grouped_adaptive_revision(u, c, counts, rho)
        np.testing.assert_allclose(stats['beta'], [[1., 1., 1., .5]])
        np.testing.assert_allclose(direction['x'], [1.125, 0.])
        _, legacy = grouped_adaptive_fcgrad(u, c, counts, rho, signed_protection=True)
        np.testing.assert_array_equal(legacy['_cumulative_beta'], 0.)

    def test_conflict_matches_legacy_for_identical_rho(self):
        u = {'x': jnp.array([[[1., 1.]]*5])}
        c = {'x': jnp.array([[[-1., 0.]]*5])}
        rho = jnp.array([[-1., -.5, 0., .5, 1.]])
        counts = jnp.ones_like(rho)
        actual, stats = grouped_adaptive_revision(u, c, counts, rho)
        expected, legacy = grouped_adaptive_fcgrad(u, c, counts, rho, signed_protection=True)
        same_tree(self, actual, expected, exact=False)
        np.testing.assert_allclose(stats['beta'], legacy['_cumulative_beta'], atol=1e-7)
        # rho=0 chooses d0, whose personal directional derivative is zero.
        np.testing.assert_allclose(stats['beta'], [[1., .75, .5, .25, 0.]])
        np.testing.assert_allclose(stats['min_local_margin'], 0., atol=1e-7)

    def test_degenerate_ties_empty_groups_and_tiny_nonzero_projection(self):
        u = {'x': jnp.array([[[0., 0.], [1., 0.], [1., 0.], [1., 0.], [9., 9.]]])}
        c = {'x': jnp.array([[[1., 0.], [0., 0.], [-1., 0.], [1., 0.], [9., 9.]]])}
        counts = jnp.array([[1, 1, 1, 1, 0]])
        rho = jnp.array([[.5, .5, 0., 0., .5]])
        direction, stats = jax.jit(grouped_adaptive_revision)(u, c, counts, rho)
        np.testing.assert_allclose(stats['beta'], [[1., .5, 0., 1., 0.]])
        np.testing.assert_allclose(direction['x'], [.625, 0.])
        empty, metrics = grouped_adaptive_revision(u, c, counts*0, rho)
        np.testing.assert_array_equal(empty['x'], 0.)
        for leaf in jax.tree_util.tree_leaves(metrics):
            self.assertTrue(np.isfinite(leaf).all())
        # A nonzero norm below the old epsilon still uses an orthogonal endpoint.
        tiny_u = {'x': jnp.array([[[1e-8, 1e-8]]])}
        tiny_c = {'x': jnp.array([[[-1e-8, 0.]]])}
        tiny, metrics = grouped_adaptive_revision(tiny_u, tiny_c, jnp.ones((1, 1)), jnp.zeros((1, 1)))
        np.testing.assert_allclose(tiny['x']/1e-8, [-.5, .5], atol=1e-7)
        np.testing.assert_allclose(metrics['beta'], .5, atol=1e-7)

    def test_shared_pooling_can_break_local_protection_and_is_reported(self):
        u = {'x': jnp.array([[[1., 0.]], [[-1., 0.]]])}
        c = {'x': jnp.array([[[1., 0.]], [[-2., 0.]]])}
        _, stats = grouped_adaptive_revision(u, c, jnp.ones((2, 1)), jnp.ones((2, 1)))
        np.testing.assert_array_equal(stats['local_violation'], False)
        self.assertTrue(bool(stats['shared_violation'][0, 0]))


class RevisionIntegrationTests(unittest.TestCase):
    def test_configs_have_separate_identity_and_only_intended_changes(self):
        with initialize_config_dir(config_dir=str(DIRECTORY/'config'), version_base=None):
            for scenario in ('clean_up', 'harvest_common_open'):
                for estimator in ('mappo', 'mae'):
                    name = f'{scenario}/{estimator}_adaptive'
                    legacy = OmegaConf.to_container(compose(config_name=name), resolve=True)
                    revised = OmegaConf.to_container(compose(config_name=name+'_revision'), resolve=True)
                    validate_config(revised)
                    self.assertEqual(revised['ADAPTIVE_REVISION_H_POSITIVE'], 2*legacy['FCGRAD_RHO_H'])
                    self.assertEqual(revised['ADAPTIVE_REVISION_H_NEGATIVE'], -legacy['FCGRAD_RHO_H'])
                    for key in ('OUTPUT_DIR', 'CHECKPOINT_DIR'):
                        self.assertNotEqual(revised[key], legacy[key])
                        self.assertIn('adaptive_revision', revised[key])
                    self.assertEqual(Path(revised['OUTPUT_DIR']).parent.name, scenario)
                    for key in list(legacy):
                        if key.startswith('FCGRAD_') and key != 'FCGRAD_MIX':
                            legacy.pop(key)
                    for key in ('ADAPTIVE_REVISION_H_POSITIVE', 'ADAPTIVE_REVISION_H_NEGATIVE'):
                        revised.pop(key)
                    for cfg in (legacy, revised):
                        for key in ('OUTPUT_DIR', 'CHECKPOINT_DIR', 'GRADIENT_METHOD'):
                            cfg.pop(key)
                    self.assertEqual(revised, legacy)

    def test_invalid_widths_and_legacy_switches_fail(self):
        for key in ('ADAPTIVE_REVISION_H_POSITIVE', 'ADAPTIVE_REVISION_H_NEGATIVE'):
            for value in (0., float('nan'), float('inf'), True, None, '10', -1. if key.endswith('POSITIVE') else 1.):
                cfg = config(method='adaptive_revision')
                cfg[key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    validate_config(cfg)
        for key, value in [('FCGRAD_RHO_MAX', .2), ('FCGRAD_RHO_H', 10.),
                           ('FCGRAD_ADAPTIVE_TIE_BREAK', 'individual'), ('FCGRAD_NEGATIVE_H_COLLECTIVE', True)]:
            cfg = config(method='adaptive_revision')
            cfg[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(cfg)
        cfg = config(method='adaptive')
        cfg['ADAPTIVE_REVISION_H_POSITIVE'] = 20.
        with self.assertRaisesRegex(ValueError, 'require GRADIENT_METHOD=adaptive_revision'):
            validate_config(cfg)

    def test_record_uses_pre_action_scores_resets_terminals_and_freezes_rho(self):
        integration = object.__new__(GradientIntegration)
        integration.config = config(method='adaptive_revision')
        integration.n, integration.e, integration.method = 2, 2, 'adaptive_revision'
        integration.network = SimpleNamespace(apply=lambda p, o: jnp.broadcast_to(p, (o.shape[0], 2)))
        state = SimpleNamespace(params=jnp.array([0., 1.]))
        obs = jnp.zeros((2, 2, 2, 2, 1))
        prefix = jnp.array([[3., 0.], [0., 10.]])
        sample, following = integration.record(state, obs, prefix,
            {'original_rewards': jnp.array([[100., 200.], [3., 4.]])}, jnp.array([True, False]))
        expected_gaps, expected_rho = total_reward_protection(prefix, jnp.broadcast_to(state.params, (2, 2)), 37.4, -18.7)
        np.testing.assert_array_equal(env_order(sample.gap, 2, 2), expected_gaps)
        np.testing.assert_array_equal(env_order(sample.rho, 2, 2), expected_rho)
        np.testing.assert_array_equal(following, [[0., 0.], [3., 14.]])
        trajectory = jax.tree_util.tree_map(lambda x: x[None], sample)
        finished = integration.finish_rollout(state, trajectory, obs)
        np.testing.assert_array_equal(finished.rho, trajectory.rho)

    def test_actor_gradient_selects_revision_and_keeps_delay_and_zero_mix(self):
        integration = object.__new__(GradientIntegration)
        integration.config = config(method='adaptive_revision')
        integration.n, integration.method = 2, 'adaptive_revision'
        actor = SimpleNamespace(apply=lambda p, x: distrax.Categorical(logits=x @ p))
        params = jnp.array([[.1, -.2], [.3, .2]])
        obs = jnp.arange(16, dtype=jnp.float32).reshape(8, 2)/10
        actions = jnp.arange(8) % 2
        adv = jnp.array([-3., 1., 2., 7., -1., .2, -.7, 4.])
        personal = SimpleNamespace(agent=jnp.tile(jnp.arange(2), 4), advantage=adv[::-1],
                                   gap=jnp.tile(jnp.array([1., -1., 0., -2.]), 2),
                                   rho=jnp.tile(jnp.array([.4, -.2, 0., -.3]), 2))
        traj = SimpleNamespace(obs=obs, action=actions, log_prob=actor.apply(params, obs).log_prob(actions), personal=personal)
        u, c, counts, mask = conditional_gradients(actor, params, obs, actions, traj.log_prob,
            personal.advantage, adv, personal.agent, 2, integration.config['CLIP_EPS'], gaps=personal.gap)
        rho = (mask*personal.rho).sum(-1)/jnp.maximum(counts, 1)
        expected, _ = grouped_adaptive_revision(u, c, counts, rho)
        entropy = jax.grad(lambda p: actor.apply(p, obs).entropy().mean())(params)
        expected = -expected-integration.config['ENT_COEF']*entropy
        original = jnp.full_like(params, 17.)
        with patch('algorithms.GradientIntegration.integration.grouped_adaptive_fcgrad', side_effect=AssertionError('legacy solver called')):
            actual, stats = integration.adjust(actor, params, traj, adv, original, None)
        same_tree(self, actual, expected)
        self.assertEqual(float(stats['gradient_adjustment_enabled']), 1.)
        integration.config['GRADIENT_START_ENV_STEPS'] = 100
        delayed, stats = integration.adjust(actor, params, traj, adv, original, None, env_steps=99)
        same_tree(self, delayed, original)
        self.assertEqual(float(stats['gradient_adjustment_enabled']), 0.)
        active, _ = integration.adjust(actor, params, traj, adv, original, None, env_steps=100)
        same_tree(self, active, expected, exact=False)
        integration.config['FCGRAD_MIX'] = 0.
        bypass, _ = integration.adjust(actor, params, traj, adv, original, None, env_steps=100)
        same_tree(self, bypass, original)


class RevisionTrainingTests(unittest.TestCase):
    def test_both_estimators_and_scenarios_complete_real_ppo_updates(self):
        from ..trainers import mae, mappo
        for scenario in ('harvest_common_open', 'clean_up'):
            for estimator, trainer in (('mappo', mappo), ('mae', mae)):
                with self.subTest(scenario=scenario, estimator=estimator):
                    result = run(trainer, config(estimator, 'adaptive_revision', scenario))
                    states = result['runner_state'][0][0]
                    self.assertEqual(int(states[0].step), 6 if estimator == 'mappo' else 8)
                    self.assertEqual(int(states[1].step), 6 if estimator == 'mappo' else 12)
                    self.assertEqual(int(states[2].step), 6 if estimator == 'mappo' else 12)
                    for leaf in jax.tree_util.tree_leaves(tuple(s.params for s in states)):
                        self.assertTrue(np.isfinite(leaf).all())
                    metrics = result['metrics']
                    np.testing.assert_array_equal(metrics['env_step'], [4, 8, 12])
                    self.assertGreater(float(metrics['personal_episode_count'].sum()), 0.)
                    self.assertGreater(float(metrics['gradient_active_groups'][-1]), 0.)
                    self.assertGreaterEqual(float(metrics['gradient_min_local_margin'].min()), -1e-6)
                    self.assertGreater(float(metrics['individual_value_loss'][-1]), 0.)
                    for name in ('gradient_beta_mean', 'gradient_rho_mean', 'gradient_shared_violation_fraction'):
                        self.assertTrue(np.isfinite(metrics[name]).all(), name)
                jax.clear_caches()


if __name__ == '__main__':
    unittest.main()
