"""Verify calibration accounting, strict-positive pooling, and critic fitting."""

import unittest

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax
import socialjax

from ..calibrate_rho import (
    check_episodes, discounted_returns, make_collector, make_fit_epoch,
    make_predict, positive_summary, prediction_metrics,
)
from ..gradient.core import IndividualCritic
from ..trainers.mappo import Actor


class CalibrationTests(unittest.TestCase):
    def tearDown(self):
        jax.clear_caches()

    def test_discounted_targets_include_terminal_reward_and_cut_reset(self):
        reward = jnp.array([[[1., 2.]], [[3., 4.]], [[100., 200.]]])
        done = jnp.array([[False], [True], [True]])
        expected = np.array([[[2.5, 4.]], [[3., 4.]], [[100., 200.]]])
        np.testing.assert_array_equal(discounted_returns(reward, done, .5), expected)

    def test_median_pools_raw_positive_samples_excluding_zero_and_negative(self):
        # Per-source medians averaged together would give a different answer.
        gaps = np.concatenate(([-10., 0., 1., 3., 5.], [101.]))
        result = positive_summary(gaps)
        self.assertEqual(result['positive_count'], 4)
        self.assertEqual(result['positive_median'], 4.)
        for bad in ([0., -1.], [1., float('nan')]):
            with self.assertRaises(ValueError):
                positive_summary(bad)

    def test_real_harvest_collection_saves_pre_action_prefix_and_exactly_one_episode(self):
        env = socialjax.make('harvest_common_open', num_agents=2, num_inner_steps=6,
            shared_rewards=True, cnn=True, jit=True, grid_size=(6, 6),
            map_ASCII=['AAAAAA', 'AQAAQA', 'AAAAAA', 'AAAAAA', 'AAAAAA', 'PPPPPP'])
        obs, _ = env.reset(jax.random.PRNGKey(1))
        actor = Actor(env.action_space().n, 'relu')
        params = actor.init(jax.random.PRNGKey(2), obs)
        before = jax.tree_util.tree_map(np.array, params)
        world, prefixes, rewards, dones = make_collector(env, actor, 2, 6)(params, jax.random.PRNGKey(3))
        check_episodes(rewards, dones)
        self.assertEqual(world.shape[:2], (6, 2))
        expected = np.concatenate((np.zeros((1, 2, 2)), np.asarray(rewards).cumsum(axis=0)[:-1]), axis=0)
        np.testing.assert_array_equal(prefixes, expected)
        self.assertGreater(float(rewards.sum()), 0.)
        for left, right in zip(jax.tree_util.tree_leaves(before), jax.tree_util.tree_leaves(params)):
            np.testing.assert_array_equal(left, right)
        with self.assertRaises(ValueError):
            check_episodes(rewards, jnp.zeros_like(dones))

    def test_fitted_critic_learns_known_targets_and_batched_prediction_removes_padding(self):
        critic = IndividualCritic(2, 'relu')
        observations = jax.random.normal(jax.random.PRNGKey(5), (12, 4, 4, 2))
        targets = jnp.tile(jnp.array([[1., 3.]]), (12, 1))
        state = TrainState.create(apply_fn=critic.apply,
            params=critic.init(jax.random.PRNGKey(6), observations[:1]), tx=optax.adam(.005))
        predict = make_predict(critic, 5)
        initial = float(jnp.mean((predict(state.params, observations)-targets)**2))
        epoch = make_fit_epoch(critic, 4)
        for i in range(20):
            state, _ = epoch(state, observations, targets, jax.random.PRNGKey(i))
        predictions = predict(state.params, observations)
        self.assertEqual(predictions.shape, targets.shape)
        self.assertLess(float(jnp.mean((predictions-targets)**2)), initial/10)
        self.assertAlmostEqual(prediction_metrics(targets, targets)['relative_explained_variance'], 1.)


if __name__ == '__main__':
    unittest.main()
