import unittest

from . import require_local_diagnostics
require_local_diagnostics()

import numpy as np
from scipy.stats import spearmanr

from ..diagnostics.test_cleanup_angle_hypothesis import (
    cluster_mean, episode_rank_correlations, longest_run, measure_events,
    prefix_variables, role_exchanges,
)


class CleanupAngleHypothesisTests(unittest.TestCase):
    def test_behavior_selected_exchange_has_correct_angle_transfer(self):
        cleaning = np.array([[[20, 0], [18, 1], [0, 16], [1, 19]]])
        angle = np.array([[[120, 30], [120, 30], [40, 130], [40, 130]]])
        events = role_exchanges(cleaning, span=2)
        record, = measure_events(angle, events, span=2)
        self.assertEqual(record['leaving_change'], -80)
        self.assertEqual(record['entering_change'], 100)
        self.assertEqual(record['transfer'], 180)
        self.assertEqual(record['strict_ID_reversal'], 1)
        self.assertEqual(record['both_expected_directions'], 1)
        # Changing angle must not change which event the behavior selects.
        self.assertEqual(role_exchanges(cleaning, span=2), events)
        self.assertEqual(measure_events(180-angle, events, 2)[0]['transfer'], -180)

    def test_prefix_scores_do_not_read_suffix_angles_rewards_or_cleaning(self):
        angle = np.arange(24, dtype=float).reshape(1, 6, 4)
        rewards = np.ones_like(angle)
        cleaning = np.ones_like(angle)
        first, outcome = prefix_variables(angle, rewards, cleaning, 3)
        altered = [x.copy() for x in (angle, rewards, cleaning)]
        for x in altered:
            x[:, 3:, 0] = 999
        second, changed = prefix_variables(*altered, 3)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        np.testing.assert_array_equal(outcome['early_gap'], changed['early_gap'])
        np.testing.assert_array_equal(outcome['early_cleaning'], changed['early_cleaning'])
        self.assertFalse(np.array_equal(outcome['late_gap'], changed['late_gap']))

    def test_longest_run_resets_and_distinguishes_fragmentation(self):
        high = np.array([[[1, 1], [1, 0], [0, 1], [1, 0], [0, 1]]], bool)
        np.testing.assert_array_equal(longest_run(high), [[2, 1]])
        np.testing.assert_array_equal(longest_run(np.ones_like(high)), [[5, 5]])
        np.testing.assert_array_equal(longest_run(np.zeros_like(high)), [[0, 0]])

    def test_native_gae_and_normalization_do_not_read_suffix_rewards(self):
        import jax
        import jax.numpy as jnp
        from ..diagnostics.analyze_saved_cleanup_critics import native_advantages, normalized_minibatches
        rewards = jnp.arange(32, dtype=jnp.float32).reshape(8, 2, 2)
        values = jnp.arange(48, dtype=jnp.float32).reshape(8, 2, 3)
        done = jnp.zeros((8, 2), bool).at[-1].set(True)
        first = native_advantages(rewards, done, values, 2, .99, .95)
        # The state value at boundary 4 is available at the end of the prefix.
        second = native_advantages(rewards.at[4:].set(999), done,
                                   values.at[5:].set(-999), 2, .99, .95)
        np.testing.assert_array_equal(first[:4], second[:4])
        key = jax.random.PRNGKey(1)
        np.testing.assert_array_equal(normalized_minibatches(first, 2, 2, key)[:4],
                                      normalized_minibatches(second, 2, 2, key)[:4])

    def test_rank_controls_remove_exactly_explained_scores(self):
        x = np.array([[2, 1, 3, 3, 7, 5, 6.]])
        y = np.array([[1, 3, 5, 7, 2, 6, 4.]])
        self.assertAlmostEqual(episode_rank_correlations(x, y)[0], spearmanr(x[0], y[0]).statistic)
        self.assertTrue(np.isnan(episode_rank_correlations(x, y, (x,))[0]))
        self.assertTrue(np.isnan(episode_rank_correlations(np.ones_like(x), y)[0]))

    def test_cluster_bootstrap_keeps_events_within_batch_together(self):
        result = cluster_mean([0, 2, 10], [0, 0, 1], group_size=2)
        self.assertEqual(result['mean'], 4)
        self.assertEqual(result['batches'], 1)
        self.assertIsNone(result['interval95'])
        self.assertEqual(result['episode_interval95'], [1, 10])
        self.assertEqual(result['observations'], 3)


if __name__ == '__main__':
    unittest.main()
