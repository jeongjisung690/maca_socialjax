import unittest

from . import require_local_diagnostics
require_local_diagnostics()

import numpy as np
import jax
import jax.numpy as jnp

from ..diagnostics.analyze_cleanup_role_exchanges import cluster_interval, role_exchanges
from ..diagnostics.analyze_saved_cleanup_critics import native_advantages, normalized_minibatches


class RoleExchangeTests(unittest.TestCase):
    def test_persistent_reciprocal_exchange_uses_behavior(self):
        cleaning = np.array([[[20, 0], [18, 1], [0, 16], [1, 19]]])
        events = role_exchanges(cleaning, span=2)
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]['boundary'], events[0]['leaving'], events[0]['entering']), (2, 0, 1))

    def test_alternating_leader_noise_is_not_a_sustained_exchange(self):
        cleaning = np.array([[[20, 0], [0, 20], [20, 0], [0, 20], [20, 0], [0, 20]]])
        self.assertEqual(role_exchanges(cleaning, span=2), [])

    def test_fixed_roles_or_all_zero_windows_do_not_create_exchanges(self):
        for episode in ([[20, 0]]*8, [[0, 0]]*8, [[10, 10]]*8):
            self.assertEqual(role_exchanges(np.array([episode])), [])

    def test_resampling_counts_episodes_as_clusters(self):
        rows = [{'episode': 0, 'value': 1.}, {'episode': 0, 'value': 2.}, {'episode': 1, 'value': 3.}]
        result = cluster_interval(rows, 'value', repeats=100)
        self.assertEqual(result['events'], 3)
        self.assertEqual(result['episodes'], 2)
        self.assertEqual(result['mean'], 2.)

    def test_native_rollout_bootstrap_is_not_full_episode_gae(self):
        rewards = jnp.zeros((4, 1, 2))
        done = jnp.array([[False], [False], [False], [True]])
        values = jnp.broadcast_to(jnp.array([0., 0., 10., 10.])[:, None, None], (4, 1, 3))
        actual = native_advantages(rewards, done, values, 2, 1., 1.)
        np.testing.assert_array_equal(actual[:, 0, 0], [10., 10., -10., -10.])

    def test_minibatch_normalization_preserves_native_head_statistics(self):
        adv = jnp.arange(48, dtype=jnp.float32).reshape((4, 4, 3))
        key = jax.random.PRNGKey(3)
        got = normalized_minibatches(adv, 2, 2, key)
        for start in (0, 2):
            order = jax.random.permutation(jax.random.fold_in(key, start), 8).reshape((2, 4))
            selected = np.asarray(got[start:start+2]).reshape((8, 3))[np.asarray(order)]
            np.testing.assert_allclose(selected.mean(1), 0., atol=2e-7)
            np.testing.assert_allclose(selected.std(1), 1., atol=2e-7)


if __name__ == '__main__':
    unittest.main()
