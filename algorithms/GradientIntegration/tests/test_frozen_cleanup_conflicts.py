import unittest

from . import require_local_diagnostics
require_local_diagnostics()

import distrax
import jax
import jax.numpy as jnp
import numpy as np

from ..diagnostics.analyze_frozen_cleanup_conflicts import make_features, make_measure, return_to_go, unique_leader


class ToyActor:
    def apply(self, params, obs):
        return distrax.Categorical(logits=obs.reshape((obs.shape[0], -1)) @ params)


class FrozenConflictTests(unittest.TestCase):
    def test_complete_returns_stop_at_terminal_not_window_boundary(self):
        rewards = jnp.array([[[1., 2.]], [[3., 4.]], [[9., 10.]]])
        done = jnp.array([[False], [True], [True]])
        got = return_to_go(rewards, done, .5)
        np.testing.assert_array_equal(got, [[[2.5, 4.]], [[3., 4.]], [[9., 10.]]])

    def test_shared_team_gradient_identity_and_direct_objective(self):
        actor = ToyActor()
        params = jnp.array([[.2, -.1], [.1, .3]])
        obs = jnp.arange(24, dtype=jnp.float32).reshape((4, 3, 1, 1, 2))/20
        actions = jnp.arange(12).reshape((4, 3)) % 2
        advantage = jnp.array([[1., -2., 3.], [2., 1., -1.], [-1., 3., 2.], [4., -1., 1.]])
        metrics, gradients = make_measure(actor)(params, obs, actions, advantage)
        def objective(p):
            logp = actor.apply(p, obs.reshape((-1, 1, 1, 2))).log_prob(actions.reshape(-1)).reshape((4, 3))
            return (logp*advantage.mean(-1)[:, None]).mean()
        expected = np.asarray(jax.grad(objective)(params)).reshape(-1)
        np.testing.assert_allclose(gradients[1].mean(0), expected, atol=1e-7)
        np.testing.assert_allclose(gradients[2].mean(0), expected, atol=1e-7)
        self.assertLess(float(metrics[-1]), 1e-6)
        # Finite differences independently verify one full individual objective.
        def individual(p):
            logp = actor.apply(p, obs.reshape((-1, 1, 1, 2))).log_prob(actions.reshape(-1)).reshape((4, 3))
            return (logp.mean(-1)*advantage[:, 1]).mean()
        direction = jnp.array([[.3, -.2], [.1, .4]])
        eps = .001
        fd = float((individual(params+eps*direction)-individual(params-eps*direction))/(2*eps))
        self.assertAlmostEqual(fd, float(gradients[2, 1] @ direction.reshape(-1)), places=4)

    def test_no_arbitrary_leader_for_tied_or_absent_cleaning(self):
        self.assertEqual(unique_leader([0, 0, 0]), -1)
        self.assertEqual(unique_leader([2, 2, 1]), -1)
        self.assertEqual(unique_leader([1, 3, 2]), 1)

    def test_separate_collective_advantage_is_used_in_pair_gradient(self):
        actor = ToyActor()
        params = jnp.array([[.2, -.1], [.1, .3]])
        obs = jnp.arange(16, dtype=jnp.float32).reshape((4, 2, 1, 1, 2))/20
        actions = jnp.arange(8).reshape((4, 2)) % 2
        individual = jnp.ones((4, 2))
        team = jnp.array([-2., 3., 1., -1.])
        _, gradients = make_measure(actor)(params, obs, actions, individual, team)
        def objective(p):
            logp = actor.apply(p, obs.reshape((-1, 1, 1, 2))).log_prob(actions.reshape(-1)).reshape((4, 2))
            return (logp*team[:, None]).mean()
        expected = jax.grad(objective)(params).reshape(-1)
        np.testing.assert_allclose(gradients[1].mean(0), expected, atol=1e-7)

    def test_diagnostic_value_features_exclude_current_and_future_outcomes(self):
        class CapturingActor:
            def apply(self, params, obs, **kwargs):
                return None, {'intermediates': {'CNN_0': {'__call__': (obs.reshape((obs.shape[0], -1)),)}}}
        features = make_features(CapturingActor())
        obs = jnp.arange(16, dtype=jnp.float32).reshape((4, 1, 2, 1, 1, 2))
        rewards, cleaning = jnp.ones((4, 1, 2)), jnp.ones((4, 1, 2))
        original = features({}, obs, rewards, cleaning)
        changed = features({}, obs, rewards.at[2:].set(100), cleaning.at[2:].set(100))
        np.testing.assert_array_equal(original[:3], changed[:3])
        self.assertFalse(np.array_equal(original[3], changed[3]))


if __name__ == '__main__':
    unittest.main()
