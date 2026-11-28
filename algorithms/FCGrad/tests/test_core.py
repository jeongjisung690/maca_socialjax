"""Scientific correctness checks; run with unittest (no pytest dependency)."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from core import actor_advantages, fairness, fcgrad, gae, ppo_agent_gradients, world_state


class LinearActor(nn.Module):
    @nn.compact
    def __call__(self, obs):
        return distrax.Categorical(logits=nn.Dense(3)(obs))


class FCGradTests(unittest.TestCase):
    def test_both_conflict_priorities_and_nonconflict(self):
        u = {"weight": jnp.array([[1., 1.], [1., 1.], [2., 0.]])}
        c = {"weight": jnp.array([[-1., 0.], [-1., 0.], [1., 1.]])}
        direction, info = fcgrad(u, c, jnp.array([0., 3., 0.]), beta=.7)
        # Low agent -> (0,1); high agent -> (-.5,.5); aligned -> (1.3,.7).
        np.testing.assert_allclose(direction["weight"], np.array([.8, 2.2]) / 3, atol=1e-6)
        self.assertAlmostEqual(float(info["conflict_rate"]), 2 / 3, places=6)
        self.assertGreaterEqual(float(info["pair_dot_after_min"]), -1e-6)

    def test_projection_uses_whole_parameter_tree(self):
        u = {"x": jnp.array([[1.]]), "y": jnp.array([[1.]])}
        c = {"x": jnp.array([[-1.]]), "y": jnp.array([[1.]])}
        direction, info = fcgrad(u, c, jnp.array([0.]), beta=.7)
        # Whole dot is zero, so use the non-conflict weighted combination.
        np.testing.assert_allclose(direction["x"], [-.4], atol=1e-6)
        np.testing.assert_allclose(direction["y"], [1.], atol=1e-6)
        self.assertEqual(float(info["conflict_rate"]), 0.)

    def test_zero_and_antiparallel_gradients_are_finite(self):
        u = {"w": jnp.array([[0., 0.], [1., 0.]])}
        c = {"w": jnp.array([[0., 0.], [-1., 0.]])}
        result, _ = fcgrad(u, c, jnp.array([0., 0.]), .7)
        np.testing.assert_array_equal(result["w"], [0., 0.])

    def test_cross_agent_interference_is_observable(self):
        # Each adjusted pair is perpendicular, yet the aggregate harms mean-col.
        u = {"w": jnp.array([[-1., -1.], [-1., -1.]])}
        c = {"w": jnp.array([[1., 0.], [0., 1.]])}
        _, info = fcgrad(u, c, jnp.array([0., 0.]), .7)
        self.assertAlmostEqual(float(info["pair_dot_after_min"]), 0.)
        self.assertLess(float(info["mean_collective_dot_direction"]), 0.)

    def test_gae_stops_at_terminal_and_bootstraps_rollout_boundary(self):
        rewards = jnp.array([[[1.]], [[2.]], [[3.]]])
        values = jnp.zeros_like(rewards)
        done = jnp.array([[False], [True], [False]])
        adv, target = gae(rewards, values, done, jnp.array([[10.]]), .5, 1.)
        np.testing.assert_allclose(adv[:, 0, 0], [2., 2., 8.])
        np.testing.assert_array_equal(adv, target)

    def test_common_advantage_scale_preserves_relative_magnitudes(self):
        advantages = jnp.array([[[1., 4., 2.]], [[2., 8., 3.]]])
        normalized, scale = actor_advantages(advantages)
        np.testing.assert_allclose(normalized[..., 0] * scale, advantages[..., :2])
        np.testing.assert_allclose(normalized[..., 1] * scale,
                                   np.broadcast_to(advantages[..., -1:], (2, 1, 2)))
        self.assertNotAlmostEqual(float(normalized.mean()), 0.)

    def test_episodewise_fairness_does_not_hide_rotating_inequality(self):
        returns = jnp.array([[10., 0.], [0., 10.], [0., 0.]])
        f = fairness(returns)
        np.testing.assert_allclose(f["gini"][:2], [.5, .5])
        np.testing.assert_allclose(f["jain"][:2], [.5, .5])
        self.assertTrue(np.isnan(float(f["gini"][2])))
        self.assertAlmostEqual(float(fairness(returns[:2].mean(axis=0))["gini"]), 0.)

    def test_global_state_agent_channels_are_ordered(self):
        obs = jnp.arange(2 * 3 * 2 * 2 * 2).reshape((2, 3, 2, 2, 2))
        global_obs = world_state(obs)
        for i in range(3):
            np.testing.assert_array_equal(global_obs[..., i * 2:(i + 1) * 2], obs[:, i])

    def test_per_agent_ppo_gradients_match_separate_autodiff(self):
        actor = LinearActor()
        obs = jnp.arange(24, dtype=jnp.float32).reshape((4, 2, 3)) / 24
        params = actor.init(jax.random.PRNGKey(0), obs[:, 0])
        actions = jnp.array([[0, 1], [1, 2], [2, 0], [0, 1]])
        old = actor.apply(params, obs.reshape((8, 3))).log_prob(actions.reshape(-1)).reshape((4, 2))
        advantages = jnp.arange(16, dtype=jnp.float32).reshape((4, 2, 2)) - 5
        u, c = ppo_agent_gradients(actor, params, obs, actions, old, advantages, .2)
        for i in range(2):
            for objective, actual in enumerate((u, c)):
                def score(p):
                    ratio = jnp.exp(actor.apply(p, obs[:, i]).log_prob(actions[:, i]) - old[:, i])
                    return jnp.mean(ratio * advantages[:, i, objective])
                expected = jax.grad(score)(params)
                for got, want in zip(jax.tree_util.tree_leaves(actual),
                                     jax.tree_util.tree_leaves(expected)):
                    np.testing.assert_allclose(got[i], want, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
