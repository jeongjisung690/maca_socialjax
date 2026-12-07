from types import SimpleNamespace
import unittest

import distrax
import jax
import jax.numpy as jnp
import numpy as np

from ..gradient.core import gae, ppo_agent_gradients
from ..gradient.cumulative_adaptive_mixing import (
    grouped_adaptive_fcgrad, signed_individual_lower_bound, total_reward_protection,
)
from ..gradient.state_priority import ppo_group_gradients
from ..integration import (
    GradientIntegration, actor_order, conditional_gradients, env_order,
    validate_config, weighted_pool,
)
from .support import config, same_tree


class ToyActor:
    def apply(self, params, observations):
        return distrax.Categorical(logits=observations @ params['w'] + params['b'])


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.actor = ToyActor()
        self.params = {'w': jnp.array([[.3, -.2], [.1, .4]]), 'b': jnp.array([.2, -.1])}

    def test_global_collective_gradient_survives_uneven_ids_and_empty_groups(self):
        obs = jnp.arange(14, dtype=jnp.float32).reshape((7, 2))/10
        actions = jnp.array([0, 1, 1, 0, 0, 1, 0])
        old = self.actor.apply(self.params, obs).log_prob(actions) + jnp.array([0., .5, -.4, .1, -.2, .5, -.5])
        adv = jnp.array([-3., 1., 2., 7., -1., .2, -.7])
        ids = jnp.array([0, 0, 0, 1, 1, 2, 2])  # ID 3 is absent.
        gap = jnp.array([1., -1., 0., 1., 2., -.5, -.2])
        _, col, counts, _ = conditional_gradients(self.actor, self.params, obs, actions, old,
                                                 adv[::-1], adv, ids, 4, .1, gaps=gap)
        got = weighted_pool(col, counts)

        def original_objective(p):
            ratio = jnp.exp(self.actor.apply(p, obs).log_prob(actions)-old)
            standardized = (adv-adv.mean())/(adv.std()+1e-8)
            return jnp.minimum(ratio*standardized, jnp.clip(ratio, .9, 1.1)*standardized).mean()

        same_tree(self, got, jax.grad(original_objective)(self.params), exact=False)
        np.testing.assert_array_equal(counts, [[1, 2], [2, 0], [0, 2], [0, 0]])
        for leaf in jax.tree_util.tree_leaves(col):
            np.testing.assert_array_equal(leaf[3], 0.)

    def test_balanced_batches_match_existing_fcgrad_personal_and_group_objectives(self):
        obs = jnp.arange(24, dtype=jnp.float32).reshape((4, 3, 2))/10
        action = jnp.arange(12).reshape((4, 3)) % 2
        old = self.actor.apply(self.params, obs).log_prob(action)
        ind = jnp.array([[1., 2., 3.], [-1., 3., .5], [2., 0., 4.], [0., 1., -1.]])
        col = jnp.arange(12, dtype=jnp.float32).reshape((4, 3))*.3
        normalized_ind = (ind-ind.mean(axis=0))/(ind.std(axis=0)+1e-8)
        normalized_col = (col-col.mean())/(col.std()+1e-8)
        both = jnp.stack((normalized_ind, normalized_col), axis=-1)
        ids = jnp.tile(jnp.arange(3), 4)
        args = (self.actor, self.params, obs.reshape((-1, 2)), action.ravel(), old.ravel(),
                ind.ravel(), col.ravel(), ids, 3, .1)
        personal, collective, counts, _ = conditional_gradients(*args)
        reference_u, reference_c = ppo_agent_gradients(self.actor, self.params, obs, action, old, both, .1)
        same_tree(self, jax.tree_util.tree_map(lambda x: x[:, 0], personal), reference_u, exact=False)
        same_tree(self, jax.tree_util.tree_map(lambda x: x[:, 0], collective), reference_c, exact=False)
        gap = jnp.array([[1., -1., 0.], [-1., 2., 1.], [2., 0., -1.], [1., 2., -2.]])
        grouped_u, grouped_c, counts, _ = conditional_gradients(*args, gaps=gap.ravel())
        ref_u, ref_c, ref_counts = ppo_group_gradients(self.actor, self.params, obs, action, old,
                                                      both, gap > 0, .1)
        same_tree(self, grouped_u, ref_u, exact=False)
        same_tree(self, grouped_c, ref_c, exact=False)
        np.testing.assert_array_equal(counts, ref_counts)

    def test_signed_lp_respects_local_constraint_with_negative_protection(self):
        # Both pairs conflict. For u=(1,0), c=(-1,1): A=.5, B=1.
        u = {'x': jnp.array([[[1., 0.], [1., 0.]]])}
        c = {'x': jnp.array([[[-1., 1.], [-1., 1.]]])}
        rho = jnp.array([[.5, -.5]])
        direction, stats = grouped_adaptive_fcgrad(u, c, jnp.array([[2, 1]]), rho,
                                                  signed_protection=True)
        np.testing.assert_allclose(stats['_cumulative_beta'], [[1/6, 2/3]], atol=1e-7)
        np.testing.assert_allclose(stats['_cumulative_lower_bound'], [[.25, -.5]], atol=1e-7)
        self.assertTrue(np.all(np.asarray(stats['_cumulative_pre_margin']) >= -1e-7))
        self.assertTrue(np.isfinite(direction['x']).all())

    def test_score_is_same_environment_pre_action_signed_and_frozen(self):
        prefix = jnp.array([[3., 0.], [0., 10.]])
        values = jnp.array([[0., 1.], [2., 0.]])
        gap, rho = total_reward_protection(prefix, values, 1., .5, signed=True)
        np.testing.assert_allclose(gap, [[-1., 1.], [4., -4.]])
        np.testing.assert_allclose(rho[0], [-.5, .25], atol=1e-7)
        np.testing.assert_array_equal(jax.jacrev(lambda v: total_reward_protection(
            prefix, v, 1., .5, signed=True)[1])(values), 0.)

    def test_strict_negative_gap_partition_preserves_collective_objective(self):
        obs = jnp.arange(18, dtype=jnp.float32).reshape((9, 2))/10
        actions = jnp.arange(9) % 2
        old = self.actor.apply(self.params, obs).log_prob(actions)
        adv = jnp.array([-3., 1., 2., 7., -1., .2, -.7, 4., -2.])
        ids = jnp.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
        gaps = jnp.array([1., -1., 0., -2., 0., 2., -3., 0., 4.])
        args = (self.actor, self.params, obs, actions, old, adv[::-1], adv, ids, 3, .1)
        _, original, original_counts, _ = conditional_gradients(*args, gaps=gaps)
        _, split, counts, mask = conditional_gradients(*args, gaps=gaps, separate_zero_gap=True)
        np.testing.assert_array_equal(counts, [[1, 2, 1], [2, 1, 2], [0, 0, 0]])
        np.testing.assert_array_equal(mask[:, 1].any(axis=0), gaps < 0)
        np.testing.assert_array_equal(mask[:, 2].any(axis=0), gaps == 0)
        same_tree(self, weighted_pool(split, counts), weighted_pool(original, original_counts), exact=False)

    def test_collective_only_bypasses_conflict_and_nonconflict_but_keeps_zero_gap_protection(self):
        # Negative-h group 1 has a conflict for ID 0 and a nonconflict for ID 1.
        # Its nonconflict would choose the personal endpoint without bypassing.
        u = {'x': jnp.array([[[1., 0.], [1., 0.], [1., 0.]],
                             [[1., 0.], [3., 0.], [1., 0.]]])}
        c = {'x': jnp.array([[[-1., 1.], [-1., 1.], [-1., 1.]],
                             [[-1., 1.], [1., 0.], [-1., 1.]]])}
        counts = jnp.array([[2, 1, 1], [1, 3, 0]])
        rho = jnp.array([[.5, -.1, 0.], [.2, -.9, 0.]])
        bypass = jnp.array([[False, True, False], [False, True, False]])
        _, baseline = grouped_adaptive_fcgrad(u, c, counts, rho, signed_protection=True)
        direction, stats = jax.jit(lambda: grouped_adaptive_fcgrad(
            u, c, counts, rho, signed_protection=True, collective_only=bypass))()
        np.testing.assert_array_equal(stats['_cumulative_beta'][:, 1], 1.)
        np.testing.assert_array_equal(stats['_cumulative_beta'][:, 0], baseline['_cumulative_beta'][:, 0])
        self.assertAlmostEqual(float(stats['_cumulative_beta'][0, 2]), 1/3, places=6)
        np.testing.assert_array_equal(stats['_cumulative_beta'][:, 2], baseline['_cumulative_beta'][:, 2])
        self.assertEqual(float(baseline['_cumulative_beta'][1, 1]), 0.)
        np.testing.assert_array_equal(stats['_cumulative_pre_violation'], 0.)
        # Reconstruct the pooled direction independently from the endpoints.
        expected = np.zeros(2)
        for agent in range(2):
            for group in range(3):
                personal, team = np.asarray(u['x'][agent, group]), np.asarray(c['x'][agent, group])
                endpoint = personal.copy()
                if personal @ team < 0:
                    endpoint -= (personal @ team)/(team @ team)*team
                beta = float(baseline['_cumulative_beta'][agent, group])
                adjusted = team if group == 1 else (1-beta)*endpoint+beta*team
                expected += float(counts[agent, group]/counts.sum())*adjusted
        np.testing.assert_allclose(direction['x'], expected, atol=1e-7)

    def test_negative_gap_routing_reaches_actor_gradient_and_preserves_zero_gap(self):
        integration = object.__new__(GradientIntegration)
        integration.config = config('mae', 'adaptive')
        integration.config['FCGRAD_NEGATIVE_H_COLLECTIVE'] = True
        integration.n, integration.method = 2, 'adaptive'
        obs = jnp.arange(16, dtype=jnp.float32).reshape((8, 2))/10
        actions = jnp.arange(8) % 2
        old = self.actor.apply(self.params, obs).log_prob(actions)
        adv = jnp.array([-3., 1., 2., 7., -1., .2, -.7, 4.])
        personal = SimpleNamespace(agent=jnp.tile(jnp.arange(2), 4), advantage=adv[::-1],
                                   gap=-jnp.ones(8), rho=-.1*jnp.ones(8))
        traj = SimpleNamespace(obs=obs, action=actions, log_prob=old, personal=personal)

        def original_loss(p):
            policy = self.actor.apply(p, obs)
            ratio = jnp.exp(policy.log_prob(actions)-old)
            standardized = (adv-adv.mean())/(adv.std()+1e-8)
            surrogate = jnp.minimum(ratio*standardized, jnp.clip(ratio, .9, 1.1)*standardized)
            return -surrogate.mean()-integration.config['ENT_COEF']*policy.entropy().mean()

        actual, stats = integration._adjust(self.actor, self.params, traj, adv, None)
        same_tree(self, actual, jax.grad(original_loss)(self.params), exact=False)
        self.assertEqual(float(stats['gradient_collective_only_fraction']), 1.)
        self.assertEqual(float(stats['gradient_beta_mean']), 1.)
        # Strict h<0 must leave every h=0 sample on the original protection rule.
        personal.gap, personal.rho = jnp.zeros(8), jnp.zeros(8)
        zero, stats = integration._adjust(self.actor, self.params, traj, adv, None)
        self.assertEqual(float(stats['gradient_collective_only_fraction']), 0.)
        integration.config.pop('FCGRAD_NEGATIVE_H_COLLECTIVE')
        original, _ = integration._adjust(self.actor, self.params, traj, adv, None)
        same_tree(self, zero, original, exact=False)
        integration.config['FCGRAD_NEGATIVE_H_COLLECTIVE'] = False
        disabled, _ = integration._adjust(self.actor, self.params, traj, adv, None)
        same_tree(self, disabled, original)

    def test_prefixes_survive_rollouts_and_reset_only_at_true_boundary(self):
        integration = object.__new__(GradientIntegration)
        integration.config = config()
        integration.n, integration.e = 2, 2
        integration.network = SimpleNamespace(apply=lambda p, o: jnp.broadcast_to(p, (o.shape[0], 2)))
        state = SimpleNamespace(params=jnp.array([0., 1.]))
        obs = jnp.zeros((2, 2, 2, 2, 1))
        prefix = jnp.array([[3., 0.], [0., 10.]])
        sample, next_prefix = integration.record(state, obs, prefix,
            {'original_rewards': jnp.array([[1., 2.], [3., 4.]])}, jnp.array([True, False]))
        np.testing.assert_array_equal(next_prefix, [[0., 0.], [3., 14.]])
        np.testing.assert_array_equal(env_order(sample.episode_return, 2, 2), [[4., 2.], [3., 14.]])
        np.testing.assert_array_equal(env_order(sample.done, 2, 2), [[True, True], [False, False]])
        # The score used [3,0] before the action, not [4,2] after its reward.
        np.testing.assert_allclose(env_order(sample.gap, 2, 2)[0], [-1., 1.])
        second, _ = integration.record(state, obs, next_prefix,
            {'original_rewards': jnp.ones((2, 2))}, jnp.array([False, False]))
        trajectory = jax.tree_util.tree_map(lambda a, b: jnp.stack((a, b)), sample, second)
        finished = integration.finish_rollout(state, trajectory, obs)
        expected, _ = gae(env_order(trajectory.reward, 2, 2), env_order(trajectory.value, 2, 2),
                          jnp.array([[True, False], [False, False]]),
                          jnp.broadcast_to(state.params, (2, 2)), .99, .95)
        np.testing.assert_array_equal(env_order(finished.advantage, 2, 2), expected)
        np.testing.assert_array_equal(finished.rho, trajectory.rho)

    def test_configs_reject_silent_estimator_and_signed_mode_changes(self):
        for key, value in [('GRADIENT_METHOD', 'unknown'), ('FCGRAD_RHO_H', 0.),
                           ('FCGRAD_SIGNED_PROTECTION', False), ('NUM_SEEDS', 2)]:
            cfg = config('mae', 'adaptive')
            cfg[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(cfg)
        cfg = config('mae', 'adaptive')
        cfg['MACA']['PSI_TYPE'] = 'fixed'
        with self.assertRaisesRegex(ValueError, 'PSI_TYPE=varmin'):
            validate_config(cfg)
        for value in ('true', 1, None):
            cfg = config('mae', 'adaptive')
            cfg['FCGRAD_NEGATIVE_H_COLLECTIVE'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'must be a boolean'):
                validate_config(cfg)
        cfg = config('mae', 'collective')
        cfg['FCGRAD_NEGATIVE_H_COLLECTIVE'] = True
        with self.assertRaisesRegex(ValueError, 'requires GRADIENT_METHOD=adaptive'):
            validate_config(cfg)


if __name__ == '__main__':
    unittest.main()
