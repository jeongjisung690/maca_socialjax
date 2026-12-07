"""Guard the mean-reward, terminal, batching and optimizer corrections."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState

from .. import mappo_cnn_cleanup, mae_cnn_cleanup
from ..gradient.core import gae
from ..integration import (
    collective_reward, collective_gae, learning_rate,
    paired_minibatch_indices, validate_config,
)
from .support import config, run, same_tree


class TrainingSemanticsTests(unittest.TestCase):
    def test_mappo_minibatches_restart_from_epoch_state_and_keep_only_last_update(self):
        cfg = config('mappo', 'adaptive_revision')
        cfg.update(TOTAL_TIMESTEPS=4, NUM_MINIBATCHES=4)
        recorded = []
        apply_gradients = TrainState.apply_gradients

        def capture_update(state, **kwargs):
            updated = apply_gradients(state, **kwargs)
            # Observe the real compiled loop, including Adam moments/counters.
            before = (state.params, state.opt_state, state.step)
            after = (updated.params, updated.opt_state, updated.step)
            jax.debug.callback(lambda a, b: recorded.append((a, b)), before, after, ordered=True)
            return updated

        with patch.object(TrainState, 'apply_gradients', capture_update):
            result = run(mappo_cnn_cleanup, cfg)
        # Each minibatch updates actor, collective critic and personal critic.
        self.assertEqual(len(recorded), cfg['UPDATE_EPOCHS']*cfg['NUM_MINIBATCHES']*3)
        updates = [recorded[index::3] for index in range(3)]
        for state, history in zip(result['runner_state'][0][0], updates):
            for epoch in range(cfg['UPDATE_EPOCHS']):
                start = epoch*cfg['NUM_MINIBATCHES']
                epoch_state = history[start][0]
                if epoch:
                    same_tree(self, epoch_state, history[start-1][1])
                for before, after in history[start:start+cfg['NUM_MINIBATCHES']]:
                    same_tree(self, before, epoch_state)
                    self.assertEqual(int(before[2]), epoch)
                    self.assertEqual(int(after[2]), epoch+1)
            same_tree(self, (state.params, state.opt_state, state.step), history[-1][1])
            self.assertEqual(int(state.step), 2)
        jax.clear_caches()

    def test_mean_reward_is_independent_of_shared_reward_scale(self):
        raw = jnp.array([[1., 0., 0., 0., 0., 0., 0.], [0., 1., 1., 0., 0., 0., 0.]])
        expected = np.tile([1/7, 2/7], 7)
        np.testing.assert_allclose(collective_reward(raw, 2, 7), expected, rtol=1e-6)
        np.testing.assert_allclose(collective_reward(raw.ravel(), 2, 7), expected, rtol=1e-6)

    def test_gae_cuts_reset_bootstrap_and_keeps_first_new_episode_future(self):
        # Two two-step episodes. The value after the final reset must be ignored.
        personal_rewards = jnp.array([[[0., 0.]], [[1., 3.]], [[2., 4.]], [[3., 5.]]])
        done = jnp.array([[False], [True], [False], [True]])
        personal_adv, personal_targets = gae(personal_rewards, jnp.zeros_like(personal_rewards),
                                            done, jnp.array([[999., 999.]]), 1., 1.)
        rewards = jnp.repeat(personal_rewards.mean(axis=-1), 2, axis=-1)
        trajectory = SimpleNamespace(reward=rewards, value=jnp.zeros_like(rewards),
            global_done=jnp.repeat(done, 2, axis=-1),
            done=jnp.array([[False, False], [False, False], [True, True], [False, False]]))
        adv, targets = collective_gae(trajectory, jnp.array([999., 999.]), 1., 1.)
        expected = np.array([[2., 2.], [2., 2.], [7., 7.], [4., 4.]])
        np.testing.assert_array_equal(targets, expected)
        np.testing.assert_array_equal(adv, expected)
        np.testing.assert_array_equal(targets[:, 0], np.asarray(personal_targets.mean(axis=-1))[:, 0])
        np.testing.assert_array_equal(adv[:, 0], np.asarray(personal_adv.mean(axis=-1))[:, 0])

    def test_paired_batches_match_old_fcgrad_and_gather_correct_observations(self):
        t, e, n, batches = 5, 3, 7, 3
        key = jax.random.PRNGKey(42)
        indices = np.asarray(paired_minibatch_indices(key, t, e, n, batches))
        np.testing.assert_array_equal(np.sort(indices.ravel()), np.arange(t*e*n))
        # Compare to the old FCGrad [time*env, ID] selection, with the same RNG.
        reference_pairs = np.asarray(jax.random.permutation(key, t*e)).reshape((batches, -1))
        env_obs = jnp.arange(t*e*n, dtype=jnp.float32).reshape((t, e, n, 1, 1, 1))
        for mb, pairs in zip(indices, reference_pairs):
            time = mb // (n*e)
            actor = mb % (n*e)
            agent, environment = actor // e, actor % e
            np.testing.assert_array_equal((time*e+environment).reshape((-1, n)),
                                          np.repeat(pairs[:, None], n, axis=1))
            np.testing.assert_array_equal(agent.reshape((-1, n)),
                                          np.tile(np.arange(n), (len(pairs), 1)))
            obs, world = mappo_cnn_cleanup.gather_minibatch_obs(env_obs, jnp.array(mb), n*e, e)
            expected_obs = np.asarray(env_obs).reshape((t*e, n))[pairs].ravel()
            np.testing.assert_array_equal(np.asarray(obs).ravel(), expected_obs)
            np.testing.assert_array_equal(np.asarray(world).reshape((-1, n)),
                np.asarray(env_obs).reshape((t*e, n))[time*e+environment])
            got_t, got_e, got_n = mae_cnn_cleanup.gather_minibatch_env_obs(env_obs, jnp.array(mb), n*e, e)
            np.testing.assert_array_equal(got_t, time)
            np.testing.assert_array_equal(got_e, environment)
            np.testing.assert_array_equal(got_n, agent)

    def test_config_rejects_splitting_agent_groups_and_invalid_critic_lr(self):
        cfg = config()
        cfg.update(NUM_ENVS=1, NUM_STEPS=2, NUM_MINIBATCHES=4)
        with self.assertRaisesRegex(ValueError, 'all IDs together'):
            validate_config(cfg)
        for rate in (None, 0., -1., float('nan'), True):
            cfg = config()
            cfg['CRITIC_LR'] = rate
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, 'CRITIC_LR'):
                validate_config(cfg)

    def test_actor_and_critic_schedules_keep_configured_minibatch_step_count(self):
        for estimator in ('mappo', 'mae'):
            cfg = config(estimator)
            cfg['NUM_UPDATES'] = 400_000
            # Check independent schedules without assuming production configs
            # use the same rates across estimators or scenarios.
            cfg.update(NUM_MINIBATCHES=4, UPDATE_EPOCHS=2, LR=.001, CRITIC_LR=.0005)
            # Keep the standalone MAPPO denominator even though only the last
            # minibatch update survives: its counter advances twice per rollout.
            for critic, rate in ((False, .001), (True, .0005)):
                updates = 399_000 if estimator == 'mae' and not critic else 400_000
                self.assertAlmostEqual(float(learning_rate(cfg, 0, critic=critic, num_updates=updates)), rate)
                self.assertAlmostEqual(float(learning_rate(cfg, updates*4, critic=critic, num_updates=updates)), rate/2)
                self.assertEqual(float(learning_rate(cfg, updates*8, critic=critic, num_updates=updates)), 0.)
                cfg['ANNEAL_LR'] = False
                self.assertAlmostEqual(float(learning_rate(cfg, updates*8, critic=critic)), rate)
                cfg['ANNEAL_LR'] = True

    def test_real_loops_use_mean_rewards_and_actual_done_and_configured_optimizer_rates(self):
        for estimator, module in [('mappo', mappo_cnn_cleanup), ('mae', mae_cnn_cleanup)]:
            captured = []
            make_env, calculate_gae = module.socialjax.make, module.collective_gae

            def environment_with_rewards(*args, **kwargs):
                env = make_env(*args, **kwargs)
                original_step = env.step
                def step(*args):
                    obs, state, reward, done, info = original_step(*args)
                    raw = jnp.arange(1, env.num_agents+1, dtype=jnp.float32)
                    info = dict(info, original_rewards=raw, shaped_rewards=jnp.full(raw.shape, raw.sum()))
                    return obs, state, jnp.full_like(reward, raw.sum()), done, info
                env.step = step
                return env

            def capture_gae(trajectory, last_value, gamma, lam):
                jax.debug.callback(lambda r, d, g: captured.append((np.asarray(r), np.asarray(d), np.asarray(g))),
                                   trajectory.reward, trajectory.done, trajectory.global_done)
                return calculate_gae(trajectory, last_value, gamma, lam)

            cfg = config(estimator)
            # Different from both defaults, so this also verifies config wiring.
            cfg.update(CRITIC_LR=.0003, INDIVIDUAL_CRITIC_LR=.0002)
            with patch.object(module.socialjax, 'make', environment_with_rewards), \
                 patch.object(module, 'collective_gae', capture_gae):
                result = run(module, cfg)
            self.assertTrue(captured)
            terminal_patterns = set()
            for reward, done, global_done in captured:
                np.testing.assert_array_equal(reward, 1.5)
                np.testing.assert_array_equal(done, global_done)
                terminal_patterns.add(tuple(global_done[:, 0].tolist()))
            self.assertEqual(terminal_patterns, {(False, False), (True, False), (False, True)})
            np.testing.assert_array_equal(result['metrics']['collective_reward_mean'], [1.5]*3)
            states = result['runner_state'][0][0]
            for state, rate in zip(states, (.001, .0003, .0002)):
                gradients = jax.tree_util.tree_map(lambda p: jnp.full_like(p, 1e-6), state.params)
                updates, _ = state.tx.update(gradients, state.tx.init(state.params), state.params)
                # First Adam step: mhat=1e-6, vhat=1e-12, epsilon=1e-5.
                for leaf in jax.tree_util.tree_leaves(updates):
                    np.testing.assert_allclose(leaf, -rate/11, rtol=2e-5, atol=1e-9)
            jax.clear_caches()


if __name__ == '__main__':
    unittest.main()
