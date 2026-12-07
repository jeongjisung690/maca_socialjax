"""Distinguish missing episodes from genuine zero returns in metrics and logs."""

import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np

from ..integration import GradientIntegration
from ..run_io import log_metrics


class EpisodeMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load only the two pure functions from the actual existing FCGrad
        # files; importing its training module would load unrelated entrypoints.
        directory = Path(__file__).resolve().parents[2] / 'FCGrad'
        namespace = {'jnp': jnp, 'np': np, 'json': json}
        for filename, name in (('core.py', 'fairness'), ('fcgrad_cnn_cleanup.py', 'masked_mean'),
                               ('fcgrad_cnn_cleanup.py', 'json_value'),
                               ('fcgrad_cnn_cleanup.py', 'append_record'),
                               ('wandb_logging.py', 'log_record')):
            parsed = ast.parse((directory / filename).read_text())
            node = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == name)
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(directory / filename), 'exec'), namespace)
        cls.legacy_fairness = staticmethod(namespace['fairness'])
        cls.legacy_mean = staticmethod(namespace['masked_mean'])
        cls.legacy_append = staticmethod(namespace['append_record'])
        cls.legacy_log = staticmethod(namespace['log_record'])

    def metrics(self, returns, terminal):
        # Inputs use explicit [time, environment, agent] axes; the production
        # buffer stores agent-major flat samples.
        returns = jnp.asarray(returns, jnp.float32)
        terminal = jnp.asarray(terminal, bool)
        _, environments, agents = returns.shape
        flatten = lambda x: x.swapaxes(-1, -2).reshape((x.shape[0], -1))
        sample = SimpleNamespace(
            episode_return=flatten(returns),
            done=flatten(jnp.broadcast_to(terminal[..., None], returns.shape)),
            gap=jnp.zeros((returns.shape[0], environments*agents)),
            rho=jnp.zeros((returns.shape[0], environments*agents)),
        )
        integration = object.__new__(GradientIntegration)
        integration.e, integration.n = environments, agents
        return integration.rollout_metrics(sample)

    def test_only_completed_episodes_contribute_to_mean_of_minimum_returns(self):
        metrics = self.metrics(
            [[[9, 3, 7], [0, 2, 1]], [[0, 1, 2], [6, 8, 4]]],
            [[True, False], [False, True]],
        )
        self.assertEqual(float(metrics['personal_episode_count']), 2.)
        self.assertEqual(float(metrics['personal_min_return']), 3.5)

    def test_missing_episodes_are_nan_but_completed_zero_returns_are_zero(self):
        for done in (False, True):
            with self.subTest(completed=done):
                metrics = self.metrics([[[0, 0, 0]]], [[done]])
                self.assertEqual(float(metrics['personal_episode_count']), float(done))
                if done:
                    self.assertEqual(float(metrics['personal_min_return']), 0.)
                else:
                    self.assertTrue(np.isnan(metrics['personal_min_return']))
                # An all-zero completed episode still has undefined fairness.
                self.assertEqual(float(metrics['personal_nonzero_episode_count']), 0.)
                for name in ('jain_positive_episodes', 'gini_positive_episodes',
                             'personal_jain_given_nonzero', 'personal_gini_given_nonzero'):
                    self.assertTrue(np.isnan(metrics[name]), name)

    def test_fairness_averages_per_episode_and_excludes_zero_or_unfinished_episodes(self):
        metrics = self.metrics(
            [[[0, 0, 9], [0, 0, 0]], [[1, 1, 1], [0, 0, 999]]],
            [[True, True], [True, False]],
        )
        self.assertEqual(float(metrics['personal_episode_count']), 3.)
        self.assertEqual(float(metrics['personal_nonzero_episode_count']), 2.)
        # Each eligible episode has equal weight, irrespective of its return.
        np.testing.assert_allclose(metrics['jain_positive_episodes'], 2/3, atol=1e-7)
        np.testing.assert_allclose(metrics['gini_positive_episodes'], 1/3, atol=1e-7)
        self.assertEqual(float(metrics['personal_jain_given_nonzero']), float(metrics['jain_positive_episodes']))
        self.assertEqual(float(metrics['personal_gini_given_nonzero']), float(metrics['gini_positive_episodes']))

    def test_fairness_matches_existing_fcgrad_functions_exactly(self):
        rng = np.random.default_rng(30)
        returns = rng.integers(0, 20, size=(4, 3, 7)).astype(np.float32)
        returns[0, 0] = 0.
        returns[1, 0] = 0.
        masks = (np.zeros((4, 3), bool), np.ones((4, 3), bool),
                 rng.random((4, 3)) > .5)
        for terminal in masks:
            with self.subTest(completed_count=terminal.sum()):
                metrics = self.metrics(returns, terminal)
                legacy = self.legacy_fairness(jnp.asarray(returns))
                positive = jnp.asarray(terminal) & ~legacy['all_zero']
                np.testing.assert_array_equal(
                    metrics['personal_min_return'],
                    self.legacy_mean(legacy['min_return'], jnp.asarray(terminal)))
                for label in ('jain', 'gini'):
                    expected = self.legacy_mean(legacy[label], positive)
                    np.testing.assert_array_equal(metrics[label + '_positive_episodes'], expected)
                    np.testing.assert_array_equal(metrics['personal_' + label + '_given_nonzero'], expected)

    def test_wandb_omits_missing_statistics_and_jsonl_uses_null_without_converting_real_zero(self):
        with TemporaryDirectory() as directory, patch(
            'algorithms.GradientIntegration.run_io.wandb.log'
        ) as log:
            config = dict(OUTPUT_DIR=directory, WRITE_METRICS=True, LOG_INTERVAL_UPDATES=1,
                          NUM_UPDATES=2, WANDB_MODE='online')
            for update, minimum in ((1, np.nan), (2, 0.)):
                log_metrics(config, dict(update_steps=update, env_step=400*update,
                                          returned_episode_returns=12.5*update,
                                          personal_min_return=minimum,
                                          jain_positive_episodes=np.nan if update == 1 else 1.,
                                          gini_positive_episodes=np.nan if update == 1 else 0.))
            records = [json.loads(line) for line in (Path(directory)/'training.jsonl').read_text().splitlines()]
            self.assertIsNone(records[0]['personal_min_return'])
            self.assertEqual(records[1]['personal_min_return'], 0.)
            self.assertNotIn('train/min_return', log.call_args_list[0].args[0])
            self.assertEqual(log.call_args_list[1].args[0]['train/min_return'], 0.)
            for update, call in enumerate(log.call_args_list, 1):
                payload = call.args[0]
                self.assertNotIn('personal_min_return', payload)
                self.assertEqual(payload['returned_episode_returns'], 12.5*update)
                self.assertEqual(call.kwargs['step'], 400*update)
                self.assertIn('returned_episode_returns', payload)
                if update == 2:
                    self.assertTrue({'train/min_return', 'train/jain_positive_episodes',
                                     'train/gini_positive_episodes'} <= payload.keys())
            for name in ('jain_positive_episodes', 'gini_positive_episodes'):
                self.assertIsNone(records[0][name])
                self.assertNotIn(name, log.call_args_list[0].args[0])
                self.assertNotIn('train/' + name, log.call_args_list[0].args[0])
                self.assertEqual(records[1][name], log.call_args_list[1].args[0]['train/' + name])

    def test_wandb_episode_statistics_match_existing_fcgrad_calculation_and_logging(self):
        cases = (
            ([[[1, 2, 3]]], [[False]]),  # No completed episode: omit all three.
            ([[[0, 0, 0]]], [[True]]),  # Completed zero: log min=0, omit fairness.
            ([[[1, 2, 3], [0, 0, 0]]], [[True, True]]),
        )
        with TemporaryDirectory() as directory, patch(
            'algorithms.GradientIntegration.run_io.wandb.log'
        ) as log:
            config = dict(OUTPUT_DIR=directory, WRITE_METRICS=True, LOG_INTERVAL_UPDATES=1,
                          NUM_UPDATES=len(cases), WANDB_MODE='online')
            for update, (returns, terminal) in enumerate(cases, 1):
                with self.subTest(update=update):
                    metrics = self.metrics(returns, terminal)
                    metrics.update(update_steps=update, env_step=400*update)
                    log_metrics(config, metrics)
                    fairness = self.legacy_fairness(jnp.asarray(returns, jnp.float32))
                    completed = jnp.asarray(terminal)
                    positive = completed & ~fairness['all_zero']
                    legacy_metrics = dict(env_step=400*update,
                        min_return=self.legacy_mean(fairness['min_return'], completed),
                        jain_positive_episodes=self.legacy_mean(fairness['jain'], positive),
                        gini_positive_episodes=self.legacy_mean(fairness['gini'], positive))
                    record = self.legacy_append(Path(directory)/'legacy.jsonl', legacy_metrics)
                    run = SimpleNamespace(log=Mock())
                    self.legacy_log(run, 'train', record, 0)
                    expected = run.log.call_args.args[0]
                    actual = log.call_args.args[0]
                    for name in ('train/min_return', 'train/jain_positive_episodes',
                                 'train/gini_positive_episodes'):
                        self.assertEqual(name in actual, name in expected, name)
                        if name in expected:
                            self.assertEqual(actual[name], expected[name], name)


if __name__ == '__main__':
    unittest.main()
