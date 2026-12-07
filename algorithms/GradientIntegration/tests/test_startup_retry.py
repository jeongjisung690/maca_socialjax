"""Startup boundary, continuous training state, and scoped retry cleanup."""

import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from .. import retry_train
from ..rollout_schedule import RolloutSchedule, scan_rollouts
from ..startup_retry import REJECTED_EXIT_CODE, StartupPolicy
from ..trainers import mappo, mae
from ..train import run as run_training
from ..run_io import log_metrics
from .support import config, run, same_tree


def policy_config(value=None, *, deadline=4, threshold=40.):
    value = config() if value is None else copy.deepcopy(value)
    value.update(WRITE_METRICS=True,
                 STARTUP_RETRY=dict(DEADLINE_ENV_STEPS=deadline, RETURN_THRESHOLD=threshold))
    return value


class StartupGateTests(unittest.TestCase):
    def tearDown(self):
        jax.clear_caches()

    def test_exact_boundary_sticky_acceptance_and_late_hits_do_not_count(self):
        schedule = RolloutSchedule(1, 1, 1, 1, 0, 5)
        for returns, expected_pass, expected_count, first in [
            ([0., 39., 40., 0., 100.], True, 5, 3),
            ([0., 39., 39.9, 40., 100.], False, 3, 0),
            ([40., 0., 0., 0., 0.], True, 5, 1),
            ([float('nan')]*5, False, 3, 0),
        ]:
            values = jnp.asarray(returns)
            def step(state, unused, *, num_steps):
                count, parameter = state
                metric = dict(env_step=count+1, returned_episode_returns=values[count])
                return (count+1, parameter+count+1), metric
            state, metrics = scan_rollouts(step, (jnp.array(0), jnp.array(0)), schedule,
                startup=dict(DEADLINE_ENV_STEPS=3))  # Default threshold is 40.
            self.assertEqual(int(state[0]), expected_count)
            self.assertEqual(int(state[1]), expected_count*(expected_count+1)//2)
            self.assertEqual(bool(metrics['startup_retry_passed'][0]), expected_pass)
            self.assertEqual(int(metrics['startup_retry_first_hit_env_step'][0]), first)
            self.assertEqual(int(metrics['env_step'][0]), expected_count)
            if expected_pass and first == 3:
                self.assertEqual(float(metrics['startup_retry_peak_return'][0]), 40.)

    def test_policy_validates_budget_alignment_and_logging(self):
        self.assertEqual(StartupPolicy(), StartupPolicy(2_000_000, 40.))
        StartupPolicy.from_config(policy_config())
        for changes in [dict(TOTAL_TIMESTEPS=2), dict(WRITE_METRICS=False),
                        dict(STARTUP_RETRY=dict(DEADLINE_ENV_STEPS=3, RETURN_THRESHOLD=40.)),
                        dict(STARTUP_RETRY=dict(DEADLINE_ENV_STEPS=4, RETURN_THRESHOLD=float('nan')))]:
            cfg = policy_config()
            cfg.update(changes)
            with self.assertRaises(ValueError):
                StartupPolicy.from_config(cfg)
        self.assertIsNone(StartupPolicy.from_config(config()))

    def test_phase_expansion_preserves_continuation_and_rejection_does_not_train_later_phase(self):
        schedule = RolloutSchedule(2, 1, 1, 2, 4, 8)
        def step(state, unused, *, num_steps, num_envs):
            counter, values = state
            self.assertEqual(values.shape, (num_envs,))
            return (counter+1, values+num_steps), dict(
                env_step=schedule.env_steps(counter+1), returned_episode_returns=jnp.array(0.))
        def resize(state, size):
            return state[0], jnp.concatenate((state[1], jnp.zeros(size-state[1].shape[0])))
        initial = (jnp.array(0), jnp.zeros(1))
        expected, _ = scan_rollouts(step, initial, schedule, resize_state=resize)
        actual, metrics = scan_rollouts(step, initial, schedule, resize_state=resize,
            startup=dict(DEADLINE_ENV_STEPS=2, RETURN_THRESHOLD=0.))
        same_tree(self, actual, expected)
        self.assertEqual(int(metrics['env_step'][0]), 8)
        rejected, metrics = scan_rollouts(step, initial, schedule, resize_state=resize,
            startup=dict(DEADLINE_ENV_STEPS=2, RETURN_THRESHOLD=40.))
        self.assertEqual(int(rejected[0]), 1)
        self.assertEqual(int(metrics['env_step'][0]), 2)
        self.assertFalse(bool(metrics['startup_retry_passed'][0]))
        rejected, metrics = scan_rollouts(step, initial, schedule, resize_state=resize,
            startup=dict(DEADLINE_ENV_STEPS=6, RETURN_THRESHOLD=40.))
        self.assertEqual(int(rejected[0]), 3)
        self.assertEqual(int(metrics['env_step'][0]), 6)

    def test_all_screening_rollouts_are_logged_before_normal_throttling_resumes(self):
        with TemporaryDirectory() as directory:
            cfg = policy_config(deadline=12)
            cfg.update(OUTPUT_DIR=directory, TOTAL_TIMESTEPS=20, NUM_UPDATES=5, LOG_INTERVAL_UPDATES=100)
            for index in range(1, 6):
                log_metrics(cfg, dict(update_steps=index, env_step=index*4,
                                     returned_episode_returns=40. if index == 2 else 0.))
            rows = [json.loads(line) for line in (Path(directory)/'training.jsonl').read_text().splitlines()]
            self.assertEqual([row['env_step'] for row in rows], [4, 8, 12, 20])
            self.assertEqual(rows[1]['returned_episode_returns'], 40.)

    def test_passed_real_training_preserves_full_runner_state_and_lr_schedule(self):
        for estimator, module in [('mappo', mappo), ('mae', mae)]:
            with self.subTest(estimator=estimator), TemporaryDirectory() as directory:
                base = config(estimator)
                expected = run(module, base)
                gated = policy_config(base, threshold=0.)
                gated['OUTPUT_DIR'] = directory
                actual = run(module, gated)
                same_tree(self, actual['runner_state'], expected['runner_state'], exact=False)
                self.assertEqual(int(actual['metrics']['env_step'][-1]), base['TOTAL_TIMESTEPS'])
                self.assertTrue(bool(actual['metrics']['startup_retry_passed'][-1]))
                self.assertEqual(int(actual['metrics']['startup_retry_first_hit_env_step'][-1]), 4)
                rows = [json.loads(line) for line in (Path(directory)/'training.jsonl').read_text().splitlines()]
                self.assertEqual(rows[0]['env_step'], 4)
            jax.clear_caches()

    def test_rejected_real_training_stops_at_deadline_and_skips_final_save(self):
        for estimator in ('mappo', 'mae'):
            with self.subTest(estimator=estimator), TemporaryDirectory() as directory:
                cfg = policy_config(config(estimator))
                cfg.update(OUTPUT_DIR=str(Path(directory)/'attempt'), RUN_FINAL_EVALUATION=False,
                           LOG_INTERVAL_UPDATES=100)
                output = run_training(cfg)
                status = json.loads((output/'startup_status.json').read_text())
                self.assertEqual(status['status'], 'rejected')
                self.assertEqual(status['env_steps'], 4)
                self.assertIsNone(status['first_hit_env_step'])
                self.assertFalse((output/'actor.pkl').exists())
                self.assertFalse((output/'training_state.pkl').exists())
                rows = [json.loads(line) for line in (output/'training.jsonl').read_text().splitlines()]
                self.assertEqual([row['env_step'] for row in rows], [4])
            jax.clear_caches()


class RetryLauncherTests(unittest.TestCase):
    def make_fake_runner(self, decisions, seen):
        def fake(payload, log):
            cfg = json.loads(payload.read_text())
            seen.append(cfg)
            output = Path(cfg['OUTPUT_DIR'])
            output.mkdir()
            log.write_text('child output\n')
            decision = decisions[len(seen)-1]
            if decision == 'crash':
                return 1
            if decision == 'interrupt':
                raise KeyboardInterrupt()
            rejected = decision == 'rejected'
            status = dict(status=decision, seed=cfg['SEED'], deadline_env_steps=4,
                          return_threshold=40., max_return_before_deadline=39. if rejected else 40.,
                          first_hit_env_step=None if rejected else 4,
                          env_steps=4 if rejected else cfg['TOTAL_TIMESTEPS'])
            (output/'startup_status.json').write_text(json.dumps(status))
            (output/'marker').write_text('owned attempt')
            return REJECTED_EXIT_CODE if rejected else 0
        return fake

    def test_reject_then_accept_same_seed_deletes_only_owned_rejection(self):
        with TemporaryDirectory() as directory:
            original = Path(directory)/'already_existing_run'
            original.mkdir()
            (original/'sentinel').write_text('preserve')
            cfg = policy_config()
            cfg.update(OUTPUT_DIR=str(original), RETRY_MAX_ATTEMPTS=3)
            seen = []
            root = retry_train.run_retries(cfg, attempt_runner=self.make_fake_runner(['rejected', 'passed'], seen))
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual([value['SEED'] for value in seen], [cfg['SEED'], cfg['SEED']])
            self.assertEqual([value['TOTAL_TIMESTEPS'] for value in seen], [12, 12])
            self.assertNotEqual(seen[0]['OUTPUT_DIR'], seen[1]['OUTPUT_DIR'])
            self.assertFalse((root/'attempt_001').exists())
            self.assertFalse((root/'attempt_001.json').exists())
            self.assertFalse((root/'attempt_001.log').exists())
            self.assertTrue((root/'attempt_002/marker').is_file())
            self.assertEqual((original/'sentinel').read_text(), 'preserve')
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(summary['total_env_steps'], 16)
            self.assertEqual(summary['rejected_env_steps'], 4)
            self.assertTrue(summary['attempts'][0]['folder_deleted'])

    def test_crashes_and_interrupts_preserve_files_and_do_not_retry(self):
        for decision, error in [('crash', RuntimeError), ('interrupt', KeyboardInterrupt)]:
            with self.subTest(decision=decision), TemporaryDirectory() as directory:
                cfg = policy_config()
                cfg['OUTPUT_DIR'] = str(Path(directory)/'experiment')
                seen = []
                with self.assertRaises(error):
                    retry_train.run_retries(cfg, attempt_runner=self.make_fake_runner([decision], seen))
                self.assertEqual(len(seen), 1)
                root = Path(seen[0]['OUTPUT_DIR']).parent
                self.assertTrue((root/'attempt_001').is_dir())
                self.assertTrue((root/'attempt_001.log').is_file())
                summary = json.loads((root/'summary.json').read_text())
                self.assertEqual(summary['status'], 'error' if decision == 'crash' else 'interrupted')

    def test_attempt_limit_is_recorded_and_all_rejected_folders_are_removed(self):
        with TemporaryDirectory() as directory:
            cfg = policy_config()
            cfg.update(OUTPUT_DIR=str(Path(directory)/'experiment'), RETRY_MAX_ATTEMPTS=2)
            root = retry_train.run_retries(cfg, attempt_runner=self.make_fake_runner(['rejected']*2, []))
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(summary['status'], 'exhausted')
            self.assertEqual(summary['total_env_steps'], 8)
            self.assertEqual(len(summary['attempts']), 2)
            self.assertFalse((root/'attempt_001').exists())
            self.assertFalse((root/'attempt_002').exists())

    def test_cleanup_rejects_symlinks_and_paths_outside_its_batch(self):
        with TemporaryDirectory() as directory:
            root, other = Path(directory)/'batch', Path(directory)/'other'
            root.mkdir()
            other.mkdir()
            (root/'attempt_001').symlink_to(other, target_is_directory=True)
            with self.assertRaises(RuntimeError):
                retry_train.remove_rejected_attempt(root, root/'attempt_001')
            with self.assertRaises(RuntimeError):
                retry_train.remove_rejected_attempt(root, other)
            self.assertTrue(other.is_dir())

    def test_launcher_import_does_not_initialize_or_import_jax(self):
        subprocess.run([sys.executable, '-c',
                        'import sys; import algorithms.GradientIntegration.retry_train; assert "jax" not in sys.modules'],
                       cwd=retry_train.PROJECT_ROOT, check=True)


if __name__ == '__main__':
    unittest.main()
