"""Small real-environment test of warmup, scan carry, termination and resume."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from fcgrad_cnn_cleanup import checkpoint, load_checkpoint, main, make_training


class TrainingTests(unittest.TestCase):
    def test_failed_startup_does_not_save_config(self):
        config = OmegaConf.load(
            Path(__file__).resolve().parents[1] / "config/fcgrad_cnn_cleanup_paper.yaml")
        with tempfile.TemporaryDirectory() as directory:
            config.OUTPUT_DIR = directory
            config.REQUIRE_GPU = False
            with patch("fcgrad_cnn_cleanup.make_training", side_effect=TypeError("startup failed")):
                with self.assertRaisesRegex(TypeError, "startup failed"):
                    main.__wrapped__(config)
            self.assertFalse((Path(directory) / "config.yaml").exists())

    def test_config_only_startup_can_retry_but_training_is_protected(self):
        config = OmegaConf.load(
            Path(__file__).resolve().parents[1] / "config/fcgrad_cnn_cleanup_paper.yaml")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            config.OUTPUT_DIR = directory
            config.REQUIRE_GPU = False
            (output / "config.yaml").write_text("failed_startup: true\n")
            (output / "hydra").mkdir()
            with patch("fcgrad_cnn_cleanup.make_training", side_effect=TypeError("retry attempted")):
                with self.assertRaisesRegex(TypeError, "retry attempted"):
                    main.__wrapped__(config)
            (output / "initial.pkl").write_bytes(b"existing checkpoint")
            with patch("fcgrad_cnn_cleanup.make_training") as factory:
                with self.assertRaisesRegex(ValueError, "OUTPUT_DIR already contains a run"):
                    main.__wrapped__(config)
                factory.assert_not_called()
            self.assertEqual((output / "initial.pkl").read_bytes(), b"existing checkpoint")

    def test_warmup_minibatch_carry_and_exact_resume(self):
        config = OmegaConf.to_container(OmegaConf.load(
            Path(__file__).resolve().parents[1] / "config/fcgrad_cnn_cleanup.yaml"))
        config.update(TOTAL_TIMESTEPS=64, NUM_ENVS=2, NUM_STEPS=8, NUM_MINIBATCHES=2,
                      UPDATE_EPOCHS=2, CRITIC_WARMUP_UPDATES=1, INITIAL_STATE_COUNT=4)
        config["ENV_KWARGS"]["num_inner_steps"] = 16
        _, _, _, initial, _, update = make_training(config)
        warmed, _ = update(initial, jnp.array(0))
        self.assertEqual(int(warmed.actor.step), 0)
        self.assertEqual(int(warmed.critic.step), 4)
        for before, after in zip(jax.tree_util.tree_leaves(initial.actor.params),
                                 jax.tree_util.tree_leaves(warmed.actor.params)):
            np.testing.assert_array_equal(before, after)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pkl"
            checkpoint(path, warmed, 1, config)
            restored, index = load_checkpoint(path, initial, config)
            self.assertEqual(index, 1)
            continued, stats = update(warmed, jnp.array(1))
            resumed, _ = update(restored, jnp.array(index))
            self.assertEqual(int(continued.actor.step), 4)
            self.assertEqual(int(continued.critic.step), 8)
            self.assertEqual(int(stats["episodes"]), 2)
            np.testing.assert_array_equal(continued.episode_lengths, [0, 0])
            for a, b in zip(jax.tree_util.tree_leaves(continued),
                            jax.tree_util.tree_leaves(resumed)):
                np.testing.assert_array_equal(a, b)
            with self.assertRaisesRegex(ValueError, "BETA"):
                load_checkpoint(path, initial, {**config, "BETA": .5})


if __name__ == "__main__":
    unittest.main()
