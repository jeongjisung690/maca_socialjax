import copy
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
from omegaconf import OmegaConf

DIRECTORY = Path(__file__).resolve().parents[1]


def config(estimator='mappo', method='collective', scenario='clean_up'):
    value = OmegaConf.to_container(OmegaConf.load(DIRECTORY / 'config' / scenario / f'{estimator}_{method}.yaml'),
                                   resolve=True)
    value.update(NUM_ENVS=2, NUM_STEPS=2, TOTAL_TIMESTEPS=12, NUM_MINIBATCHES=2,
                 UPDATE_EPOCHS=2, REQUIRE_GPU=False, WANDB_MODE='disabled', WRITE_METRICS=False,
                 INITIAL_STATE_COUNT=2, INITIAL_NUM_ENVS=2, NUM_STEPS_SWITCH_ENV_STEPS=0,
                 GRADIENT_START_ENV_STEPS=0)
    value['ENV_KWARGS'].update(num_agents=2, num_inner_steps=3)
    if estimator == 'mae':
        value['CRITIC_WARMUP_UPDATES'] = 1
        value['MACA'].update(N_EMBD=4, ZS_DIM=8)
    return value


def run(module, value):
    with patch.object(module.wandb, 'log'), patch.object(module, 'make_periodic_saver',
                                                       return_value=lambda *args: None):
        keys = jax.random.split(jax.random.PRNGKey(value['SEED']), 1)
        result = jax.vmap(module.make_train(copy.deepcopy(value)))(keys)
        jax.block_until_ready(result)
        return jax.tree_util.tree_map(lambda x: x[0], result)


def same_tree(test, actual, expected, *, exact=True):
    left = jax.tree_util.tree_leaves(actual)
    right = jax.tree_util.tree_leaves(expected)
    test.assertEqual(len(left), len(right))
    for a, b in zip(left, right):
        if exact:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-7)

