"""Actor-only transfer into a fresh FCGrad training state."""

import hashlib
import inspect
from collections.abc import Mapping
from pathlib import Path
import pickle

from flax import serialization
from flax.training.train_state import TrainState
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf


def checkpoint_config(config):
    """Resolve pre-fix Cleanup metadata without changing a saved payload."""
    if config.get("ENV_NAME") != "clean_up":
        return config
    return {**config, "ENV_KWARGS": {
        **config["ENV_KWARGS"], "observation_version":
        config["ENV_KWARGS"].get("observation_version", "legacy")}}


def validate_source_config(source, target, env):
    """Check policy semantics and environment options, including omitted defaults."""
    for key in ("ENV_NAME", "ACTIVATION"):
        if key not in source or source[key] != target[key]:
            raise ValueError(f"Initial actor config mismatch: {key}")
    if "ENV_KWARGS" not in source:
        raise ValueError("Initial actor config is missing ENV_KWARGS")
    defaults = {name: param.default for name, param in
                inspect.signature(type(env).__init__).parameters.items()
                if param.default is not inspect.Parameter.empty}
    before, after = source["ENV_KWARGS"], target["ENV_KWARGS"]
    keys = before.keys() | after.keys()
    if source["ENV_NAME"] == "clean_up":
        keys = keys | {"observation_version"}
    for key in keys:
        if key == "jit":  # Execution setting, not policy/environment semantics.
            continue
        source_default = "legacy" if key == "observation_version" else defaults.get(key)
        if before.get(key, source_default) != after.get(key, defaults.get(key)):
            raise ValueError(f"Initial actor config mismatch: ENV_KWARGS.{key}")


def initialize_actor(runner, config, env):
    """Load shared actor params; never import source critic or optimizer state.

    Supports the plain params pickles saved by MAE/MAPPO and FCGrad checkpoints.
    A plain pickle cannot identify its activation or training environment: supply
    INIT_ACTOR_CONFIG, or keep a matching config.yaml beside the pickle.
    """
    path = Path(config["INIT_ACTOR_PATH"]).expanduser().resolve()
    data = path.read_bytes()
    saved = pickle.loads(data)
    source_config = {}
    if isinstance(saved, dict) and "state" in saved and "config" in saved:
        params = saved["state"]["actor"]["params"]
        source_config = saved["config"]
        checkpoint_format = "fcgrad_training_checkpoint"
    else:
        params = saved
        checkpoint_format = "plain_actor_params"

    config_path = config.get("INIT_ACTOR_CONFIG")
    if config_path:
        config_path = Path(config_path).expanduser().resolve()
    elif not source_config and (path.parent / "config.yaml").is_file():
        config_path = path.parent / "config.yaml"
    config_hash = None
    if config_path:
        config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
        source_config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if config_path or source_config:
        if not isinstance(source_config, dict):
            raise ValueError("Initial actor config must be a training configuration dictionary")
        validate_source_config(source_config, config, env)

    expected = serialization.to_state_dict(runner.actor.params)
    if not isinstance(params, Mapping):
        raise ValueError("Initial actor must contain one shared actor parameter dictionary")
    actual = serialization.to_state_dict(params)
    expected_flat, actual_flat = flatten_dict(expected), flatten_dict(actual)
    if expected_flat.keys() != actual_flat.keys():
        raise ValueError("Initial actor parameter keys do not match the FCGrad Actor")
    for key, template in expected_flat.items():
        value = np.asarray(actual_flat[key])
        name = "/".join(key)
        if value.shape != template.shape:
            raise ValueError(f"Initial actor parameter shape mismatch: {name}: "
                             f"{value.shape} != {template.shape}")
        if value.dtype != template.dtype or not np.isfinite(value).all():
            raise ValueError(f"Initial actor parameter dtype or finite-value mismatch: {name}")
    params = jax.tree_util.tree_map(
        jnp.asarray, serialization.from_state_dict(runner.actor.params, actual))
    actor = TrainState.create(apply_fn=runner.actor.apply_fn, params=params, tx=runner.actor.tx)
    provenance = {
        "actor_path": str(path), "actor_sha256": hashlib.sha256(data).hexdigest(),
        "format": checkpoint_format,
        "source_config_path": str(config_path) if config_path else None,
        "source_config_sha256": config_hash,
        "source_config_verified": bool(source_config),
        "source_config": source_config,
    }
    return runner._replace(actor=actor), provenance


def evaluation_comparison(experiment, team_return, step, label):
    """Compare like-for-like evaluation seeds and retain Phase 1 accounting."""
    baseline_key = f"baseline_{label}_team_return"
    if step == 0:
        experiment[baseline_key] = float(team_return)
    baseline = experiment.get(baseline_key)
    phase1 = experiment.get("phase1_env_steps")
    return {
        "phase2_env_steps": step,
        "phase1_env_steps": phase1,
        "total_training_env_steps": phase1 + step if phase1 is not None else None,
        "baseline_team_return": baseline,
        "team_return_retention": float(team_return) / baseline
        if baseline is not None and baseline > 0 else None,
        "team_return_change": float(team_return) - baseline if baseline is not None else None,
    }
