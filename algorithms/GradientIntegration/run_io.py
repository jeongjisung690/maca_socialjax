"""Outputs belonging exclusively to a new integration experiment."""

import json
from pathlib import Path

import numpy as np
import wandb


def json_value(value):
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    array = np.asarray(value)
    return json_value(array.tolist())


def write_json(path, value):
    Path(path).write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + '\n')


def log_metrics(config, metrics):
    if not config.get('WRITE_METRICS', True):
        return
    step = int(metrics['update_steps'])
    startup = config.get('STARTUP_RETRY')
    screening = startup is not None and int(metrics['env_step']) <= startup.get('DEADLINE_ENV_STEPS', 2_000_000)
    interval = config.get('LOG_INTERVAL_UPDATES', 10)
    switch = config.get('NUM_STEPS_SWITCH_ENV_STEPS', 0)
    initial = config.get('INITIAL_NUM_STEPS', config.get('NUM_STEPS'))
    initial_envs = config.get('INITIAL_NUM_ENVS', config.get('NUM_ENVS'))
    boundary = switch // (initial_envs * initial) if switch else 0
    at_switch = switch and step in (boundary, boundary + 1)
    start = config.get('GRADIENT_START_ENV_STEPS', 0)
    at_gradient_start = False
    if start and config.get('GRADIENT_METHOD') != 'collective' and config.get('FCGRAD_MIX', 1) > 0:
        # Round up to the first rollout whose START has consumed >= start.
        early_size = initial_envs * initial
        later_size = config['NUM_ENVS'] * config['NUM_STEPS']
        gradient_boundary = ((start + early_size - 1) // early_size if switch and start <= switch
                             else boundary + (start-switch + later_size-1) // later_size)
        at_gradient_start = step in (gradient_boundary, gradient_boundary + 1)
    if (step != 1 and step % interval and step != config['NUM_UPDATES']
            and not at_switch and not at_gradient_start and not screening):
        return
    # Every record describes this particular rollout, not the interval since
    # the last record. Episode counts therefore accompany all return statistics.
    record = json_value(metrics)
    with (Path(config['OUTPUT_DIR']) / 'training.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
    if config.get('WANDB_MODE') != 'disabled':
        # FCGrad converts non-finite scalars to JSON null, then omits them
        # from W&B. A rollout without eligible episodes contributes no point.
        payload = {name: value for name, value in record.items() if value is not None}
        if 'personal_min_return' in payload:
            payload['train/min_return'] = payload.pop('personal_min_return')
        for name in ('jain_positive_episodes', 'gini_positive_episodes'):
            if name in payload:
                payload['train/' + name] = payload.pop(name)
        wandb.log(payload, step=int(metrics['env_step']))

