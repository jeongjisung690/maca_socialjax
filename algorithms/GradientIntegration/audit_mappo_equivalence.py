"""Compare current MAPPO with collective integration under native training settings.

Only the outer scan length is shortened in memory. TOTAL_TIMESTEPS and the
learning-rate schedule retain their configured values. Existing files, W&B
runs, and checkpoints are never written. --trace exposes per-update state and
trajectory data for locating a discrepancy; it changes the compiled outputs.

The integration differs in reward scale, terminals, minibatches and critic
rate; its optimizer carry matches standalone MAPPO again. This historical
comparison no longer establishes equivalence to the unchanged standalone MAPPO.
"""

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import time
import types
from unittest.mock import patch

import jax
import numpy as np
from omegaconf import OmegaConf

from .run_io import write_json


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]


def snapshot(runner):
    actor, critic = runner[0][:2]
    return {
        'actor_params': actor.params, 'actor_adam': actor.opt_state, 'actor_step': actor.step,
        'critic_params': critic.params, 'critic_adam': critic.opt_state, 'critic_step': critic.step,
        'environment': runner[1], 'observations': runner[2], 'dones': runner[3], 'rng': runner[4],
    }


def load_trainer(path, label, updates, trace):
    parsed = ast.parse(path.read_text())
    make = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == 'make_train')
    train = next(n for n in make.body if isinstance(n, ast.FunctionDef) and n.name == 'train')
    scan_index = next(i for i, node in enumerate(train.body) if
        isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and
        ((isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'scan') or
         (isinstance(node.value.func, ast.Name) and node.value.func.id == 'scan_rollouts')))
    scan = train.body[scan_index].value
    assert isinstance(scan.args[0], ast.Name) and scan.args[0].id == '_update_step'
    if isinstance(scan.func, ast.Name):
        # This historical audit deliberately runs a fixed-length shortened scan.
        scan.func = ast.parse('jax.lax.scan', mode='eval').body
        scan.args = [ast.parse("lambda carry, unused: _update_step(carry, unused, num_steps=config['NUM_STEPS'])",
                               mode='eval').body,
                     scan.args[1], ast.Constant(None), ast.Constant(updates)]
        scan.keywords = []
    else:
        scan.args[3] = ast.Constant(updates)
    if trace:
        update = next(n for n in train.body if isinstance(n, ast.FunctionDef) and n.name == '_update_step')
        env_step = next(n for n in update.body if isinstance(n, ast.FunctionDef) and n.name == '_env_step')
        env_step.body[-1].value.elts[1] = ast.Tuple(
            elts=[env_step.body[-1].value.elts[1], ast.Name(id='env_state', ctx=ast.Load())], ctx=ast.Load())
        env_scan = next(n for n in update.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                        and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'scan')
        env_scan.targets[0].elts[1] = ast.Tuple(elts=[
            ast.Name(id='traj_batch', ctx=ast.Store()), ast.Name(id='_audit_environment', ctx=ast.Store())], ctx=ast.Store())
        result = update.body[-1]
        assert isinstance(result, ast.Return) and isinstance(result.value, ast.Tuple)
        result.value.elts[1] = ast.parse("""{
            'metrics': metric, 'state': _audit_snapshot(runner_state),
            'action': traj_batch.action, 'reward': traj_batch.reward,
            'value': traj_batch.value, 'log_prob': traj_batch.log_prob,
            'advantage': advantages, 'target': targets,
            'env_obs': traj_batch.env_obs, 'env_state_after_action': _audit_environment,
        }""", mode='eval').body
        train.body.insert(scan_index, ast.parse('_audit_initial = _audit_snapshot(runner_state)').body[0])
        train.body[-1] = ast.parse("return {'runner_state': runner_state, 'trace': metric, 'initial': _audit_initial}").body[0]
    ast.fix_missing_locations(parsed)
    name = 'algorithms.GradientIntegration._equivalence_' + label
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ('algorithms.GradientIntegration.trainers'
                          if path.parent.name == 'trainers' else 'algorithms.GradientIntegration')
    module._audit_snapshot = snapshot
    sys.modules[name] = module
    checkpoint_path = ROOT / 'algorithms/MAPPO/periodic_checkpoint.py'
    spec = importlib.util.spec_from_file_location(name + '_checkpoint', checkpoint_path)
    checkpoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checkpoint)
    # Restore only this import alias. Restoring the entire sys.modules mapping
    # would remove newly imported Rust extensions that cannot initialize twice.
    previous = sys.modules.get('periodic_checkpoint')
    sys.modules['periodic_checkpoint'] = checkpoint
    try:
        exec(compile(parsed, str(path), 'exec'), module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop('periodic_checkpoint', None)
        else:
            sys.modules['periodic_checkpoint'] = previous
    return module


def difference(actual, expected):
    left = jax.tree_util.tree_leaves(actual)
    right = jax.tree_util.tree_leaves(expected)
    if len(left) != len(right):
        return {'exact': False, 'different_structure': True}
    exact, max_absolute, different, total = True, 0., 0, 0
    first = None
    for index, (a, b) in enumerate(zip(left, right)):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return {'exact': False, 'different_shapes': [list(a.shape), list(b.shape)]}
        matching = (a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind in 'fc' else a == b
        count = int((~matching).sum())
        total += a.size
        different += count
        if count:
            exact = False
            delta = np.abs(a.astype(np.float64)-b.astype(np.float64))
            maximum = float(np.nanmax(delta))
            max_absolute = max(max_absolute, maximum)
            if first is None:
                indices = np.argwhere(~matching)[:8]
                key = jax.tree_util.tree_flatten_with_path(actual)[0][index][0]
                first = {'leaf': index, 'path': jax.tree_util.keystr(key),
                         'shape': list(a.shape), 'max_absolute': maximum,
                         'indices': indices.tolist(),
                         'actual': [float(a[tuple(i)]) for i in indices],
                         'expected': [float(b[tuple(i)]) for i in indices]}
    return {'exact': exact, 'max_absolute': max_absolute, 'different_elements': different,
            'elements': total, 'first_different_leaf': first}


def compare(actual, expected, *, trace=False):
    left, right = snapshot(actual['runner_state'][0]), snapshot(expected['runner_state'][0])
    result = {'final': {key: difference(left[key], right[key]) for key in right}}
    if trace:
        result['initial'] = {key: difference(actual['initial'][key], expected['initial'][key])
                             for key in expected['initial']}
        result['first_different_update'] = {}
        for section in ('state', 'action', 'reward', 'value', 'log_prob', 'advantage', 'target',
                        'env_obs', 'env_state_after_action'):
            a, b = actual['trace'][section], expected['trace'][section]
            if section == 'state':
                entries = a.keys()
            else:
                a, b, entries = {section: a}, {section: b}, [section]
            for key in entries:
                leaves = jax.tree_util.tree_leaves(a[key])
                length = leaves[0].shape[0]
                for index in range(length):
                    info = difference(jax.tree_util.tree_map(lambda x: x[index], a[key]),
                                      jax.tree_util.tree_map(lambda x: x[index], b[key]))
                    if not info['exact']:
                        result['first_different_update'][key] = {'update': index+1, **info}
                        break
    return result


def run_case(module, config):
    records = {}
    def capture(metric):
        records[int(metric['update_steps'])] = {name: np.asarray(value).tolist() for name, value in metric.items()}
    with patch.object(module, 'make_periodic_saver', return_value=lambda *args: None), \
            patch.object(module.wandb, 'log', side_effect=capture):
        context = patch.object(module, 'log_metrics', side_effect=lambda cfg, metric: capture(metric)) \
            if hasattr(module, 'log_metrics') else patch.dict({}, {})
        with context:
            key = jax.random.split(jax.random.PRNGKey(config['SEED']), 1)
            started = time.monotonic()
            result = jax.vmap(module.make_train(copy.deepcopy(config)))(key)
            jax.block_until_ready(result)
            result = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), result)
            print(f'{module.__name__}: {len(records)} updates in {time.monotonic()-started:.2f}s', flush=True)
    return result, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--seed', type=int, default=30)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--repeat-baseline', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.updates < 1 or args.output.exists():
        raise ValueError('Use positive --updates and a fresh --output directory')
    args.output.mkdir(parents=True)
    config = OmegaConf.to_container(OmegaConf.load(DIRECTORY / 'config/clean_up/mappo_collective.yaml'), resolve=True)
    config.update(SEED=args.seed, WANDB_MODE='disabled', WRITE_METRICS=False, NUM_STEPS_SWITCH_ENV_STEPS=0)
    original_path = ROOT / 'algorithms/MAPPO/mappo_cnn_cleanup.py'
    integration_path = DIRECTORY / 'trainers/mappo.py'
    original = load_trainer(original_path, 'original', args.updates, args.trace)
    integrated = load_trainer(integration_path, 'integration', args.updates, args.trace)
    original_config = OmegaConf.to_container(OmegaConf.load(ROOT / 'algorithms/MAPPO/config/mappo_cnn_cleanup.yaml'), resolve=True)
    original_config.update(SEED=args.seed)
    semantic_differences = {key: [value, config.get(key)] for key, value in original_config.items()
                            if value != config.get(key) and key not in {'WANDB_MODE', 'CHECKPOINT_DIR'}}
    report = {'config': config, 'updates_executed': args.updates, 'trace_enabled': args.trace,
              'original_config_differences': semantic_differences,
              'jax_version': jax.__version__, 'devices': [str(device) for device in jax.devices()],
              'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (original_path, integration_path,
                                             ROOT / 'socialjax/environments/cleanup/clean_up.py',
                                             ROOT / 'algorithms/MAPPO/config/mappo_cnn_cleanup.yaml',
                                             DIRECTORY / 'config/clean_up/mappo_collective.yaml')}}
    first, first_records = run_case(original, config)
    second, second_records = run_case(integrated, config)
    report['integration_vs_original'] = compare(second, first, trace=args.trace)
    if args.trace:
        for name, result in [('original', first), ('integration', second)]:
            with (args.output / (name + '_trace.pkl')).open('xb') as stream:
                pickle.dump({key: result[key] for key in ('initial', 'trace')}, stream)
    report['logged_metrics_comparison'] = {}
    for name in ('returned_episode_returns', 'original_rewards', 'returned_episode', 'env_step'):
        a = [second_records[i][name] for i in sorted(first_records)]
        b = [first_records[i][name] for i in sorted(first_records)]
        report['logged_metrics_comparison'][name] = difference(np.asarray(a), np.asarray(b))
    report['raw_original_rewards_sum'] = sum(record['original_rewards'] for record in first_records.values())
    if args.repeat_baseline:
        repeated, _ = run_case(original, config)
        report['original_repeatability'] = compare(repeated, first, trace=args.trace)
    write_json(args.output / 'report.json', report)
    write_json(args.output / 'original_metrics.json', first_records)
    write_json(args.output / 'integration_metrics.json', second_records)
    print(json.dumps(report['integration_vs_original'], indent=2), flush=True)
    print(f'Report: {args.output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
