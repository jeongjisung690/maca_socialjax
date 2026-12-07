"""Retry integration training in fresh processes, keeping the same seed.

Example (from SocialJax/):
python -m algorithms.GradientIntegration.retry_train --config-name clean_up/mae_adaptive_revision

No existing run is removed. Only rejected attempts created by this launcher
may be deleted, after their outcomes have been saved to summary.json.
"""

import copy
from datetime import datetime
import json
from pathlib import Path
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from zoneinfo import ZoneInfo

import hydra
from omegaconf import OmegaConf

from .startup_retry import REJECTED_EXIT_CODE, StartupPolicy


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def write_summary(root, summary):
    temporary = root / 'summary.json.tmp'
    with temporary.open('w') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(root / 'summary.json')


def launch_attempt(config_path, log_path):
    command = [sys.executable, '-m', 'algorithms.GradientIntegration.retry_attempt', str(config_path)]
    environment = dict(os.environ, PYTHONUNBUFFERED='1')
    with log_path.open('x') as log:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait()
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise


def verified_status(output, returncode, policy, seed, total_steps):
    if returncode not in (0, REJECTED_EXIT_CODE):
        raise RuntimeError(f'Training process exited with code {returncode}')
    status = json.loads((output / 'startup_status.json').read_text())
    if (status['seed'] != seed or status['deadline_env_steps'] != policy.deadline_env_steps
            or status['return_threshold'] != policy.return_threshold):
        raise RuntimeError('Startup status does not match this attempt')
    peak, first = status['max_return_before_deadline'], status['first_hit_env_step']
    if returncode == REJECTED_EXIT_CODE:
        valid = (status['status'] == 'rejected' and status['env_steps'] == policy.deadline_env_steps
                 and first is None and (peak is None or peak < policy.return_threshold))
    else:
        valid = (status['status'] == 'passed' and status['env_steps'] == total_steps
                 and peak is not None and peak >= policy.return_threshold
                 and first is not None and 0 < first <= policy.deadline_env_steps)
    if not valid:
        raise RuntimeError('Inconsistent startup decision; preserving this attempt for inspection')
    return status


def remove_rejected_attempt(root, output):
    # Never follow a replacement symlink or delete an arbitrary configured path.
    if (output.is_symlink() or output.parent.resolve() != root.resolve()
            or not output.name.startswith('attempt_') or not output.is_dir()):
        raise RuntimeError(f'Refusing to remove an unowned attempt directory: {output}')
    shutil.rmtree(output)


def run_retries(config, *, attempt_runner=None):
    config = copy.deepcopy(config)
    attempts = config.pop('RETRY_MAX_ATTEMPTS', 10)
    keep_failed = config.pop('RETRY_KEEP_FAILED', False)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
        raise ValueError('RETRY_MAX_ATTEMPTS must be an integer >= 0 (0 means unlimited)')
    if not isinstance(keep_failed, bool):
        raise ValueError('RETRY_KEEP_FAILED must be boolean')
    if config.get('NUM_SEEDS', 1) != 1:
        raise ValueError('Retries require NUM_SEEDS=1')
    config['WRITE_METRICS'] = True
    config.setdefault('STARTUP_RETRY', StartupPolicy().as_dict())
    policy = StartupPolicy.from_config(config)
    if policy is None:
        raise ValueError('STARTUP_RETRY cannot be null in retry_train')
    config['STARTUP_RETRY'] = policy.as_dict()
    original = Path(config['OUTPUT_DIR']).resolve()
    root = original.with_name(original.name + '_retries_' + uuid.uuid4().hex[:10])
    root.mkdir(parents=True, exist_ok=False)
    (root / 'config.json').write_text(json.dumps(config, indent=2, allow_nan=False)+'\n')
    summary = dict(status='running', created_at=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
                   batch_dir=str(root), original_output_dir=str(original), seed=config['SEED'],
                   startup=policy.as_dict(), max_attempts=attempts, keep_failed=keep_failed,
                   attempts=[], total_env_steps=0, rejected_env_steps=0)
    write_summary(root, summary)
    runner = launch_attempt if attempt_runner is None else attempt_runner
    index = 0
    while attempts == 0 or index < attempts:
        index += 1
        output = root / f'attempt_{index:03d}'
        payload, log = root / f'attempt_{index:03d}.json', root / f'attempt_{index:03d}.log'
        value = copy.deepcopy(config)
        value.update(OUTPUT_DIR=str(output), CHECKPOINT_DIR=str(output / 'checkpoints'),
                     STARTUP_RETRY_ATTEMPT=index, STARTUP_RETRY_BATCH=root.name)
        payload.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
        print(f'Attempt {index}: same seed={value["SEED"]}; log={log}', flush=True)
        start = time.monotonic()
        record = dict(attempt=index, seed=value['SEED'], output_dir=str(output), folder_deleted=False)
        try:
            code = runner(payload, log)
            record.update(verified_status(output, code, policy, value['SEED'], int(value['TOTAL_TIMESTEPS'])))
            record.update(exit_code=code, wall_seconds=round(time.monotonic()-start, 3))
        except BaseException as error:
            record.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'error',
                          error=f'{type(error).__name__}: {error}', wall_seconds=round(time.monotonic()-start, 3))
            summary['attempts'].append(record)
            summary['status'] = record['status']
            write_summary(root, summary)
            print(f'Stopped; attempt files preserved. Summary: {root / "summary.json"}', flush=True)
            raise
        summary['attempts'].append(record)
        summary['total_env_steps'] += record['env_steps']
        if record['status'] == 'rejected':
            summary['rejected_env_steps'] += record['env_steps']
        summary['status'] = 'completed' if record['status'] == 'passed' else 'running'
        # Persist evidence before deleting a rejected attempt and its verbose log.
        write_summary(root, summary)
        if record['status'] == 'passed':
            print(f'Completed accepted attempt: {output}\nSummary: {root / "summary.json"}', flush=True)
            return root
        if not keep_failed:
            try:
                remove_rejected_attempt(root, output)
                payload.unlink()
                log.unlink(missing_ok=True)
                record['folder_deleted'] = True
                write_summary(root, summary)
            except Exception as error:
                summary['status'] = 'cleanup_error'
                record['cleanup_error'] = f'{type(error).__name__}: {error}'
                write_summary(root, summary)
                raise
        print(f'Rejected at {record["env_steps"]} steps; peak={record["max_return_before_deadline"]}', flush=True)
    summary['status'] = 'exhausted'
    write_summary(root, summary)
    print(f'Attempt limit reached. Summary: {root / "summary.json"}', flush=True)
    return root


@hydra.main(version_base=None, config_path='config', config_name='clean_up/mappo_fcgrad')
def main(config):
    root = run_retries(OmegaConf.to_container(config, resolve=True))
    if json.loads((root / 'summary.json').read_text())['status'] == 'exhausted':
        raise SystemExit(REJECTED_EXIT_CODE)


if __name__ == '__main__':
    main()
