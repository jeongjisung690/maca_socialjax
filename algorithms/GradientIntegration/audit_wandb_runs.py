"""Read two specified W&B runs for the baseline-equivalence investigation."""

import argparse
import json
from pathlib import Path

import wandb
from wandb.apis.public.history import SampledHistoryScan


CONFIG_KEYS = (
    'LR', 'NUM_ENVS', 'NUM_STEPS', 'TOTAL_TIMESTEPS', 'UPDATE_EPOCHS', 'NUM_MINIBATCHES',
    'GAMMA', 'GAE_LAMBDA', 'CLIP_EPS', 'ENT_COEF', 'VF_COEF', 'MAX_GRAD_NORM', 'SCALE_CLIP_EPS',
    'ACTIVATION', 'ENV_NAME', 'ENV_KWARGS', 'ANNEAL_LR', 'SEED', 'NUM_SEEDS', 'TUNE', 'REWARD',
    'COLLECTIVE_ESTIMATOR', 'GRADIENT_METHOD', 'FCGRAD_MIX', 'LOG_INTERVAL_UPDATES',
    'CRITIC_WARMUP_UPDATES', 'INDIVIDUAL_CRITIC_LR', 'NUM_UPDATES', 'NUM_ACTORS',
)
METRIC_KEYS = (
    '_step', '_timestamp', 'env_step', 'update_steps', 'returned_episode_returns',
    'returned_episode', 'returned_episode_lengths', 'original_rewards', 'shaped_rewards',
    'personal_team_return', 'personal_episode_count', 'team_return', 'train/team_return',
    'gradient_active_groups', 'gradient_conflict_fraction', 'actor_loss', 'value_loss',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--details', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    api = wandb.Api(timeout=45)
    reports = []
    for path in args.paths:
        run = api.run(path)
        report = {'path': path, 'name': run.name, 'state': run.state,
                  'config': {key: run.config[key] for key in CONFIG_KEYS if key in run.config},
                  'summary': {key: run.summary.get(key) for key in METRIC_KEYS if key in run.summary}}
        rows = run.history(samples=2000, pandas=False)
        report['history_sample'] = [{key: row[key] for key in METRIC_KEYS if key in row} for row in rows]
        report['history_keys'] = sorted({key for row in rows for key in row})
        folder = args.output / path.rsplit('/', 1)[1]
        folder.mkdir()
        try:
            metadata_file = run.file('wandb-metadata.json')
            if metadata_file.size:
                metadata_file.download(root=str(folder), replace=False)
                metadata = json.loads((folder / 'wandb-metadata.json').read_text())
                report['metadata'] = {key: metadata[key] for key in (
                    'program', 'args', 'executable', 'python', 'gpu', 'cuda', 'git', 'os') if key in metadata}
        except (ValueError, FileNotFoundError) as error:
            report['metadata_status'] = str(error)
        if args.details:
            files = list(run.files())
            report['files'] = [{'name': file.name, 'size': file.size} for file in files]
            for file in files:
                if file.size and file.size < 2_000_000 and (
                    file.name == 'requirements.txt' or file.name.endswith('.py')
                ):
                    file.download(root=str(folder), replace=False)
                    if file.name == 'requirements.txt':
                        packages = ('jax', 'flax', 'optax', 'numpy', 'distrax', 'wandb', 'nvidia')
                        report['requirements'] = [line for line in (folder / file.name).read_text().splitlines()
                                                  if line.startswith(packages)]
            common = ['env_step', 'update_steps', 'returned_episode_returns',
                      'returned_episode', 'original_rewards', 'shaped_rewards',
                      'clean_action_info', 'cleaned_water']
            integration = run.config.get('COLLECTIVE_ESTIMATOR') == 'mappo'
            # W&B's internal step is env_step in integration and an auto counter
            # in the original. Select the same first 2500 rollout updates.
            maximum = 2500 * run.config['NUM_ENVS'] * run.config['NUM_STEPS'] if integration else 2500
            # A single ranged query avoids thousands of empty pages when the
            # integration run's internal step jumps by 4000 at every log.
            result = run.client.execute(SampledHistoryScan.QUERY, variable_values={
                'entity': run.entity, 'project': run.project, 'run': run.id,
                'spec': json.dumps({'keys': common, 'minStep': 0, 'maxStep': maximum, 'samples': 5000}),
            })
            early = result['project']['run']['sampledHistory'][0]
            (folder / 'early_history.json').write_text(json.dumps(early, indent=2) + '\n')
            report['early_history_records'] = len(early)
        (folder / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        reports.append({key: value for key, value in report.items() if key != 'history_sample'})
        print(json.dumps(reports[-1], indent=2, ensure_ascii=False), flush=True)
    (args.output / 'comparison.json').write_text(json.dumps(reports, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
