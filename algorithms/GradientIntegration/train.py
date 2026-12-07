"""Run an isolated MAPPO/MAE x FCGrad/signed-adaptive scenario experiment."""

import copy
import hashlib
from pathlib import Path
import pickle
import shutil

from flax import serialization
import hydra
import jax
import numpy as np
from omegaconf import OmegaConf
import wandb

from .integration import validate_config
from .run_io import write_json
from .verify_isolation import DIRECTORY
from .startup_retry import StartupPolicy


def run(config):
    config = copy.deepcopy(config)
    validate_config(config)
    startup_policy = StartupPolicy.from_config(config)
    if startup_policy is not None:
        config['STARTUP_RETRY'] = startup_policy.as_dict()
    if config.get('REQUIRE_GPU', True) and not any(device.platform == 'gpu' for device in jax.devices()):
        raise RuntimeError('REQUIRE_GPU=true but no JAX GPU is available; use REQUIRE_GPU=false for CPU smoke tests')
    output = Path(config['OUTPUT_DIR']).resolve()
    # Never append a different experiment to an old run or overwrite its files.
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite an existing run: {output}')
    config['OUTPUT_DIR'] = str(output)
    config['CHECKPOINT_DIR'] = str(output / 'checkpoints')
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(OmegaConf.create(config), output / 'config.yaml')
    shutil.copyfile(DIRECTORY / 'source_manifest.json', output / 'source_manifest.json')
    implementation = {str(path.relative_to(DIRECTORY)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in DIRECTORY.rglob('*.py')
                      if not set(path.relative_to(DIRECTORY).parts) & {'runs', 'reference', 'tests', '__pycache__'}}
    write_json(output / 'implementation_hashes.json', implementation)
    estimator = config['COLLECTIVE_ESTIMATOR']
    if estimator == 'mappo':
        from .trainers import mappo as trainer
    else:
        from .trainers import mae as trainer
    if config['WANDB_MODE'] != 'disabled':
        wandb.init(entity=config['ENTITY'] or None, project=config['PROJECT'], config=config,
                   mode=config['WANDB_MODE'], dir=str(output),
                   name=f"{estimator}_{config['GRADIENT_METHOD']}_{config['ENV_NAME']}_seed{config['SEED']}"
                        + (f"_attempt{config['STARTUP_RETRY_ATTEMPT']:03d}" if 'STARTUP_RETRY_ATTEMPT' in config else ''),
                   group=config.get('STARTUP_RETRY_BATCH'),
                   tags=['GradientIntegration', estimator, config['GRADIENT_METHOD'], config['ENV_NAME']]
                        + config.get('WANDB_TAGS', [])
                        + ([config['ENV_KWARGS']['observation_version']]
                           if 'observation_version' in config['ENV_KWARGS'] else []))
    try:
        # Match the original single_run seed split and leading seed vmap exactly.
        keys = jax.random.split(jax.random.PRNGKey(config['SEED']), config['NUM_SEEDS'])
        result = jax.vmap(trainer.make_train(copy.deepcopy(config)))(keys)
        jax.block_until_ready(result)
        result = jax.tree_util.tree_map(lambda x: x[0], result)
        jax.effects_barrier()
        final_metrics = jax.tree_util.tree_map(lambda x: np.asarray(x[-1]), result['metrics'])
        if startup_policy is not None:
            accepted = bool(final_metrics['startup_retry_passed'])
            status = dict(status='passed' if accepted else 'rejected', seed=config['SEED'],
                          deadline_env_steps=startup_policy.deadline_env_steps,
                          return_threshold=startup_policy.return_threshold,
                          max_return_before_deadline=final_metrics['startup_retry_peak_return'],
                          first_hit_env_step=int(final_metrics['startup_retry_first_hit_env_step']) or None,
                          env_steps=int(final_metrics['env_step']))
            write_json(output / 'startup_status.json', status)
            if config['WANDB_MODE'] != 'disabled':
                wandb.summary.update({'startup_retry/'+key: value for key, value in status.items()})
            if not accepted:
                write_json(output / 'final_training_metrics.json', final_metrics)
                print(f"Startup rejected at {status['env_steps']} env steps: {output}")
                return output
        states = result['runner_state'][0][0]
        params = jax.tree_util.tree_map(np.asarray, states[0].params)
        with (output / 'actor.pkl').open('xb') as stream:
            pickle.dump(params, stream)
        # Preserve parameters, optimizer states, environment/RNG and MAE varmin
        # state for inspection. Resuming this payload is not implemented yet.
        with (output / 'training_state.pkl').open('xb') as stream:
            pickle.dump(serialization.to_state_dict(jax.device_get(result['runner_state'])), stream)
        write_json(output / 'final_training_metrics.json', final_metrics)
        if config.get('RUN_FINAL_EVALUATION', True):
            from .evaluate import evaluate
            import socialjax
            actor = trainer.Actor(socialjax.make(config['ENV_NAME'], **config['ENV_KWARGS']).action_space().n,
                                  config['ACTIVATION'])
            evaluation = evaluate(actor, states[0].params, config)
            write_json(output / 'evaluation.json', evaluation)
            if config['WANDB_MODE'] != 'disabled':
                wandb.log({'test/'+key: value for key, value in evaluation.items()
                           if isinstance(value, (int, float))},
                          step=int(config['TOTAL_TIMESTEPS']))
        print(f"Completed {estimator} + {config['GRADIENT_METHOD']}: {output}")
    finally:
        if config['WANDB_MODE'] != 'disabled':
            wandb.finish()
    return output


@hydra.main(version_base=None, config_path='config', config_name='clean_up/mappo_fcgrad')
def main(config):
    run(OmegaConf.to_container(config, resolve=True))


if __name__ == '__main__':
    main()
