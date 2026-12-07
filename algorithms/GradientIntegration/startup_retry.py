"""Startup policy shared by the launcher and compiled trainers; no JAX imports."""

from dataclasses import dataclass
import math
from numbers import Integral, Real


REJECTED_EXIT_CODE = 75


@dataclass(frozen=True)
class StartupPolicy:
    deadline_env_steps: int = 2_500_000
    return_threshold: float = 40.

    def __post_init__(self):
        if (isinstance(self.deadline_env_steps, bool)
                or not isinstance(self.deadline_env_steps, Integral) or self.deadline_env_steps <= 0):
            raise ValueError('STARTUP_RETRY.DEADLINE_ENV_STEPS must be a positive integer')
        if (isinstance(self.return_threshold, bool) or not isinstance(self.return_threshold, Real)
                or not math.isfinite(self.return_threshold)):
            raise ValueError('STARTUP_RETRY.RETURN_THRESHOLD must be finite')

    @classmethod
    def from_config(cls, config):
        options = config.get('STARTUP_RETRY')
        if options is None:
            return None
        if not isinstance(options, dict):
            raise ValueError('STARTUP_RETRY must be a mapping')
        unknown = set(options) - {'DEADLINE_ENV_STEPS', 'RETURN_THRESHOLD'}
        if unknown:
            raise ValueError(f'Unknown STARTUP_RETRY options: {sorted(unknown)}')
        policy = cls(options.get('DEADLINE_ENV_STEPS', 2_000_000), options.get('RETURN_THRESHOLD', 40.))
        policy.validate_rollouts(config)
        return policy

    def as_dict(self):
        return dict(DEADLINE_ENV_STEPS=int(self.deadline_env_steps), RETURN_THRESHOLD=float(self.return_threshold))

    def validate_rollouts(self, config):
        if config['TOTAL_TIMESTEPS'] < self.deadline_env_steps:
            raise ValueError('TOTAL_TIMESTEPS must cover the STARTUP_RETRY deadline; keep the full training budget')
        switch = config.get('NUM_STEPS_SWITCH_ENV_STEPS', 0)
        if switch and self.deadline_env_steps <= switch:
            size = config.get('INITIAL_NUM_ENVS', config['NUM_ENVS']) * config.get('INITIAL_NUM_STEPS', config['NUM_STEPS'])
            elapsed = self.deadline_env_steps
        else:
            size = config['NUM_ENVS'] * config['NUM_STEPS']
            elapsed = self.deadline_env_steps - switch
        if size <= 0 or elapsed % size:
            raise ValueError('STARTUP_RETRY deadline must align with a rollout boundary')
        if not config.get('WRITE_METRICS', True):
            raise ValueError('STARTUP_RETRY requires WRITE_METRICS=true')
