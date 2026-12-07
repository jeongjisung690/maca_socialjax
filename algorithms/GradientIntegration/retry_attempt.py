"""One fresh training process for retry_train; not the public Hydra entry point."""

import argparse
import json
from pathlib import Path

from .startup_retry import REJECTED_EXIT_CODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    # Only the child imports JAX; GPU memory is released when this process exits.
    from .train import run
    output = run(config)
    status = json.loads((output / 'startup_status.json').read_text())
    return REJECTED_EXIT_CODE if status['status'] == 'rejected' else 0


if __name__ == '__main__':
    raise SystemExit(main())
