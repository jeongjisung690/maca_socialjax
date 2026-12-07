"""Check the captured, uncommitted originals and their byte-exact snapshots."""

import hashlib
import json
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]


def verify():
    manifest = json.loads((DIRECTORY / 'source_manifest.json').read_text())
    failures = []
    for relative, expected in manifest['existing_files'].items():
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(relative)
    for relative, record in manifest['sources'].items():
        snapshot = DIRECTORY / record['snapshot']
        if not snapshot.is_file() or hashlib.sha256(snapshot.read_bytes()).hexdigest() != record['sha256']:
            failures.append(record['snapshot'])
    return manifest, failures


def main():
    manifest, failures = verify()
    if failures:
        raise SystemExit('Changed or missing original/snapshot files:\n' + '\n'.join(failures))
    print(f"Verified {len(manifest['existing_files'])} existing source/config files and "
          f"{len(manifest['sources'])} snapshots: unchanged.")


if __name__ == '__main__':
    main()

