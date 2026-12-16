#!/usr/bin/env python3
"""Update migrated training provenance after moving unclassified runs."""

import json
from pathlib import Path


ROOT = Path('/data/xuzijing/checkpoints/unclassified/legacy_training')


def main():
    for manifest in ROOT.glob('run_*/source.json'):
        record = json.loads(manifest.read_text())
        record['classification'] = str(manifest.parent.parent)
        record['current_path'] = str(manifest.parent)
        manifest.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
