#!/usr/bin/env python3
"""Record source result and claim state before queuing S+/B seeds1-4."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

SOURCE_OUT = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper')
MODELS = {'biodino_20tb_splus_main_ck22935', 'biodino_20tb_b_main_ck15127'}
SEEDS = {1, 2, 3, 4}
QUEUES = (
    'ctc_queue.json', 'detection_queue.json', 'native_detection_queue.json',
    'bbbc038_official_queue.json', 'segmentation_queue.json',
)
FM_CLAIMS = Path('/mnt/liyixin22/fm/queue/claims')


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    queue_hashes = {name: sha(SOURCE_OUT / name) for name in QUEUES}
    rows = []
    for name in QUEUES:
        for job in read(SOURCE_OUT / name)['tasks']:
            if job.get('model') not in MODELS or job.get('seed') not in SEEDS:
                continue
            if name == 'native_detection_queue.json' and job.get('dataset') != 'bccd':
                continue
            key = job['key']
            result = Path(job['result'])
            claim_key = job.get('claim_key') or 'None'
            claim = SOURCE_OUT / 'locks' / f'{claim_key}.claimdir'
            fm_claim = FM_CLAIMS / key
            rows.append({
                'key': key,
                'result': str(result),
                'result_exists': result.exists(),
                'claim_path': str(claim),
                'claim_exists': claim.exists(),
                'fm_claim_path': str(fm_claim),
                'fm_claim_exists': fm_claim.exists() or fm_claim.is_symlink(),
            })
    if len(rows) != 224 or len({row['key'] for row in rows}) != 224:
        raise ValueError(f'Expected 224 unique tasks, got {len(rows)}')
    blocked = [row for row in rows if any(row[field] for field in
               ('result_exists', 'claim_exists', 'fm_claim_exists'))]
    if blocked:
        raise RuntimeError(f'Existing results or claims require reuse audit: {blocked[:10]}')
    payload = {'source_out': str(SOURCE_OUT), 'checked_at': time.time(),
               'queue_sha256': queue_hashes, 'tasks': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps({'tasks': len(rows), 'blocked': len(blocked),
                      'queue_sha256': queue_hashes, 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
