#!/usr/bin/env python3
"""Restrict the FM-ID seed0 campaign to 5090-zxr GPUs 0-3."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_atomic(path: Path, value) -> None:
    payload = (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main() -> None:
    campaign_path = OUT / 'campaign.json'
    config_path = OUT / 'config.json'
    queue_path = OUT / 'queue.json'
    campaign = read(campaign_path)
    config = read(config_path)
    queue = read(queue_path)
    if len(queue.get('tasks', [])) != 819:
        raise ValueError('Unexpected FM-ID seed0 queue size')

    zxr = {'5090-zxr': [0, 1, 2, 3]}
    previous = {
        'campaign': campaign.get('evaluation_hosts'),
        'config': config.get('evaluation_hosts'),
        'queue_sha256': digest(queue_path),
    }
    for task in queue['tasks']:
        task['allowed_hosts'] = ['5090-zxr']
    campaign['evaluation_hosts'] = zxr
    campaign['dispatch_note'] = campaign.get('dispatch_note', '').replace(
        'deepcad remains GPU0/2/3 only. ', '')
    campaign['dispatch_note'] = (
        campaign.get('dispatch_note', '').rstrip()
        + ' User-directed resource restriction: FM-ID seed0 evaluation runs only on '
          '5090-zxr GPUs 0-3; single-card 3090 hosts and deepcad are excluded.'
    ).strip()
    config['evaluation_hosts'] = zxr

    write_atomic(campaign_path, campaign)
    write_atomic(config_path, config)
    write_atomic(queue_path, queue)

    audit = {
        'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'campaign': str(OUT),
        'reason': 'User requested no single-card 3090 use and specified 5090-zxr GPUs 0-3.',
        'previous': previous,
        'evaluation_hosts': zxr,
        'queue_tasks': len(queue['tasks']),
        'queue_sha256_after': digest(queue_path),
        'all_task_allowed_hosts': ['5090-zxr'],
        'deepcad_and_single_card_3090_excluded': True,
    }
    write_atomic(OUT / 'resource_restriction_20261104.json', audit)
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
