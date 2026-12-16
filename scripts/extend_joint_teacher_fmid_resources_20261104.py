#!/usr/bin/env python3
"""Add user-authorized idle 3090 hosts to the FM-ID seed0 campaign."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'
AUDIT = OUT / 'resource_expansion_20261104.json'


def read(path: Path):
    return json.loads(path.read_text())


def digest(value) -> str:
    return hashlib.sha256(value).hexdigest()


def write_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def rollback() -> None:
    if not AUDIT.is_file():
        raise FileNotFoundError('No resource expansion audit to roll back')
    audit = read(AUDIT)
    campaign_path = OUT / 'campaign.json'
    config_path = OUT / 'config.json'
    queue_path = OUT / 'queue.json'
    campaign = read(campaign_path)
    config = read(config_path)
    queue = read(queue_path)
    previous_hosts = audit['previous_campaign_hosts']
    for task in queue['tasks']:
        task['allowed_hosts'] = sorted(set(task.get('allowed_hosts', [])) - {'cpu5', 'cpu9'})
    campaign['evaluation_hosts'] = previous_hosts
    config['evaluation_hosts'] = previous_hosts
    marker = (' Added idle cpu5/cpu9 3090 workers under the existing shared RAM/GPU admission gates; '
              'deepcad remains GPU0/2/3 only.')
    replacement = (' CPU5/cpu9 checked but withheld because their Python/torch runtimes do not match '
                   'the locked evaluator; deepcad remains GPU0/2/3 only.')
    campaign['dispatch_note'] = campaign.get('dispatch_note', '').replace(marker, replacement)
    write_atomic(campaign_path, campaign)
    write_atomic(config_path, config)
    write_atomic(queue_path, queue)
    audit.update(
        host_expansion_status='rolled_back_before worker creation',
        rollback_time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        cpu5_runtime='Python 3.8.10; PyTorch 2.4.1+cu121; NumPy 1.24.4; sklearn 1.3.2',
        cpu9_runtime='PyTorch unavailable in /usr/bin/python3',
        locked_runtime='Python 3.11.15; PyTorch 2.10.0+cu128; NumPy 2.4.3; sklearn 1.8.0',
        queue_sha256_after_rollback=digest(queue_path.read_bytes()),
        allowed_hosts_after_rollback=previous_hosts,
    )
    write_atomic(AUDIT, audit)
    print(json.dumps(audit, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--rollback', action='store_true')
    args = parser.parse_args()
    if args.rollback:
        rollback()
        return
    if not (OUT / 'campaign.json').is_file():
        raise FileNotFoundError(OUT)
    if AUDIT.exists():
        raise FileExistsError(f'Resource expansion already recorded: {AUDIT}')

    campaign_path = OUT / 'campaign.json'
    config_path = OUT / 'config.json'
    queue_path = OUT / 'queue.json'
    campaign = read(campaign_path)
    config = read(config_path)
    queue = read(queue_path)
    tasks = queue['tasks']
    if len(tasks) != 819 or len(config.get('models', [])) != 13:
        raise ValueError('Unexpected campaign identity or queue size')

    hosts = {
        '5090-zxr': [0, 1, 2, 3],
        'cpu1': [0],
        'cpu2': [0],
        'cpu5': [0],
        'cpu9': [0],
        'cpu10': [0],
        'cpu20': [0],
        'deepcad': [0, 2, 3],
    }
    old_campaign_hosts = campaign.get('evaluation_hosts', {})
    old_config_hosts = config.get('evaluation_hosts', {})
    old_queue_sha = digest(queue_path.read_bytes())

    for task in tasks:
        task['allowed_hosts'] = sorted(set(task.get('allowed_hosts', [])) | {'cpu5', 'cpu9'})

    campaign['evaluation_hosts'] = hosts
    campaign['dispatch_note'] = (
        campaign.get('dispatch_note', '').rstrip()
        + ' Added idle cpu5/cpu9 3090 workers under the existing shared RAM/GPU admission gates; '
          'deepcad remains GPU0/2/3 only.'
    ).strip()
    config['evaluation_hosts'] = hosts
    queue['scope'] = campaign['scope']

    write_atomic(campaign_path, campaign)
    write_atomic(config_path, config)
    write_atomic(queue_path, queue)

    audit = {
        'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'campaign': str(OUT),
        'reason': 'User authorized idle single-card 3090 hosts for this seed0 evaluation.',
        'new_hosts': ['cpu5', 'cpu9'],
        'allowed_gpus_by_host': hosts,
        'previous_campaign_hosts': old_campaign_hosts,
        'previous_config_hosts': old_config_hosts,
        'queue_tasks': len(tasks),
        'queue_sha256_before': old_queue_sha,
        'queue_sha256_after': digest(queue_path.read_bytes()),
        'admission': 'Existing host RAM and per-task GPU peak reservations remain mandatory.',
    }
    write_atomic(AUDIT, audit)
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
