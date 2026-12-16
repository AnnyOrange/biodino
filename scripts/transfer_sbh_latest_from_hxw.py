#!/usr/bin/env python3
"""Resume and verify the user-selected latest B/H+ training checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


ROOT = Path('/mnt/huawei_deepcad/biodino_checkpoints/20TB')
SOURCE = '/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB'
CHECKPOINTS = {
    'B': (3415, '30003de9430d67ba40f0fecce92331758fc842ff0fd89115aec73b2ef0609aae'),
    'Hplus': (5855, 'ba924cdde494766a461cee87515cd5900d683c796a31fbb0e63055cfa4751a6b'),
}


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def status(path, state, **details):
    payload = dict(model=path.parent.parent.name, state=state, updated=time.time(), **details)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=CHECKPOINTS, required=True)
    args = parser.parse_args()
    step, expected = CHECKPOINTS[args.model]
    destination = ROOT / args.model / 'continued_main'
    target = destination / 'ckpt' / str(step) / 'checkpoint.pth'
    target.parent.mkdir(parents=True, exist_ok=True)
    state_path = destination / 'transfer_status.json'
    remote_run = f'{SOURCE}/{args.model}/baseline_hxw/training_run'
    remote_checkpoint = f'5090-hxw-xzj:{remote_run}/ckpt/{step}/checkpoint.pth'
    remote_config = f'5090-hxw-xzj:{remote_run}/config.yaml'
    config = destination / 'config.yaml'
    source_config_hash = subprocess.check_output(
        ['ssh', '-o', 'BatchMode=yes', '5090-hxw-xzj', 'sha256sum', f'{remote_run}/config.yaml'],
        text=True).split()[0]
    if not config.exists() or digest(config) != source_config_hash:
        subprocess.run(['rsync', '-a', '--partial-dir=.rsync-partial', remote_config, str(config)], check=True)
    if digest(config) != source_config_hash:
        raise RuntimeError('Training config hash mismatch')
    if target.is_file():
        actual = digest(target)
        if actual == expected:
            status(state_path, 'VERIFIED_COMPLETE', step=step, checkpoint=str(target),
                   checkpoint_sha256=actual, config=str(config), config_sha256=source_config_hash)
            return
        raise RuntimeError(f'Existing checkpoint has wrong SHA256: {actual}')
    attempt = 0
    while True:
        attempt += 1
        status(state_path, 'COPYING', step=step, attempt=attempt, source=remote_checkpoint,
               checkpoint=str(target), config=str(config), config_sha256=source_config_hash)
        result = subprocess.run(['rsync', '-a', '--partial-dir=.rsync-partial',
                                 remote_checkpoint, str(target)])
        if result.returncode == 0:
            actual = digest(target)
            if actual != expected:
                status(state_path, 'HASH_MISMATCH', step=step, checkpoint=str(target),
                       expected_sha256=expected, actual_sha256=actual)
                raise RuntimeError('Transferred checkpoint failed SHA256 verification')
            status(state_path, 'VERIFIED_COMPLETE', step=step, checkpoint=str(target),
                   checkpoint_sha256=actual, config=str(config), config_sha256=source_config_hash)
            return
        status(state_path, 'RETRY_WAIT', step=step, attempt=attempt, rsync_exit=result.returncode,
               checkpoint=str(target), config=str(config))
        time.sleep(min(300, 30 * attempt))


if __name__ == '__main__':
    main()
