#!/usr/bin/env python3
"""Archive every fourth H+ EMA export and older full checkpoints on lyx-xr."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


RUN = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw')
EXPORTS = RUN / 'training_run/eval'
CONFIG = RUN / 'hplus_8gpu.yaml'
STATUS = RUN / 'lyx_fmid_relay_status.json'
DEST = Path('/data/xuzijing/checkpoints/20tb/h+/continued')
SEED1_RUN = RUN.parent / 'seed1_4gpu_hxw'
SEED1_EXPORTS = SEED1_RUN / 'training_run/eval'
SEED1_CONFIG = SEED1_RUN / 'hplus_seed1_4gpu.yaml'
SEED1_STATUS = SEED1_RUN / 'lyx_fmid_relay_status.json'
SEED1_DEST = Path('/data/xuzijing/checkpoints/20tb/h+/seed1_4gpu')
LYX = '5090-lyx-xr'
FIRST = 5855
INTERVAL = 1952


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write_status(value):
    temporary = STATUS.with_name(STATUS.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(STATUS)


def write_seed1_status(value):
    temporary = SEED1_STATUS.with_name(SEED1_STATUS.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(SEED1_STATUS)


def command(*args, capture=False):
    return subprocess.run(args, check=True, text=True,
                          capture_output=capture, timeout=1800)


def transfer(source, destination, expected):
    command('ssh', LYX, 'mkdir', '-p', str(destination.parent))
    existing = subprocess.run(['ssh', LYX, 'test', '-f', str(destination)],
                              check=False, timeout=30)
    if existing.returncode == 0:
        actual = command('ssh', LYX, 'sha256sum', str(destination), capture=True).stdout.split()[0]
        if actual != expected:
            raise ValueError(f'Existing destination has a different checksum: {destination}')
        return
    partial = str(destination) + '.partial'
    command('rsync', '-a', '--partial', '--append-verify', '--bwlimit=120000',
            str(source), f'{LYX}:{partial}')
    actual = command('ssh', LYX, 'sha256sum', partial, capture=True).stdout.split()[0]
    if actual != expected:
        raise ValueError(f'Checksum mismatch after transfer: {source}')
    command('ssh', LYX, 'mv', partial, str(destination))


def archive_old_full_checkpoints():
    checkpoints = sorted((int(path.parent.name), path)
                         for path in (RUN / 'training_run/ckpt').glob('*/checkpoint.pth')
                         if path.parent.name.isdigit() and path.stat().st_size > 17_000_000_000)
    filesystem = os.statvfs(RUN)
    free_gib = filesystem.f_bavail * filesystem.f_frsize / 2**30
    archived = []
    if free_gib >= 120 or len(checkpoints) < 3:
        return archived
    for step, path in checkpoints[:-2]:
        if step == FIRST or time.time() - path.stat().st_mtime < 120:
            continue
        remote = DEST / 'full' / str(step) / 'checkpoint.pth'
        transfer(path, remote, digest(path))
        path.unlink()
        archived.append(step)
    return archived


def run_once():
    prior = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    completed = set(prior.get('transferred_steps', prior.get('registered_steps', [])))
    candidates = sorted(
        (int(folder.name.removeprefix('training_')), folder / 'teacher_checkpoint.pth')
        for folder in EXPORTS.glob('training_*')
        if folder.name.removeprefix('training_').isdigit()
        and int(folder.name.removeprefix('training_')) > FIRST
        and (int(folder.name.removeprefix('training_')) - FIRST) % INTERVAL == 0
    )
    error = None
    for step, weight in candidates:
        if step in completed or not weight.is_file():
            continue
        if weight.stat().st_size < 3_000_000_000 or time.time() - weight.stat().st_mtime < 120:
            continue
        try:
            weight_sha = digest(weight)
            config_sha = digest(CONFIG)
            remote_config = DEST / 'ema/configs' / f'{config_sha}.yaml'
            remote_weight = DEST / 'ema' / f'training_{step}' / 'teacher_checkpoint.pth'
            transfer(CONFIG, remote_config, config_sha)
            transfer(weight, remote_weight, weight_sha)
            completed.add(step)
            print(f'ARCHIVED step={step} weight={remote_weight}', flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError,
                subprocess.TimeoutExpired) as exc:
            error = repr(exc)
            print(f'RELAY_RETRY step={step} error={error}', flush=True)
            break
    archived = set(prior.get('archived_full_steps', []))
    try:
        archived.update(archive_old_full_checkpoints())
    except (OSError, ValueError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as exc:
        error = repr(exc)
        print(f'FULL_CHECKPOINT_ARCHIVE_RETRY error={error}', flush=True)
    write_status(dict(updated=time.time(), transferred_steps=sorted(completed),
                      next_step=FIRST + INTERVAL * (len(completed) + 1), error=error,
                      candidates=[step for step, _ in candidates],
                      archived_full_steps=sorted(archived)))
    relay_seed1()


def relay_seed1():
    if not SEED1_CONFIG.is_file():
        return
    prior = json.loads(SEED1_STATUS.read_text()) if SEED1_STATUS.exists() else {}
    completed = set(prior.get('transferred_steps', []))
    candidates = sorted(
        (int(folder.name.removeprefix('training_')), folder / 'teacher_checkpoint.pth')
        for folder in SEED1_EXPORTS.glob('training_*')
        if folder.name.removeprefix('training_').isdigit()
        and int(folder.name.removeprefix('training_')) % 488 == 487
    )
    error = None
    for step, weight in candidates:
        if step in completed or not weight.is_file():
            continue
        if weight.stat().st_size < 3_000_000_000 or time.time() - weight.stat().st_mtime < 120:
            continue
        try:
            weight_sha = digest(weight)
            config_sha = digest(SEED1_CONFIG)
            remote_config = SEED1_DEST / 'configs' / f'{config_sha}.yaml'
            remote_weight = SEED1_DEST / 'ema' / f'training_{step}' / 'teacher_checkpoint.pth'
            transfer(SEED1_CONFIG, remote_config, config_sha)
            transfer(weight, remote_weight, weight_sha)
            completed.add(step)
            print(f'ARCHIVED seed=1 step={step} weight={remote_weight}', flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError,
                subprocess.TimeoutExpired) as exc:
            error = repr(exc)
            print(f'RELAY_RETRY seed=1 step={step} error={error}', flush=True)
            break
    write_seed1_status(dict(updated=time.time(), transferred_steps=sorted(completed),
                            next_step=max(completed, default=-1) + 488,
                            error=error, candidates=[step for step, _ in candidates]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    while True:
        run_once()
        if args.once:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
