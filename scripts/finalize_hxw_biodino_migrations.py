#!/usr/bin/env python3
"""Verify completed hxw BioDINO copies before replacing their old paths."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time


JOBS = {
    'microscopy': (
        Path('/data/microscopy-100k-patched'),
        Path('/home/xzj/storage/disks/a/microscopy-100k-patched'), 961608),
    'adaptive_l': (
        Path('/home/xzj/storage/merged/5tb_adaptive_checkpoints_20261008/global_cls_w3'),
        Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/5TB/L/adaptive_v2_global_cls_w3/training_run'), 938996),
    'domain_l': (
        Path('/home/xzj/storage/merged/l20tb_domain_recoverability_from47823_len19520_hxw_20261019'),
        Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/L/domain_recoverability/training_run'), 962031),
    'bio_l': (
        Path('/home/xzj/storage/disks/b/l20tb_complement_bio5tb_from47823_len19520_hxw_20261019'),
        Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/L/complement_bio5tb/training_run'), 962662),
}


def copy_still_running(pid: int, source: Path) -> bool:
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ')
    except OSError:
        return False
    return b'rsync ' in command and os.fsencode(str(source)) in command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('job', choices=JOBS)
    args = parser.parse_args()
    source, destination, copy_pid = JOBS[args.job]
    while copy_still_running(copy_pid, source):
        print(f'{args.job}: copy/verification still running (pid={copy_pid})', flush=True)
        time.sleep(60)
    if source.is_symlink():
        if source.resolve() != destination.resolve():
            raise RuntimeError(f'Unexpected existing link: {source}')
        print(f'{args.job}: already finalized', flush=True)
        return
    if not source.is_dir() or not destination.is_dir():
        raise RuntimeError('Source or destination is missing')
    print(f'{args.job}: running whole-tree checksum verification', flush=True)
    verify = subprocess.run(['rsync', '-anic', '--delete', str(source) + '/',
                             str(destination) + '/'], text=True, capture_output=True)
    if verify.returncode or verify.stdout or verify.stderr:
        raise RuntimeError(f'Verification mismatch (rc={verify.returncode}): '
                           f'{verify.stdout[:2000]} {verify.stderr[:2000]}')
    print(f'{args.job}: checksums and file lists match', flush=True)
    old = source.with_name(source.name + '.migrated')
    if old.exists() or old.is_symlink():
        raise RuntimeError(f'Cleanup path already exists: {old}')
    source.rename(old)
    try:
        source.symlink_to(destination, target_is_directory=True)
    except Exception:
        old.rename(source)
        raise
    print(f'{args.job}: old path now resolves to {destination}; removing verified old copy', flush=True)
    shutil.rmtree(old)
    print(f'{args.job}: finalized', flush=True)


if __name__ == '__main__':
    main()
