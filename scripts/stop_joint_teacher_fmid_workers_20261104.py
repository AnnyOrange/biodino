#!/usr/bin/env python3
"""Gracefully stop this campaign's workers on a host removed from its allowlist."""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path


CAMPAIGN = '/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'
WORKER_SCRIPT = '/mnt/huawei_deepcad/dinov3/scripts/run_joint_teacher_eval_20261102.py'
CHILD_SCRIPT = '/mnt/huawei_deepcad/dinov3/scripts/run_unified_paper_joint_teacher_20261102.py'
WATCHER_SCRIPT = '/mnt/huawei_deepcad/dinov3/scripts/watch_joint_teacher_eval_20261102.py'


def cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f'/proc/{pid}/cmdline').read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return []
    return [part.decode(errors='replace') for part in raw.split(b'\0') if part]


def start_ticks(pid: int) -> int | None:
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    fields = raw.rsplit(')', 1)[1].split()
    return int(fields[19])


def is_target(argv: list[str], host: str) -> str | None:
    joined = ' '.join(argv)
    if CAMPAIGN not in joined:
        return None
    if WORKER_SCRIPT in argv and '--worker' in argv and '--host-label' in argv:
        index = argv.index('--host-label')
        if index + 1 < len(argv) and argv[index + 1] == host:
            return 'worker'
    if CHILD_SCRIPT in argv and '--job-key' in argv:
        return 'active_child'
    if WATCHER_SCRIPT in argv and '--host' in argv:
        index = argv.index('--host')
        if index + 1 < len(argv) and argv[index + 1] == host:
            return 'watcher'
    if len(argv) >= 3 and argv[0].endswith('bash') and argv[1:2] == ['-c']:
        if 'while true' in argv[2] and WATCHER_SCRIPT in argv[2] and f'--host {host}' in argv[2]:
            return 'supervisor_loop'
    return None


def signal_checked(pid: int, host: str, kind: str) -> dict:
    before = cmdline(pid)
    if is_target(before, host) != kind:
        return {'pid': pid, 'kind': kind, 'result': 'identity_changed_before_signal'}
    try:
        fd = os.pidfd_open(pid)
    except AttributeError:
        before_ticks = start_ticks(pid)
        after = cmdline(pid)
        after_ticks = start_ticks(pid)
        if (before_ticks is None or before_ticks != after_ticks or after != before
                or is_target(after, host) != kind):
            return {'pid': pid, 'kind': kind, 'result': 'identity_changed_before_fallback_signal'}
        try:
            os.kill(pid, signal.SIGTERM)
            return {'pid': pid, 'kind': kind, 'result': 'SIGTERM_sent_after_cmdline_and_starttime_recheck'}
        except ProcessLookupError:
            return {'pid': pid, 'kind': kind, 'result': 'already_exited'}
    except OSError as error:
        return {'pid': pid, 'kind': kind, 'result': 'pidfd_open_failed', 'error': repr(error)}
    try:
        after = cmdline(pid)
        if after != before or is_target(after, host) != kind:
            return {'pid': pid, 'kind': kind, 'result': 'identity_changed_after_pidfd'}
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        return {'pid': pid, 'kind': kind, 'result': 'SIGTERM_sent'}
    except ProcessLookupError:
        return {'pid': pid, 'kind': kind, 'result': 'already_exited'}
    finally:
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    args = parser.parse_args()
    found = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        pid = int(path.name)
        kind = is_target(cmdline(pid), args.host)
        if kind:
            found.append((pid, kind))
    outcomes = []
    for pid, kind in found:
        if kind in {'supervisor_loop', 'watcher'}:
            outcomes.append(signal_checked(pid, args.host, kind))

    children = [(pid, kind) for pid, kind in found if kind == 'active_child']
    workers = [(pid, kind) for pid, kind in found if kind == 'worker']
    for pid, kind in children:
        outcomes.append(signal_checked(pid, args.host, kind))
    child_pids = {pid for pid, _ in children}
    deadline = time.monotonic() + 25
    while child_pids and time.monotonic() < deadline:
        child_pids = {pid for pid in child_pids if cmdline(pid)}
        if child_pids:
            time.sleep(1)
    outcomes.extend(signal_checked(pid, args.host, kind) for pid, kind in workers)
    print(json.dumps({'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      'host': args.host, 'targets_found': len(found), 'outcomes': outcomes},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
