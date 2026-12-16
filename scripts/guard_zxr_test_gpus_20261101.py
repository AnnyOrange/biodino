"""Keep shared 5090-zxr test GPUs 0-3 below 60% total VRAM."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from stop_zxr_shared_gpu_overage_20261101 import command, pidfd_open, pidfd_signal

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'outputs/02_eval_runs/unified_paper/audits/scale_seed_id_20261031'
TARGETS = range(4)


def gpu_state():
    cards = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total',
         '--format=csv,noheader,nounits'], text=True)
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory',
         '--format=csv,noheader,nounits'], text=True)
    rows = {}
    for line in cards.splitlines():
        index, uuid, used, total = (part.strip() for part in line.split(','))
        if int(index) in TARGETS:
            rows[int(index)] = dict(uuid=uuid, used_mib=int(used), total_mib=int(total), apps=[])
    for line in apps.splitlines():
        pid, uuid, used = (part.strip() for part in line.split(','))
        if not (pid.isdigit() and used.isdigit()):
            continue
        for row in rows.values():
            if row['uuid'] == uuid:
                row['apps'].append((int(pid), int(used)))
    return rows


def stop_own_test(gpu, row):
    candidates = sorted(row['apps'], key=lambda item: item[1], reverse=True)
    for child, memory in candidates:
        child_fd = parent_fd = None
        try:
            child_fd = pidfd_open(child)
            child_cmd = command(child)
            if not any(Path(arg).name.startswith('run_unified_paper_') and arg.endswith('.py')
                       for arg in child_cmd):
                continue
            parent = int(Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()[1])
            parent_fd = pidfd_open(parent)
            parent_cmd = command(parent)
            if ('unified_paper_queue.py' not in ' '.join(parent_cmd) or
                    f'--gpu {gpu}' not in ' '.join(parent_cmd) or
                    int(Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()[1]) != parent):
                continue
            pidfd_signal(parent_fd, signal.SIGTERM)
            return dict(action='stopped_own_test_worker', gpu=gpu, child_pid=child,
                        parent_pid=parent, child_memory_mib=memory, child_command=child_cmd,
                        used_mib=row['used_mib'], total_mib=row['total_mib'])
        except (OSError, ValueError) as error:
            continue
        finally:
            if parent_fd is not None:
                os.close(parent_fd)
            if child_fd is not None:
                os.close(child_fd)
    return dict(action='over_60_no_eligible_test', gpu=gpu,
                used_mib=row['used_mib'], total_mib=row['total_mib'])


def once():
    rows = gpu_state()
    actions = []
    for gpu, row in rows.items():
        if row['used_mib'] > .60 * row['total_mib']:
            actions.append(stop_own_test(gpu, row))
    AUDIT.mkdir(parents=True, exist_ok=True)
    status = dict(time=time.time(), target_fraction=[.40, .60],
                  cards={str(gpu): dict(used_mib=row['used_mib'], total_mib=row['total_mib'],
                                       fraction=round(row['used_mib'] / row['total_mib'], 4))
                         for gpu, row in rows.items()}, actions=actions)
    temporary = AUDIT / 'zxr_test_gpu_guard_status.tmp'
    temporary.write_text(json.dumps(status, indent=2) + '\n')
    temporary.replace(AUDIT / 'zxr_test_gpu_guard_status.json')
    if actions:
        with (AUDIT / 'zxr_test_gpu_guard_events.jsonl').open('a') as stream:
            stream.write(json.dumps(status) + '\n')
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    with (AUDIT / 'zxr_test_gpu_guard.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            try:
                print(json.dumps(once()), flush=True)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                print('GUARD ERROR', repr(error), flush=True)
            if not args.watch:
                return
            time.sleep(10)


if __name__ == '__main__':
    main()
