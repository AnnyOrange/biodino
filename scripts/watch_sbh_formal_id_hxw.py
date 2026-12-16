#!/usr/bin/env python3
"""Restore only the isolated hxw single-seed FM-ID global workers."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


BASE = Path('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0')
REPO = BASE / 'repo'
OUT = REPO / 'outputs/02_eval_runs/unified_paper'
PYTHON = Path('/home/xzj/eval_envs/hs6_protocol_v2/bin/python')
SCRIPT = REPO / 'scripts/unified_paper_queue.py'
QUEUE = OUT / 'global_queue.json'
HOST = '5090-hxw-xzj'
QUEUES = {0: OUT / 'global_queue.json', 1: OUT / 'retrieval_queue.json',
          2: OUT / 'segmentation_queue.json', 3: OUT / 'segmentation_cache_queue.json'}


def workers(queue):
    found = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            parts = [os.fsdecode(p) for p in (proc / 'cmdline').read_bytes().split(b'\0') if p]
            if str(SCRIPT) not in parts or str(queue) not in parts:
                continue
            gpu = int(parts[parts.index('--gpu') + 1])
            slot = int(parts[parts.index('--slot') + 1])
            found.add((gpu, slot))
        except (OSError, ValueError, IndexError):
            continue
    return found


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'formal_watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (BASE / 'EVALUATION_PAUSED').exists():
            return
        queues = {name: path for name, path in QUEUES.items() if path.is_file()}
        progress = {name: (lambda tasks: (sum(Path(task['result']).is_file() for task in tasks),
                                           len(tasks)))(json.loads(path.read_text())['tasks'])
                    for name, path in queues.items()}
        if all(done == expected for done, expected in progress.values()):
            return
        disk = os.statvfs(BASE)
        free_gib = disk.f_bavail * disk.f_frsize / 1024**3
        if free_gib < 120:
            return
        launched = []
        environment = os.environ.copy()
        environment.update(UNIFIED_PAPER_PYTHON=str(PYTHON),
                           UNIFIED_PAPER_BENCHMARK_ROOT='/data/benchmark')
        active_count = 0
        disabled_path = OUT / 'disabled_worker_slots.json'
        disabled = set(json.loads(disabled_path.read_text())) if disabled_path.is_file() else set()
        for name, queue in queues.items():
            done, expected = progress[name]
            if done == expected:
                continue
            active = workers(queue)
            active_count += len(active)
            slots = (range(1) if name == 0 else range(4, 5) if name == 1
                     else range(5, 6) if name == 2 else range(6, 7))
            for gpu in range(8):
                for slot in slots:
                    if (gpu, slot) in active or f'{HOST}_gpu{gpu}_slot{slot}' in disabled:
                        continue
                    command = [str(PYTHON), '-u', str(SCRIPT), '--gpu', str(gpu),
                               '--host-label', HOST, '--queue-file', str(queue),
                               '--model-kind', 'biodino', '--slot', str(slot)]
                    with (BASE / f'worker_gpu{gpu}_slot{slot}.log').open('a') as log:
                        child = subprocess.Popen(command, env=environment,
                                                 stdout=log, stderr=subprocess.STDOUT,
                                                 stdin=subprocess.DEVNULL, start_new_session=True)
                    launched.append(dict(queue=name, gpu=gpu, slot=slot, pid=child.pid))
        status = dict(updated=time.time(), progress=progress,
                      free_disk_gib=round(free_gib, 1), active_workers=active_count,
                      launched=launched)
        temporary = OUT / 'formal_watch_status.tmp'
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(OUT / 'formal_watch_status.json')


if __name__ == '__main__':
    main()
