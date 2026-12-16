#!/usr/bin/env python3
"""Keep the system-disk S+/B/H+ evaluation controller running on hxw."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


BASE = Path('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh')
CAMPAIGN = BASE / 'evaluation'
WRAPPER = BASE / 'source/scripts/run_sbh_screening45_bounded_20261030.py'
REPO = Path('/home/xzj/biodino_archive/evaluation/screening45_8k/workspace/repo')
PYTHON = Path('/home/xzj/miniconda3/envs/dinov3/bin/python')
STATE = CAMPAIGN / '_state'


def controller_pids():
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            parts = (entry / 'cmdline').read_bytes().split(b'\0')
        except (OSError, ProcessLookupError):
            continue
        if (len(parts) > 2 and parts[1] == os.fsencode(WRAPPER)
                and b'--campaign' in parts and os.fsencode(CAMPAIGN) in parts
                and b'--task' not in parts):
            found.append(int(entry.name))
    return found


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'system_watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (BASE / 'EVALUATION_PAUSED').exists():
            return
        manifest = json.loads((CAMPAIGN / 'campaign_manifest.json').read_text())
        expected = len(manifest['tasks'])
        done = len(list((STATE / 'done').glob('*.json')))
        if done >= expected:
            return
        if controller_pids():
            return
        disk = os.statvfs(CAMPAIGN)
        if disk.f_bavail * disk.f_frsize < 120 * 1024**3:
            return
        command = [str(PYTHON), str(WRAPPER), '--repo', str(REPO),
                   '--campaign', str(CAMPAIGN), '--python', str(PYTHON),
                   '--gpus', *map(str, range(8)), '--max-per-gpu', '8',
                   '--ceiling', '0.80', '--minimum-free-ram-mib', '65536']
        with (CAMPAIGN / 'id_supervisor.log').open('a') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        with (STATE / 'system_watch_events.jsonl').open('a') as events:
            events.write(json.dumps(dict(time=time.time(), event='controller_started',
                                         pid=child.pid, completed=done, expected=expected)) + '\n')


if __name__ == '__main__':
    main()
