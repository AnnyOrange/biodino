#!/usr/bin/env python3
"""Guard H+ disk headroom and record host memory pressure."""

import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw')
OUTPUT = ROOT / 'training_run'
SERVICE = 'hs6-hplus-8gpu-resume.service'
WARNING_GIB = 80
HARD_GIB = 45
GIB = 2**30


def write(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def latest_complete_checkpoints():
    result = {}
    for model in json.loads((ROOT / 'plan.json').read_text())['models']:
        paths = (Path(model['output']) / 'ckpt').glob('*/checkpoint.pth')
        result[model['name']] = max((int(path.parent.name) for path in paths
                                    if path.parent.name.isdigit() and path.stat().st_size > 1_000_000),
                                   default=-1)
    return result


def memory_status():
    meminfo = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    cgroup = subprocess.check_output(
        ['systemctl', '--user', 'show', SERVICE, '-p', 'ControlGroup', '--value'],
        text=True).strip()
    group = Path('/sys/fs/cgroup') / cgroup.lstrip('/')
    stats = dict(line.split() for line in (group / 'memory.stat').read_text().splitlines())
    pressure = dict(field.split('=') for field in
                    (group / 'memory.pressure').read_text().splitlines()[0].split()[1:])
    return dict(host_available_gib=round(int(meminfo['MemAvailable'].split()[0]) / 1048576, 1),
                swap_free_gib=round(int(meminfo['SwapFree'].split()[0]) / 1048576, 1),
                service_memory_gib=round(int((group / 'memory.current').read_text()) / GIB, 1),
                service_anon_gib=round(int(stats['anon']) / GIB, 1),
                service_file_gib=round(int(stats['file']) / GIB, 1),
                service_pressure_avg10=float(pressure['avg10']))


def main():
    pending_after = None
    while True:
        active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', SERVICE]).returncode == 0
        disk = os.statvfs(OUTPUT)
        free_gib = disk.f_bavail * disk.f_frsize / 2**30
        latest = latest_complete_checkpoints()
        if free_gib >= WARNING_GIB:
            pending_after = None
        elif pending_after is None:
            pending_after = latest.copy()
        stop = active and (free_gib < HARD_GIB or
                           (pending_after is not None and all(
                               latest[name] > step for name, step in pending_after.items())))
        status = dict(updated=time.time(), active=active,
              free_gib=round(free_gib, 1), latest_complete_checkpoints=latest,
              pending_after_checkpoint=pending_after, will_stop=stop)
        if active:
            try:
                status.update(memory_status())
            except (OSError, ValueError, subprocess.CalledProcessError):
                status['memory_status_error'] = True
        write(ROOT / 'disk_guard_status.json', status)
        with (ROOT / 'resource_history.jsonl').open('a') as history:
            history.write(json.dumps(status) + '\n')
        if stop:
            write(ROOT / 'DISK_GUARD_STOPPED.json',
                  dict(time=time.time(), free_gib=round(free_gib, 1),
                       latest_complete_checkpoint=latest, warning_gib=WARNING_GIB,
                       hard_gib=HARD_GIB))
            subprocess.run(['systemctl', '--user', 'stop', SERVICE], check=True)
            return
        if not active:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
