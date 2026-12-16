#!/usr/bin/env python3
"""Keep isolated S+/B FM-ID worker pools filled under shared admission."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/run_scale_seed_single_20261104.py'


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def processes():
    rows = []
    for command_file in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [os.fsdecode(item) for item in command_file.read_bytes().split(b'\0') if item]
            stat = (command_file.parent / 'stat').read_text().rsplit(')', 1)[1].split()
            if stat[0] == 'Z':
                continue
            rows.append((int(command_file.parent.name), int(stat[1]), argv))
        except (OSError, ValueError, UnicodeDecodeError):
            continue
    return rows


def active_workers(campaign: Path, prefix: str, rows):
    active = {}
    campaign = str(campaign.resolve())
    for pid, _, argv in rows:
        if str(RUNNER) not in argv or '--worker' not in argv or '--slot' not in argv:
            continue
        try:
            found_campaign = str(Path(argv[argv.index('--campaign') + 1]).resolve())
            slot = argv[argv.index('--slot') + 1]
        except (ValueError, IndexError, OSError):
            continue
        if found_campaign == campaign and slot.startswith(prefix + '_'):
            active[slot] = pid
    return active


def is_ctc_process(argv, campaign_filter=None):
    if any(Path(arg).name == 'run_unified_paper_ctc.py' for arg in argv):
        return True
    if str(RUNNER) not in argv or '--job-key' not in argv:
        return False
    try:
        campaign = Path(argv[argv.index('--campaign') + 1]).resolve()
        key = argv[argv.index('--job-key') + 1]
        if campaign_filter is not None and campaign != campaign_filter.resolve():
            return False
        task = next(row for row in read(campaign / 'queue.json')['tasks']
                    if row['key'] == key)
    except (OSError, ValueError, StopIteration, IndexError):
        return False
    return task.get('runner') == 'run_unified_paper_ctc'


def active_ctc_jobs(rows):
    return sum(is_ctc_process(argv) for _, _, argv in rows)


def campaign_ctc_jobs(campaign: Path, rows):
    return sum(is_ctc_process(argv, campaign) for _, _, argv in rows)


def missing_jobs(campaign: Path):
    return [task for task in read(campaign / 'queue.json')['tasks']
            if not Path(task['result']).is_file()]


def launch_pool(campaign: Path, name: str, host: str, interpreter: str,
                slots_per_gpu: int, prefix: str, rows, children):
    metadata = read(campaign / 'campaign.json')
    gpus = metadata['evaluation_hosts'][host]
    jobs = missing_jobs(campaign)
    active = active_workers(campaign, prefix, rows)
    started = []
    if jobs and not (campaign / 'USER_EVALUATION_PAUSED.json').exists():
        for gpu in gpus:
            for index in range(slots_per_gpu):
                slot = f'{prefix}_{host}_gpu{gpu}_{index}'
                if slot in active:
                    continue
                if name == 'ctc':
                    outside_jobs = max(0, active_ctc_jobs(rows) - campaign_ctc_jobs(campaign, rows))
                    if outside_jobs + len(active) >= 2:
                        break
                command = [interpreter, '-u', str(RUNNER), '--campaign', str(campaign),
                           '--worker', '--host-label', host, '--gpu', str(gpu),
                           '--slot', slot, '--python', interpreter,
                           '--queue-file', str(campaign / 'queue.json')]
                worker_env = os.environ.copy()
                worker_env.update({key: str(value)
                                   for key, value in metadata.get('environment', {}).items()})
                log_path = campaign / 'logs' / f'worker_{slot}.log'
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open('a') as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=worker_env, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                children[slot] = child
                active[slot] = child.pid
                started.append({'slot': slot, 'pid': child.pid})
                rows.append((child.pid, os.getpid(), command))
    status = {
        'time': time.time(), 'pid': os.getpid(), 'host': host,
        'campaign': str(campaign), 'queue': str(campaign / 'queue.json'),
        'outputs_present': len(read(campaign / 'queue.json')['tasks']) - len(jobs),
        'jobs': len(read(campaign / 'queue.json')['tasks']),
        'active_workers': active, 'started': started,
        'active_ctc_jobs_hostwide': active_ctc_jobs(rows),
        'slots_per_gpu': slots_per_gpu,
    }
    write(campaign / f'watch_{host}.json', status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ctc-campaign', type=Path, required=True)
    parser.add_argument('--cache-campaign', type=Path, required=True)
    parser.add_argument('--main-campaign', type=Path, required=True)
    parser.add_argument('--host', default=socket.gethostname())
    parser.add_argument('--python', default='/data_2/suxin/eval_envs/hs6_protocol_v2/bin/python')
    parser.add_argument('--cache-slots-per-gpu', type=int, default=1)
    parser.add_argument('--main-slots-per-gpu', type=int, default=5)
    parser.add_argument('--loop', action='store_true')
    args = parser.parse_args()
    children = {}
    while True:
        rows = processes()
        for slot, child in list(children.items()):
            if child.poll() is not None:
                children.pop(slot, None)
        ctc = launch_pool(args.ctc_campaign.resolve(), 'ctc', args.host,
                          args.python, 1, 'splusb_fmid_ctc', rows, children)
        rows = processes()
        cache = launch_pool(args.cache_campaign.resolve(), 'cache', args.host,
                            args.python, args.cache_slots_per_gpu,
                            'splusb_fmid_cache', rows, children)
        rows = processes()
        main_pool = launch_pool(args.main_campaign.resolve(), 'main', args.host,
                                args.python, args.main_slots_per_gpu,
                                'splusb_fmid_main', rows, children)
        print(json.dumps({'ctc': ctc, 'cache': cache, 'main': main_pool}), flush=True)
        if not args.loop:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
