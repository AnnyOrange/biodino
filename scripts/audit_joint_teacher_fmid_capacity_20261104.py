"""Audit live GPU capacity and add campaign workers on lightly loaded cards."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/run_joint_teacher_eval_20261102.py'
WATCHER = ROOT / 'scripts/watch_joint_teacher_eval_20261102.py'
DEFAULT_CAMPAIGN = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'


def gpu_snapshot(gpu: int) -> dict:
    row = subprocess.check_output(
        ['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True, timeout=15).strip()
    used, total, utilization = (float(value.strip()) for value in row.split(','))
    return dict(gpu=gpu, used_mib=used, total_mib=total,
                used_ratio=used / total, utilization_pct=utilization)


def own_worker_counts(campaign: Path, host: str, gpus: list[int]) -> dict[int, int]:
    counts = {gpu: 0 for gpu in gpus}
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [os.fsdecode(value) for value in proc.read_bytes().split(b'\0') if value]
            if str(RUNNER) not in argv or '--worker' not in argv or '--campaign' not in argv:
                continue
            if argv[argv.index('--campaign') + 1] != str(campaign) or '--host-label' not in argv:
                continue
            if argv[argv.index('--host-label') + 1] != host or '--gpu' not in argv:
                continue
            gpu = int(argv[argv.index('--gpu') + 1])
            if gpu in counts:
                counts[gpu] += 1
        except (OSError, ValueError, IndexError):
            continue
    return counts


def active_job_counts(campaign: Path, host: str, gpus: list[int]) -> dict[int, int]:
    counts = {gpu: 0 for gpu in gpus}
    now = time.time()
    for path in (campaign / 'states').glob('worker_*.json'):
        try:
            state = json.loads(path.read_text())
            if (state.get('host') == host and state.get('status') == 'running'
                    and now - state.get('heartbeat', 0) < 120):
                gpu = int(state['gpu'])
                if gpu in counts:
                    counts[gpu] += 1
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return counts


def host_ram_gate(campaign: Path, host: str) -> dict:
    try:
        import sys
        sys.path.insert(0, str(ROOT / 'scripts'))
        from unified_paper_host_admission import launch_ready
        queue = json.loads((campaign / 'queue.json').read_text())['tasks']
        task = next(task for task in queue if host in task.get('allowed_hosts', []))
        fits, details = launch_ready(task)
        return dict(fits=fits, **details)
    except Exception as error:
        return dict(error=f'{type(error).__name__}: {error}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--host', required=True)
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--threshold', type=float, default=0.40)
    parser.add_argument('--max-utilization-pct', type=float, default=100.0)
    parser.add_argument('--slots-cap', type=int, default=8)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    gpus = [int(value) for value in args.gpus.split(',') if value]
    if (not gpus or not 0 < args.threshold < 1 or
            not 0 <= args.max_utilization_pct <= 100 or not 1 <= args.slots_cap <= 8):
        parser.error('invalid GPU list, threshold, or slot cap')

    meta = json.loads((campaign / 'campaign.json').read_text())
    allowed = meta.get('evaluation_hosts', {})
    if isinstance(allowed, list):
        allowed = {name: [0, 1, 2, 3] for name in allowed}
    if args.host not in allowed or any(gpu not in allowed[args.host] for gpu in gpus):
        parser.error('host/GPU set is not authorized by campaign.json')

    snapshots = [gpu_snapshot(gpu) for gpu in gpus]
    workers = own_worker_counts(campaign, args.host, gpus)
    active = active_job_counts(campaign, args.host, gpus)
    ram = host_ram_gate(campaign, args.host)
    selected = ([row['gpu'] for row in snapshots
                 if row['used_ratio'] < args.threshold
                 and row['utilization_pct'] <= args.max_utilization_pct
                 and workers[row['gpu']] < args.slots_cap]
                if ram.get('fits') is True else [])
    event = dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 host=args.host, threshold=args.threshold,
                 max_utilization_pct=args.max_utilization_pct, slots_cap=args.slots_cap,
                 gpus=snapshots,
                 workers={str(gpu): workers[gpu] for gpu in gpus},
                 active_tasks={str(gpu): active[gpu] for gpu in gpus},
                 host_ram_gate=ram,
                 selected_for_worker_addition=selected,
                 admission='unchanged shared RAM/GPU gates apply to every task')
    if ram.get('fits') is not True:
        event['worker_addition_blocked_reason'] = 'shared host RAM admission is not currently available'
    if selected:
        command = [sys.executable, str(WATCHER), '--campaign', str(campaign), '--launch',
                   '--host', args.host, '--gpus', ','.join(map(str, selected)),
                   '--slots-per-gpu', str(args.slots_cap)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=300)
        event['watcher_returncode'] = result.returncode
        event['watcher_stdout'] = result.stdout[-4000:]
        event['watcher_stderr'] = result.stderr[-4000:]
    else:
        event['watcher_returncode'] = None

    log = campaign / 'capacity_audit_20261104.jsonl'
    with log.open('a') as stream:
        stream.write(json.dumps(event, ensure_ascii=True) + '\n')
    print(json.dumps(event, ensure_ascii=False))


if __name__ == '__main__':
    main()
