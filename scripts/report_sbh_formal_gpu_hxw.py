#!/usr/bin/env python3
"""Record actual admitted FM-ID tests per hxw GPU, distinct from worker slots."""

import json
import os
from pathlib import Path
import subprocess
import time


OUT = Path('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0/repo/outputs/02_eval_runs/unified_paper')
HOST = '5090-hxw-xzj'


def alive(pid):
    try:
        return bool(Path(f'/proc/{pid}/cmdline').read_bytes())
    except (OSError, ValueError):
        return False


def main():
    rows = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True)
    cards = {}
    by_uuid = {}
    for line in rows.splitlines():
        gpu, uuid, used, total, util = [value.strip() for value in line.split(',')]
        gpu, used, total, util = map(int, (gpu, used, total, util))
        by_uuid[uuid] = gpu
        cards[gpu] = dict(memory_used_mib=used, memory_total_mib=total,
                          memory_fraction=round(used / total, 3), utilization_percent=util,
                          admitted_tests=[], waiting_children=0, worker_slots=0)
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
         '--format=csv,noheader,nounits'], text=True)
    gpu_processes = {}
    for line in apps.splitlines():
        fields = [part.strip() for part in line.split(',')]
        if len(fields) == 3 and fields[0] in by_uuid and fields[1].isdigit():
            gpu_processes[int(fields[1])] = by_uuid[fields[0]]
    for path in (OUT / 'states').glob(f'worker_{HOST}_gpu*_slot*.json'):
        try:
            state = json.loads(path.read_text())
            pid, gpu = int(state['pid']), int(state['gpu'])
            if gpu not in cards or not alive(pid):
                continue
            if b'unified_paper_queue.py' not in Path(f'/proc/{pid}/cmdline').read_bytes():
                continue
            cards[gpu]['worker_slots'] += 1
            child = state.get('child_pid')
            if not child or not alive(int(child)):
                continue
            if b'/scripts/run_' not in Path(f'/proc/{child}/cmdline').read_bytes():
                continue
            reservation = OUT / 'gpu_reservations' / f'process_{os.uname().nodename}_{child}.json'
            evidence = json.loads(reservation.read_text()) if reservation.is_file() else {}
            started = Path(f'/proc/{child}/stat').read_text().rsplit(')', 1)[1].split()[19]
            if (evidence.get('status') == 'admitted' and evidence.get('task') == state.get('task')
                    and evidence.get('start_ticks') == started and gpu_processes.get(int(child)) == gpu):
                cards[gpu]['admitted_tests'].append(state['task'])
            else:
                cards[gpu]['waiting_children'] += 1
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for card in cards.values():
        card['admitted_count'] = len(card['admitted_tests'])
        card['user_floor_met'] = (card['admitted_count'] >= 5 and
                                  card['memory_fraction'] >= 0.6)
    from unified_paper_host_admission import launch_ready
    from unified_paper_memory import memory
    fits, details = launch_ready(dict(entrypoint='run_unified_paper_global.py',
                                      host_peak_mib=8192))
    total, _ = memory()
    max_minimum_peak_jobs = int((total * 0.8) // (8 * 1024**3))
    report = dict(updated=time.time(), cards=cards,
                  another_8gib_task_fits_host=bool(fits), host_admission=details,
                  max_8gib_tasks_under_20_percent_host_reserve=max_minimum_peak_jobs,
                  required_for_five_per_gpu=40,
                  five_per_gpu_host_feasible_at_minimum_peak=max_minimum_peak_jobs >= 40,
                  scope='Real admitted children only; controller slots and loading/waiting children excluded')
    destination = OUT / 'formal_gpu_actual_status.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(destination)
    print(json.dumps({gpu: dict(admitted=card['admitted_count'],
                               memory_mib=card['memory_used_mib'], util=card['utilization_percent'])
                      for gpu, card in cards.items()}))


if __name__ == '__main__':
    main()
