"""Maintain two-host workers and report actual four-checkpoint ID progress."""
import concurrent.futures
import fcntl
import json
import shlex
import subprocess
import time
from pathlib import Path

from prepare_scale_seed_id_20261031 import AUDIT, HOSTS, OUT, ROOT, read, write
from unified_paper_transport import local_host, ssh

PY = '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
TARGET_GPUS = {'5090-zxr': [0, 1, 2, 3], '3090-qi': [2, 5]}


def gpu_snapshot(host):
    query = 'nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits'
    command = (['nvidia-smi', '--query-gpu=index,memory.used,memory.total',
                '--format=csv,noheader,nounits'] if local_host(host)
               else ssh(host) + [query])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=12, check=True)
        rows = {}
        for line in result.stdout.splitlines():
            index, used, total = (int(value.strip()) for value in line.split(','))
            if index in TARGET_GPUS[host]:
                fraction = used / total
                rows[str(index)] = dict(used_mib=used, total_mib=total,
                                        fraction=round(fraction, 4),
                                        status='below_40' if fraction < .40 else
                                               'above_60' if fraction > .60 else 'in_range')
        return rows
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return dict(error=str(error))


def launch(host, gpu, lane, queue, slot=None):
    args = [PY, str(ROOT / 'scripts/launch_unified_priority_worker.py'),
            '--host-label', host, '--gpu', str(gpu), '--queue', queue,
            '--slot', slot or f'scale_seed_id31_{lane}']
    command = args if local_host(host) else ssh(host) + [shlex.join(args)]
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=25)
        return dict(host=host, gpu=gpu, lane=lane, returncode=result.returncode,
                    output=result.stdout[-500:], error=result.stderr[-500:])
    except subprocess.TimeoutExpired:
        return dict(host=host, gpu=gpu, lane=lane, error='launch timed out')


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    with (AUDIT / 'watch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        tasks = read(OUT / 'scale_seed_id_20261031_queue.json')['tasks']
        pending = [job for job in tasks if not Path(job['result']).is_file()]
        failures = []
        for job in pending:
            attempts = OUT / 'states' / f'{job["key"]}_attempts.json'
            if attempts.is_file() and read(attempts).get('attempts', 0) >= 2:
                failures.append(dict(key=job['key'], attempts=read(attempts), log=job['log']))
        requests = []
        models = [row['model'] for row in read(AUDIT / 'admission.json')['models']]
        for lane in ('fast', 'ctc', 'rsna'):
            if lane == 'rsna':
                jobs = [job for job in pending if job['entrypoint'] == 'run_unified_paper_rsna.py']
            else:
                jobs = [job for job in pending if (job['task'] == 'cell_tracking') == (lane == 'ctc')]
            grouped = [[job for job in jobs if job['model'] == model] for model in models]
            jobs = [group[index] for index in range(max(map(len, grouped), default=0))
                    for group in grouped if index < len(group)]
            name = f'scale_seed_id_20261031_{lane}_queue.json'
            path = OUT / name
            content = dict(tasks=jobs)
            if not path.is_file() or read(path) != content:
                write(path, content)
            if not jobs:
                continue
            for host in HOSTS:
                gpus = [0, 1, 2, 3] if host == '5090-zxr' else list(range(8))
                if lane == 'ctc':
                    gpus = [2] if host == '5090-zxr' else [7, 6, 1, 3]
                elif lane == 'rsna':
                    gpus = [3] if host == '5090-zxr' else [2]
                requests.extend((host, gpu, lane, name) for gpu in gpus)
                if lane == 'rsna' and host == '5090-zxr':
                    requests.extend((host, 3, lane, name, f'scale_seed_id31_rsna_extra{index}')
                                    for index in (1, 2, 3))
                if lane == 'rsna' and host == '3090-qi':
                    requests.extend((host, 2, lane, name, f'scale_seed_id31_rsna_extra{index}')
                                    for index in (1, 2, 3))
                if lane == 'fast':
                    targets = [0, 1, 2, 3] if host == '5090-zxr' else [2, 5]
                    requests.extend((host, gpu, lane, name, f'scale_seed_id31_extra{index}')
                                    for gpu in targets for index in (1, 2))
                    if host == '3090-qi':
                        requests.append((host, 2, lane, name, 'scale_seed_id31_extra3'))
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            launched = list(pool.map(lambda item: launch(*item), requests))
        summary = {}
        for model in read(AUDIT / 'admission.json')['models']:
            model_jobs = [job for job in tasks if job['model'] == model['model']]
            summary[model['model']] = dict(total=len(model_jobs),
                result_files_present=sum(Path(job['result']).is_file() for job in model_jobs))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            snapshots = dict(zip(HOSTS, pool.map(gpu_snapshot, HOSTS)))
        write(AUDIT / 'status.json', dict(time=time.time(), models=summary,
              pending=len(pending), failures=failures, launched=launched,
              gpu_target_fraction=[.40, .60], target_gpu_memory=snapshots,
              note='Result-file presence is not scientific validation; use canonical metric audit for acceptance.'))
        print(json.dumps(dict(models=summary, pending=len(pending), failures=len(failures))))


if __name__ == '__main__':
    main()
