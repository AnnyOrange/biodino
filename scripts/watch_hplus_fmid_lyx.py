#!/usr/bin/env python3
"""Keep the isolated H+ formal FM-ID queue running on lyx-xr GPUs 2-5."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


BASE = Path('/data/xuzijing/hs6_hplus_20tb_fmid')
ROOT = BASE / 'repo'
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
PYTHON = Path('/data/xuzijing/eval_envs/hs6_protocol_v2/bin/python')
SCRIPT = ROOT / 'scripts/unified_paper_queue.py'
QUEUES = ('global_queue.json', 'retrieval_queue.json',
          'segmentation_cache_queue.json', 'segmentation_queue.json',
          'detection_queue.json', 'ctc_queue.json',
          'lc25000_rebuild_queue.json', 'lc25000_grouped_queue.json')
REFERENCE = Path('/data/xuzijing/l20tb_selected29_dense_20261021/unified_paper')
REFERENCE_OUT = REFERENCE / 'outputs/02_eval_runs/unified_paper'
COMPLETION = ROOT / 'scripts/prepare_sbh_fmid_lyx_completion.py'
VALIDATORS = ('manage_sbh_formal_segmentation_seed0.py',
              'validate_sbh_formal_global.py', 'validate_sbh_formal_retrieval.py',
              'validate_sbh_fmid_completion_lyx.py')


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def existing_workers():
    workers = set()
    target = os.fsencode(SCRIPT)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            parts = (proc / 'cmdline').read_bytes().split(b'\0')
            if target not in parts:
                continue
            args = [os.fsdecode(part) for part in parts if part]
            workers.add((int(args[args.index('--gpu') + 1]),
                         args[args.index('--queue-file') + 1]))
        except (OSError, ValueError, IndexError):
            continue
    return workers


def run_once(last_validation):
    env = dict(os.environ, UNIFIED_PAPER_PYTHON=str(PYTHON),
               UNIFIED_PAPER_BENCHMARK_ROOT='/data/benchmark',
               UNIFIED_PAPER_CANONICAL_BENCHMARK_ROOT='/data/benchmark',
               HS6_FORMAL_BASE=str(BASE))
    registered = json.loads((OUT / 'config.json').read_text()).get('selected_models', [])
    completed = {task['model'] for task in
                 json.loads((OUT / 'detection_queue.json').read_text())['tasks']}
    if any(model not in completed for model in registered):
        with (OUT / 'logs/sbh_fmid_completion_registration.log').open('a') as stream:
            subprocess.run([str(PYTHON), str(COMPLETION), '--base', str(BASE),
                            '--reference', str(REFERENCE), '--build'],
                           cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=300, check=True)
    progress = {}
    for filename in QUEUES:
        tasks = json.loads((OUT / filename).read_text())['tasks']
        progress[filename] = dict(done=sum(Path(task['result']).is_file() for task in tasks),
                                  expected=len(tasks))
    pending = any(row['done'] < row['expected'] for row in progress.values())
    workers = existing_workers()
    started = []
    if pending and not (BASE / 'EVALUATION_PAUSED').exists():
        for gpu in (2, 3, 4, 5):
            for slot, filename in enumerate(QUEUES):
                queue = OUT / filename
                if progress[filename]['done'] == progress[filename]['expected']:
                    continue
                if (gpu, str(queue)) in workers:
                    continue
                log = OUT / 'logs' / f'worker_gpu{gpu}_slot{slot}.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                command = [str(PYTHON), '-u', str(SCRIPT), '--gpu', str(gpu),
                           '--host-label', '5090-lyx-xr', '--queue-file', str(queue),
                           '--model-kind', 'biodino', '--slot', str(slot)]
                with log.open('a') as stream:
                    child = subprocess.Popen(command, env=env, cwd=ROOT,
                                             stdout=stream, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
                started.append(dict(gpu=gpu, queue=filename, pid=child.pid))
        grouped = OUT / 'lc25000_grouped_queue.json'
        if (progress['lc25000_grouped_queue.json']['done'] <
                progress['lc25000_grouped_queue.json']['expected'] and
                (-1, str(grouped)) not in workers):
            log = OUT / 'logs/worker_cpu_lc25000_grouped.log'
            command = [str(PYTHON), '-u', str(SCRIPT), '--cpu', '--gpu', '-1',
                       '--host-label', '5090-lyx-xr', '--queue-file', str(grouped),
                       '--model-kind', 'biodino', '--slot', 'lc25000_grouped_cpu']
            with log.open('a') as stream:
                child = subprocess.Popen(command, env=env, cwd=ROOT,
                                         stdout=stream, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            started.append(dict(gpu='cpu', queue='lc25000_grouped_queue.json', pid=child.pid))
    now = time.time()
    if pending and now - last_validation > 300:
        for script in VALIDATORS:
            with (OUT / 'logs' / f'{script}.log').open('a') as stream:
                subprocess.run([str(PYTHON), str(ROOT / 'scripts' / script)],
                               env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                               timeout=300, check=False)
        last_validation = now
    write(OUT / 'hplus_lyx_watch_status.json',
          dict(updated=time.time(), progress=progress, pending=pending,
               workers=len(workers), started=started, last_validation=last_validation))
    return last_validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    status_path = OUT / 'hplus_lyx_watch_status.json'
    try:
        last_validation = json.loads(status_path.read_text()).get('last_validation', 0)
    except (OSError, ValueError):
        last_validation = 0
    with (OUT / 'hplus_lyx_watch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            try:
                last_validation = run_once(last_validation)
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired,
                    subprocess.CalledProcessError) as exc:
                write(status_path, dict(updated=time.time(), error=repr(exc),
                                        last_validation=last_validation))
            if args.once:
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
