#!/usr/bin/env python3
"""Register every other 488-step S+/B checkpoint for full FM-ID evaluation."""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
SOURCE = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/unified_paper')
AUDIT = OUT / 'audits/20tb_splus_b_fmid_20261102'
PYTHON = '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
TEMPLATE = 'biodino_1pb_seed1_ck4999'
RUNS = {
    'splus': (Path('/mnt/liyixin22/20tb_splus_deepcad_20261102'), 'deepcad'),
    'b': (Path('/mnt/liyixin22/20tb_b_5090zxr_20261102'), '5090-zxr'),
}
QUEUES = (
    'global_queue.json', 'lc25000_grouped_queue.json',
    'retrieval_queue.json', 'hpa_retrieval_queue.json',
    'rxrx1_retrieval_queue.json', 'rxrx3_retrieval_queue.json',
    'detection_queue.json', 'ctc_queue.json',
    'bbbc038_official_queue.json', 'native_detection_queue.json',
    'nucls_queue.json', 'film_queue.json', 'bone_age_queue.json',
    'rsna_queue.json',
)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and read(path) == value:
        return
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def initialize():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'locks').mkdir(exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    (OUT / 'states').mkdir(exist_ok=True)
    (OUT / 'corrections').mkdir(exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    for source in SOURCE.glob('*.json'):
        if source.name in QUEUES or source.name in (
                'config.json', 'biodino_segmentation_inventory.json',
                'segmentation_cache_queue.json', 'segmentation_queue.json'):
            continue
        target = OUT / source.name
        if not target.exists():
            shutil.copy2(source, target)
    for name in ('validation', 'prepared_inputs', 'manifests', 'provenance', 'anchor_specs'):
        target = OUT / name
        if not target.exists() and (SOURCE / name).exists():
            target.symlink_to(SOURCE / name, target_is_directory=True)
    if not (OUT / 'config.json').exists():
        shutil.copy2(SOURCE / 'config.json', OUT / 'config.json')
    inventory = OUT / 'biodino_segmentation_inventory.json'
    if not inventory.exists():
        cells = [row for row in read(SOURCE / inventory.name)['cells']
                 if row['model'] == 'biodino_1tb_l']
        write(inventory, {'cells': cells, 'scope': 'FM-ID S+/B template and new points'})
    for name in ('segmentation_cache_queue.json', 'segmentation_queue.json'):
        if not (OUT / name).exists():
            write(OUT / name, {'tasks': []})
    for name in QUEUES:
        if not (OUT / name).exists():
            write(OUT / name, {'tasks': []})
    policy = SOURCE / 'gpu_exclusions.json'
    if policy.exists():
        write(OUT / policy.name, read(policy))


def make_readable(host, directory):
    if os.access(directory / 'checkpoint.pth', os.R_OK):
        return True
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6', host,
               'chmod', 'a+rx', str(directory)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=12)
    except subprocess.TimeoutExpired:
        return False
    if result.returncode:
        return False
    return os.access(directory / 'checkpoint.pth', os.R_OK)


def discovered(config):
    known = {row['model']: row for row in config['models']}
    specs, deferred = [], []
    for arm, (run, host) in RUNS.items():
        train_config = run / 'config.yaml'
        for directory in sorted((run / 'ckpt').iterdir(), key=lambda p: p.name):
            if not directory.name.isdigit():
                continue
            step = int(directory.name)
            if step < 3415 or (step - 3415) % 976:
                continue
            if not make_readable(host, directory):
                deferred.append(f'{arm}/{step}: checkpoint not readable')
                continue
            checkpoint = directory / 'checkpoint.pth'
            if checkpoint.stat().st_size < 1_000_000_000:
                deferred.append(f'{arm}/{step}: incomplete checkpoint')
                continue
            model = f'biodino_20tb_{arm}_main_ck{step}'
            stat = checkpoint.stat()
            old = known.get(model)
            if old:
                if (old['checkpoint'] != str(checkpoint) or
                        old['checkpoint_bytes'] != stat.st_size or
                        old['checkpoint_mtime_ns'] != stat.st_mtime_ns):
                    raise ValueError(f'Registered checkpoint changed: {model}')
                continue
            specs.append(dict(model=model, checkpoint=str(checkpoint),
                              checkpoint_sha256=digest(checkpoint),
                              checkpoint_bytes=stat.st_size,
                              checkpoint_mtime_ns=stat.st_mtime_ns,
                              train_config=str(train_config),
                              train_config_sha256=digest(train_config),
                              kind='biodino', step=step, min_free_mib=8000,
                              selection_note='Prospective every-two-checkpoint FM-ID point; 488-step saving yields 976-step evaluation spacing.'))
    return specs, deferred


def clone(template, model):
    raw = json.dumps(template).replace(TEMPLATE, model).replace(str(SOURCE), str(OUT))
    job = json.loads(raw)
    job['allowed_hosts'] = ['5090-zxr', '3090-qi']
    if job.get('selection_locked_sha256'):
        selection = Path(job['selection_locked'])
        if selection.is_file():
            job['selection_locked_sha256'] = digest(selection)
        else:
            job.pop('selection_locked_sha256')
    return job


def register(specs):
    if not specs:
        return
    with (OUT / 'locks/model_admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = read(OUT / 'config.json')
        known = {row['model']: row for row in config['models']}
        for spec in specs:
            prior = known.get(spec['model'])
            if prior and prior != spec:
                raise ValueError(f'Model identity collision: {spec["model"]}')
            if not prior:
                config['models'].append(spec)
        write(OUT / 'config.json', config)
        for name in QUEUES:
            queue = read(OUT / name)
            source = read(SOURCE / name)
            templates = [job for job in source['tasks'] if job['model'] == TEMPLATE]
            if not templates:
                raise ValueError(f'No locked FM-ID template: {name}')
            keys = {job['key'] for job in queue['tasks']}
            for spec in specs:
                for template in templates:
                    job = clone(template, spec['model'])
                    if job['key'] not in keys:
                        queue['tasks'].append(job)
                        keys.add(job['key'])
            write(OUT / name, queue)
    for spec in specs:
        subprocess.run([sys.executable, str(ROOT / 'scripts/admit_unified_biodino_spatial_gaps.py'),
                        '--model', spec['model'], '--allowed-hosts', '5090-zxr', '3090-qi'],
                       check=True, timeout=120)


def dispatch():
    steps = {row['model']: row['step'] for row in read(OUT / 'config.json')['models']
             if row['model'].startswith(('biodino_20tb_splus_main_ck',
                                         'biodino_20tb_b_main_ck'))}
    models = set(steps)
    jobs = {}
    for name in (*QUEUES, 'segmentation_cache_queue.json', 'segmentation_queue.json'):
        for job in read(OUT / name)['tasks']:
            if (job['model'] in models and not job.get('blocked_reason') and
                    (job['dataset'] != 'multimodal_cellseg' or
                     'neurips22-author-public52-v2' in str(job))):
                jobs[job['key']] = job
    grouped = {}
    for job in jobs.values():
        grouped.setdefault(job['model'], []).append(job)
    for model, tasks in grouped.items():
        if len(tasks) != 218:
            raise ValueError(f'{model}: expected 218 locked FM-ID tasks, found {len(tasks)}')
    pending = [job for job in jobs.values() if not Path(job['result']).is_file()]
    pending.sort(key=lambda job: (steps[job['model']], job['key']))
    write(OUT / 'splus_b_fmid_queue.json', {'tasks': pending,
          'scope': 'Full 218-job FM-ID per 976-step S+/B training point; qi/zxr only'})
    return grouped, pending


def launch(gpu, slot):
    command = [PYTHON, str(ROOT / 'scripts/launch_unified_priority_worker.py'),
               '--host-label', '5090-zxr', '--gpu', str(gpu),
               '--queue', 'splus_b_fmid_queue.json',
               '--slot', f'splus_b_fmid_{slot}']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return dict(gpu=gpu, slot=slot, code=result.returncode,
                    output=result.stdout.strip()[-250:], error=result.stderr.strip()[-250:])
    except subprocess.TimeoutExpired:
        return dict(gpu=gpu, slot=slot, error='launcher timeout')


def once():
    initialize()
    config = read(OUT / 'config.json')
    specs, deferred = discovered(config)
    register(specs)
    grouped, pending = dispatch()
    launches = []
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            launches = list(pool.map(lambda pair: launch(*pair),
                                     [(gpu, slot) for gpu in (0, 1, 2, 3)
                                      for slot in range(2)]))
    status = dict(time=time.time(), new_models=[row['model'] for row in specs],
                  deferred=deferred, models={model: dict(total=len(tasks),
                  result_files_present=sum(Path(job['result']).is_file() for job in tasks))
                  for model, tasks in grouped.items()}, pending=len(pending),
                  workers=launches,
                  note='Result-file presence is dispatch progress, not scientific validation.')
    write(AUDIT / 'status.json', status)
    print(json.dumps(dict(new=len(specs), models=len(grouped), pending=len(pending),
                          deferred=deferred)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    os.umask(0)
    while True:
        try:
            once()
        except Exception as error:
            print(f'WATCH ERROR {error!r}', flush=True)
        if not args.watch:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
