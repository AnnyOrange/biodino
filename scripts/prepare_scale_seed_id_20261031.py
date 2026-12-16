"""Register four frozen 1PB/100TB repeats for the existing FM ID protocol."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
RUNS = Path('/mnt/liyixin22/seed_repeats_1pb_100tb_20261028')
AUDIT = OUT / 'audits/scale_seed_id_20261031'
HOSTS = ['5090-zxr', '3090-qi']
SELECTION = {'1pb_seed1': 4999, '1pb_seed2': 3499,
             '100tb_seed1': 7999, '100tb_seed3': 5999}
QUEUES = ['global_queue.json', 'lc25000_grouped_queue.json',
          'retrieval_queue.json', 'hpa_retrieval_queue.json',
          'rxrx1_retrieval_queue.json', 'rxrx3_retrieval_queue.json',
          'detection_queue.json', 'ctc_queue.json',
          'bbbc038_official_queue.json', 'native_detection_queue.json',
          'nucls_queue.json', 'film_queue.json', 'bone_age_queue.json',
          'rsna_queue.json']


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def specs():
    result = []
    for run, step in SELECTION.items():
        base = RUNS / run
        checkpoint = base / 'ckpt' / str(step) / 'checkpoint.pth'
        config = base / 'config.yaml'
        if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000_000:
            raise ValueError(f'Missing or incomplete checkpoint: {checkpoint}')
        if not config.is_file():
            raise ValueError(f'Missing training config: {config}')
        result.append(dict(model=f'biodino_{run}_ck{step}', checkpoint=str(checkpoint),
                           train_config=str(config), checkpoint_sha256=fingerprint(checkpoint),
                           train_config_sha256=fingerprint(config), kind='biodino',
                           step=step, min_free_mib=8000,
                           selection_note='User fixed this step before the new FM ID evaluations; separate training seed.'))
    return result


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    chosen = specs()
    with (OUT / 'locks/model_admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config_path = OUT / 'config.json'
        config = read(config_path)
        known = {model['model']: model for model in config['models']}
        for spec in chosen:
            old = known.get(spec['model'])
            if old and old['checkpoint_sha256'] != spec['checkpoint_sha256']:
                raise ValueError(f'Model ID already refers to different weights: {spec["model"]}')
            if not old:
                config['models'].append(spec)
        write(config_path, config)
        for name in QUEUES:
            path = OUT / name
            queue = read(path)
            templates = [job for job in queue['tasks'] if job['model'] == 'biodino_1tb_l']
            if not templates:
                raise ValueError(f'No canonical ID template in {path}')
            keys = {job['key'] for job in queue['tasks']}
            for spec in chosen:
                for template in templates:
                    job = json.loads(json.dumps(template).replace('biodino_1tb_l', spec['model']))
                    job['allowed_hosts'] = HOSTS
                    # Selection is model-specific; a cloned template hash is never valid.
                    if job.get('selection_locked_sha256'):
                        selection = Path(job['selection_locked'])
                        if selection.is_file():
                            job['selection_locked_sha256'] = fingerprint(selection)
                        else:
                            job.pop('selection_locked_sha256')
                    if job['key'] not in keys:
                        queue['tasks'].append(job)
                        keys.add(job['key'])
            write(path, queue)
    for spec in chosen:
        subprocess.run([sys.executable, str(ROOT / 'scripts/admit_unified_biodino_spatial_gaps.py'),
                        '--model', spec['model'], '--allowed-hosts', *HOSTS], check=True)
    jobs = {}
    for name in QUEUES + ['segmentation_cache_queue.json', 'segmentation_queue.json']:
        for job in read(OUT / name)['tasks']:
            if job['model'] not in {s['model'] for s in chosen} or job.get('blocked_reason'):
                continue
            if job['dataset'] == 'multimodal_cellseg' and 'neurips22-author-public52-v2' not in str(job):
                continue
            if not Path(job['result']).is_file():
                jobs[job['key']] = job
    priority = OUT / 'scale_seed_id_20261031_queue.json'
    write(priority, dict(tasks=list(jobs.values()), scope='FM matched ID tasks; four user-fixed checkpoints; qi/zxr only'))
    write(AUDIT / 'admission.json', dict(time=time.time(), models=chosen,
                                       priority_jobs=len(jobs), queue=str(priority),
                                       hosts=HOSTS, task_templates=QUEUES))
    print(json.dumps(dict(models=[s['model'] for s in chosen], jobs=len(jobs))))


if __name__ == '__main__':
    main()
