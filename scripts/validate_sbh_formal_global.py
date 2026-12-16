#!/usr/bin/env python3
"""Validate formal global results and release completed feature caches."""

import fcntl
import json
import math
import os
from pathlib import Path
import time

import numpy as np


BASE = Path(os.environ.get('HS6_FORMAL_BASE',
                           '/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0'))
OUT = BASE / 'repo/outputs/02_eval_runs/unified_paper'


def validate(job):
    result = Path(job['result'])
    record = json.loads(result.read_text())
    if (record.get('protocol') != 'bio-eval-union-v4'
            or record.get('model') != job['model']
            or record.get('dataset') != job['dataset']):
        raise ValueError('Model, dataset, or formal protocol mismatch')
    prediction = Path(record['prediction_path'])
    manifest = Path(record['sample_manifest'])
    if not prediction.is_file() or not manifest.is_file():
        raise FileNotFoundError('Missing prediction or sample manifest')
    members = json.loads(manifest.read_text())
    with np.load(prediction) as pack:
        sample_ids = pack['sample_id'].tolist()
    if len(sample_ids) != record['n_test'] or len(members['test']) != record['n_test']:
        raise ValueError('Test sample count mismatch')
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError('Duplicate test sample IDs')
    if sample_ids != [item[0] for item in members['test']]:
        raise ValueError('Prediction membership differs from manifest')
    for metric in ('accuracy', 'balanced_accuracy', 'macro_f1', 'r2', 'spearman', 'mae'):
        if metric in record and not math.isfinite(float(record[metric])):
            raise ValueError(f'Non-finite {metric}')
    return result.parent


def main():
    with (OUT / 'formal_validation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = json.loads((OUT / 'global_queue.json').read_text())['tasks']
        valid = []
        invalid = []
        removed = 0
        for job in queue:
            if not Path(job['result']).is_file():
                continue
            try:
                directory = validate(job)
            except (OSError, ValueError, KeyError, TypeError) as error:
                invalid.append(dict(task=job['key'], error=repr(error)))
                continue
            valid.append(job['key'])
            for name in ('train_features.npz', 'test_features.npz'):
                cache = directory / name
                if cache.is_file():
                    cache.unlink()
                    removed += 1
        status = dict(updated=time.time(), expected=len(queue), validated=len(valid),
                      invalid=invalid, cache_files_removed=removed,
                      pending=len(queue) - len(valid) - len(invalid))
        destination = OUT / 'formal_validation_status.json'
        temporary = destination.with_suffix(f'.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(destination)
        print(json.dumps({key: status[key] for key in
                          ('expected', 'validated', 'pending', 'cache_files_removed')}))


if __name__ == '__main__':
    main()
