#!/usr/bin/env python3
"""Admit dense feature jobs gradually and remove verified completed caches."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np


BASE = Path(os.environ.get('HS6_FORMAL_BASE',
                           '/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0'))
OUT = BASE / 'repo/outputs/02_eval_runs/unified_paper'
MAX_INFLIGHT = 6
MIN_FREE_GIB = 200


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def complete(job):
    path = Path(job['result'])
    if not path.is_file():
        return False
    try:
        result = json.loads(path.read_text())
        prediction = Path(result['prediction_path'])
        manifest = Path(result['sample_manifest'])
        if not prediction.is_file() or not manifest.is_file():
            return False
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != result['sample_manifest_sha256']:
            return False
        samples = json.loads(manifest.read_text())['samples']
        with np.load(prediction) as payload:
            indices = payload['sample_index']
        return (len(indices) == len(samples) and np.array_equal(indices, np.arange(len(samples)))
                and result['model'] == job['model'] and result['dataset'] == job['dataset']
                and result['budget'] == job['budget'] and result['seed'] == 0
                and result['split'] == job['split']
                and result['sample_manifest_status'] == 'verified'
                and all(row['sample_index'] == i for i, row in enumerate(samples)))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def main():
    with (OUT / 'formal_segmentation_manager.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (BASE / 'EVALUATION_PAUSED').exists():
            return
        plan = json.loads((OUT / 'segmentation_cache_plan.json').read_text())['tasks']
        queue_path = OUT / 'segmentation_cache_queue.json'
        queue = json.loads(queue_path.read_text())
        heads = json.loads((OUT / 'segmentation_queue.json').read_text())['tasks']
        by_cell = {}
        for job in heads:
            by_cell.setdefault((job['model'], job['dataset'], job['split']), []).append(job)
        cleaned, invalid = 0, []
        for job in queue['tasks']:
            completion = Path(job['result'])
            marker = completion.parent / 'formal_cache_released.json'
            if marker.is_file() or not completion.is_file():
                continue
            partners = by_cell[job['model'], job['dataset'], job['split']]
            if not all(complete(head) for head in partners):
                if all(Path(head['result']).is_file() for head in partners):
                    invalid.append(job['key'])
                continue
            caches = json.loads(completion.read_text())['caches']
            for row in caches.values():
                path = Path(row['path'])
                if path.is_file():
                    path.unlink()
                    cleaned += 1
            write(marker, dict(model=job['model'], dataset=job['dataset'],
                               split=job['split'], verified_heads=[h['result'] for h in partners],
                               released=time.time()))
        existing = {job['key'] for job in queue['tasks']}
        inflight = sum(1 for job in queue['tasks'] if not
                       (Path(job['result']).parent / 'formal_cache_released.json').is_file())
        free_gib = os.statvfs(BASE).f_bavail * os.statvfs(BASE).f_frsize / 1024**3
        added = []
        previous = {}
        for job in plan:
            model = job['model']
            prior = previous.get(model)
            previous[model] = job
            if job['key'] in existing:
                continue
            if (inflight >= MAX_INFLIGHT or free_gib < MIN_FREE_GIB or
                    (prior and not (Path(prior['result']).parent /
                                   'formal_cache_released.json').is_file())):
                continue
            queue['tasks'].append(job)
            existing.add(job['key'])
            inflight += 1
            added.append(job['key'])
        if added:
            write(queue_path, queue)
        write(OUT / 'formal_segmentation_manager_status.json',
              dict(updated=time.time(), planned=len(plan), queued=len(queue['tasks']),
                   inflight=inflight, free_disk_gib=round(free_gib, 1),
                   added=added, cache_files_removed=cleaned, invalid_results=invalid,
                   completed_heads=sum(complete(job) for job in heads),
                   expected_heads=len(heads)))
        print(json.dumps(dict(queued=len(queue['tasks']), inflight=inflight,
                              added=len(added), cleaned=cleaned, invalid=len(invalid))))


if __name__ == '__main__':
    main()
