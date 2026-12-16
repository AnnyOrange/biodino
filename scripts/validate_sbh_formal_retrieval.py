#!/usr/bin/env python3
"""Verify completed seed0 retrieval jobs before deleting frozen feature caches."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


BASE = Path(os.environ.get('HS6_FORMAL_BASE',
                           '/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0'))
OUT = BASE / 'repo/outputs/02_eval_runs/unified_paper'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def validate(job):
    result = Path(job['result'])
    record = json.loads(result.read_text())
    if (record.get('model') != job['model'] or record.get('dataset') != job['dataset']
            or record.get('seed_policy') != 'user_requested_seed0_only'
            or record.get('completed_clustering_seeds') != 1):
        raise ValueError('Result identity, seed policy, or completed seed count differs')
    retrieval = json.loads(Path(record['retrieval_result']).read_text())
    clustering = json.loads(Path(record['clustering_results'][0]).read_text())
    if (len(record['clustering_results']) != 1 or clustering.get('seed') != 0
            or clustering.get('required_seeds') != 1
            or retrieval.get('model') != job['model']
            or clustering.get('model') != job['model']):
        raise ValueError('Missing or mismatched seed0 artifacts')
    for entry in (retrieval, clustering):
        prediction = Path(entry['prediction_path'])
        if not prediction.is_file() or digest(prediction) != entry['prediction_sha256']:
            raise ValueError('Prediction file missing or hash changed')
    if digest(Path(record['manifest'])) != record['manifest_sha256']:
        raise ValueError('Source manifest changed')
    return result.parent


def main():
    with (OUT / 'formal_retrieval_validation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = json.loads((OUT / 'retrieval_queue.json').read_text())['tasks']
        valid, invalid = [], []
        removed = 0
        for job in queue:
            if not Path(job['result']).is_file():
                continue
            try:
                directory = validate(job)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                invalid.append(dict(task=job['key'], error=repr(error)))
                continue
            valid.append(job['key'])
            if (job['dataset'] == 'lc25000' and not
                    (OUT / 'results' / job['model'] / 'global/lc25000/component_result.json').is_file()):
                continue
            for cache in list(directory.glob('*features.npz')) + list(directory.glob('features.npy')):
                cache.unlink()
                removed += 1
        status = dict(updated=time.time(), expected=len(queue), validated=len(valid),
                      invalid=invalid, pending=len(queue) - len(valid) - len(invalid),
                      cache_files_removed=removed)
        destination = OUT / 'formal_retrieval_validation_status.json'
        temp = destination.with_suffix('.tmp')
        temp.write_text(json.dumps(status, indent=2) + '\n')
        temp.replace(destination)
        print(json.dumps({key: status[key] for key in ('expected', 'validated', 'pending',
                                                        'cache_files_removed')}))


if __name__ == '__main__':
    main()
