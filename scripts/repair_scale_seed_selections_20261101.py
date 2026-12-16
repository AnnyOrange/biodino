"""Verify model-specific validation selections and repair cloned queue locks."""
import hashlib
import json
import math
import time
from pathlib import Path

from prepare_scale_seed_id_20261031 import AUDIT, OUT, QUEUES, SELECTION, read, write


def sha(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def verify(model, dataset):
    directory = OUT / 'results' / model / dataset
    path = directory / 'selected_recipe.json'
    recipe = read(path)
    candidates = recipe['candidates']
    if dataset == 'nucls_qc':
        config = OUT / 'nucls_native_config.json'
        metric = 'bbox_ap_50_95'
        assert recipe['selection_fold'] == 1 and recipe['fold2_5_scores_used'] is False
        assert recipe['config_sha256'] == sha(config)
        assert {c['learning_rate'] for c in candidates} == set(read(config)['learning_rates'])
        valid = [c for c in candidates if c['status'] == 'complete' and math.isfinite(c['validation'][metric])]
    else:
        manifest = OUT.parents[1] / '02_eval_inputs/formal_v4/rsna_pneumonia_manifest.json'
        metric = 'rsna_mean_precision'
        assert recipe['test_used'] is False and recipe['manifest_sha256'] == sha(manifest)
        assert {c['learning_rate'] for c in candidates} == {0.001, 0.005}
        valid = candidates
    assert valid
    winner = max(valid, key=lambda c: (c['validation'][metric], -c['learning_rate']))
    assert recipe['selected'] == winner
    for candidate in valid:
        state = Path(candidate['state'])
        assert state.is_file() and state.stat().st_size > 0 and directory in state.parents
    return str(path), sha(path)


def main():
    models = [f'biodino_{run}_ck{step}' for run, step in SELECTION.items()]
    selections = {(model, dataset): verify(model, dataset)
                  for model in models for dataset in ('nucls_qc', 'rsna_pneumonia')}
    queue_names = QUEUES + ['segmentation_cache_queue.json', 'segmentation_queue.json',
                            'scale_seed_id_20261031_queue.json',
                            'scale_seed_id_20261031_fast_queue.json',
                            'scale_seed_id_20261031_ctc_queue.json']
    touched = {}
    retries = []
    for name in queue_names:
        path = OUT / name
        if not path.exists():
            continue
        queue = read(path)
        count = 0
        for job in queue['tasks']:
            dataset = 'rsna_pneumonia' if job.get('dataset') == 'xray_chest' else job.get('dataset')
            selection = selections.get((job.get('model'), dataset))
            if not selection or not job.get('selection_locked_sha256'):
                continue
            assert job['selection_locked'] == selection[0]
            if job['selection_locked_sha256'] != selection[1]:
                job['selection_locked_sha256'] = selection[1]
                count += 1
        if count:
            write(path, queue)
            touched[name] = count
    priority = read(OUT / 'scale_seed_id_20261031_queue.json')['tasks']
    for job in priority:
        dataset = 'rsna_pneumonia' if job.get('dataset') == 'xray_chest' else job.get('dataset')
        if (job.get('model'), dataset) not in selections or Path(job['result']).exists():
            continue
        attempt_path = OUT / 'states' / f'{job["key"]}_attempts.json'
        if not attempt_path.exists():
            continue
        prior = read(attempt_path)
        if prior.get('attempts', 0) < 2:
            continue
        log = Path(job['log'])
        last_run = log.read_text(errors='replace').rsplit('\nSTART ', 1)[-1]
        if 'Locked validation selection changed before independent fit' not in last_run:
            continue
        retries.append(dict(key=job['key'], previous=prior))
        write(attempt_path, dict(attempts=0, repair='verified model-specific selection lock', time=time.time()))
    AUDIT.mkdir(parents=True, exist_ok=True)
    write(AUDIT / 'selection_repair_20261101.json', dict(selections=[
        dict(model=model, dataset=dataset, path=path, sha256=digest)
        for (model, dataset), (path, digest) in selections.items()],
        updated_queues=touched, reset_attempts=retries, time=time.time()))
    print(json.dumps(dict(updated_queues=touched, reset_attempts=len(retries))))


if __name__ == '__main__':
    main()
