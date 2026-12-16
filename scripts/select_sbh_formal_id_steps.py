#!/usr/bin/env python3
"""Limit the active hxw FM-ID campaign to the selected EMA steps."""

import fcntl
import json
from pathlib import Path
import time


OUT = Path('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0/repo/outputs/02_eval_runs/unified_paper')
STEPS = {
    '20tb_splus': {975, 1951, 2927, 3415},
    '20tb_b': {975, 1951, 2927, 3415},
    '20tb_hplus': {975, 1951, 2927, 3903, 4879, 5855},
}
QUEUES = (
    'global_queue.json',
    'retrieval_queue.json',
    'segmentation_queue.json',
    'segmentation_cache_plan.json',
    'segmentation_cache_queue.json',
)


def write(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def main():
    config_path = OUT / 'config.json'
    config = json.loads(config_path.read_text())
    models = {entry['model']: entry for entry in config['models']}
    selected = {name for name, entry in models.items()
                if entry['step'] in STEPS[entry['arm']]}
    assert len(selected) == 14, f'Expected 14 selected weights, got {len(selected)}'
    removed = {name for name in models if name not in selected}
    counts = {}
    with (OUT / 'formal_segmentation_manager.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for filename in QUEUES:
            path = OUT / filename
            payload = json.loads(path.read_text())
            original = payload['tasks']
            filtered = [task for task in original if task['model'] in selected]
            if len(filtered) != len(original):
                payload['tasks'] = filtered
                write(path, payload)
            counts[filename] = dict(before=len(original), selected=len(filtered))
        config['selected_models'] = sorted(selected)
        config['selection'] = dict(splus_steps=sorted(STEPS['20tb_splus']),
                                   b_steps=sorted(STEPS['20tb_b']),
                                   hplus_steps=sorted(STEPS['20tb_hplus']),
                                   excluded_models=sorted(removed),
                                   policy='Approximately every 1000 steps for all arms; retain S+ and B latest endpoints')
        write(config_path, config)
        write(OUT / 'selected_ema_steps.json',
              dict(updated=time.time(), selected_models=sorted(selected),
                   excluded_models=sorted(removed), queues=counts,
                   note='Existing results and already-running jobs are retained; no new excluded jobs are queued.'))
    print(json.dumps(dict(selected_models=len(selected), excluded_models=sorted(removed),
                          queues=counts), indent=2))


if __name__ == '__main__':
    main()
