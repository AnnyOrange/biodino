#!/usr/bin/env python3
"""Enqueue every second H+ EMA export for concurrent seed0 formal FM-ID."""

import copy
import fcntl
import hashlib
import json
from pathlib import Path
import time


RUN = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw')
OUT = Path('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0/repo/outputs/02_eval_runs/unified_paper')
REFERENCE = 'biodino_20tb_hplus_ck5855'
FIRST = 5855
INTERVAL = 976
MIN_WEIGHT_BYTES = 1_000_000_000
QUEUES = ('global_queue.json', 'retrieval_queue.json',
          'segmentation_queue.json', 'segmentation_cache_plan.json')


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def renamed(value, name):
    if isinstance(value, str):
        return value.replace(REFERENCE, name)
    if isinstance(value, list):
        return [renamed(item, name) for item in value]
    if isinstance(value, dict):
        return {key: renamed(item, name) for key, item in value.items()}
    return value


def run_once():
    exports = RUN / 'training_run/eval'
    candidates = sorted(
        (int(folder.name.removeprefix('training_')), folder / 'teacher_checkpoint.pth')
        for folder in exports.glob('training_*') if folder.name.removeprefix('training_').isdigit()
        and (int(folder.name.removeprefix('training_')) - FIRST) % INTERVAL == 0
        and int(folder.name.removeprefix('training_')) > FIRST
    )
    added = []
    with (OUT / 'formal_segmentation_manager.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config_path = OUT / 'config.json'
        config = read(config_path)
        inventory_path = OUT / 'biodino_segmentation_inventory.json'
        inventory = read(inventory_path)
        queues = {filename: read(OUT / filename) for filename in QUEUES}
        known = {entry['model'] for entry in config['models']}
        reference = next(entry for entry in config['models'] if entry['model'] == REFERENCE)
        reference_cells = [(index, cell) for index, cell in enumerate(inventory['cells'])
                           if cell['model'] == REFERENCE]
        assert len(reference_cells) == 9
        template_jobs = {
            filename: [job for job in queue['tasks'] if job['model'] == REFERENCE]
            for filename, queue in queues.items()
        }
        assert [len(template_jobs[name]) for name in QUEUES] == [29, 7, 18, 9]
        for step, weight in candidates:
            name = f'biodino_20tb_hplus_ck{step}'
            if name in known or not weight.is_file():
                continue
            stat = weight.stat()
            if stat.st_size < MIN_WEIGHT_BYTES or time.time() - stat.st_mtime < 120:
                continue
            config_file = RUN / 'hplus_8gpu.yaml'
            config_sha = digest(config_file)
            model = {**reference, 'model': name, 'step': step,
                     'checkpoint': str(weight), 'train_config': str(config_file),
                     'checkpoint_sha256': digest(weight),
                     'train_config_sha256': config_sha}
            index_map = {}
            for old_index, cell in reference_cells:
                new_index = len(inventory['cells'])
                index_map[old_index] = new_index
                new_cell = renamed(copy.deepcopy(cell), name)
                recipe_path = Path(new_cell['invocation'])
                recipe = renamed(read(Path(cell['invocation'])), name)
                recipe['model'] = model
                write(recipe_path, recipe)
                inventory['cells'].append(new_cell)
            for filename, template in template_jobs.items():
                for job in template:
                    new_job = renamed(copy.deepcopy(job), name)
                    if '--cell-index' in new_job.get('args', []):
                        position = new_job['args'].index('--cell-index') + 1
                        new_job['args'][position] = str(index_map[int(new_job['args'][position])])
                    queues[filename]['tasks'].append(new_job)
            config['models'].append(model)
            config.setdefault('selected_models', []).append(name)
            config.setdefault('selection', {}).setdefault('hplus_steps', []).append(step)
            known.add(name)
            added.append(dict(model=name, step=step, checkpoint=str(weight),
                              checkpoint_sha256=model['checkpoint_sha256']))
        if added:
            write(inventory_path, inventory)
            write(config_path, config)
            for filename, queue in queues.items():
                write(OUT / filename, queue)
            selection_path = OUT / 'selected_ema_steps.json'
            selection = read(selection_path)
            selection['selected_models'] = config['selected_models']
            selection['updated'] = time.time()
            write(selection_path, selection)
        write(RUN / 'formal_id_export_watch.json',
              dict(updated=time.time(), next_step=FIRST + INTERVAL *
                   (1 + max((entry['step'] - FIRST) // INTERVAL for entry in
                            config['models'] if entry['arm'] == '20tb_hplus')),
                   added=added, selected_models=len(config['selected_models'])))
    return added


def main():
    while True:
        added = run_once()
        if added:
            print(json.dumps(added), flush=True)
        time.sleep(60)


if __name__ == '__main__':
    main()
