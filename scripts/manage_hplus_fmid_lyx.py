#!/usr/bin/env python3
"""Bootstrap and extend the isolated H+ formal FM-ID queue on lyx-xr."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import fcntl


OLD_ROOT = '/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0/repo'
ROOT = Path('/data/xuzijing/hs6_hplus_20tb_fmid/repo')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
REFERENCE = 'biodino_20tb_hplus_ck5855'
QUEUES = ('global_queue.json', 'retrieval_queue.json', 'segmentation_queue.json',
          'segmentation_cache_queue.json', 'segmentation_cache_plan.json')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            value.update(block)
    return value.hexdigest()


def replace(value, name):
    if isinstance(value, str):
        return value.replace(OLD_ROOT, str(ROOT)).replace(REFERENCE, name)
    if isinstance(value, list):
        return [replace(item, name) for item in value]
    if isinstance(value, dict):
        return {key: replace(item, name) for key, item in value.items()}
    return value


def bootstrap():
    assert not (OUT / 'reference_templates.json').exists(), 'Already bootstrapped'
    config = read(OUT / 'config.json')
    inventory = read(OUT / 'biodino_segmentation_inventory.json')
    reference = next(model for model in config['models'] if model['model'] == REFERENCE)
    indexed_cells = [(index, cell) for index, cell in enumerate(inventory['cells'])
                     if cell['model'] == REFERENCE]
    cells = [cell for _, cell in indexed_cells]
    assert len(cells) == 9
    jobs = {filename: [job for job in read(OUT / filename)['tasks']
                       if job['model'] == REFERENCE] for filename in QUEUES}
    assert [len(jobs[name]) for name in QUEUES] == [29, 7, 18, 9, 9]
    recipes = [read(Path(replace(cell['invocation'], REFERENCE))) for cell in cells]
    template = replace(dict(model=reference, cells=cells, jobs=jobs, recipes=recipes,
                            cell_indices=[index for index, _ in indexed_cells]), REFERENCE)
    write(OUT / 'reference_templates.json', template)
    config = replace(config, REFERENCE)
    config['models'] = [template['model']]
    config['selected_models'] = []
    config['selection'] = {'hplus_steps': []}
    write(OUT / 'config.json', config)
    inventory['cells'] = []
    write(OUT / 'biodino_segmentation_inventory.json', inventory)
    for filename in QUEUES:
        queue = read(OUT / filename)
        queue['tasks'] = []
        write(OUT / filename, queue)
    write(OUT / 'selected_ema_steps.json', dict(selected_models=[], hplus_steps=[]))
    print(json.dumps(dict(bootstrapped=True, template_jobs=[len(jobs[n]) for n in QUEUES])))


def preflight():
    template = read(OUT / 'reference_templates.json')
    indices = set(template['cell_indices'])
    assert len(indices) == 9
    assert OLD_ROOT not in json.dumps(template)
    assert Path('/data/benchmark/segmentation').is_dir()
    for cell in template['cells']:
        assert Path(cell['invocation']).is_file()
    for filename in QUEUES:
        for task in template['jobs'][filename]:
            if '--cell-index' in task.get('args', []):
                position = task['args'].index('--cell-index') + 1
                assert int(task['args'][position]) in indices
    print(json.dumps(dict(preflight='passed', cells=len(indices),
                          formal_tasks=sum(len(template['jobs'][name]) for name in QUEUES[:3]),
                          cache_tasks=len(template['jobs']['segmentation_cache_queue.json']))))


def register(step, weight, config_file, expected_weight_sha, expected_config_sha):
    name = f'biodino_20tb_hplus_ck{step}'
    assert step > 5855 and (step - 5855) % 1952 == 0
    assert weight.is_file() and weight.stat().st_size > 3_000_000_000
    assert config_file.is_file()
    assert digest(weight) == expected_weight_sha
    assert digest(config_file) == expected_config_sha
    with (OUT / 'registration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = read(OUT / 'config.json')
        if name in config['selected_models']:
            existing = next(model for model in config['models'] if model['model'] == name)
            assert existing['checkpoint_sha256'] == expected_weight_sha
            assert existing['train_config_sha256'] == expected_config_sha
            print(json.dumps(dict(model=name, already_registered=True)))
            return
        template = read(OUT / 'reference_templates.json')
        inventory = read(OUT / 'biodino_segmentation_inventory.json')
        model = replace(copy.deepcopy(template['model']), name)
        model.update(model=name, step=step, checkpoint=str(weight), train_config=str(config_file),
                     checkpoint_sha256=expected_weight_sha, train_config_sha256=expected_config_sha,
                     execution_host='5090-lyx-xr')
        index_map = {}
        for old_index, cell, recipe in zip(template['cell_indices'], template['cells'],
                                           template['recipes']):
            new_cell = replace(copy.deepcopy(cell), name)
            new_index = len(inventory['cells'])
            index_map[old_index] = new_index
            new_recipe = replace(copy.deepcopy(recipe), name)
            new_recipe['model'] = model
            write(Path(new_cell['invocation']), new_recipe)
            inventory['cells'].append(new_cell)
        for filename in QUEUES:
            queue = read(OUT / filename)
            for task in template['jobs'][filename]:
                new_task = replace(copy.deepcopy(task), name)
                if '--cell-index' in new_task.get('args', []):
                    position = new_task['args'].index('--cell-index') + 1
                    old_index = int(new_task['args'][position])
                    new_task['args'][position] = str(index_map[old_index])
                queue['tasks'].append(new_task)
            write(OUT / filename, queue)
        config['models'].append(model)
        config['selected_models'].append(name)
        config['selection']['hplus_steps'].append(step)
        write(OUT / 'biodino_segmentation_inventory.json', inventory)
        write(OUT / 'config.json', config)
        write(OUT / 'selected_ema_steps.json',
              dict(selected_models=config['selected_models'], hplus_steps=config['selection']['hplus_steps']))
        print(json.dumps(dict(model=name, registered=True, jobs=63)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bootstrap', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--step', type=int)
    parser.add_argument('--weight', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--weight-sha256')
    parser.add_argument('--config-sha256')
    args = parser.parse_args()
    if args.bootstrap:
        bootstrap()
    elif args.preflight:
        preflight()
    else:
        assert all((args.step, args.weight, args.config, args.weight_sha256, args.config_sha256))
        register(args.step, args.weight, args.config, args.weight_sha256, args.config_sha256)


if __name__ == '__main__':
    main()
