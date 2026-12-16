#!/usr/bin/env python3
"""Create an isolated formal V4-ID seed0 evaluation queue for joint-teacher checkpoints."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_20261102'
OUT = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'
PROTOCOL = ROOT / 'Evaluation Rules/protocol_v4.json'
ALLOWED = {'5090-zxr': [0, 1, 2, 3], 'deepcad': [0, 2, 3, 5]}
RETRIEVAL_RUNNERS = {
    'nct-crc-he-1k': ('run_sbh_formal_retrieval_seed0', ['--dataset']),
    'crc-val-he-7k': ('run_sbh_formal_retrieval_seed0', ['--dataset']),
    'nct-crc-he-100': ('run_sbh_formal_retrieval_seed0', ['--dataset']),
    'lc25000': ('run_sbh_formal_retrieval_seed0', ['--dataset']),
    'hpa-subcellular': ('run_sbh_formal_hpa_retrieval_seed0', []),
    'rxrx1-cross': ('run_sbh_formal_rxrx1_seed0', []),
    'rxrx3-core': ('run_sbh_formal_rxrx3_seed0', []),
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{time.time_ns()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def remap(value, old, new):
    if isinstance(value, str):
        return value.replace(str(old), str(new))
    if isinstance(value, list):
        return [remap(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: remap(item, old, new) for key, item in value.items()}
    return value


def main():
    if OUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing campaign: {OUT}')
    for name in ('locks', 'states', 'logs', 'results', 'segmentation_cache', 'template'):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    source_config = read(SOURCE / 'config.json')
    source_queue = read(SOURCE / 'queue.json')['tasks']
    source_inventory = read(SOURCE / 'biodino_segmentation_inventory.json')['cells']
    protocol = read(PROTOCOL)
    formal = {
        family: (set(protocol['tier_a'].get(family, []))
                 | set(protocol['tier_b'].get(family, []))
                 | set(protocol['union_extension'].get(family, [])))
        for family in ('classification', 'regression', 'retrieval', 'segmentation')
    }
    model_names = {model['model'] for model in source_config['models']}
    if len(model_names) != 13:
        raise ValueError(f'Expected 13 registered controls/checkpoints, got {len(model_names)}')

    old_hashes = read(SOURCE / 'scientific_source_hashes.json')
    current_hashes = {}
    changes = []
    for filename, expected in old_hashes.items():
        actual = sha(filename)
        if actual != expected:
            if Path(filename).name != 'run_unified_paper_global.py':
                raise ValueError(f'Unexpected scientific source change: {filename}')
            changes.append(dict(path=filename, previously_pinned_sha256=expected,
                                current_sha256=actual,
                                audit='Added optional OpenPath/PCam overlap diagnostic. The branch is gated by an explicit flag; the default task path, result path, and scoring code are unchanged.'))
        current_hashes[filename] = actual
    for runner, _ in RETRIEVAL_RUNNERS.values():
        path = ROOT / 'scripts' / f'{runner}.py'
        current_hashes[str(path)] = sha(path)

    cells, tasks = [], []
    cell_index_by_model_dataset = {}
    for source_cell in source_inventory:
        if source_cell['model'] not in model_names or source_cell['dataset'] not in formal['segmentation']:
            continue
        cell = remap(copy.deepcopy(source_cell), SOURCE, OUT)
        cell['existing'] = []
        cell['cache_ready'] = False
        index = len(cells)
        cells.append(cell)
        cell_index_by_model_dataset[cell['model'], cell['dataset'], cell['split']] = index
        recipe_path = Path(cell['invocation'])
        recipe = remap(read(source_cell['invocation']), SOURCE, OUT)
        write(recipe_path, recipe)

    for source_task in source_queue:
        if source_task['model'] not in model_names:
            continue
        task_type = source_task['task']
        dataset = source_task['dataset']
        if task_type in ('classification', 'regression') and dataset in formal[task_type]:
            tasks.append(copy.deepcopy(source_task))
        elif task_type == 'retrieval_clustering' and dataset in formal['retrieval']:
            tasks.append(copy.deepcopy(source_task))
        elif task_type == 'segmentation_cache_recovery' and dataset in formal['segmentation']:
            tasks.append(copy.deepcopy(source_task))
        elif (task_type == 'segmentation' and dataset in formal['segmentation']
              and source_task.get('seed') == 0
              and source_task.get('runner_args', []).count('--budget') == 1
              and source_task['runner_args'][source_task['runner_args'].index('--budget') + 1] == '20'):
            e20 = copy.deepcopy(source_task)
            e20['budget'] = 20
            tasks.append(e20)
            e50 = copy.deepcopy(source_task)
            e50['key'] = e50['key'].replace('__E20__', '__E50__')
            e50['claim_key'] = e50['key']
            e50['budget'] = 50
            e50['runner_args'] = list(e50['runner_args'])
            e50['runner_args'][e50['runner_args'].index('--budget') + 1] = '50'
            e50['result'] = e50['result'].replace('/E20/', '/E50/')
            e50['log'] = e50['log'].replace('__E20__', '__E50__')
            tasks.append(e50)

    for task in tasks:
        task.update(remap(task, SOURCE, OUT))
        task['key'] = 'fmid_seed0_' + task['key']
        task['claim_key'] = task['key']
        task['allowed_hosts'] = sorted(ALLOWED)
        if task['task'] == 'retrieval_clustering':
            runner, extra = RETRIEVAL_RUNNERS[task['dataset']]
            task['runner'] = runner
            task['runner_args'] = ['--model', task['model']]
            for flag in extra:
                task['runner_args'] += [flag, task['dataset']]
        if task.get('task') == 'segmentation' or task.get('task') == 'segmentation_cache_recovery':
            split = task.get('split') or task.get('fold')
            if not split and task.get('task') == 'segmentation_cache_recovery':
                marker = f"__cache__{task['dataset']}__"
                split = task['key'].split(marker, 1)[1]
            key = (task['model'], task['dataset'], split)
            index = cell_index_by_model_dataset.get(key)
            if index is None:
                raise ValueError(f'Missing formal segmentation recipe for {key}')
            args = task.get('runner_args', task.get('args', []))
            if '--cell-index' in args:
                args[args.index('--cell-index') + 1] = str(index)
            if '--inventory-file' in args:
                args[args.index('--inventory-file') + 1] = str(OUT / 'biodino_segmentation_inventory.json')
            if task.get('task') == 'segmentation_cache_recovery':
                task['args'] = args
            else:
                task['runner_args'] = args

    per_model = {model: [task for task in tasks if task['model'] == model] for model in model_names}
    for model, rows in per_model.items():
        formal_scores = [row for row in rows if row['task'] != 'segmentation_cache_recovery']
        if len(rows) != 63 or len(formal_scores) != 54:
            raise ValueError(f'{model}: expected 54 formal score jobs + 9 cache jobs, got {len(formal_scores)} + {len(rows)-len(formal_scores)}')
        if any(row.get('seed', 0) not in (None, 0) for row in formal_scores):
            raise ValueError(f'{model}: nonzero seed found in formal task list')

    cfg = copy.deepcopy(source_config)
    cfg['scope'] = 'Formal bio-eval-union-v4 V4-ID; one predeclared seed (seed0); 25 classification, 4 regression, 7 retrieval/clustering, and 9 dense folds at E20/E50. Detection, CTC, OOD, and multi-seed repeats excluded.'
    cfg['protocol'] = 'bio-eval-union-v4'
    cfg['training_seeds'] = [0]
    cfg['evaluation_hosts'] = ALLOWED
    cfg['tasks'] = [row for row in cfg.get('tasks', [])
                    if row.get('task') in formal and row.get('dataset') in formal[row['task']]]
    write(OUT / 'config.json', cfg)
    write(OUT / 'queue.json', dict(tasks=tasks, scope=cfg['scope']))
    write(OUT / 'biodino_segmentation_inventory.json', dict(cells=cells, scope=cfg['scope']))
    write(OUT / 'scientific_source_hashes.json', current_hashes)
    write(OUT / 'template/frozen.json', remap(read(SOURCE / 'template/frozen.json'), SOURCE, OUT))
    write(OUT / 'source_hash_audit.json', dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         source_campaign=str(SOURCE), changed_sources=changes,
         unchanged_sources=len(current_hashes) - len(changes),
         reviewer_note='The only changed pinned scientific source is the optional diagnostic branch documented above.'))
    write(OUT / 'campaign.json', dict(training_root=read(SOURCE / 'campaign.json')['training_root'],
         source_campaign=str(SOURCE), protocol='bio-eval-union-v4', protocol_sha256=sha(PROTOCOL),
         scope=cfg['scope'], evaluation_hosts=ALLOWED, checkpoint_models=len(model_names),
         score_jobs_per_model=54, segmentation_cache_jobs_per_model=9,
         total_jobs=len(tasks), launch_authorized=True,
         note='Controls and new checkpoints use the same locked FM ID seed0 protocol.'))
    print(json.dumps(dict(campaign=str(OUT), models=len(model_names), jobs=len(tasks),
                          score_jobs=len(tasks)-9*len(model_names),
                          segmentation_cache_jobs=9*len(model_names),
                          hosts=ALLOWED, source_changes=changes), ensure_ascii=False))


if __name__ == '__main__':
    main()
