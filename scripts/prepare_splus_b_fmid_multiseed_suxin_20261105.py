#!/usr/bin/env python3
"""Build the isolated S+/B FM-ID seed1-4 queues after inputs are staged."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PREFIX = '/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper'
MODELS = ('biodino_20tb_splus_main_ck22935', 'biodino_20tb_b_main_ck15127')
SEEDS = {1, 2, 3, 4}
QUEUE_FILES = (
    ('ctc_queue.json', 'ctc'),
    ('detection_queue.json', 'main'),
    ('native_detection_queue.json', 'main'),
    ('bbbc038_official_queue.json', 'main'),
    ('segmentation_queue.json', 'main'),
)


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def replace_prefix(value, source: str, target: str):
    if isinstance(value, str):
        return target + value[len(source):] if value == source or value.startswith(source + '/') else value
    if isinstance(value, list):
        return [replace_prefix(item, source, target) for item in value]
    if isinstance(value, dict):
        return {key: replace_prefix(item, source, target) for key, item in value.items()}
    return value


def model_config(source_out: Path, checkpoint_dir: Path, models):
    source = read(source_out / 'config.json')
    selected = [copy.deepcopy(row) for row in source['models'] if row['model'] in models]
    assert {row['model'] for row in selected} == set(models)
    for row in selected:
        filename = 'splus_22935' if 'splus' in row['model'] else 'b_15127'
        checkpoint = checkpoint_dir / f'{filename}.pth'
        train_config = checkpoint_dir / f'{filename}.yaml'
        assert checkpoint.is_file() and train_config.is_file()
        assert sha(checkpoint) == row['checkpoint_sha256']
        assert sha(train_config) == row['train_config_sha256']
        stat = checkpoint.stat()
        row.update(checkpoint=str(checkpoint), train_config=str(train_config),
                   checkpoint_bytes=stat.st_size,
                   checkpoint_mtime_ns=stat.st_mtime_ns,
                   checkpoint_stat=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                        inode=stat.st_ino))
    source['models'] = selected
    return source


def merge_model_config(existing, update):
    merged = copy.deepcopy(existing)
    rows = {row['model']: row for row in merged.get('models', [])}
    rows.update({row['model']: row for row in update['models']})
    merged.update({key: value for key, value in update.items() if key != 'models'})
    merged['models'] = list(rows.values())
    return merged


def stage_segmentation_inventory(source_out: Path, output_root: Path,
                                 source_prefix: str, benchmark_root: Path, models):
    source_inventory = read(source_out / 'biodino_segmentation_inventory.json')
    inventory_path = output_root / 'biodino_segmentation_inventory.json'
    if inventory_path.is_file():
        inventory = read(inventory_path)
        identity = lambda value: [(cell.get('model'), cell.get('dataset'), cell.get('split'))
                                  for cell in value['cells']]
        if identity(inventory) != identity(source_inventory):
            raise ValueError('Staged segmentation inventory no longer matches source ordering')
    else:
        inventory = source_inventory
    selected = [cell for cell in inventory['cells'] if cell.get('model') in models]
    assert len(selected) == 9 * len(models), 'Unexpected fixed S+/B segmentation scope'
    cache_tasks = []
    template_source = output_root / 'manifests/monuseg_cache_template_invocation_source.json'
    template_target = output_root / 'manifests/monuseg_cache_template_invocation.json'
    template_validation = output_root / 'manifests/monuseg_cache_template_validation.json'
    for index, cell in enumerate(inventory['cells']):
        if cell.get('model') not in models:
            continue
        destination = output_root / 'segmentation_cache_regenerated_20261106' / cell['model'] / cell['dataset'] / cell['split']
        target_invocation = destination / 'invocation_manifest.json'
        assert target_invocation.is_file(), target_invocation
        completion = destination / 'cache_complete_fmid_multiseed_20261105.json'
        for split in ('train', 'val', 'test'):
            target_cache = destination / 'cache' / f'{split}.npz'
            cell['caches'][split] = str(target_cache)
        cache_ready = all(Path(path).is_file() and Path(path).stat().st_size > 0
                          for path in cell['caches'].values())
        if completion.exists() and not cache_ready:
            raise FileExistsError(f'Cache completion exists without all split caches: {completion}')
        if not cache_ready:
            key = f"{cell['model']}__spatial_cache__{cell['dataset']}__{cell['split']}"
            cache_tasks.append(dict(
                key=key, model=cell['model'], dataset=cell['dataset'],
                task='segmentation_cache_recovery', split=cell['split'],
                entrypoint='run_unified_paper_biodino_segmentation_cache.py',
                args=['--cell-index', str(index)], claim_key=key,
                min_free_mib=8000, expected_peak_mib=7000,
                host_peak_mib=32768 if cell['dataset'] in ('livecell', 'pannuke') else 16384,
                result=str(completion), log=str(output_root / 'logs' / f'{key}.log')))
        cell['cell'] = str(destination)
        cell['invocation'] = str(destination / 'invocation_manifest.json')
        cell['cache_completion'] = str(completion)
        cell['input_spec']['data_root_base'] = str(benchmark_root / 'segmentation')
        cell['cache_ready'] = cache_ready
        if cell['dataset'] == 'monuseg':
            if not template_source.is_file() or not template_validation.is_file():
                raise FileNotFoundError('Locked MoNuSeg cache template is not staged')
            template = read(template_source)
            source_hashes = template['dataset']['source_hashes']
            manifest = benchmark_root / 'segmentation/monuseg/extracted/monuseg2018_train30_extra7val_test14_manifest.json'
            expected = next((value for name, value in source_hashes.items()
                             if name.endswith('monuseg2018_train30_extra7val_test14_manifest.json')), None)
            if expected is None or sha(manifest) != expected:
                raise ValueError('MoNuSeg cache template differs from the verified resident manifest')
            template['dataset']['source_hashes'] = {str(manifest): expected}
            write(template_target, template)
            recipe = read(target_invocation)
            recipe['template_invocation'] = str(template_target)
            recipe['template_validation'] = str(template_validation)
            write(target_invocation, recipe)
    write(inventory_path, inventory)
    cache_queue_path = output_root / 'segmentation_cache_queue.json'
    existing_cache = read(cache_queue_path)['tasks'] if cache_queue_path.is_file() else []
    merged_cache = {task['key']: task for task in existing_cache}
    for task in cache_tasks:
        if task['key'] in merged_cache and merged_cache[task['key']] != task:
            raise ValueError(f'Existing cache task changed: {task["key"]}')
        merged_cache[task['key']] = task
    write(cache_queue_path, {'tasks': list(merged_cache.values())})
    return cache_tasks


def transform_job(job, source_root: str, output_root: Path, campaign_dir: Path, host: str,
                  inventory_path: Path):
    task = copy.deepcopy(job)
    task['result'] = replace_prefix(task['result'], source_root, str(output_root))
    task['log'] = replace_prefix(task['log'], source_root, str(output_root))
    task['requires'] = replace_prefix(task.get('requires') or [], source_root, str(output_root))
    task['runner'] = task['entrypoint'].removesuffix('.py')
    task['runner_args'] = list(task['args'])
    task['entrypoint'] = 'run_unified_paper_scale_seed_single_20261104.py'
    task['args'] = ['--campaign', str(campaign_dir), '--job-key', task['key']]
    task['allowed_hosts'] = [host]
    if task.get('claim_key') is None:
        task['claim_key'] = task['key']
    if task['runner'] == 'run_unified_paper_segmentation':
        cell_index = int(task['runner_args'][task['runner_args'].index('--cell-index') + 1])
        task['requires'] = [read(inventory_path)['cells'][cell_index]['cache_completion']]
        task['runner_args'] += ['--inventory-file', str(inventory_path)]
    return task


def code_hashes(root: Path):
    names = (
        'scripts/run_unified_paper_scale_seed_single_20261104.py',
        'scripts/scale_seed_single_queue_20261104.py',
        'scripts/run_unified_paper_ctc.py',
        'scripts/run_unified_paper_detection.py',
        'scripts/run_unified_paper_native_detection.py',
        'scripts/run_unified_paper_bbbc038_official.py',
        'scripts/run_unified_paper_segmentation.py',
        'scripts/run_unified_paper_biodino_segmentation_cache.py',
        'scripts/run_new_fm_v4_detection_20261016.py',
        'scripts/unified_paper_segmentation_artifacts.py',
        'scripts/unified_paper_ctc_runner.py',
        'scripts/run_ctc_native_full_hs6.py',
        'scripts/unified_paper_host_admission.py',
        'scripts/unified_paper_gpu_admission.py',
        'scripts/unified_paper_gpu_policy.py',
        'scripts/unified_paper_resident_native_inputs.py',
        'scripts/unified_paper_center_inputs.py',
        'scripts/prepare_splus_b_fmid_multiseed_suxin_20261105.py',
        'scripts/watch_splus_b_fmid_multiseed_suxin_20261105.py',
        'scripts/audit_splus_b_fmid_multiseed_sources_20261105.py',
        'scripts/prepare_splus_b_fmid_resident_inputs_suxin_20261105.py',
        'dinov3/eval/bio_segmentation/datasets/multimodal_cellseg.py',
        'dinov3/eval/bio_segmentation/datasets/monuseg_official.py',
        'dinov3/eval/bio_segmentation/linear_probe.py',
        'dinov3/eval/bio_segmentation/feature_extractor.py',
        'dinov3/eval/bio_segmentation/scripts/run_linear_probe_pipeline.py',
        'dinov3/eval/bio_detection/native.py',
        'dinov3/eval/bio_segmentation/instance_seg/train.py',
    )
    paths = [root / name for name in names]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return {str(path): sha(path) for path in paths}


def link_shared_gpu_state(output_root: Path, source_root: Path):
    for name in ('gpu_reservations', 'gpu_memory_observations.json'):
        source = source_root / name
        if not source.exists():
            continue
        target = output_root / name
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise RuntimeError(f'Unexpected shared GPU state link: {target}')
        elif target.exists():
            raise FileExistsError(f'Output path blocks shared GPU state: {target}')
        else:
            target.symlink_to(source, target_is_directory=source.is_dir())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--campaign-root', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--source-out', type=Path, required=True)
    parser.add_argument('--source-audit', type=Path, required=True)
    parser.add_argument('--shared-gpu-state-root', type=Path, required=True)
    parser.add_argument('--source-prefix', default=SOURCE_PREFIX)
    parser.add_argument('--benchmark-root', type=Path, default=Path('/data_2/suxin/test-dataset'))
    parser.add_argument('--host', default='suxin-8H100-1')
    parser.add_argument('--gpus', default='4,5,6,7')
    parser.add_argument('--models', default='splus,b', choices=('splus,b', 'splus', 'b'))
    args = parser.parse_args()
    model_ids = dict(splus=MODELS[0], b=MODELS[1])
    selected_models = tuple(model_ids[name] for name in args.models.split(','))
    output_root = args.output_root.resolve()
    campaign_root = args.campaign_root.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()
    benchmark_root = args.benchmark_root.resolve()
    gpus = [int(value) for value in args.gpus.split(',') if value]
    if len(gpus) < 2 or len(set(gpus)) != len(gpus):
        raise ValueError('At least two distinct authorized GPUs are required for CTC')
    source_out = args.source_out.resolve()
    source_audit = read(args.source_audit.resolve())
    for filename, _ in QUEUE_FILES:
        if source_audit['queue_sha256'].get(filename) != sha(source_out / filename):
            raise ValueError(f'Source audit does not match staged queue: {filename}')
    config = model_config(source_out, checkpoint_dir, selected_models)
    shared_config_path = output_root / 'config.json'
    if shared_config_path.is_file():
        config = merge_model_config(read(shared_config_path), config)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / 'locks').mkdir(parents=True, exist_ok=True)
    (output_root / 'logs').mkdir(parents=True, exist_ok=True)
    (output_root / 'states').mkdir(parents=True, exist_ok=True)
    write(shared_config_path, config)
    link_shared_gpu_state(output_root, args.shared_gpu_state_root.resolve())
    preflight = read(output_root / 'validation/input_preflight.json')
    if preflight.get('status') != 'PASS' or preflight.get('benchmark_root') != str(benchmark_root):
        raise ValueError('Resident FM-ID benchmark input preflight is missing or has another root')
    write(output_root / 'config.json', config)
    cache_jobs = stage_segmentation_inventory(
        source_out, output_root, args.source_prefix, benchmark_root, selected_models)
    inventory_path = output_root / 'biodino_segmentation_inventory.json'
    source_root = args.source_prefix.rstrip('/')
    campaigns = {name: campaign_root / name for name in ('ctc', 'cache', 'main')}
    tasks = {name: [] for name in campaigns}
    seen = set()
    audit_tasks = {row['key']: row for row in source_audit['tasks']}
    selected_audit_keys = {key for key in audit_tasks
                           if any(key.startswith(model + '__') for model in selected_models)}
    for source_job in cache_jobs:
        tasks['cache'].append(transform_job(
            source_job, source_root, output_root, campaigns['cache'], args.host,
            inventory_path))
    for filename, group in QUEUE_FILES:
        for source_job in read(source_out / filename)['tasks']:
            if source_job.get('model') not in selected_models or source_job.get('seed') not in SEEDS:
                continue
            if filename == 'native_detection_queue.json' and source_job.get('dataset') != 'bccd':
                continue
            job = transform_job(source_job, source_root, output_root,
                                campaigns[group], args.host, inventory_path)
            if job['key'] in seen:
                raise ValueError(f'Duplicate FM-ID job key: {job["key"]}')
            source_record = audit_tasks.get(job['key'])
            if not source_record or any(source_record[field] for field in
                                        ('result_exists', 'claim_exists', 'fm_claim_exists')):
                raise ValueError(f'Source task is no longer clear to run: {job["key"]}')
            seen.add(job['key'])
            if Path(job['result']).exists():
                raise FileExistsError(f'Would repeat an existing result: {job["result"]}')
            tasks[group].append(job)
    if len(tasks['ctc']) != 20 * len(selected_models) or len(tasks['main']) != 92 * len(selected_models):
        raise ValueError(f'Unexpected FM-ID scope: CTC={len(tasks["ctc"])} main={len(tasks["main"])}')
    if seen != selected_audit_keys:
        raise ValueError('Source audit task keys differ from the selected FM-ID queue')

    hashes = code_hashes(ROOT)
    environments = {
        'UNIFIED_PAPER_BENCHMARK_ROOT': str(benchmark_root),
        'UNIFIED_PAPER_CANONICAL_BENCHMARK_ROOT': '/mnt/huawei_deepcad/benchmark',
        'UNIFIED_PAPER_BENCHMARK_MODEL_ROOT': '/data_2/suxin/benchmark_model',
        'UNIFIED_PAPER_PYTHON': '/data_2/suxin/eval_envs/hs6_protocol_v2/bin/python',
    }
    for name, campaign_dir in campaigns.items():
        campaign_dir.mkdir(parents=True, exist_ok=True)
        host_gpus = gpus[:2] if name == 'ctc' else gpus
        campaign_config_path = campaign_dir / 'config.json'
        campaign_config = (merge_model_config(read(campaign_config_path), config)
                           if campaign_config_path.is_file() else config)
        write(campaign_config_path, campaign_config)
        queue_path = campaign_dir / 'queue.json'
        existing_tasks = read(queue_path)['tasks'] if queue_path.is_file() else []
        merged_tasks = {task['key']: task for task in existing_tasks}
        for task in tasks[name]:
            if task['key'] in merged_tasks and merged_tasks[task['key']] != task:
                raise ValueError(f'Existing task changed: {task["key"]}')
            merged_tasks[task['key']] = task
        write(queue_path, {'tasks': list(merged_tasks.values())})
        write(campaign_dir / 'scientific_source_hashes.json', hashes)
        metadata_path = campaign_dir / 'campaign.json'
        previous = read(metadata_path) if metadata_path.is_file() else {}
        all_models = list(dict.fromkeys(previous.get('selected_models', []) + list(selected_models)))
        write(campaign_dir / 'campaign.json', {
            'output_root': str(output_root),
            'evaluation_hosts': {args.host: host_gpus},
            'campaign_scoped_gpu_exception': True,
            'selected_models': all_models,
            'seeds': [1, 2, 3, 4],
            'scope': 'FM ID continuation of existing seed0 results; only missing downstream seeds 1-4; no deterministic task or seed0 rerun',
            'environment': environments,
        })
    print(json.dumps({'output_root': str(output_root), 'campaign_root': str(campaign_root),
                      'models': list(selected_models), 'ctc_jobs_added': len(tasks['ctc']),
                      'cache_jobs': len(tasks['cache']),
                      'main_jobs_added': len(tasks['main']), 'total_jobs_added': len(seen),
                      'queue_totals': {name: len(read(campaign_dir / 'queue.json')['tasks'])
                                       for name, campaign_dir in campaigns.items()},
                      'gpus': gpus}, indent=2))


if __name__ == '__main__':
    main()
