#!/usr/bin/env python3
"""Reconcile validated FM dense outputs into the source paper table."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
TABLE = REPORT / 'paper_results.csv'
FM_CONFIG = Path('/mnt/liyixin22/fm/config.json')
DETECTION_QUEUE = OUT / 'detection_queue.json'
SEGMENTATION_INVENTORY = OUT / 'fm_segmentation_inventory.json'
AUDIT = OUT / 'corrections/fm_canonical_dense_reconciliation_20261105.json'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f'CSV has no header: {path}')
        return list(reader.fieldnames), list(reader)


def write_rows(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def row_key(row: dict[str, str]) -> tuple[str, str, str, str, str, str]:
    return tuple(row.get(name, '') for name in
                 ('model', 'task', 'dataset', 'budget', 'fold', 'metric'))


def finite_number(value: object) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f'Expected finite numeric metric, got {value!r}')
    return float(value)


def validate_detection_group(model: str, dataset: str, jobs: list[dict], row: dict[str, str]) -> dict:
    if len(jobs) != 5 or sorted(int(job['seed']) for job in jobs) != list(range(5)):
        raise ValueError(f'{model}/{dataset}: expected exactly seeds 0-4')
    results = []
    for job in sorted(jobs, key=lambda item: int(item['seed'])):
        path = Path(job['result'])
        if not path.is_file():
            raise ValueError(f'Missing result: {path}')
        payload = json.loads(path.read_text())
        seed = int(job['seed'])
        if (payload.get('model') != model or payload.get('dataset') != dataset or
                payload.get('seed') != seed or int(payload.get('batch_size', -1)) != 8 or
                int(payload.get('epochs', -1)) != 5):
            raise ValueError(f'{path}: model/data/seed/B8/E5 identity mismatch')
        prediction = Path(payload.get('prediction_path', ''))
        if not prediction.is_file():
            raise ValueError(f'Missing test predictions: {prediction}')
        test_ids_hash = payload.get('test_ids_sha256', '')
        if not test_ids_hash:
            raise ValueError(f'{path}: no fixed test membership hash')
        manifest = Path(payload.get('canonical_manifest', ''))
        manifest_hash = payload.get('manifest_sha256', '')
        if dataset in ('conic', 'livecell'):
            if (not manifest.is_file() or not manifest_hash or
                    sha256(manifest) != manifest_hash):
                raise ValueError(f'{path}: canonical manifest is absent or hash-mismatched')
        results.append({
            'seed': seed,
            'value': finite_number(payload.get('test_patch_f1')),
            'result': str(path),
            'result_sha256': sha256(path),
            'prediction': str(prediction),
            'prediction_sha256': sha256(prediction),
            'manifest': str(manifest) if manifest.is_file() else '',
            'manifest_sha256': manifest_hash,
            'test_ids_sha256': test_ids_hash,
            'split_id': payload.get('split_id', ''),
            'grouping': payload.get('grouping', ''),
            'primary_grouping_verified': payload.get('primary_grouping_verified', False),
        })
    for field in ('test_ids_sha256', 'split_id'):
        if len({item[field] for item in results}) != 1:
            raise ValueError(f'{model}/{dataset}: seeds disagree on {field}')
    if dataset in ('conic', 'livecell'):
        if len({item['manifest_sha256'] for item in results}) != 1:
            raise ValueError(f'{model}/{dataset}: seeds disagree on canonical manifest')
        if len({item['grouping'] for item in results}) != 1:
            raise ValueError(f'{model}/{dataset}: seeds disagree on grouping')
        expected_split = row.get('split_sha256', '')
        if expected_split and results[0]['test_ids_sha256'] != expected_split:
            raise ValueError(f'{model}/{dataset}: test IDs differ from the canonical split')
    return {'results': results, 'values': [item['value'] for item in results]}


def validate_segmentation_group(model: str, dataset: str, budget: int,
                                cell: dict, rows: list[dict[str, str]]) -> dict:
    split = cell['split']
    result_dir = OUT / 'results' / model / cell['result_family'] / dataset / split / f'E{budget}'
    results = []
    for seed in range(5):
        path = result_dir / f'seed{seed}' / 'component_result.json'
        if not path.is_file():
            raise ValueError(f'Missing segmentation result: {path}')
        payload = json.loads(path.read_text())
        if (payload.get('model') != model or payload.get('dataset') != dataset or
                payload.get('seed') != seed or payload.get('budget') != budget or
                payload.get('split') != split or
                payload.get('sample_manifest_status') != 'verified'):
            raise ValueError(f'{path}: segmentation identity/split validation failed')
        meta = payload.get('_meta', {})
        if (meta.get('probe_epochs') != budget or meta.get('probe_batch_size') != 32 or
                meta.get('selection_metric') != 'val_mIoU'):
            raise ValueError(f'{path}: segmentation head protocol mismatch')
        manifest = Path(payload.get('sample_manifest', ''))
        prediction = Path(payload.get('prediction_path', ''))
        if (not manifest.is_file() or sha256(manifest) != payload.get('sample_manifest_sha256') or
                not prediction.is_file()):
            raise ValueError(f'{path}: missing or invalid sample manifest/prediction')
        results.append({
            'seed': seed,
            'value': finite_number(payload.get('test', {}).get('mDice')),
            'result': str(path),
            'result_sha256': sha256(path),
            'prediction': str(prediction),
            'prediction_sha256': sha256(prediction),
            'sample_manifest': str(manifest),
            'sample_manifest_sha256': payload['sample_manifest_sha256'],
            'patient_group_verified': bool(payload.get('patient_group_verified', False)),
        })
    if len({item['patient_group_verified'] for item in results}) != 1:
        raise ValueError(f'{model}/{dataset}: group verification differs by seed')
    return {'results': results, 'values': [item['value'] for item in results],
            'split': split, 'cell': cell['cell']}


def maybe_dense_ci(model: str, dataset: str, results: list[dict], mean: float) -> dict | None:
    path = OUT / 'statistics' / f'{model}__{dataset}__ci.json'
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    metric = payload.get('metrics', {}).get('test_patch_f1', {})
    ordered = sorted(results, key=lambda item: item['seed'])
    if (payload.get('training_seeds') != [item['seed'] for item in ordered] or
            payload.get('prediction_sha256') != [item['prediction_sha256'] for item in ordered] or
            not math.isclose(finite_number(metric.get('value')), mean, abs_tol=1e-7)):
        return None
    return {'path': str(path), **metric, 'uncertainty': payload.get('uncertainty', '')}


def maybe_segmentation_ci(model: str, dataset: str, budget: int,
                          split: str, results: list[dict], mean: float) -> dict | None:
    path = OUT / 'statistics' / f'{model}__segmentation_refit__{dataset}__{split}__E{budget}__ci.json'
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    metric = payload.get('metrics', {}).get('mDice', {})
    old_hashes = sorted(item.get('result_sha256', '') for item in payload.get('source', []))
    hashes = sorted(item['result_sha256'] for item in results)
    if (old_hashes != hashes or not math.isclose(finite_number(metric.get('value')), mean, abs_tol=1e-7)):
        return None
    return {'path': str(path), **metric, 'uncertainty': payload.get('uncertainty', '')}


def apply_summary(row: dict[str, str], values: list[float], results: list[dict],
                  ci: dict | None, metric: str, split: str, queue_path: str = '') -> None:
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    row.update(
        value=str(mean), sd=str(sd), completed_seeds='5', required_seeds='5',
        seed_ids=json.dumps([item['seed'] for item in results]),
        seed_values=json.dumps(values), metric=metric, metric_status='complete',
        display=f'{mean:.6f} +/- {sd:.6f}', display_status='5/5 seeds',
        data_complete='是', protocol_verified='True', seed_semantics='training_randomness',
        ci_low=str(ci['ci_low']) if ci else '', ci_high=str(ci['ci_high']) if ci else '',
        statistics_path=ci['path'] if ci else '',
        statistics_status=('grouped CI complete; paired comparison tracked separately' if ci
                           else 'grouped CI pending for reconciled predictions'),
        status='部分完成' if not ci else '已完成',
        reason=('5/5 prescribed fits with retained sample predictions; grouped CI matched this run set'
                if ci else '5/5 prescribed fits with retained sample predictions; grouped CI pending'),
        raw_result_path=json.dumps([item['result'] for item in results]),
        prediction_path=json.dumps([item['prediction'] for item in results]),
        prediction_completed_seeds='5',
        snapshot_utc=datetime.now(timezone.utc).isoformat(),
    )
    if queue_path:
        row['queue_file'] = queue_path
    if ci:
        row['uncertainty_note'] = ci.get('uncertainty', '')
    else:
        row['uncertainty_note'] = ''


def main() -> None:
    config = json.loads(FM_CONFIG.read_text())
    fm_models = {item['model'] for item in config['models'] if item.get('kind') == 'fm'}
    columns, rows = load_rows(TABLE)
    if 'model' not in columns or 'metric_status' not in columns:
        raise ValueError('Source paper table schema is incomplete')
    indexed: dict[tuple[str, str, str, str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        indexed.setdefault(row_key(row), []).append(row)
    changes = []
    detection_jobs: dict[tuple[str, str], list[dict]] = {}
    for job in json.loads(DETECTION_QUEUE.read_text())['tasks']:
        if job.get('model') in fm_models and job.get('dataset') in ('bbbc038', 'conic', 'livecell'):
            detection_jobs.setdefault((job['model'], job['dataset']), []).append(job)
    if len(detection_jobs) != 54:
        raise ValueError(f'Expected 54 FM detection cells, found {len(detection_jobs)}')
    for (model, dataset), jobs in sorted(detection_jobs.items()):
        key = (model, 'detection_proxy', dataset, '', 'fixed', 'test_patch_f1')
        matches = indexed.get(key, [])
        if len(matches) != 1:
            raise ValueError(f'Expected one source paper row for {key}, found {len(matches)}')
        row = matches[0]
        validated = validate_detection_group(model, dataset, jobs, row)
        values = validated['values']
        mean = statistics.mean(values)
        ci = maybe_dense_ci(model, dataset, validated['results'], mean)
        before = {name: row.get(name, '') for name in
                  ('value', 'sd', 'completed_seeds', 'seed_ids', 'seed_values',
                   'prediction_completed_seeds', 'status', 'raw_result_path', 'prediction_path')}
        apply_summary(row, values, validated['results'], ci, 'test_patch_f1',
                      validated['results'][0]['split_id'], str(DETECTION_QUEUE))
        row['split_id'] = validated['results'][0]['split_id']
        row['split_sha256'] = validated['results'][0]['test_ids_sha256']
        if dataset in ('conic', 'livecell'):
            first = validated['results'][0]
            row['sample_manifest'] = first['manifest']
            row['manifest_sha256'] = first['manifest_sha256']
            row['patient_group_verified'] = str(first['primary_grouping_verified'])
            row['uncertainty_group_scope'] = first['grouping']
        row['result'] = json.dumps([item['result'] for item in validated['results']])
        changes.append({'key': list(key), 'before': before,
                        'after': {name: row.get(name, '') for name in before},
                        'result_hashes': [item['result_sha256'] for item in validated['results']],
                        'prediction_hashes': [item['prediction_sha256'] for item in validated['results']]
                        })

    inventory = json.loads(SEGMENTATION_INVENTORY.read_text())
    cells = {(cell['model'], cell['dataset']): cell for cell in inventory['cells']
             if cell.get('model') == 'genbio_pathfm' and cell.get('dataset') in ('conic', 'monuseg')}
    if set(cells) != {('genbio_pathfm', 'conic'), ('genbio_pathfm', 'monuseg')}:
        raise ValueError('GenBio CoNIC/MoNuSeg inventory cells are missing')
    for (model, dataset), cell in sorted(cells.items()):
        if not cell.get('requires_fresh_training') or cell.get('result_family') != 'segmentation_refit':
            raise ValueError(f'{model}/{dataset}: expected fresh-refit inventory declaration')
        for budget in (20, 50):
            key = (model, 'segmentation', dataset, str(budget), 'fixed', 'mDice')
            matches = indexed.get(key, [])
            if len(matches) != 1:
                raise ValueError(f'Expected one source paper row for {key}, found {len(matches)}')
            row = matches[0]
            validated = validate_segmentation_group(model, dataset, budget, cell, rows)
            mean = statistics.mean(validated['values'])
            ci = maybe_segmentation_ci(model, dataset, budget, validated['split'],
                                       validated['results'], mean)
            before = {name: row.get(name, '') for name in
                      ('value', 'sd', 'completed_seeds', 'seed_ids', 'seed_values',
                       'status', 'raw_result_path', 'prediction_path', 'protocol_verified')}
            apply_summary(row, validated['values'], validated['results'], ci,
                          'mDice', validated['split'])
            row['split_id'] = validated['split']
            row['result'] = validated['cell']
            row['patient_group_verified'] = str(all(item['patient_group_verified']
                                                     for item in validated['results']))
            row['validation_basis'] = (
                'Fresh cache refit using the inventory split; B32 and budget-matched frozen linear head; '
                'best validation mIoU selection; per-seed sample manifest hashes and predictions verified')
            row['sample_manifest'] = json.dumps([item['sample_manifest']
                                                 for item in validated['results']])
            row['manifest_sha256'] = json.dumps([item['sample_manifest_sha256']
                                                 for item in validated['results']])
            changes.append({'key': list(key), 'before': before,
                            'after': {name: row.get(name, '') for name in before},
                            'result_hashes': [item['result_sha256'] for item in validated['results']],
                            'prediction_hashes': [item['prediction_sha256'] for item in validated['results']],
                            'sample_manifest_hashes': [item['sample_manifest_sha256']
                                                       for item in validated['results']]})

    backup = REPORT / 'audits/paper_results_before_fm_dense_reconciliation_20261105.csv'
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copy2(TABLE, backup)
    write_rows(TABLE, columns, rows)
    audit_payload = {
        'updated_utc': datetime.now(timezone.utc).isoformat(),
        'source_table': str(TABLE),
        'source_table_sha256': sha256(TABLE),
        'backup': str(backup),
        'backup_sha256': sha256(backup),
        'detection_cells': len(detection_jobs),
        'segmentation_cells': 4,
        'changed_rows': len(changes),
        'ctc_rows_changed': 0,
        'changes': changes,
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    temporary = AUDIT.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(audit_payload, indent=2) + '\n')
    temporary.replace(AUDIT)
    print(json.dumps({'source_table': str(TABLE), 'detection_cells': len(detection_jobs),
                      'segmentation_cells': 4, 'changed_rows': len(changes),
                      'audit': str(AUDIT), 'backup': str(backup)}))


if __name__ == '__main__':
    main()
