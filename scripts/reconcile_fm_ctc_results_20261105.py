#!/usr/bin/env python3
"""Merge validated FM CTC fold/seed results into the canonical paper table."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import math
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
TABLE = REPORT / 'paper_results.csv'
FM = Path('/mnt/liyixin22/fm')
CONFIG = FM / 'config.json'
DATA = ROOT / 'outputs/02_eval_inputs/formal_v3/ctc_native_full/data_manifest.json'
BACKUP = OUT / 'corrections/paper_results_before_ctc_reconciliation_20261105.csv'
AUDIT = OUT / 'corrections/fm_ctc_results_reconciliation_20261105.json'
PROTOCOL = 'ctc-labelled-training-sequence-domain-heldout-v1'


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def atomic_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


REMOTE_HEAD_HOSTS = {'suxin-8H100-1'}


def remote_head(pointer: Path, result_sha: str) -> dict | None:
    """Head weights kept on the evaluation host (user decision 2026-11-06: do not transfer them yet).

    Accepted only as a pointer bound to this exact result: host allow-list, path, byte size, SHA256 of the
    head file, and the SHA256 of the component_result.json it was produced with. The head file itself is
    not re-verified from here; its existence is attested by the evaluation host's own record.
    """
    try:
        info = read_json(pointer)
    except (OSError, ValueError):
        return None
    sha = str(info.get('sha256', ''))
    if (info.get('host') not in REMOTE_HEAD_HOSTS or not str(info.get('path', '')).endswith('head_epoch50.pth')
            or not isinstance(info.get('bytes'), int) or info['bytes'] <= 0
            or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)
            or info.get('result_sha256') != result_sha):
        return None
    return info


def valid_result(path: Path, model: str, fold: int, seed: int,
                 expected_domains: set[str], data_sha: str) -> dict | None:
    head = path.parent / 'head_epoch50.pth'
    index_csv = path.parent / 'test_frame_index.csv'
    index_json = index_csv.with_suffix('.json')
    if not all(item.is_file() for item in (path, index_csv, index_json)):
        return None
    head_remote = None
    if not head.is_file():
        head_remote = remote_head(path.parent / 'head_epoch50.pth.REMOTE.json', digest(path))
        if head_remote is None:
            return None
    try:
        result = read_json(path)
        index = read_json(index_json)
        if (result.get('model') != model or result.get('fold') != fold or
                result.get('seed') != seed or result.get('protocol_id') != PROTOCOL or
                result.get('n_domains') != 4 or index.get('model') != model or
                index.get('fold') != fold or index.get('seed') != seed or
                index.get('n_domain_blocks') != 4 or
                index.get('data_manifest_sha256') != data_sha or
                index.get('result_sha256') != digest(path) or
                index.get('index_sha256') != digest(index_csv) or
                not index.get('protocol', '').startswith('Released labelled sequence02')):
            return None
        domain_rows = result.get('domain_rows', [])
        if (len(domain_rows) != 4 or
                {item.get('domain') for item in domain_rows} != expected_domains or
                any(item.get('status') != 'VALID_COMPLETE' or
                    item.get('ctc_metrics', {}).get('Valid') != 1
                    for item in domain_rows)):
            return None
        values = [float(item['ctc_metrics']['TRA']) for item in domain_rows]
        macro = float(result['macro']['TRA'])
        if not all(math.isfinite(value) for value in values + [macro]):
            return None
        if not math.isclose(statistics.mean(values), macro, rel_tol=0, abs_tol=1e-12):
            return None
        return {
            'seed': seed,
            'value': macro,
            'result': str(path),
            'result_sha256': digest(path),
            'prediction': str(path.parent / 'domains'),
            'index': str(index_csv),
            'index_sha256': index['index_sha256'],
            'head_remote': head_remote,
            'group_unit': index.get('group_unit', ''),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


def find_result(model: str, fold: int, seed: int,
                expected_domains: set[str], data_sha: str) -> dict | None:
    relative = Path(model) / 'ctc' / f'fold{fold}' / f'seed{seed}' / 'component_result.json'
    candidates = (
        OUT / 'results' / relative,
        FM / 'results' / relative,
    )
    for path in candidates:
        result = valid_result(path, model, fold, seed, expected_domains, data_sha)
        if result is not None:
            return result
    return None


def main() -> None:
    lock_path = OUT / 'locks/fm_ctc_reconcile.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = read_json(DATA)
        data_sha = digest(DATA)
        expected = {int(item['fold']): set(item['test_domains']) for item in data['folds']}
        models = {item['model'] for item in read_json(CONFIG)['models']
                  if item.get('kind') == 'fm'}
        with TABLE.open(newline='') as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = list(reader)
        if not columns:
            raise ValueError('Canonical paper table is missing its header')

        indexed = {}
        for row in rows:
            if (row.get('model') in models and row.get('task') == 'cell_tracking' and
                    row.get('dataset') == 'ctc' and row.get('metric') == 'TRA'):
                key = (row['model'], int(row['fold']))
                if key in indexed:
                    raise ValueError(f'Duplicate FM CTC canonical row: {key}')
                indexed[key] = row
        expected_keys = {(model, fold) for model in models for fold in range(5)}
        if set(indexed) != expected_keys:
            raise ValueError(f'FM CTC canonical row coverage mismatch: '
                             f'{len(indexed)} found, expected {len(expected_keys)}')

        changes = []
        coverage = []
        for model, fold in sorted(expected_keys):
            results = [result for seed in range(5)
                       if (result := find_result(model, fold, seed, expected[fold], data_sha))]
            results.sort(key=lambda item: item['seed'])
            values = [item['value'] for item in results]
            row = indexed[model, fold]
            before = {name: row.get(name, '') for name in (
                'value', 'sd', 'completed_seeds', 'seed_ids', 'seed_values',
                'raw_result_path', 'prediction_path', 'metric_status', 'status')}
            n = len(results)
            mean = statistics.mean(values) if values else None
            sd = statistics.stdev(values) if n > 1 else None
            source_paths = [item['result'] for item in results]
            prediction_paths = [item['prediction'] for item in results]
            changed_sources = row.get('raw_result_path', '') != json.dumps(source_paths)

            row['value'] = '' if mean is None else f'{mean:.15g}'
            row['sd'] = '' if sd is None else f'{sd:.15g}'
            row['ci_low'] = '' if changed_sources else row.get('ci_low', '')
            row['ci_high'] = '' if changed_sources else row.get('ci_high', '')
            row['display'] = ('not available' if mean is None else
                              f'{mean:.6f} ± {sd:.6f} ({n}/5 seed)' if sd is not None else
                              f'{mean:.6f} ({n}/5 seed)')
            row['required_seeds'] = '5'
            row['completed_seeds'] = str(n)
            row['data_complete'] = '是'
            row['status'] = '已完成' if n == 5 else '部分完成' if n else '未完成'
            row['reason'] = (f'{n}/5 downstream fits complete; grouped CI and paired comparison pending'
                             if n else 'No validated FM CTC predictions found')
            row['result'] = source_paths[0] if source_paths else ''
            row['protocol'] = 'bio-eval-union-v4'
            row['protocol_verified'] = 'True'
            row['raw_result_path'] = json.dumps(source_paths)
            row['seed_ids'] = json.dumps([item['seed'] for item in results])
            row['seed_values'] = json.dumps(values)
            row['prediction_path'] = json.dumps(prediction_paths)
            row['prediction_completed_seeds'] = str(n)
            row['statistics_status'] = 'recompute grouped CI and paired comparisons'
            row['statistics_path'] = '' if changed_sources else row.get('statistics_path', '')
            row['uncertainty_note'] = 'Seed SD is across five separate fits; grouped domain CI and paired test are pending'
            row['aggregate_eligible'] = 'True' if n == 5 else 'False'
            row['metric_status'] = 'complete' if n == 5 else 'partial' if n else 'missing'
            row['display_status'] = f'{n}/5 seed'
            row['uncertainty_group_scope'] = 'Whole held-out CTC domain/sequence within fixed fold'
            row['grouping_proof'] = (results[0]['group_unit'] if results else
                                     'Whole held-out CTC domain/sequence; all frames stay together')
            row['source_hashes'] = json.dumps([
                {'seed': item['seed'], 'result_sha256': item['result_sha256'],
                 'frame_index_sha256': item['index_sha256'],
                 **({'head_remote': item['head_remote']} if item.get('head_remote') else {})} for item in results
            ], sort_keys=True)
            if before != {name: row.get(name, '') for name in before}:
                row['snapshot_utc'] = datetime.now(timezone.utc).isoformat()
                changes.append({
                    'model': model, 'fold': fold, 'seeds': [item['seed'] for item in results],
                    'values': values, 'source_paths': source_paths,
                    'result_hashes': [item['result_sha256'] for item in results],
                })
            coverage.append({'model': model, 'fold': fold, 'completed_seeds': n})

        if changes:
            BACKUP.parent.mkdir(parents=True, exist_ok=True)
            if not BACKUP.exists():
                with TABLE.open('rb') as source, BACKUP.open('wb') as target:
                    target.write(source.read())
            atomic_csv(TABLE, columns, rows)
            AUDIT.parent.mkdir(parents=True, exist_ok=True)
            AUDIT.write_text(json.dumps({
                'updated': datetime.now(timezone.utc).isoformat(),
                'table': str(TABLE),
                'table_sha256': digest(TABLE),
                'changed_rows': len(changes),
                'coverage': coverage,
                'changes': changes,
            }, indent=2) + '\n')
        print(json.dumps({
            'changed_rows': len(changes),
            'validated_seed_fits': sum(item['completed_seeds'] for item in coverage),
            'expected_seed_fits': len(models) * 5 * 5,
            'table': str(TABLE),
            'audit': str(AUDIT) if changes else '',
        }, indent=2))


if __name__ == '__main__':
    main()
