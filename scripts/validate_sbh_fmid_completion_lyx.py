#!/usr/bin/env python3
"""Fail-closed progress audit for the isolated SBH single-seed FM-ID completion."""

import json
import hashlib
from pathlib import Path
import time


ROOT = Path('/data/xuzijing/hs6_hplus_20tb_fmid/repo')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
REFERENCE = (Path('/data/xuzijing/l20tb_selected29_dense_20261021/unified_paper') /
             'outputs/02_eval_runs/unified_paper')
QUEUES = ('detection_queue.json', 'ctc_queue.json',
          'lc25000_grouped_queue.json')


def read(path):
    return json.loads(path.read_text())


def expected_ids(family, dataset):
    if family == 'detection_queue.json':
        candidates = REFERENCE.glob(f'results/*/detection_proxy/{dataset}/seed0/component_result.json')
    else:
        candidates = REFERENCE.glob(f'results/*/ood_groupfix_v3/{dataset}_result.json')
    values = {read(path)['test_ids_sha256'] for path in candidates}
    if len(values) != 1:
        raise ValueError(f'Reference membership ambiguous: {family}/{dataset}: {values}')
    return values.pop()


def valid(task, family):
    result = Path(task['result'])
    if not result.is_file():
        return False, 'missing result'
    try:
        row = read(result)
        if row['model'] != task['model'] or row.get('dataset', task['dataset']) != task['dataset']:
            raise ValueError('model or dataset differs')
        if family == 'detection_queue.json':
            if (row['protocol'] != 'bio-eval-union-v4' or row['seed'] != 0 or
                    row['epochs'] != 5 or row['batch_size'] != 8 or
                    row['test_ids_sha256'] != expected_ids(family, task['dataset'])):
                raise ValueError('detection recipe or test members differ')
            if not Path(row['sample_manifest']).is_file() or not Path(row['prediction_path']).is_file():
                raise ValueError('detection manifest or predictions missing')
            if not 0 <= float(row['test_patch_f1']) <= 100:
                raise ValueError('invalid detection metric')
        elif family == 'ood_repair_queue.json':
            if (row['protocol'] != 'bio-eval-union-v4/formal-ood' or
                    row['split_revision'] != 'source_stratified_fov_disjoint_v3' or
                    row['input_revision'] != 'cyclops_raw_float_percentile_0p5_99p5_v2' or
                    row['test_ids_sha256'] != expected_ids(family, task['dataset'])):
                raise ValueError('OOD revision or test members differ')
            if not Path(row['prediction_path']).is_file() or not Path(row['selection']).is_file():
                raise ValueError('OOD predictions or selection missing')
            if not 0 <= float(row['metrics']['auroc']) <= 1:
                raise ValueError('invalid OOD metric')
        elif family == 'ctc_queue.json':
            if (row['protocol_id'] != 'ctc-labelled-training-sequence-domain-heldout-v1' or
                    row['seed'] != 0 or row['fold'] != task['fold'] or
                    row['n_domains'] != 4 or row['head']['epochs'] != 50 or
                    len(row['domain_rows']) != 4):
                raise ValueError('CTC recipe or fold incomplete')
            if not Path(row['invocation']).is_file():
                raise ValueError('CTC invocation missing')
            if not all(int(domain['ctc_metrics']['Valid']) == 1 and
                       domain['status'] == 'VALID_COMPLETE' for domain in row['domain_rows']):
                raise ValueError('CTC domain score invalid')
        else:
            if (row['protocol'] != 'lc25000-clean-original-tile-80-20-seed0-v1' or
                    row['n_train'] != 19949 or row['n_test'] != 5051 or
                    row['annotation_sha256'] != '2ff9e992f759f265dfc9aa2363de0dfcc8e6559884d8bb02a4c925214fdf7e23'):
                raise ValueError('LC25000 grouped split or protocol differs')
            prediction = Path(row['prediction_path'])
            manifest = Path(row['sample_manifest'])
            if not prediction.is_file() or not manifest.is_file():
                raise ValueError('LC25000 predictions or membership missing')
            for path, expected in ((prediction, row['prediction_sha256']),
                                   (manifest, row['split_sha256'])):
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                        raise ValueError('LC25000 retained artifact hash differs')
    except (OSError, KeyError, ValueError, TypeError) as exc:
        return False, repr(exc)
    return True, ''


def main():
    families = {}
    models = {}
    invalid = []
    removed = 0
    for family in QUEUES:
        tasks = read(OUT / family)['tasks']
        count = 0
        for task in tasks:
            complete, reason = valid(task, family)
            name = task['model']
            bucket = models.setdefault(name, {})
            cell = bucket.setdefault(family, {'validated': 0, 'expected': 0})
            cell['expected'] += 1
            if complete:
                cell['validated'] += 1
                count += 1
                if family == 'lc25000_grouped_queue.json':
                    score = read(Path(task['result']))
                    cache = Path(score['feature_cache'])
                    if cache.is_file():
                        with cache.open('rb') as stream:
                            if hashlib.file_digest(stream, 'sha256').hexdigest() != score['feature_sha256']:
                                invalid.append({'task': task['key'], 'error': 'Feature cache hash differs'})
                            else:
                                cache.unlink()
                                removed += 1
            elif reason != 'missing result':
                invalid.append({'task': task['key'], 'error': reason})
        families[family] = {'validated': count, 'expected': len(tasks)}
    status = {'updated': time.time(), 'families': families, 'models': models,
              'invalid': invalid, 'cache_files_removed': removed,
              'all_queued_valid': not invalid and all(
                  row['validated'] == row['expected'] for row in families.values())}
    target = OUT / 'sbh_fmid_completion_validation.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(status, indent=2) + '\n')
    temporary.replace(target)
    print(json.dumps({'families': families, 'invalid': invalid[:5]}))


if __name__ == '__main__':
    main()
