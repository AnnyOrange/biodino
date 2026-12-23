#!/usr/bin/env python3
"""Group-bootstrap fixed Fig. 3 ID macros and index random-head seed outputs."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
from openpyxl import Workbook

import unified_paper_global_statistics as global_stats


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
CONFIG = REPORT / 'fig3_id_uncertainty_config.json'


def write_csv(path, rows, columns):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_workbook(path, macro_rows, macro_columns, seed_rows, seed_columns):
    workbook = Workbook()
    for index, (name, rows, columns) in enumerate((
            ('fig3_macro_ci', macro_rows, macro_columns),
            ('ood_film_seed_metrics', seed_rows, seed_columns))):
        sheet = workbook.active if index == 0 else workbook.create_sheet()
        sheet.title = name
        sheet.append(columns)
        for row in rows:
            sheet.append([row.get(column, '') for column in columns])
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    workbook.save(temporary)
    temporary.replace(path)


def seed_index(paper):
    rows = []
    for row in paper:
        if row['dataset'] != 'film_age' or row['task'] != 'classification':
            continue
        try:
            paths = json.loads(row['raw_result_path'])
        except (ValueError, TypeError):
            paths = []
        for path in paths:
            source = Path(path)
            if not source.is_file():
                continue
            payload = json.loads(source.read_text())
            prediction = Path(payload.get('prediction_path', ''))
            if (payload.get('model') != row['model'] or payload.get('dataset') != 'film_age' or
                    payload.get('seed') not in range(5) or not prediction.is_file() or
                    not Path(payload.get('manifest', '')).is_file()):
                continue
            for metric, value in payload['metrics'].items():
                rows.append({'model': row['model'], 'checkpoint': payload['checkpoint'],
                             'dataset': 'film_age', 'task': 'classification', 'fold': row['fold'],
                             'seed': payload['seed'], 'metric': metric, 'value': value,
                             'result_path': str(source), 'prediction_path': str(prediction),
                             'manifest_sha256': payload['manifest_sha256'],
                             'protocol': payload['protocol'],
                             'seed_semantics': row['seed_semantics']})
    rows.sort(key=lambda item: (item['model'], item['seed'], item['metric']))
    write_csv(REPORT / 'ood_random_head_seed_metrics.csv', rows,
              ['model', 'checkpoint', 'dataset', 'task', 'fold', 'seed', 'metric', 'value',
               'result_path', 'prediction_path', 'manifest_sha256', 'protocol', 'seed_semantics'])
    return rows


def resample_global(payload, metric, repeats, seed):
    groups = len(payload['data'])
    rng = np.random.default_rng(seed)
    draws = []
    for offset in range(0, repeats, 64):
        n = min(64, repeats - offset)
        weights = np.zeros((n, groups), dtype=np.float64)
        for indices in payload['strata']:
            weights[:, indices] = rng.multinomial(
                len(indices), np.full(len(indices), 1 / len(indices)), size=n)
        draws.append(global_stats.metric(
            global_stats.sums(payload['data'], weights, payload['strata']), metric))
    return np.concatenate(draws), groups


def resample_retrieval(path, repeats, seed):
    result = json.loads(path.read_text())
    prediction = Path(result['prediction_path'])
    with np.load(prediction) as arrays:
        groups, codes = np.unique(arrays['group_id'].astype(str), return_inverse=True)
        scores = arrays['recall_at_1'].astype(np.float64)
    counts = np.zeros((len(groups), 2), dtype=np.float64)
    np.add.at(counts[:, 0], codes, scores)
    np.add.at(counts[:, 1], codes, 1)
    point = float(counts[:, 0].sum() / counts[:, 1].sum())
    if not math.isclose(point, result['metrics']['recall_at_1'], abs_tol=1e-10):
        raise ValueError(f'Retrieval point mismatch: {path}')
    rng = np.random.default_rng(seed)
    draws = []
    for offset in range(0, repeats, 64):
        n = min(64, repeats - offset)
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n)
        totals = weights @ counts
        draws.append(totals[:, 0] / totals[:, 1])
    return point, np.concatenate(draws), len(groups), str(prediction)


def compute_model(model, paper, config):
    scores = {(row['task'], row['dataset'], row['metric']): row for row in paper
              if row['model'] == model and row['value']}
    output = []
    cache = {}
    for family, spec in config['families'].items():
        task, metric, datasets = spec['task'], spec['metric'], spec['datasets']
        weights = np.full(len(datasets), 1 / len(datasets))
        components, missing = [], []
        for dataset, weight in zip(datasets, weights):
            key = (task, dataset, metric)
            row = scores.get(key)
            if row is None:
                missing.append(dataset)
                continue
            seed = config['random_seed'] + int.from_bytes(
                hashlib.sha256(dataset.encode()).digest()[:4], 'big')
            try:
                if task == 'retrieval':
                    path = OUT / 'results' / model / 'retrieval_clustering' / dataset / 'retrieval_result.json'
                    point, draws, groups, prediction = resample_retrieval(
                        path, config['bootstrap_replicates'], seed)
                else:
                    path = OUT / 'results' / model / 'global' / dataset / 'component_result.json'
                    if dataset not in cache:
                        cache[dataset] = global_stats.load(path)
                    payload = cache[dataset]
                    point = float(global_stats.point({**payload, 'metric': metric}))
                    draws, groups = resample_global(payload, metric,
                                                    config['bootstrap_replicates'], seed)
                    prediction = payload['raw']['prediction_path']
                if not math.isclose(point, float(row['value']), abs_tol=1e-6):
                    raise ValueError(f'Paper score mismatch: {model}/{dataset}/{metric}')
                components.append({'dataset': dataset, 'weight': float(weight), 'point': point,
                                   'draws': draws, 'groups': groups,
                                   'result': str(path), 'prediction': prediction})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                missing.append(f'{dataset}: {exc}')
        record = {'model': model, 'family': family, 'task': task, 'metric': metric,
                  'datasets': json.dumps(datasets), 'weights': json.dumps(weights.tolist()),
                  'completed_datasets': len(components), 'required_datasets': len(datasets),
                  'training_seed': 'not_applicable',
                  'bootstrap_replicates': config['bootstrap_replicates'],
                  'random_seed': config['random_seed'], 'status': 'incomplete' if missing else 'complete',
                  'reason': '; '.join(missing), 'point': '', 'ci_low': '', 'ci_high': '',
                  'n_groups_by_dataset': json.dumps({item['dataset']: item['groups'] for item in components}),
                  'prediction_paths': json.dumps({item['dataset']: item['prediction'] for item in components}),
                  'component_results': json.dumps({item['dataset']: item['result'] for item in components})}
        if not missing:
            draws = sum(item['weight'] * item['draws'] for item in components)
            valid = np.isfinite(draws)
            if valid.mean() < .95:
                record.update(status='incomplete', reason='Fewer than 95% finite grouped bootstrap draws')
            else:
                low, high = np.quantile(draws[valid], [.025, .975])
                record.update(point=sum(item['weight'] * item['point'] for item in components),
                              ci_low=float(low), ci_high=float(high))
        output.append(record)
    return output


def publish(args):
    config = json.loads(CONFIG.read_text())
    paper = list(csv.DictReader((REPORT / 'paper_results.csv').open(newline='')))
    snapshot = list(csv.DictReader((REPORT / 'fig3_plotted_snapshot.csv').open(newline='')))
    models = sorted({row['model'] for row in snapshot})
    if args.model:
        if args.model not in models:
            parser.error(f'Model absent from current Fig. 3: {args.model}')
        models = [args.model]
    fm_paper = list(csv.DictReader((REPORT / 'fm_canonical_paper_results.csv').open(newline='')))
    seed_rows = seed_index(fm_paper)
    output_path = REPORT / 'fig3_id_macro_ci.csv'
    columns = ['model', 'family', 'task', 'metric', 'datasets', 'weights',
               'completed_datasets', 'required_datasets', 'training_seed',
               'bootstrap_replicates', 'random_seed', 'status', 'reason', 'point',
               'ci_low', 'ci_high', 'n_groups_by_dataset', 'prediction_paths', 'component_results']
    existing = []
    if args.model and output_path.is_file():
        existing = [row for row in csv.DictReader(output_path.open(newline=''))
                    if row['model'] != args.model]
    for model in models:
        existing.extend(compute_model(model, paper, config))
        write_csv(output_path, existing, columns)
        print(f'{model}: macro CI rows published', flush=True)
    seed_columns = ['model', 'checkpoint', 'dataset', 'task', 'fold', 'seed', 'metric', 'value',
                    'result_path', 'prediction_path', 'manifest_sha256', 'protocol',
                    'seed_semantics']
    write_workbook(REPORT / 'fig3_id_uncertainty.xlsx', existing, columns,
                   seed_rows, seed_columns)
    print(json.dumps({'models': len(models), 'macro_rows': len(existing),
                      'complete': sum(row['status'] == 'complete' for row in existing),
                      'seed_metric_rows': len(seed_rows), 'output': str(output_path)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='Limit to one model for validation')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=int, default=900)
    args = parser.parse_args()
    if args.interval < 60:
        parser.error('--interval must be at least 60 seconds')
    while True:
        try:
            publish(args)
        except Exception:
            if not args.watch:
                raise
            traceback.print_exc()
        if not args.watch:
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
