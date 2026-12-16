#!/usr/bin/env python3
"""Validate corrected BBBC005 results and summarize them on suxin."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


ROOT = Path(__file__).resolve().parents[1] / 'outputs/02_eval_runs'
RUN = ROOT / 'main11_bbbc005_corrected'
PRIOR_GPFM = ROOT / 'gpfm_regression_audit_20261130/corrected_bbbc005'
SPLIT_SHA = '393b3cad45489020224e5c8567c7d6f0cc0c54e82d449f8ac7ae34e8b3a3cfb1'


def read(path):
    return json.loads(path.read_text())


def verify(directory, spec):
    row = read(directory / 'component_result.json')
    model = spec['model']
    if (row['model'], row['checkpoint'], row['dataset'], row['split_sha256']) != (
            model, spec['checkpoint'], 'bbbc005', SPLIT_SHA):
        raise ValueError(f'Unexpected model, weights, dataset or labels in {directory}')
    if (row['n_train'], row['n_test'], row['probe']) != (7675, 1925, 'StandardScaler+Ridge(alpha=1)'):
        raise ValueError(f'Unexpected cohort or probe in {directory}')
    manifest = read(directory / 'sample_manifest.json')
    manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if manifest_sha != SPLIT_SHA:
        raise ValueError(f'Manifest digest mismatch in {directory}')
    for cohort in ('train', 'test'):
        for path, label in manifest[cohort]:
            count = Path(path).stem.split('_')[2]
            if count[0] != 'C' or int(count[1:]) != label:
                raise ValueError(f'Label disagrees with the official count field for {path}')
    ids, labels = zip(*manifest['test'])
    with np.load(directory / 'test_predictions.npz') as predictions:
        if not np.array_equal(predictions['sample_id'], ids) or not np.array_equal(predictions['true_label'], labels):
            raise ValueError(f'Scored sample or label mismatch in {directory}')
        y_true, y_pred = predictions['true_label'], predictions['prediction']
        for key, metric in [('r2', r2_score), ('mae', mean_absolute_error)]:
            if not np.isclose(metric(y_true, y_pred), row[key], rtol=0, atol=1e-10):
                raise ValueError(f'{key} does not match the saved predictions in {directory}')
    return [model, spec.get('display_name', model), row['checkpoint'], spec.get('step', ''), row['n_train'],
            row['n_test'], row['r2'], row['mae'], SPLIT_SHA, str(directory / 'component_result.json')]


def main():
    specs = read(RUN / 'config.json')['models']
    gpfm = next(m for m in read(PRIOR_GPFM / 'config.json')['models'] if m['model'] == 'gpfm')
    pairs = [(RUN / 'results' / m['model'] / 'global/bbbc005', m) for m in specs]
    pairs.append((PRIOR_GPFM / 'results/gpfm/global/bbbc005', gpfm))
    rows = [verify(directory, spec) for directory, spec in pairs if (directory / 'component_result.json').is_file()]
    rows.sort(key=lambda v: (-v[6], v[7]))
    temp = RUN / 'bbbc005_corrected_scores.tmp'
    with temp.open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['model', 'model_name', 'checkpoint', 'step', 'n_train', 'n_test', 'r2', 'mae', 'split_sha256', 'source'])
        out.writerows(rows)
    temp.replace(RUN / 'bbbc005_corrected_scores.csv')
    print(f'{len(rows)}/{len(pairs)} verified', flush=True)


if __name__ == '__main__':
    main()
