#!/usr/bin/env python3
"""Per-model ridge alpha: training-internal CV curve + held-out test R2 at every alpha, plus kNN test.

Reuses the exact fold/feature logic of sweep_shared_regression_alpha_20261204.py.
Test sets are never used for selection here; 'own_cv' = alpha chosen on the model's
own training-internal grouped CV (ties -> larger alpha), then scored once on test.
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_shared_regression_alpha_20261204 as sw  # noqa: E402

ALPHAS = sw.ALPHAS


def select(curve):
    best = max(curve.values())
    return max(a for a, v in curve.items() if v >= best - 1e-12)


def validation_curves(directory, dataset, model, corrected, conic):
    acc = defaultdict(list)
    for row in sw.sweep(directory, dataset, model, corrected, conic):
        if row['method'] == 'ridge':
            acc[(row['outer_held_row'], row['alpha'])].append(row['r2'])
    curves = defaultdict(dict)
    for (outer, alpha), vals in acc.items():
        curves[outer][alpha] = float(np.mean(vals))
    return curves


def test_split(directory, dataset, model, corrected):
    if dataset == 'bbbc005':
        feats, _, paths = sw.archive(directory / 'train_features.npz', model)
        idx = {sw.identity(p): i for i, p in enumerate(paths)}
        tr = [idx[sw.identity(p)] for p, _ in corrected['train']]
        te = [idx[sw.identity(p)] for p, _ in corrected['test']]
        ytr = np.array([y for _, y in corrected['train']], float)
        yte = np.array([y for _, y in corrected['test']], float)
        return feats[tr], ytr, feats[te], yte
    manifest = json.loads((directory / 'sample_manifest.json').read_text())
    ftr, ytr, ptr = sw.archive(directory / 'train_features.npz', model)
    sw.validate_order(ptr, ytr, manifest['train'])
    fte, yte, pte = sw.archive(directory / 'test_features.npz', model)
    sw.validate_order(pte, yte, manifest['test'])
    return ftr, ytr, fte, yte


def score(y, p):
    return r2_score(y, p), mean_absolute_error(y, p)


def run(directory, dataset, model, corrected, conic):
    out = []
    curves = validation_curves(directory, dataset, model, corrected, conic)
    for outer, curve in curves.items():
        for alpha, v in curve.items():
            out.append(dict(model=model, dataset=dataset, split='cv', outer_held_row=outer, method='ridge',
                            alpha=alpha, r2=v, mae=''))
    if dataset == 'bbbc013':
        manifest = json.loads((directory / 'sample_manifest.json').read_text())
        feats, y, paths = sw.archive(directory / 'train_features.npz', model)
        sw.validate_order(paths, y, manifest['test'])
        y = np.log1p(y)
        rows = np.array([sw.extract_match(r'Channel\d+-\d+-([A-H])-\d+\.BMP', p).upper() for p in paths])
        pred = np.zeros((len(y), len(ALPHAS)))
        knn = np.zeros(len(y))
        own = np.zeros(len(y))
        own_alpha = {}
        for comp in ('ABCD', 'EFGH'):
            for outer in comp:
                tr = np.isin(rows, [r for r in comp if r != outer]); te = rows == outer
                pred[te] = sw.grid_predictions(feats[tr], y[tr], feats[te])
                knn[te] = sw.knn_predict(feats[tr], y[tr], feats[te])
                a = select(curves[outer]); own_alpha[outer] = a
                own[te] = pred[te][:, list(ALPHAS).index(a)]

        def cmean(p):
            r = [score(y[np.isin(rows, list(c))], p[np.isin(rows, list(c))]) for c in ('ABCD', 'EFGH')]
            return float(np.mean([x[0] for x in r])), mean_absolute_error(y, p)
        for i, a in enumerate(ALPHAS):
            r2, mae = cmean(pred[:, i])
            out.append(dict(model=model, dataset=dataset, split='test', outer_held_row='compound_mean',
                            method='ridge', alpha=float(a), r2=r2, mae=mae))
        r2, mae = cmean(own)
        out.append(dict(model=model, dataset=dataset, split='test', outer_held_row='compound_mean',
                        method='ridge_own_cv', alpha=json.dumps(own_alpha, sort_keys=True), r2=r2, mae=mae))
        r2, mae = cmean(knn)
        out.append(dict(model=model, dataset=dataset, split='test', outer_held_row='compound_mean',
                        method='knn', alpha='', r2=r2, mae=mae))
        return out
    ftr, ytr, fte, yte = test_split(directory, dataset, model, corrected)
    pred = sw.grid_predictions(ftr, ytr, fte)
    for i, a in enumerate(ALPHAS):
        r2, mae = score(yte, pred[:, i])
        out.append(dict(model=model, dataset=dataset, split='test', outer_held_row='', method='ridge',
                        alpha=float(a), r2=r2, mae=mae))
    a = select(curves[''])
    r2, mae = score(yte, pred[:, list(ALPHAS).index(a)])
    out.append(dict(model=model, dataset=dataset, split='test', outer_held_row='', method='ridge_own_cv',
                    alpha=float(a), r2=r2, mae=mae))
    r2, mae = score(yte, sw.knn_predict(ftr, ytr, fte))
    out.append(dict(model=model, dataset=dataset, split='test', outer_held_row='', method='knn', alpha='',
                    r2=r2, mae=mae))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--corrected-bbbc005-manifest', type=Path, required=True)
    ap.add_argument('--conic-count-csv', type=Path, required=True)
    ap.add_argument('--models', nargs='*')
    a = ap.parse_args()
    corrected = json.loads(a.corrected_bbbc005_manifest.read_text())
    import hashlib
    assert hashlib.sha256(json.dumps(corrected, sort_keys=True).encode()).hexdigest() == sw.BBBC005_SPLIT_SHA256
    with a.conic_count_csv.open(newline='') as s:
        conic = {r['image_index']: r['source_image'] for r in csv.DictReader(s)}
    fields = 'model dataset split outer_held_row method alpha r2 mae'.split()
    tmp = a.output.with_suffix('.tmp')
    with tmp.open('w', newline='') as s:
        w = csv.DictWriter(s, fieldnames=fields); w.writeheader()
        for ds in sw.DATASETS:
            for d in sorted(a.input.glob(f'*/global/{ds}')):
                m = d.parents[1].name
                if a.models and m not in a.models:
                    continue
                w.writerows(run(d, ds, m, corrected, conic)); s.flush()
                print(ds, m, flush=True)
    tmp.replace(a.output)


if __name__ == '__main__':
    main()
