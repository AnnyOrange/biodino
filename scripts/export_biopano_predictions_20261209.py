#!/usr/bin/env python3
"""Export per-sample test predictions for one frozen encoder, as a single small file, so that test-set
bootstrap SD / CI can be computed on the receiving side with exactly the same resamples for every model.

Nothing here re-runs the encoder. Two parts, both read files that the standard evaluation already wrote:

1. registered: every <results-root>/<model>/global/<dataset>/test_predictions.npz (24 classification +
   regression datasets, registered probes, Ridge alpha=1). Only the prediction column is kept; sample IDs,
   labels and groups are replaced by SHA256 fingerprints (the receiver holds the same manifests).
   Multilabel datasets (chestmnist) also keep the per-label scores (float32) because AUC/AP need them.
2. grid: BBBC005 (corrected labels), BBBC013, CoNIC count, LIVECell count from the cached
   train/test features: test predictions of StandardScaler + Ridge at all 11 alphas (1e-4 ... 1e6) and of
   cosine kNN (k=20, T=0.07), using the fitting code of sweep_shared_regression_alpha_20261204.py.
   BBBC013 keeps the outer held row of each sample (each row predicted from the other 3 rows of its compound).

Output: <output-dir>/predictions.npz and <output-dir>/receipt.json (fingerprints, metrics recomputed from the
exported predictions next to the metrics stored by the evaluation, checkpoint SHA256, library versions).
CPU only. Run from the repository root.
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
                             r2_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_shared_regression_alpha_20261204 as sw  # noqa: E402

GRID_DATASETS = ('bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count')
ALPHAS = [float(a) for a in sw.ALPHAS]
_upstream_identity = sw.identity


def _identity(path):
    # CoNIC caches store '<...>/images.npy:<index>' while the manifest stores '<index>' (same fix as compat.py).
    name = _upstream_identity(path)
    return name.split(':', 1)[1] if name.startswith('images.npy:') else name


sw.identity = _identity


def sha_strings(values):
    return hashlib.sha256('\n'.join(str(v) for v in values).encode()).hexdigest()


def sha_array(values, dtype):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values, dtype=dtype)).tobytes()).hexdigest()


def sha_file(path, block=1 << 24):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while chunk := stream.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def compact_int(values):
    values = np.asarray(values)
    for dtype in (np.int8, np.int16, np.int32):
        if values.min() >= np.iinfo(dtype).min and values.max() <= np.iinfo(dtype).max:
            return values.astype(dtype)
    return values.astype(np.int64)


def scalar_metrics(result):
    return {k: v for k, v in result.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
            and k not in ('n_train', 'n_test', 'solver_seed', 'required_seeds', 'image_size', 'resize_size',
                          'feature_inference_microbatch', 'inference_oom_backoffs')}


def registered(directory, arrays, receipt):
    result = json.loads((directory / 'component_result.json').read_text())
    with np.load(directory / 'test_predictions.npz', allow_pickle=False) as data:
        pred, truth = data['prediction'], data['true_label']
        ids = data['sample_id']
        groups = data['group_id'] if 'group_id' in data.files else None
        scores = data['score'] if 'score' in data.files else None
    name = directory.name
    task = result['task']
    entry = dict(task=task, n_test=int(len(pred)), split_sha256=result.get('split_sha256'),
                 sample_id_order_sha256=sha_strings(ids),
                 group_id_order_sha256=None if groups is None else sha_strings(groups),
                 manifest_file_sha256=sha_file(directory / 'sample_manifest.json')
                 if (directory / 'sample_manifest.json').exists() else None,
                 reported=scalar_metrics(result), probe=result.get('probe'))
    if task == 'regression':
        entry['true_label_sha256'] = sha_array(truth, np.float64)
        arrays[f'reg__{name}__prediction'] = np.asarray(pred, np.float64)
        entry['recomputed'] = dict(r2=float(r2_score(truth, pred)), mae=float(mean_absolute_error(truth, pred)))
        if name == 'bbbc013':  # registered R2 = mean of the per-compound R2 (rows ABCD, EFGH)
            rows = np.asarray([sw.extract_match(r'Channel\d+-\d+-([A-H])-\d+\.BMP', i).upper() for i in ids])
            first = np.isin(rows, list('ABCD'))
            entry['recomputed']['r2'] = float(np.mean([r2_score(truth[m], pred[m]) for m in (first, ~first)]))
    elif np.ndim(pred) == 2:  # multilabel
        entry['true_label_sha256'] = sha_array(truth, np.int64)
        arrays[f'cls__{name}__prediction'] = np.asarray(pred).astype(np.int8)
        if scores is not None:
            arrays[f'cls__{name}__score'] = np.asarray(scores, np.float32)
        entry['recomputed'] = dict(accuracy=float(accuracy_score(truth, pred)),
                                   macro_f1=float(f1_score(truth, pred, average='macro', zero_division=0)))
    else:
        entry['true_label_sha256'] = sha_array(truth, np.int64)
        arrays[f'cls__{name}__prediction'] = compact_int(pred)
        entry['recomputed'] = dict(accuracy=float(accuracy_score(truth, pred)),
                                   balanced_accuracy=float(balanced_accuracy_score(truth, pred)),
                                   macro_f1=float(f1_score(truth, pred, average='macro')))
    entry['recomputed_matches_reported'] = all(
        abs(v - entry['reported'][k]) <= 1e-9 for k, v in entry['recomputed'].items() if k in entry['reported'])
    receipt['registered'][name] = entry


def fixed_split(directory, dataset, model, corrected):
    if dataset == 'bbbc005':
        X, _, paths = sw.archive(directory / 'train_features.npz', model)
        by_name = {sw.identity(p): i for i, p in enumerate(paths)}
        if len(by_name) != len(paths) or set(by_name) != {sw.identity(p) for p, _ in corrected['train'] + corrected['test']}:
            raise ValueError('BBBC005 cache membership differs from the corrected manifest')

        def pick(records):
            return X[[by_name[sw.identity(p)] for p, _ in records]], np.asarray([t for _, t in records], float)
        return (*pick(corrected['train']), *pick(corrected['test']),
                [sw.identity(p) for p, _ in corrected['test']])
    manifest = json.loads((directory / 'sample_manifest.json').read_text())
    Xtr, ytr, ptr = sw.archive(directory / 'train_features.npz', model)
    sw.validate_order(ptr, ytr, manifest['train'])
    Xte, yte, pte = sw.archive(directory / 'test_features.npz', model)
    sw.validate_order(pte, yte, manifest['test'])
    return Xtr, ytr, Xte, yte, [sw.identity(p) for p in pte]


def grid(directory, dataset, model, corrected, arrays, receipt):
    entry = dict(alphas=ALPHAS, knn=dict(k=20, temperature=0.07, similarity='cosine'))
    if dataset == 'bbbc013':
        manifest = json.loads((directory / 'sample_manifest.json').read_text())
        X, y, paths = sw.archive(directory / 'train_features.npz', model)
        sw.validate_order(paths, y, manifest['test'])
        y = np.log1p(y)
        rows = np.asarray([sw.extract_match(r'Channel\d+-\d+-([A-H])-\d+\.BMP', p).upper() for p in paths])
        ridge = np.full((len(y), len(ALPHAS)), np.nan)
        knn = np.full(len(y), np.nan)
        for compound in ('ABCD', 'EFGH'):
            for outer in compound:
                train = np.isin(rows, [r for r in compound if r != outer])
                test = rows == outer
                ridge[test] = sw.grid_predictions(X[train], y[train], X[test])
                knn[test] = sw.knn_predict(X[train], y[train], X[test])
        assert not np.isnan(ridge).any() and not np.isnan(knn).any()
        arrays['grid__bbbc013__outer_held_row'] = rows
        first = np.isin(rows, list('ABCD'))

        def r2(p):  # registered BBBC013 R2: mean of the two per-compound out-of-fold R2
            return float(np.mean([r2_score(y[m], p[m]) for m in (first, ~first)]))
        entry.update(target='log1p(dose)', r2_definition='mean of per-compound OOF R2 (ABCD, EFGH)',
                     n_train_per_outer_row=36, ids=[sw.identity(p) for p in paths])
    else:
        Xtr, ytr, X, y, ids = fixed_split(directory, dataset, model, corrected)
        ridge = sw.grid_predictions(Xtr, ytr, X)
        knn = sw.knn_predict(Xtr, ytr, X)
        r2 = lambda p: float(r2_score(y, p))  # noqa: E731
        entry.update(n_train=int(len(ytr)), ids=ids)
    ids = entry.pop('ids')
    entry.update(n_test=int(len(y)), test_order_sha256=sha_strings(ids), y_sha256=sha_array(y, np.float64),
                 test_r2={f'{a:g}': r2(ridge[:, i]) for i, a in enumerate(ALPHAS)},
                 test_mae={f'{a:g}': float(mean_absolute_error(y, ridge[:, i])) for i, a in enumerate(ALPHAS)},
                 knn_test_r2=r2(knn), knn_test_mae=float(mean_absolute_error(y, knn)))
    arrays[f'grid__{dataset}__y'] = y.astype(np.float64)
    arrays[f'grid__{dataset}__ridge'] = ridge.astype(np.float64)
    arrays[f'grid__{dataset}__knn'] = knn.astype(np.float64)
    receipt['grid'][dataset] = entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results-root', type=Path, default=Path('outputs/02_eval_runs/unified_paper/results'),
                    help='holds <model>/global/<dataset>/test_predictions.npz')
    ap.add_argument('--feature-root', type=Path, help='holds <model>/global/<dataset>/train_features.npz '
                    '(default: --results-root)')
    ap.add_argument('--model', default='biodino_7b')
    ap.add_argument('--checkpoint', type=Path, help='checkpoint file to fingerprint (SHA256)')
    ap.add_argument('--checkpoint-sha256', help='known SHA256 instead of hashing --checkpoint')
    ap.add_argument('--corrected-bbbc005-manifest', type=Path,
                    default=Path('collaborator_handoff/FM_evaluation/regression_alpha/bbbc005_corrected_manifest.json'))
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--skip-registered', action='store_true')
    ap.add_argument('--skip-grid', action='store_true')
    a = ap.parse_args()
    if not (a.checkpoint or a.checkpoint_sha256):
        ap.error('give --checkpoint or --checkpoint-sha256')
    feature_root = a.feature_root or a.results_root
    receipt = dict(model=a.model, script=Path(__file__).name, script_sha256=sha_file(__file__),
                   sweep_script_sha256=sha_file(sw.__file__),
                   checkpoint_sha256=a.checkpoint_sha256 or sha_file(a.checkpoint),
                   versions=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__, sklearn=sklearn.__version__),
                   registered={}, grid={}, missing=[])
    arrays = {}
    if not a.skip_registered:
        directories = sorted(p.parent for p in (a.results_root / a.model / 'global').glob('*/test_predictions.npz'))
        if not directories:
            raise SystemExit(f'no test_predictions.npz under {a.results_root / a.model / "global"}')
        for directory in directories:
            registered(directory, arrays, receipt)
            print('registered', directory.name, flush=True)
    if not a.skip_grid:
        corrected = json.loads(a.corrected_bbbc005_manifest.read_text())
        if hashlib.sha256(json.dumps(corrected, sort_keys=True).encode()).hexdigest() != sw.BBBC005_SPLIT_SHA256:
            raise SystemExit('unexpected corrected BBBC005 manifest')
        for dataset in GRID_DATASETS:
            directory = feature_root / a.model / 'global' / dataset
            if not (directory / 'train_features.npz').exists():
                receipt['missing'].append(f'grid:{dataset} (no train_features.npz)')
                print('MISSING features for', dataset, flush=True)
                continue
            grid(directory, dataset, a.model, corrected, arrays, receipt)
            print('grid', dataset, flush=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output_dir / 'predictions.npz', **arrays)
    receipt['predictions_npz_sha256'] = sha_file(a.output_dir / 'predictions.npz')
    receipt['predictions_npz_bytes'] = (a.output_dir / 'predictions.npz').stat().st_size
    bad = [k for k, v in receipt['registered'].items() if not v['recomputed_matches_reported']]
    receipt['registered_mismatch'] = bad
    (a.output_dir / 'receipt.json').write_text(json.dumps(receipt, indent=1, ensure_ascii=False))
    print(f"wrote {a.output_dir}/predictions.npz ({receipt['predictions_npz_bytes'] / 1e6:.2f} MB); "
          f"registered {len(receipt['registered'])}, grid {len(receipt['grid'])}, "
          f"mismatch {bad}, missing {receipt['missing']}")


if __name__ == '__main__':
    main()
