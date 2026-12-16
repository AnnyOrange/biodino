#!/usr/bin/env python3
"""Export validation curves for selecting one shared Ridge alpha per dataset."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


ALPHAS = np.logspace(-4, 6, 11)
DATASETS = ('bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count')
BBBC005_SPLIT_SHA256 = '393b3cad45489020224e5c8567c7d6f0cc0c54e82d449f8ac7ae34e8b3a3cfb1'


def grid_predictions(train, targets, validation):
    scaler = StandardScaler().fit(train)
    train = scaler.transform(train)
    validation = scaler.transform(validation)
    mean = targets.mean()
    centered = targets - mean
    if len(train) < train.shape[1]:
        values, vectors = eigh(train @ train.T, check_finite=False)
        projection = validation @ (train.T @ vectors)
        response = vectors.T @ centered
    else:
        values, vectors = eigh(train.T @ train, check_finite=False)
        projection = validation @ vectors
        response = vectors.T @ (train.T @ centered)
    return mean + projection @ (response[:, None] / (np.maximum(values, 0)[:, None] + ALPHAS))


def knn_predict(train, targets, validation):
    gallery = train.astype(np.float32)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-12)
    predictions = []
    count = min(20, len(train))
    for start in range(0, len(validation), 128):
        query = validation[start:start + 128].astype(np.float32)
        query /= np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
        similarities = query @ gallery.T
        neighbors = np.argpartition(similarities, -count, axis=1)[:, -count:]
        values = np.take_along_axis(similarities, neighbors, axis=1)
        weights = np.exp((values - values.max(axis=1, keepdims=True)) / 0.07)
        predictions.append((weights * targets[neighbors]).sum(axis=1) / weights.sum(axis=1))
    return np.concatenate(predictions)


def archive(path, model):
    with np.load(path, allow_pickle=False) as data:
        if str(data['model']) != model:
            raise ValueError(f'Unexpected encoder in {path}')
        return data['features'].astype(np.float64), data['labels'].astype(np.float64).reshape(-1), data['paths']


def identity(path):
    name = Path(str(path).split('#image_id=')[0]).name
    return name.removeprefix('images.npy:')


def validate_order(paths, labels, records):
    if [identity(path) for path in paths] != [identity(path) for path, _ in records]:
        raise ValueError('Feature order and manifest differ')
    np.testing.assert_allclose(labels, [target for _, target in records], rtol=1e-6, atol=1e-8)


def extract_match(pattern, path):
    match = re.fullmatch(pattern, identity(path), re.IGNORECASE)
    if match is None:
        raise ValueError(f'Cannot parse sample identity {path}')
    return match.group(1)


def grouped_training(directory, dataset, model, manifest, corrected, conic_groups):
    features, labels, paths = archive(directory / 'train_features.npz', model)
    if dataset == 'bbbc005':
        by_name = {identity(path): index for index, path in enumerate(paths)}
        train = corrected['train']
        members = corrected['train'] + corrected['test']
        if len(by_name) != len(paths) or len(paths) != len(members) or set(by_name) != {identity(path) for path, _ in members}:
            raise ValueError('BBBC005 cache membership differs from corrected manifest')
        labels = np.asarray([label for _, label in train], dtype=np.float64)
        groups = []
        for path, label in train:
            group = extract_match(r'SIMCEPImages_([A-Za-z]\d+_C\d+_F\d+)_.*', path)
            if not re.search(rf'_C{int(label)}_', f'_{group}_'):
                raise ValueError(f'Incorrect count label in {path}')
            groups.append(group)
        features = features[[by_name[identity(path)] for path, _ in train]]
    else:
        validate_order(paths, labels, manifest['train'])
        if dataset == 'conic-cell-count':
            groups = [conic_groups[str(path).rsplit(':', 1)[1]] for path in paths]
        else:
            groups = [extract_match(r'(.+)_\d+d\d+h\d+m_\d+\.[^.]+', path) + ':' +
                      identity(path).rsplit('_', 1)[1].split('.')[0] for path in paths]
    return features, labels, np.asarray(groups)


def rows_for_fold(dataset, model, outer_row, validation_group, targets, predictions, neighbors):
    for method, alpha, values in [('ridge', float(alpha), predictions[:, index])
                                  for index, alpha in enumerate(ALPHAS)] + [('knn', '', neighbors)]:
        yield dict(dataset=dataset, model=model, outer_held_row=outer_row, validation_fold=validation_group,
                   n_validation=len(targets), method=method, alpha=alpha,
                   r2=r2_score(targets, values), mae=mean_absolute_error(targets, values))


def sweep(directory, dataset, model, corrected, conic_groups):
    manifest = None if dataset == 'bbbc005' else json.loads((directory / 'sample_manifest.json').read_text())
    if dataset == 'bbbc013':
        features, labels, paths = archive(directory / 'train_features.npz', model)
        validate_order(paths, labels, manifest['test'])
        labels = np.log1p(labels)
        rows = np.asarray([extract_match(r'Channel\d+-\d+-([A-H])-\d+\.BMP', path).upper() for path in paths])
        if set(rows) != set('ABCDEFGH') or any((rows == row).sum() != 12 for row in 'ABCDEFGH'):
            raise ValueError('BBBC013 requires eight replicate rows of 12 wells')
        folds = [(outer, held, np.isin(rows, [row for row in compound if row not in (outer, held)]), rows == held)
                 for compound in ('ABCD', 'EFGH') for outer in compound for held in compound if outer != held]
    else:
        features, labels, groups = grouped_training(directory, dataset, model, manifest, corrected, conic_groups)
        folds = [('', str(index), train, validation) for index, (train, validation) in enumerate(
            GroupKFold(n_splits=5).split(features, labels, groups), start=1)]
    for outer, held, train, validation in folds:
        predictions = grid_predictions(features[train], labels[train], features[validation])
        neighbors = knn_predict(features[train], labels[train], features[validation])
        yield from rows_for_fold(dataset, model, outer, held, labels[validation], predictions, neighbors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', choices=DATASETS, nargs='+', required=True)
    parser.add_argument('--corrected-bbbc005-manifest', type=Path)
    parser.add_argument('--conic-count-csv', type=Path)
    args = parser.parse_args()
    corrected, conic_groups = None, {}
    if 'bbbc005' in args.datasets:
        if args.corrected_bbbc005_manifest is None:
            parser.error('BBBC005 requires the corrected sample manifest')
        corrected = json.loads(args.corrected_bbbc005_manifest.read_text())
        manifest_hash = hashlib.sha256(json.dumps(corrected, sort_keys=True).encode()).hexdigest()
        if manifest_hash != BBBC005_SPLIT_SHA256:
            parser.error('Expected the pinned corrected BBBC005 manifest')
    if 'conic-cell-count' in args.datasets:
        if args.conic_count_csv is None:
            parser.error('CoNIC requires its source-image mapping CSV')
        with args.conic_count_csv.open(newline='') as stream:
            conic_groups = {row['image_index']: row['source_image'] for row in csv.DictReader(stream)}
    fields = 'dataset model outer_held_row validation_fold n_validation method alpha r2 mae'.split()
    temporary = args.output.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for dataset in args.datasets:
            directories = sorted(args.input.glob(f'*/global/{dataset}'))
            if not directories:
                raise ValueError(f'No caches for {dataset}')
            for directory in directories:
                model = directory.parents[1].name
                writer.writerows(sweep(directory, dataset, model, corrected, conic_groups))
                print(dataset, model, flush=True)
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
