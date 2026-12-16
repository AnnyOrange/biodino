#!/usr/bin/env python3
"""Reproduce the December 7 locked-alpha probes and bootstrap their test groups."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATASETS = ('bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count')
CORRECTED_SPLIT = '393b3cad45489020224e5c8567c7d6f0cc0c54e82d449f8ac7ae34e8b3a3cfb1'
ROW_ALPHAS = {row: 10000 if row in 'CDG' else 1000 for row in 'ABCDEFGH'}


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def manifest_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def identity(path):
    name = Path(str(path).split('#image_id=')[0]).name
    return name.split(':')[-1] if name.startswith('images.npy:') else name


def archive(directory, part, model):
    with np.load(directory / f'{part}_features.npz', allow_pickle=False) as cached:
        if str(cached['model']) != model:
            raise ValueError(f'Wrong model in {directory}')
        return (cached['features'].astype(np.float64),
                cached['labels'].astype(np.float64).reshape(-1), cached['paths'])


def verify_order(paths, labels, entries):
    if [identity(path) for path in paths] != [identity(path) for path, _ in entries]:
        raise ValueError('Feature order differs from the registered manifest')
    np.testing.assert_allclose(labels, [label for _, label in entries], rtol=1e-6, atol=1e-8)


def ridge(train, targets, test, alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train, targets).predict(test)


def predict(directory, selected, corrected):
    model, dataset = selected['model'], selected['dataset']
    record = json.loads((directory / 'component_result.json').read_text())
    manifest = json.loads((directory / 'sample_manifest.json').read_text())
    if manifest_digest(manifest) != record['split_sha256']:
        raise ValueError(f'Source manifest fingerprint mismatch: {directory}')
    if record['model'] != model or record['dataset'] != dataset or record['checkpoint'] != selected['checkpoint']:
        raise ValueError(f'Source model/checkpoint identity mismatch: {directory}')
    features, targets, paths = archive(directory, 'train', model)
    if dataset == 'bbbc005':
        if float(selected['alpha']) != 1:
            raise ValueError('Expected the December 7 BBBC005 alpha=1')
        lookup = {identity(path): index for index, path in enumerate(paths)}
        expected_ids = {identity(path) for cohort in ('train', 'test') for path, _ in corrected[cohort]}
        if len(lookup) != len(paths) or set(lookup) != expected_ids:
            raise ValueError('BBBC005 cache membership differs from the corrected split')
        train, test = [features[[lookup[identity(path)] for path, _ in corrected[cohort]]]
                       for cohort in ('train', 'test')]
        train_targets, targets = [np.asarray([label for _, label in corrected[cohort]], dtype=float)
                                  for cohort in ('train', 'test')]
        prediction = ridge(train, train_targets, test, 1)
        manifest = corrected
    elif dataset == 'bbbc013':
        if selected['alpha'] != 'A/B/E/F/H=1000, C/D/G=10000':
            raise ValueError('Unexpected locked BBBC013 outer-fold alphas')
        verify_order(paths, targets, manifest['test'])
        rows = np.asarray([re.fullmatch(r'Channel\d+-\d+-([A-H])-\d+\.BMP', identity(path), re.I)[1].upper()
                           for path in paths])
        if set(rows) != set(ROW_ALPHAS) or any(np.count_nonzero(rows == row) != 12 for row in ROW_ALPHAS):
            raise ValueError('Expected eight BBBC013 replicate rows with twelve wells each')
        if not np.array_equal(rows, np.asarray(manifest['test_groups'])):
            raise ValueError('BBBC013 group identity differs from its replicate row')
        targets = np.log1p(targets)
        prediction = np.full(len(targets), np.nan)
        for row, alpha in ROW_ALPHAS.items():
            compound = 'ABCD' if row in 'ABCD' else 'EFGH'
            train_mask = np.isin(rows, list(compound)) & (rows != row)
            test_mask = rows == row
            prediction[test_mask] = ridge(features[train_mask], targets[train_mask], features[test_mask], alpha)
    else:
        if float(selected['alpha']) != 1000:
            raise ValueError('Expected the December 7 count-regression alpha=1000')
        test, test_targets, test_paths = archive(directory, 'test', model)
        verify_order(paths, targets, manifest['train'])
        verify_order(test_paths, test_targets, manifest['test'])
        prediction = ridge(features, targets, test, float(selected['alpha']))
        targets = test_targets
    if manifest_digest(manifest) != selected['split_sha256']:
        raise ValueError('Effective split differs from the December 7 locked-alpha result')
    sample_ids = np.asarray([path for path, _ in manifest['test']])
    groups = np.asarray(manifest['test_groups'])
    if len(sample_ids) != len(set(sample_ids)) or len(groups) != len(targets):
        raise ValueError('Invalid test sample identities or groups')
    if dataset == 'bbbc013':
        point_r2 = float(np.mean([r2_score(targets[np.isin(groups, list(compound))],
                                           prediction[np.isin(groups, list(compound))])
                                  for compound in ('ABCD', 'EFGH')]))
    else:
        point_r2 = float(r2_score(targets, prediction))
    points = {'r2': point_r2, 'mae': float(mean_absolute_error(targets, prediction))}
    for metric, value in points.items():
        np.testing.assert_allclose(value, float(selected[f'selected_{metric}']), rtol=0, atol=1e-9,
                                   err_msg=f'Locked point mismatch: {model}/{dataset}/{metric}')
    if len(targets) != int(selected['n_test']):
        raise ValueError('Test cohort size differs from the locked result')
    return targets, prediction, sample_ids, groups, points, manifest['group_note']


def grouped_bootstrap(targets, prediction, groups, dataset, replicates, seed):
    names, codes = np.unique(groups, return_inverse=True)
    totals = np.zeros((len(names), 5), dtype=float)
    samples = np.column_stack((np.ones(len(targets)), targets, targets ** 2,
                               (targets - prediction) ** 2, np.abs(targets - prediction)))
    np.add.at(totals, codes, samples)
    strata = ([np.flatnonzero(np.isin(names, list(compound))) for compound in ('ABCD', 'EFGH')]
              if dataset == 'bbbc013' else [np.arange(len(names))])
    generator = np.random.default_rng(seed)
    draws = []
    for start in range(0, replicates, 128):
        count = min(128, replicates - start)
        weights = np.zeros((count, len(names)))
        for indices in strata:
            weights[:, indices] = generator.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=count)
        grouped = np.stack([weights[:, indices] @ totals[indices] for indices in strata], axis=1)
        sample_count, target_sum, squared_sum, squared_error, absolute_error = np.moveaxis(grouped, -1, 0)
        variance = squared_sum - target_sum ** 2 / sample_count
        r2 = np.divide(squared_error, variance, out=np.full_like(variance, np.nan), where=variance > 1e-12)
        r2 = (1 - r2).mean(axis=1)
        mae = absolute_error.sum(axis=1) / sample_count.sum(axis=1)
        draws.append(np.column_stack((r2, mae)))
    draws = np.concatenate(draws)
    if np.isfinite(draws).all(axis=1).sum() < replicates * .95:
        raise ValueError('More than 5% of bootstrap draws have degenerate target variance')
    return draws, len(names), [len(indices) for indices in strata]


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def export(output):
    points = []
    for path in sorted((output / 'results').glob('*/global/*/component_result.json')):
        result = json.loads(path.read_text())
        for metric, values in result['metrics'].items():
            multiplier = 100 if metric == 'r2' else 1
            points.append(dict(model=result['model'], dataset=result['dataset'], alpha=result['alpha'], metric=metric,
                               **values, plot_mean=values['value'] * multiplier, plot_sd=values['bootstrap_sd'] * multiplier,
                               plot_ci_low=values['ci_low'] * multiplier, plot_ci_high=values['ci_high'] * multiplier,
                               std_type='test_bootstrap_SD', bootstrap_replicates=result['bootstrap_replicates'],
                               bootstrap_seed=result['bootstrap_seed'], n_test=result['n_test'], n_groups=result['n_groups'],
                               split_sha256=result['split_sha256'], prediction_sha256=result['prediction_sha256'],
                               group_note=result['group_note'], source=str(path)))
    with (output / 'plot_ready.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    for metric in ('r2', 'mae'):
        selected = [point for point in points if point['metric'] == metric]
        with (output / f'{metric}_mean_sd_wide.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['model', *DATASETS])
            writer.writeheader()
            for model in sorted({point['model'] for point in selected}):
                writer.writerow(dict(model=model, **{point['dataset']: f"{point['plot_mean']:.4f} ± {point['plot_sd']:.4f}"
                                                     for point in selected if point['model'] == model}))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--locked-scores', type=Path, required=True)
    parser.add_argument('--corrected-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=20261021)
    parser.add_argument('--models', nargs='*')
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error('--replicates must be at least two')
    corrected = json.loads(args.corrected_manifest.read_text())
    if manifest_digest(corrected) != CORRECTED_SPLIT:
        raise ValueError('Unexpected corrected BBBC005 manifest')
    with args.locked_scores.open(newline='') as stream:
        selected = list(csv.DictReader(stream))
    signature = dict(script_sha256=digest(Path(__file__)), locked_scores_sha256=digest(args.locked_scores),
                     corrected_manifest_sha256=digest(args.corrected_manifest), bootstrap_replicates=args.replicates,
                     bootstrap_seed=args.seed, numpy_version=np.__version__, sklearn_version=sklearn.__version__)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'run_config.json', dict(input=str(args.input), locked_scores=str(args.locked_scores), **signature))
    for selection in selected:
        model, dataset = selection['model'], selection['dataset']
        if args.models and model not in args.models:
            continue
        source = args.input / model / 'global' / dataset
        destination = args.output / 'results' / model / 'global' / dataset
        destination.mkdir(parents=True, exist_ok=True)
        result_path = destination / 'component_result.json'
        prediction_path = destination / 'test_predictions.npz'
        draws_path = destination / 'bootstrap_draws.npz'
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            if (previous['provenance'] == signature and prediction_path.exists() and draws_path.exists()
                    and digest(prediction_path) == previous['prediction_sha256']
                    and digest(draws_path) == previous['bootstrap_draws_sha256']):
                print(f'RESUMED {model} {dataset}', flush=True)
                continue
            raise ValueError(f'Existing result has different provenance: {result_path}')
        targets, prediction, ids, groups, points, group_note = predict(source, selection, corrected)
        draws, group_count, stratum_sizes = grouped_bootstrap(targets, prediction, groups, dataset, args.replicates, args.seed)
        np.savez_compressed(prediction_path, true_label=targets, prediction=prediction, sample_id=ids, group_id=groups)
        np.savez_compressed(draws_path, r2=draws[:, 0], mae=draws[:, 1])
        metrics = {}
        for index, metric in enumerate(('r2', 'mae')):
            values = draws[:, index]
            values = values[np.isfinite(values)]
            low, high = np.quantile(values, [.025, .975])
            metrics[metric] = dict(value=points[metric], bootstrap_sd=float(values.std(ddof=1)),
                                   bootstrap_mean=float(values.mean()), ci_low=float(low), ci_high=float(high),
                                   valid_bootstrap_replicates=len(values))
        result = dict(model=model, dataset=dataset, alpha=selection['alpha'], checkpoint=selection['checkpoint'],
                      split_sha256=selection['split_sha256'], n_test=len(targets), n_groups=group_count,
                      stratum_group_counts=stratum_sizes, group_note=group_note, metrics=metrics,
                      bootstrap_replicates=args.replicates, bootstrap_seed=args.seed, std_ddof=1,
                      point_estimate_basis='full held-out test predictions at December 7 locked alpha',
                      uncertainty_scope='fixed-probe grouped test bootstrap; conditional on locked alpha and frozen weights',
                      source_component=str(source / 'component_result.json'), source_component_sha256=digest(source / 'component_result.json'),
                      prediction_sha256=digest(prediction_path), bootstrap_draws_sha256=digest(draws_path), provenance=signature)
        write_json(result_path, result)
        export(args.output)
        print(f"DONE {model} {dataset} R2={points['r2']:.10f} SD={metrics['r2']['bootstrap_sd']:.10f} groups={group_count}", flush=True)
    points = export(args.output)
    print(f'EXPORTED {len(points)} metric rows to {args.output}', flush=True)


if __name__ == '__main__':
    main()
