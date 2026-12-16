"""Compute additional test metrics from the saved, aligned probabilities."""
import csv
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)

from archives import WORK

METRICS = ('accuracy', 'balanced_accuracy', 'macro_precision', 'macro_auroc',
           'macro_auprc', 'mcc', 'log_loss', 'brier', 'unknown_rate')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    results = WORK / 'results'
    out = results / 'additional_metrics'
    out.mkdir(exist_ok=True)
    run_rows, group_rows, class_rows, confusion = [], [], [], {}
    for species in ('medaka', 'stickleback'):
        data = json.loads((WORK / f'{species}_manifest.json').read_text())
        rows = [r for r in data['rows'] if r['split'] == 'test']
        labels = np.asarray([r['label'] for r in rows])
        ids = np.asarray([r['sample_id'] for r in rows])
        classes = data['classes']
        targets = np.eye(len(classes))[labels]
        runs = [('official_raw', 'fixed', results / species / 'official' / 'predictions.npz', 'probability'),
                ('official_8view', 'fixed', results / species / 'official' / 'predictions.npz', 'tta')]
        for method in ('frozen', 'lora', 'full'):
            for path in sorted((results / species / method).glob('seed_*/result.json')):
                runs.append((method, path.parent.name.removeprefix('seed_'), path.with_name('predictions.npz'), 'probability'))
        groups = {}
        for method, seed, path, key in runs:
            with np.load(path) as saved:
                if not (np.array_equal(saved['sample_id'], ids) and np.array_equal(saved['truth'], labels)):
                    raise ValueError(f'Test rows differ: {path}')
                probs = saved[key].astype(np.float64)
            if probs.shape != targets.shape or not np.isfinite(probs).all() or (probs < 0).any():
                raise ValueError(f'Invalid probability array: {path}')
            if not np.allclose(probs.sum(1), 1, atol=.01):
                raise ValueError(f'Invalid probability sums: {path}')
            probs /= probs.sum(1, keepdims=True)
            pred = probs.argmax(1)
            precision, recall, _, support = precision_recall_fscore_support(
                labels, pred, labels=np.arange(len(classes)), zero_division=0)
            auroc = roc_auc_score(targets, probs, average=None)
            auprc = average_precision_score(targets, probs, average=None)
            identity = dict(species=species, method=method, seed=seed)
            scores = dict(accuracy=accuracy_score(labels, pred),
                          balanced_accuracy=balanced_accuracy_score(labels, pred),
                          macro_precision=precision.mean(), macro_auroc=auroc.mean(),
                          macro_auprc=auprc.mean(), mcc=matthews_corrcoef(labels, pred),
                          log_loss=log_loss(labels, probs, labels=np.arange(len(classes))),
                          brier=np.square(probs - targets).sum(1).mean(),
                          unknown_rate=float((pred == classes.index('UNKNOWN')).mean()) if 'UNKNOWN' in classes else None)
            run_rows.append(dict(**identity, **scores))
            groups.setdefault(method, []).append(scores)
            for i, name in enumerate(classes):
                class_rows.append(dict(**identity, class_name=name, support=int(support[i]),
                                       precision=precision[i], recall=recall[i], auroc=auroc[i], auprc=auprc[i]))
            confusion[f'{species}/{method}/{seed}'] = dict(classes=classes,
                matrix=confusion_matrix(labels, pred, labels=np.arange(len(classes))).tolist())
        for method, scores in groups.items():
            row = dict(species=species, method=method, runs=len(scores))
            for metric in METRICS:
                values = [item[metric] for item in scores if item[metric] is not None]
                row[metric] = np.mean(values) if values else None
                row[f'{metric}_sd'] = np.std(values, ddof=1) if len(values) > 1 else None
            group_rows.append(row)
    write_csv(out / 'summary.csv', group_rows)
    write_csv(out / 'per_seed.csv', run_rows)
    write_csv(out / 'per_class.csv', class_rows)
    (out / 'confusion.json').write_text(json.dumps(confusion, indent=2) + '\n')
    for row in group_rows:
        print(row['species'], row['method'], row['runs'],
              *(f'{row[k]:.4f}' if row[k] is not None else '—' for k in METRICS))


if __name__ == '__main__':
    main()
