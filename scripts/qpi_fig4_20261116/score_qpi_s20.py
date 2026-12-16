#!/usr/bin/env python3
"""Supplementary QPI readouts, with explicit limits on batch and donor claims."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path('/home/suxin/usb_device/fig4_ood_20261113/eval/qpi_fig4_20261116')
ENCODERS = ('BioPanorama', 'CCy', 'LC', 'CPA', 'EMT')


def load(task, encoder):
    with np.load(ROOT / 'features' / f'{encoder}_to_{task}.npz') as z:
        paths = z['paths'].astype(str)
        labels = z['labels'].astype(str)
        x = z['mean' if encoder == 'BioPanorama' else 'sample'].astype(np.float32)
    return paths, labels, x


def model(kind):
    return (DecisionTreeClassifier(max_depth=3, random_state=1) if kind == 'tree_depth3'
            else make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=10000)))


def score(y, pred, classes):
    return dict(macro_f1=float(f1_score(y, pred, labels=classes, average='macro', zero_division=0)),
                accuracy=float(accuracy_score(y, pred)),
                recall_by_class=dict(zip(classes, map(float, recall_score(
                    y, pred, labels=classes, average=None, zero_division=0)))))


def main():
    out = ROOT / 'scores/s20'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in ('TCells', 'Batches'):
        arrays = {encoder: load(task, encoder) for encoder in ENCODERS}
        paths, labels = arrays['BioPanorama'][:2]
        for encoder, (p, y, x) in arrays.items():
            if not np.array_equal(p, paths) or not np.array_equal(y, labels):
                raise RuntimeError(f'Identity mismatch {task} {encoder}')
            if not np.isfinite(x).all():
                raise RuntimeError(f'Nonfinite features {task} {encoder}')
        batch = np.array([p.split('/')[2] for p in paths]) if task == 'Batches' else None
        specs = []
        train_idx, test_idx = train_test_split(np.arange(len(paths)), test_size=.3, random_state=1)
        specs.append(('random_70_30', train_idx, test_idx, sorted(set(labels))))
        if task == 'Batches':
            # Only H2170 and H69 occur in both Batch1 and Batch3. Other class
            # x batch cells are absent, so a four-class batch holdout is invalid.
            common = np.isin(labels, ['H2170', 'H69'])
            for train_batch, test_batch in (('Batch1', 'Batch3'), ('Batch3', 'Batch1')):
                specs.append((f'{train_batch}_to_{test_batch}',
                              np.where(common & (batch == train_batch))[0],
                              np.where(common & (batch == test_batch))[0],
                              ['H2170', 'H69']))
        for protocol, train_idx, test_idx, classes in specs:
            (out / f'{task}_{protocol}_split.json').write_text(json.dumps(dict(
                task=task, protocol=protocol, n_train=len(train_idx), n_test=len(test_idx),
                classes=classes, train_paths=paths[train_idx].tolist(),
                test_paths=paths[test_idx].tolist()), indent=2) + '\n')
            for encoder, (_, _, x) in arrays.items():
                for head in ('tree_depth3', 'linear_probe'):
                    clf = model(head)
                    clf.fit(x[train_idx], labels[train_idx])
                    pred = clf.predict(x[test_idx])
                    result = dict(task=task, protocol=protocol, encoder=encoder, head=head,
                                  n_train=len(train_idx), n_test=len(test_idx),
                                  **score(labels[test_idx], pred, classes))
                    rows.append(result)
                    print(task, protocol, encoder, head, result['macro_f1'], flush=True)
    (out / 'all_results.json').write_text(json.dumps(rows, indent=2) + '\n')
    with (out / 'all_results.csv').open('w', newline='') as f:
        cols = [k for k in rows[0] if k != 'recall_by_class']
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows({k: row[k] for k in cols} for row in rows)
    (out / 'LIMITATIONS.md').write_text(
        'These are new matched readouts, not exact reproductions of Supplementary Fig. S20.\n'
        'The T-cell release lacks donor IDs, so the random split cannot establish donor transfer.\n'
        'The Batches release has confounded class x batch coverage. The cross-batch readout '
        'uses only H2170 and H69 in Batch1 and Batch3.\n')


if __name__ == '__main__':
    main()
