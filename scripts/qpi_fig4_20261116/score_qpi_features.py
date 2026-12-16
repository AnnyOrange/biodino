#!/usr/bin/env python3
"""Common held-out QPI comparison using frozen published and BioPanorama features.

This is a new matched protocol based on the released MorphoGenie example's
70/30 split (seed 1) and depth-3 decision tree. It is not represented as an
exact reproduction of Fig. 6b, whose split identities are unavailable.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path('/home/suxin/usb_device/fig4_ood_20261113/eval/qpi_fig4_20261116')
FEATURES = ROOT / 'features'
SCORES = ROOT / 'scores'
ENCODERS = ('BioPanorama', 'CCy', 'LC', 'CPA', 'EMT')
TASKS = ('CCy', 'LC')
FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def load(task, encoder):
    path = FEATURES / f'{encoder}_to_{task}.npz'
    with np.load(path, allow_pickle=False) as z:
        paths, labels = z['paths'].astype(str), z['labels'].astype(str)
        features = z['sample' if encoder != 'BioPanorama' else 'mean'].astype(np.float32)
        mean = z['mean'].astype(np.float32)
    if not (len(paths) == len(labels) == len(features)):
        raise RuntimeError(f'Mismatched array lengths in {path}')
    if not np.all(np.isfinite(features)):
        raise RuntimeError(f'Nonfinite features in {path}')
    return paths, labels, features, mean


def make_head(kind):
    if kind == 'tree_depth3':
        return DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=1)
    if kind == 'linear_probe':
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=10000))
    raise ValueError(kind)


def metrics(y, pred, classes):
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=classes, average='macro', zero_division=0)),
                weighted_f1=float(f1_score(y, pred, labels=classes, average='weighted', zero_division=0)),
                recall_by_class={str(k): float(v) for k, v in zip(classes, recall_score(
                    y, pred, labels=classes, average=None, zero_division=0))},
                confusion=confusion_matrix(y, pred, labels=classes).tolist())


def subset_by_class(y, train_idx, fraction, seed):
    if fraction == 1.0:
        return np.array(train_idx)
    rng = np.random.default_rng(seed)
    chosen = []
    for label in sorted(set(y[train_idx])):
        pool = np.asarray(train_idx)[y[train_idx] == label]
        n = max(2, round(len(pool) * fraction))
        chosen.extend(rng.choice(pool, size=min(n, len(pool)), replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=int)


def main():
    SCORES.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in TASKS:
        loaded = {encoder: load(task, encoder) for encoder in ENCODERS}
        canonical_paths, labels = loaded['BioPanorama'][:2]
        classes = sorted(set(labels))
        for encoder, (paths, y, *_rest) in loaded.items():
            if not np.array_equal(paths, canonical_paths) or not np.array_equal(y, labels):
                raise RuntimeError(f'Image identity/order mismatch: {task} {encoder}')
        all_idx = np.arange(len(labels))
        train_idx, test_idx = train_test_split(all_idx, test_size=0.3, random_state=1)
        split = dict(task=task, classes=classes, paths_sha256=hashlib.sha256(
            '\n'.join(canonical_paths).encode()).hexdigest(),
            train_paths=canonical_paths[train_idx].tolist(), test_paths=canonical_paths[test_idx].tolist(),
            protocol='released MorphoGenie_Test.py 70/30 seed1; depth3 decision tree; '
                     'macro-F1; new matched comparison, not exact Fig.6b reproduction')
        (SCORES / f'{task}_split.json').write_text(json.dumps(split, indent=2) + '\n')
        for encoder in ENCODERS:
            features = loaded[encoder][2]
            for kind in ('tree_depth3', 'linear_probe'):
                for fraction in FRACTIONS:
                    for repeat in range(5 if fraction < 1.0 else 1):
                        fit_idx = subset_by_class(labels, train_idx, fraction, 1000 + repeat)
                        clf = make_head(kind)
                        clf.fit(features[fit_idx], labels[fit_idx])
                        prediction = clf.predict(features[test_idx])
                        row = dict(task=task, encoder=encoder, head=kind,
                                   label_fraction=fraction, repeat=repeat,
                                   n_train=len(fit_idx), n_test=len(test_idx),
                                   **metrics(labels[test_idx], prediction, classes))
                        rows.append(row)
                        if fraction == 1.0:
                            print(task, encoder, kind, 'macro-F1', row['macro_f1'],
                                  'accuracy', row['accuracy'], flush=True)
    with (SCORES / 'all_scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k not in ('recall_by_class', 'confusion')])
        writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k in writer.fieldnames} for row in rows)
    (SCORES / 'all_scores.json').write_text(json.dumps(rows, indent=2) + '\n')
    (SCORES / 'protocol.json').write_text(json.dumps(dict(tasks=TASKS,
        encoders=ENCODERS, fractions=FRACTIONS, split='train_test_split(test_size=0.3,random_state=1)',
        tree='DecisionTreeClassifier(criterion=gini,max_depth=3,random_state=1)',
        linear='StandardScaler then LogisticRegression(C=1,max_iter=10000)',
        budget='class-balanced subsampling of training pool, five seeds; test fixed',
        checkpoint='preselected BioPanorama lw5 step79543',
        note='Original Fig.6b source-specific exact splits could not be recovered from released files.'),
        indent=2) + '\n')


if __name__ == '__main__':
    main()
