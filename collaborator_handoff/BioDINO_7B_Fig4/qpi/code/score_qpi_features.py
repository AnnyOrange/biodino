#!/usr/bin/env python3
"""Common held-out QPI comparison using frozen features (handoff version).

Protocol identical to our run (scripts/qpi_fig4_20261116/score_qpi_features.py):
  tasks CCy, LC; train_test_split(test_size=0.3, random_state=1) over the image
  list sorted by path; heads DecisionTreeClassifier(gini, max_depth=3,
  random_state=1) and StandardScaler+LogisticRegression(C=1, max_iter=10000);
  label fractions .01 .02 .05 .1 .2 .5 1.0 of the training pool, class-balanced,
  rng = default_rng(1000 + repeat), 5 repeats (1 at 100%); macro-F1.
Only the encoder list and directories are parameters. MorphoGenie encoders use
their sampled 10-D code ('sample'), DINOv3-style encoders use 'mean'.

This is a matched comparison on MorphoGenie's released-code split, not a
reproduction of the paper's Fig. 6b.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import (BIOPANORAMA, DATA, MORPHOGENIE, RESERVED, SHIPPED_FEATURES, default_feature_dir,
                        default_new_encoder, default_out_dir, feature_key)

TASKS = ('CCy', 'LC')
FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def encoder_list(new_encoder: str, include_biopanorama: bool) -> tuple[str, ...]:
    """Reference/new encoder first (it defines the canonical image order), then
    optionally BioPanorama, then the four MorphoGenie encoders."""
    encoders = [new_encoder]
    if include_biopanorama and new_encoder != BIOPANORAMA:
        encoders.append(BIOPANORAMA)
    encoders.extend(MORPHOGENIE)
    return tuple(encoders)


def add_common_args(p: argparse.ArgumentParser):
    p.add_argument('--features-dir', type=Path, default=default_feature_dir(),
                   help='dir with <encoder>_to_<task>.npz ($QPI_FEATURE_DIR, default <package>/data/features)')
    p.add_argument('--out-dir', type=Path, default=default_out_dir(),
                   help='output dir ($QPI_OUT_DIR, default ./qpi_outputs)')
    p.add_argument('--new-encoder', default=default_new_encoder(),
                   help='reference encoder compared against the MorphoGenie encoders '
                        '($QPI_NEW_ENCODER, default BioDINO7B; use BioPanorama to reproduce our run)')
    p.add_argument('--include-biopanorama', action='store_true',
                   help='also score our shipped BioPanorama features as an extra column')


def feature_path(features_dir: Path, task, encoder, suffix='.npz') -> Path:
    """New-encoder features come from features_dir; shipped baselines (MorphoGenie,
    BioPanorama) fall back to <package>/data/features if not present there."""
    path = features_dir / f'{encoder}_to_{task}{suffix}'
    if not path.exists() and encoder in RESERVED:
        path = SHIPPED_FEATURES / f'{encoder}_to_{task}{suffix}'
    return path


def load(features_dir: Path, task, encoder):
    path = feature_path(features_dir, task, encoder)
    with np.load(path, allow_pickle=False) as z:
        paths, labels = z['paths'].astype(str), z['labels'].astype(str)
        features = z[feature_key(encoder)].astype(np.float32)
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


def check_against_shipped_split(task, split):
    shipped = json.loads((DATA / f'{task}_split.json').read_text())
    for key in ('classes', 'paths_sha256', 'train_paths', 'test_paths'):
        if split[key] != shipped[key]:
            raise RuntimeError(f'{task}: split field {key!r} differs from shipped data/{task}_split.json')


def run(features_dir: Path, out_dir: Path, new_encoder: str, include_biopanorama: bool):
    encoders = encoder_list(new_encoder, include_biopanorama)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    feature_meta = {}
    for task in TASKS:
        loaded = {encoder: load(features_dir, task, encoder) for encoder in encoders}
        for encoder in encoders:
            meta = feature_path(features_dir, task, encoder, '.json')
            feature_meta[f'{encoder}_to_{task}'] = json.loads(meta.read_text()) if meta.exists() else None
        canonical_paths, labels = loaded[new_encoder][:2]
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
        check_against_shipped_split(task, split)
        (out_dir / f'{task}_split.json').write_text(json.dumps(split, indent=2) + '\n')
        for encoder in encoders:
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
    with (out_dir / 'all_scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k not in ('recall_by_class', 'confusion')])
        writer.writeheader()
        writer.writerows({k: v for k, v in row.items() if k in writer.fieldnames} for row in rows)
    (out_dir / 'all_scores.json').write_text(json.dumps(rows, indent=2) + '\n')
    (out_dir / 'protocol.json').write_text(json.dumps(dict(tasks=TASKS,
        encoders=encoders, reference_encoder=new_encoder, fractions=FRACTIONS,
        split='train_test_split(test_size=0.3,random_state=1)',
        tree='DecisionTreeClassifier(criterion=gini,max_depth=3,random_state=1)',
        linear='StandardScaler then LogisticRegression(C=1,max_iter=10000)',
        budget='class-balanced subsampling of training pool, five seeds; test fixed',
        feature_files=feature_meta,
        note='Original Fig.6b source-specific exact splits could not be recovered from released files. '
             'Handoff version of scripts/qpi_fig4_20261116/score_qpi_features.py; protocol unchanged.'),
        indent=2) + '\n')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    args = p.parse_args()
    run(args.features_dir, args.out_dir, args.new_encoder, args.include_biopanorama)


if __name__ == '__main__':
    main()
