#!/usr/bin/env python3
"""Check exact image overlap and simple pixel-statistics baselines for QPI."""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path('/home/suxin/usb_device/fig4_ood_20261113')
EVAL = ROOT / 'eval/qpi_fig4_20261116'
QPI = ROOT / 'MorphoGenie/QPI/ProcessedDatasets'


def image_stats(path):
    with Image.open(path) as image:
        image = image.convert('L').resize((64, 64))
        x = np.asarray(image, dtype=np.float32) / 255.0
    gx = np.abs(np.diff(x, axis=1))
    gy = np.abs(np.diff(x, axis=0))
    return [x.mean(), x.std(), np.quantile(x, .1), np.quantile(x, .5),
            np.quantile(x, .9), (x > .25).mean(), (x > .5).mean(),
            (x > .75).mean(), gx.mean(), gy.mean(), gx.std(), gy.std()]


def main():
    results = {}
    for task in ('CCy', 'LC'):
        split = json.loads((EVAL / 'scores' / f'{task}_split.json').read_text())
        train, test = split['train_paths'], split['test_paths']
        paths = train + test
        labels = np.array([p.split('/')[1] if task == 'CCy' else p.split('/')[2]
                           for p in paths])
        hash_to_sides = defaultdict(set)
        hash_to_labels = defaultdict(set)
        stats = []
        for i, rel in enumerate(paths):
            path = QPI / rel
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            hash_to_sides[h].add('train' if i < len(train) else 'test')
            hash_to_labels[h].add(labels[i])
            stats.append(image_stats(path))
            if i % 1000 == 0:
                print(task, i, len(paths), flush=True)
        exact_cross = sum(1 for sides in hash_to_sides.values() if len(sides) > 1)
        exact_cross_label = sum(1 for ls in hash_to_labels.values() if len(ls) > 1)
        x = np.asarray(stats, dtype=np.float32)
        y = labels
        n_train = len(train)
        baselines = {}
        for name, clf in (
            ('pixel_stats_tree_depth3', DecisionTreeClassifier(max_depth=3, random_state=1)),
            ('pixel_stats_linear', make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000))),
        ):
            clf.fit(x[:n_train], y[:n_train])
            pred = clf.predict(x[n_train:])
            baselines[name] = dict(macro_f1=float(f1_score(y[n_train:], pred, average='macro')),
                                   accuracy=float(accuracy_score(y[n_train:], pred)))
        results[task] = dict(n_images=len(paths), n_unique_sha256=len(hash_to_sides),
                             exact_cross_split_sha256=exact_cross,
                             exact_cross_label_sha256=exact_cross_label,
                             pixel_stats_baselines=baselines)
        (EVAL / 'scores' / 'image_audit.json').write_text(json.dumps(results, indent=2) + '\n')
        print(task, json.dumps(results[task]), flush=True)


if __name__ == '__main__':
    main()
