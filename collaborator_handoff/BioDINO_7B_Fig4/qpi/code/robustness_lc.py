#!/usr/bin/env python3
"""Paired LC label-budget repeats and conditional cell bootstrap (handoff version).

Protocol identical to scripts/qpi_fig4_20261116/robustness_lc.py: fixed LC
70/30 split (random_state=1, asserted equal to data/LC_split.json), both heads,
fractions .01-1.0, 20 paired class-balanced draws (seeds 1000..1019, identical
indices for all encoders), 2,000 stratified bootstrap resamples of the held-out
cells at 5% linear (rng default_rng(20261116)). 'best_of_four' is always the
best of the four MorphoGenie encoders. Only the reference encoder name and
directories are parameters.

Run score_qpi_features.py first with the same --new-encoder/--include-biopanorama:
the first five draws must reproduce its all_scores.json within 0.002 macro-F1.

Repeated label draws and cell resampling are not independent biological replicates.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import DATA, MORPHOGENIE
from score_qpi_features import add_common_args, encoder_list, load, make_head, subset_by_class


FRACTIONS = (.01, .02, .05, .10, .20, .50, 1.0)
HEADS = ('tree_depth3', 'linear_probe')
N_DRAWS = 20
N_BOOTSTRAP = 2000


def f1(y, pred, classes):
    return float(f1_score(y, pred, labels=classes, average='macro', zero_division=0))


def run(features_dir: Path, scores_dir: Path, new: str, include_biopanorama: bool):
    encoders = encoder_list(new, include_biopanorama)
    out = scores_dir / 'lc_robustness'
    out.mkdir(parents=True, exist_ok=True)
    loaded = {m: load(features_dir, 'LC', m) for m in encoders}
    paths, y = loaded[new][:2]
    classes = sorted(set(y))
    for m in encoders:
        assert np.array_equal(loaded[m][0], paths)
        assert np.array_equal(loaded[m][1], y)
    train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=1)
    assert paths[test].tolist() == json.loads((DATA / 'LC_split.json').read_text())['test_paths']
    rows = []
    predictions = {}
    for head in HEADS:
        for frac in FRACTIONS:
            for draw in range(N_DRAWS if frac < 1 else 1):
                fit = subset_by_class(y, train, frac, 1000 + draw)
                for model in encoders:
                    clf = make_head(head)
                    clf.fit(loaded[model][2][fit], y[fit])
                    pred = clf.predict(loaded[model][2][test])
                    score = f1(y[test], pred, classes)
                    rows.append(dict(head=head, label_fraction=frac, draw=draw,
                                     model=model, n_train=len(fit), n_test=len(test),
                                     macro_f1=score))
                    if frac == .05 and head == 'linear_probe':
                        predictions[(draw, model)] = pred
                if draw % 5 == 4:
                    print(head, frac, 'draw', draw, flush=True)

    # The 5-draw results from score_qpi_features.py must reproduce; this checks
    # scoring and the fixed train/test split before any new uncertainty is reported.
    old_path = scores_dir / 'all_scores.json'
    if not old_path.exists():
        raise SystemExit(f'{old_path} missing: run score_qpi_features.py first with the same --out-dir')
    old = json.loads(old_path.read_text())
    old_lookup = {(r['head'], r['label_fraction'], r['repeat'], r['encoder']): r['macro_f1']
                  for r in old if r['task'] == 'LC'}
    max_abs_replication_delta = 0.0
    for r in rows:
        if r['draw'] < 5:
            key = (r['head'], r['label_fraction'], r['draw'], r['model'])
            if key not in old_lookup:
                raise SystemExit(f'{key} missing in {old_path}: rerun scoring with the same encoder options')
            delta = abs(r['macro_f1'] - old_lookup[key])
            max_abs_replication_delta = max(max_abs_replication_delta, delta)
            if delta > 0.002:
                raise RuntimeError(f'Failed original-score replication: {key}, delta={delta}')

    with (out / 'draw_scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    summary = []
    for head in HEADS:
        for frac in FRACTIONS:
            for model in encoders:
                v = np.array([r['macro_f1'] for r in rows if r['head'] == head
                              and r['label_fraction'] == frac and r['model'] == model])
                summary.append(dict(head=head, label_fraction=frac, model=model,
                                    n_draws=len(v), mean=float(v.mean()),
                                    sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                    min=float(v.min()), max=float(v.max())))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)

    # At 5%: paired differences over identical label draws, plus a stratified
    # bootstrap on the fixed held-out cell set. The latter conditions on this
    # acquisition and is not a confidence interval over future experiments.
    rng = np.random.default_rng(20261116)
    truth = y[test]
    by_class = [np.flatnonzero(truth == c) for c in classes]
    compared = [m for m in encoders if m != new]          # MorphoGenie (+ BioPanorama if included)
    baseline_models = [m for m in compared if m in MORPHOGENIE]
    score_lookup = {(r['head'], r['label_fraction'], r['draw'], r['model']): r['macro_f1'] for r in rows}
    paired = {}
    for m in compared:
        v = np.array([score_lookup['linear_probe', .05, d, new] -
                      score_lookup['linear_probe', .05, d, m] for d in range(N_DRAWS)])
        paired[m] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                         min=float(v.min()), max=float(v.max()), all_positive=bool(np.all(v > 0)))
    bootstrap = {m: [] for m in compared}
    bootstrap['best_of_four'] = []
    for _ in range(N_BOOTSTRAP):
        d = int(rng.integers(N_DRAWS))
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in by_class])
        ref = f1(truth[idx], predictions[d, new][idx], classes)
        others = {m: f1(truth[idx], predictions[d, m][idx], classes) for m in compared}
        for m in compared:
            bootstrap[m].append(ref - others[m])
        bootstrap['best_of_four'].append(ref - max(others[m] for m in baseline_models))
    ci = {m: dict(q025=float(np.quantile(v, .025)), median=float(np.median(v)),
                  q975=float(np.quantile(v, .975))) for m, v in bootstrap.items()}
    stats = dict(task='LC', head='linear_probe', label_fraction=.05, reference_encoder=new,
                 n_train=int(next(r['n_train'] for r in rows if r['label_fraction'] == .05)),
                 n_test=len(test), n_draws=N_DRAWS, n_bootstrap=N_BOOTSTRAP,
                 paired_label_draw_difference=paired, conditional_bootstrap_difference=ci,
                 max_abs_replication_delta=max_abs_replication_delta,
                 note='Differences are reference_encoder minus the named model. Bootstrap stratifies by '
                      'target class and resamples cells within the same fixed test set; label draws are '
                      'paired. best_of_four = best of the four MorphoGenie encoders. Not independent '
                      'experiments or patient-level inference.')
    (out / 'five_percent_stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    (out / 'protocol.json').write_text(json.dumps(dict(
        source='released MorphoGenie QPI LC images, new matched re-evaluation',
        fixed_split='70/30 random_state=1, same as prior pilot',
        encoders=list(encoders), reference_encoder=new, heads=HEADS, label_fractions=FRACTIONS,
        label_sampling='class-balanced training subsamples, seeds 1000..1019; identical indices for all models',
        bootstrap='2000 stratified resamples of fixed held-out cells, one paired label draw per resample, seed 20261116',
        scope='within-released-acquisition only; no biological replicate or new-batch uncertainty'), indent=2) + '\n')
    print('COMPLETE', json.dumps(stats), flush=True)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    args = p.parse_args()
    run(args.features_dir, args.out_dir, args.new_encoder, args.include_biopanorama)


if __name__ == '__main__':
    main()
