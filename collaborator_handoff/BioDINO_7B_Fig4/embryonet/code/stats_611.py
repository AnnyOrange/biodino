#!/usr/bin/env python3
"""Significance for the 611-embryo paper-protocol label budget versus the released EmbryoNet.

Per budget (25/50/75 % of 611: 10 draws; 100 %: main experiment, 3 seeds): across-draw mean, sample
SD, 95 % t CI; one-sample t test of draws against EmbryoNet; hierarchical bootstrap of the paired
difference (pick a draw, resample the 102 test embryos, score both models on the same embryos),
95 % percentile interval and one-sided p (BioPano-L > EmbryoNet). 8-view, raw and track, accuracy
macro-F1 and balanced accuracy (mean per-class recall). Same estimator as stats_lowdata.py.

Handoff version: python stats_611.py --work W [--mode biodino7b_frozen_attn_reg]
(defaults: --out W/paper_budget_611, --official W/results/medaka/official,
 --main-dir W/results/medaka/<mode>; code = this directory).
"""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import stats

import paths

paths.apply_cli()
HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', default='biodino7b_frozen_attn_reg')
    p.add_argument('--out', type=Path, default=None)       # paper_budget_611 dir
    p.add_argument('--official', type=Path, default=None)  # dir with predictions_selected.npz
    p.add_argument('--main-dir', type=Path, default=None)  # <mode>/seed_*/predictions.npz of the main experiment
    p.add_argument('--boot', type=int, default=5000)
    a = p.parse_args()
    work = Path(os.environ['EMBRYONET_WORK']) if os.environ.get('EMBRYONET_WORK') else None
    a.out = a.out or work / 'paper_budget_611'
    a.official = a.official or work / 'results' / 'medaka' / 'official'
    if not (a.official / 'predictions_selected.npz').exists():  # shipped with this package
        a.official = HERE.parent / 'reference' / 'results' / 'medaka' / 'official'
    a.main_dir = a.main_dir or work / 'results' / 'medaka' / a.mode
    sys.path.insert(0, str(HERE))
    from score_v2 import embryo_logic, tracks
    rng = np.random.default_rng(20261203)
    index = json.loads((a.out / 'budget_index.json').read_text())
    man = json.loads(Path(index[0]['manifest']).read_text())
    k = len(man['classes'])
    rows = [r for r in man['rows'] if r['split'] == 'test']
    ids = [r['sample_id'] for r in rows]
    truth = np.array([r['label'] for r in rows])
    present = sorted(set(truth.tolist()))
    order = tracks(rows)
    keys = sorted({(r['group'], r['embryo']) for r in rows})
    eidx = np.array([keys.index((r['group'], r['embryo'])) for r in rows])
    n_emb = len(keys)

    def counts(pred):
        out = np.zeros((n_emb, 2 + 3 * k))
        np.add.at(out[:, 0], eidx, (pred == truth).astype(float))
        np.add.at(out[:, 1], eidx, 1.0)
        for c in range(k):
            np.add.at(out[:, 2 + 3 * c], eidx, ((pred == c) & (truth == c)).astype(float))
            np.add.at(out[:, 3 + 3 * c], eidx, ((pred == c) & (truth != c)).astype(float))
            np.add.at(out[:, 4 + 3 * c], eidx, ((pred != c) & (truth == c)).astype(float))
        return out

    def metrics(tot):
        acc = tot[..., 0] / tot[..., 1]
        f1 = np.mean([np.where(2 * tot[..., 2 + 3 * c] + tot[..., 3 + 3 * c] + tot[..., 4 + 3 * c] > 0,
                               2 * tot[..., 2 + 3 * c] / np.maximum(2 * tot[..., 2 + 3 * c] + tot[..., 3 + 3 * c]
                                                                     + tot[..., 4 + 3 * c], 1e-12), 0.)
                      for c in present], axis=0)
        ba = np.mean([tot[..., 2 + 3 * c] / np.maximum(tot[..., 2 + 3 * c] + tot[..., 4 + 3 * c], 1e-12)
                      for c in present], axis=0)  # balanced accuracy = mean per-class recall
        return acc, f1, ba

    def load(path):
        with np.load(path) as d:
            assert d['sample_id'].tolist() == ids, path
            pred = d['tta'].argmax(1)
        corrected = pred.copy()
        for ix in order:
            corrected[ix] = embryo_logic(pred[ix])
        return dict(raw=counts(pred), track=counts(corrected))

    official = load(a.official / 'predictions_selected.npz')
    groups = defaultdict(list)
    for item in index:
        path = a.out / 'runs' / item['tag'] / a.mode / 'final' / 'predictions.npz'
        groups[item['fraction_of_611']].append((f"draw_{item['draw']}", load(path), item['embryos']))
    for seed in (17, 23, 42):
        groups[1.0].append((f'main_seed_{seed}', load(a.main_dir / f'seed_{seed}' / 'predictions.npz'), 611))
    table = []
    for frac in sorted(groups):
        runs = groups[frac]
        for post in ('raw', 'track'):
            off = metrics(official[post].sum(0))
            per = np.array([metrics(c[post].sum(0)) for _, c, _ in runs])
            stacked = np.stack([c[post] for _, c, _ in runs])
            pick = rng.integers(len(runs), size=a.boot)
            w = rng.multinomial(n_emb, np.full(n_emb, 1 / n_emb), size=a.boot).astype(float)
            b = metrics(np.einsum('be,bec->bc', w, stacked[pick]))
            o = metrics(w @ official[post])
            for j, m in enumerate(('accuracy', 'f_score_macro', 'balanced_accuracy')):
                x = per[:, j]
                n = len(x)
                sd = x.std(ddof=1)
                half = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)
                d = b[j] - o[j]
                table.append(dict(fraction_of_611=frac, train_embryos=runs[0][2], post=post, metric=m, n=n,
                                  mean=round(x.mean(), 4), sd=round(sd, 4), ci95_low=round(x.mean() - half, 4),
                                  ci95_high=round(x.mean() + half, 4), embryonet=round(float(off[j]), 4),
                                  diff=round(x.mean() - float(off[j]), 4),
                                  t_p_greater=float(f"{stats.ttest_1samp(x, off[j], alternative='greater').pvalue:.3g}"),
                                  boot_ci95_low=round(float(np.percentile(d, 2.5)), 4),
                                  boot_ci95_high=round(float(np.percentile(d, 97.5)), 4),
                                  boot_p_greater=float(f'{max((d <= 0).mean(), 1 / a.boot):.3g}'),
                                  per_draw=';'.join(f'{v:.4f}' for v in x)))
    with (a.out / 'paper_budget_611_stats.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    for r in table:
        print(r['fraction_of_611'], r['post'], r['metric'], r['n'], r['mean'], r['sd'], 'EN', r['embryonet'],
              'diff', r['diff'], 'boot', r['boot_ci95_low'], r['boot_ci95_high'], 'p', r['boot_p_greater'])


if __name__ == '__main__':
    main()
