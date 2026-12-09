#!/usr/bin/env python3
"""LC linear discriminant projection of held-out cells (Fig. 4d), handoff version.

Same fixed LC 70/30 split as score_qpi_features.py / robustness_lc.py
(train_test_split(random_state=1), asserted equal to data/LC_split.json: 4,197
training and 1,800 held-out cells). For each encoder independently:

  StandardScaler fitted on training cells -> LinearDiscriminantAnalysis(n_components=2,
  solver='svd') fitted on training cells and their cell-line labels -> transform the
  held-out cells.

Reported per encoder (held-out cells only, in the 2-D LDA space):
  silhouette  sklearn silhouette_score(held-out 2-D coordinates, cell line)
  knn15_acc   15-NN accuracy of held-out cells against the training cells' 2-D coordinates
The method is the one used for our BioPanorama-L panel (make_qpi_lc_umap_lda.py), applied
to the split used in Fig. 4b,c. Held-out labels are never used to fit anything.

Encoders: the new encoder (default $QPI_NEW_ENCODER = BioDINO7B, features 'mean') and the
MorphoGenie encoder trained on LC (features 'sample'); --include-biopanorama adds our
shipped BioPanorama-L features. CPU only, about a minute.

Outputs in <out-dir>/lc_lda/:
  lda_coordinates.csv   encoder, split (train/test), path, cell_line, ld1, ld2
  lda_metrics.json      per encoder: silhouette, knn15_acc, explained_variance_ratio, n_train, n_test,
                        feature file sha256; plus split identity
  lc_lda.png / .pdf / .svg

Usage: python plot_lc_lda.py [--features-dir DIR] [--out-dir DIR] [--new-encoder NAME] [--include-biopanorama]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import BIOPANORAMA, DATA, feature_key, paths_sha256
from score_qpi_features import add_common_args, feature_path, load

COMPARATOR = 'LC'  # MorphoGenie-LC: the only MorphoGenie encoder compared on the LC task
LINE_COLORS = {'H1975': '#3d7fb8', 'H2170': '#d0a040', 'H526': '#c2477a'}
DISPLAY = {COMPARATOR: 'MorphoGenie-LC', BIOPANORAMA: 'BioPanorama-L'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def project(x, y, train, test):
    scaler = StandardScaler().fit(x[train])
    lda = LinearDiscriminantAnalysis(n_components=2, solver='svd').fit(scaler.transform(x[train]), y[train])
    return (lda.transform(scaler.transform(x[train])), lda.transform(scaler.transform(x[test])),
            lda.explained_variance_ratio_.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_common_args(p)
    a = p.parse_args()
    if a.new_encoder == COMPARATOR:
        raise SystemExit('--new-encoder must not be the MorphoGenie comparator')
    encoders = [a.new_encoder] + ([BIOPANORAMA] if a.include_biopanorama and a.new_encoder != BIOPANORAMA else []) \
        + [COMPARATOR]
    out = a.out_dir / 'lc_lda'
    out.mkdir(parents=True, exist_ok=True)

    loaded = {m: load(a.features_dir, 'LC', m) for m in encoders}
    paths, labels = loaded[a.new_encoder][:2]
    for m in encoders:
        if not (np.array_equal(loaded[m][0], paths) and np.array_equal(loaded[m][1], labels)):
            raise SystemExit(f'{m}: image list/labels differ from {a.new_encoder}')
    split_ref = json.loads((DATA / 'LC_split.json').read_text())
    if paths_sha256(paths.tolist()) != split_ref['paths_sha256']:
        raise SystemExit('LC paths_sha256 differs from data/LC_split.json')
    train, test = train_test_split(np.arange(len(labels)), test_size=.3, random_state=1)
    if paths[test].tolist() != split_ref['test_paths'] or paths[train].tolist() != split_ref['train_paths']:
        raise SystemExit('LC split differs from data/LC_split.json')
    lines = sorted(set(labels))
    y = np.searchsorted(lines, labels)

    metrics, coords = {}, {}
    rows = []
    for m in encoders:
        x = loaded[m][2]
        ref, held, evr = project(x, y, train, test)
        knn = float(KNeighborsClassifier(15).fit(ref, y[train]).score(held, y[test]))
        sil = float(silhouette_score(held, y[test]))
        fpath = feature_path(a.features_dir, 'LC', m)
        metrics[m] = dict(display=DISPLAY.get(m, m), feature_field=feature_key(m), feature_dim=int(x.shape[1]),
                          feature_file=str(fpath), feature_sha256=sha256_file(fpath),
                          silhouette=sil, knn15_acc=knn, explained_variance_ratio=evr,
                          n_train=int(len(train)), n_test=int(len(test)))
        coords[m] = held
        for split, idx, xy in (('train', train, ref), ('test', test, held)):
            for i, j in enumerate(idx):
                rows.append(dict(encoder=m, split=split, path=paths[j], cell_line=labels[j],
                                 ld1=float(xy[i, 0]), ld2=float(xy[i, 1])))
        print(f'{m}: silhouette {sil:.4f}  15-NN acc {knn:.4f}  dim {x.shape[1]}', flush=True)

    with (out / 'lda_coordinates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / 'lda_metrics.json').write_text(json.dumps(dict(
        task='LC', split='train_test_split(test_size=0.3, random_state=1) == data/LC_split.json',
        paths_sha256=split_ref['paths_sha256'], cell_lines=lines,
        method='StandardScaler + LinearDiscriminantAnalysis(n_components=2, solver=svd) fitted on training '
               'cells only; held-out cells transformed; silhouette and 15-NN accuracy on held-out 2-D coordinates',
        encoders=metrics), indent=2))

    plt.rcParams.update({'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axs = plt.subplots(1, len(encoders), figsize=(3.4 * len(encoders), 3.4), squeeze=False)
    for ax, m in zip(axs[0], encoders):
        held = coords[m]
        for k, line in enumerate(lines):
            sel = y[test] == k
            ax.scatter(held[sel, 0], held[sel, 1], s=3, alpha=.6, lw=0, color=LINE_COLORS.get(line), label=line)
        ax.set_title(DISPLAY.get(m, m))
        ax.text(.98, .03, f"silhouette {metrics[m]['silhouette']:.3f}", transform=ax.transAxes, ha='right')
        ax.set_xlabel('LDA 1'), ax.set_ylabel('LDA 2')
        ax.set_xticks([]), ax.set_yticks([])
    axs[0, 0].legend(frameon=False, markerscale=3, loc='upper left')
    fig.suptitle(f'LC held-out cells (n = {len(test):,}); LDA fitted on {len(train):,} training cells')
    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'lc_lda.{ext}', dpi=300)
    print('wrote', out)


if __name__ == '__main__':
    main()
